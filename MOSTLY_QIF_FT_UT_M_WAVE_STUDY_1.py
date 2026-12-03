# MOSTLY_QIF_EMG_M_WAVE_UT.py
# ------------------------------------------------------------
# UT_fiber_type EMG M-wave analysis across UT trials (Proximal + Distal + Bipolar + Latency/CV)
# - Uses df_emg_mwave_ut_filt (your 10–999 Hz BP, no notch output)
# - UT windows are built from UT_comments with labels: UT_{i}_start / UT_{i}_end
# - Logic/workflow intentionally mirrors MOSTLY_QIF_EMG_M_WAVE_SETS / _NMA
# ------------------------------------------------------------

from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple, Optional, Any, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import simpson


__all__ = [
    "build_ft_ut_ut_time_ranges",
    "detect_stimulation_onset",
    "analyze_proximal_mwave",
    "analyze_distal_mwave",
    "analyze_bipolar_mwave",
    "compute_latency_and_conduction_velocity",
    "run_emg_m_wave_ft_ut",
]


# =============================================================================
# Comments helpers
# =============================================================================

def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(s))


def _format_label_for_title(set_key: str) -> str:
    # e.g., "UT_1" -> "UT 1"
    return " ".join(str(set_key).split("_"))


def _get_comment_col(df_comments: pd.DataFrame) -> str:
    """Try common comment column names."""
    for c in ("comments", "comment", "label", "marker", "event", "Event"):
        if c in df_comments.columns:
            return c
    raise KeyError("Could not find a comment column. Tried: comments/comment/label/marker/event")


def _get_time_col(df_comments: pd.DataFrame) -> str:
    """Try common time column names."""
    for c in ("time_s", "time", "Time (s)", "timestamp_s", "t_s"):
        if c in df_comments.columns:
            return c
    raise KeyError("Could not find a time column. Tried: time_s/time/Time (s)/timestamp_s/t_s")


def build_ft_ut_ut_time_ranges(
    UT_comments: pd.DataFrame,
    *,
    label_prefix: str = "UT",
    time_col: Optional[str] = None,
    comment_col: Optional[str] = None,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Build UT_time_ranges from UT_comments.

    Expected labels:
        UT_{i}_start
        UT_{i}_end

    Output:
        {"UT_1": [(start, end)], "UT_2": [(start, end)], ...}
    """
    if UT_comments is None or UT_comments.empty:
        print("Warning: UT_comments is empty. No UT ranges built.")
        return {}

    if comment_col is None:
        comment_col = _get_comment_col(UT_comments)
    if time_col is None:
        time_col = _get_time_col(UT_comments)

    dfc = UT_comments.copy()
    dfc[comment_col] = dfc[comment_col].astype(str)

    labels = dfc[comment_col].values
    idxs: set[int] = set()
    for lab in labels:
        m1 = re.match(rf"^{re.escape(label_prefix)}_(\d+)_start$", lab)
        if m1:
            idxs.add(int(m1.group(1)))
            continue
        m2 = re.match(rf"^{re.escape(label_prefix)}_(\d+)_end$", lab)
        if m2:
            idxs.add(int(m2.group(1)))

    if not idxs:
        print(f"Warning: No {label_prefix}_{{i}}_start/end labels found in UT_comments.")
        return {}

    UT_time_ranges: Dict[str, List[Tuple[float, float]]] = {}

    for i in sorted(idxs):
        start_lab = f"{label_prefix}_{i}_start"
        end_lab = f"{label_prefix}_{i}_end"

        start_times = dfc.loc[dfc[comment_col] == start_lab, time_col].astype(float).tolist()
        end_times = dfc.loc[dfc[comment_col] == end_lab, time_col].astype(float).tolist()

        if not start_times or not end_times:
            print(f"Warning: Missing {start_lab} or {end_lab}. Skipping UT_{i}.")
            continue

        n_pairs = min(len(start_times), len(end_times))
        pairs: List[Tuple[float, float]] = []
        for k in range(n_pairs):
            s = float(start_times[k])
            e = float(end_times[k])
            if e <= s:
                print(f"Warning: End time <= start time for UT_{i}: {s} to {e}. Skipping pair.")
                continue
            pairs.append((s, e))

        if pairs:
            UT_time_ranges[f"UT_{i}"] = pairs

    print("UT Time Ranges (seconds):", UT_time_ranges)
    return UT_time_ranges


# =============================================================================
# Detection (robust candidates + QC)
# =============================================================================

def _rising_edges(t: np.ndarray, x: np.ndarray, thr: float) -> np.ndarray:
    """Return candidate onset times for rising edges across threshold."""
    if len(x) < 2:
        return np.array([], dtype=float)
    cross = (x[:-1] <= thr) & (x[1:] > thr)
    return t[1:][cross]


def _window_mean(
    df: pd.DataFrame,
    *,
    time_col: str,
    sig_col: str,
    t0: float,
    t1: float,
    min_samples: int = 10,
) -> Optional[float]:
    w = df[(df[time_col] >= t0) & (df[time_col] <= t1)]
    if w.empty or len(w) < min_samples:
        return None
    return float(w[sig_col].mean())


def _compute_baseline_post_adaptive(
    df: pd.DataFrame,
    *,
    time_col: str,
    sig_col: str,
    min_time: float,
    baseline_dur_s: float,
    baseline_post_delay_s: float = 0.10,
    min_samples: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """
    baseline_post = mean of a window of duration baseline_dur_s.

    Default window starts at (min_time + baseline_post_delay_s) and spans forward.
    If insufficient data, use the furthest available segment after min_time and compute backwards
    with the same duration.

    Returns: (baseline_post, diag)
    """
    t_min = float(min_time)
    t_end = float(df[time_col].max())

    # primary attempt: forward window from min_time + delay
    t0 = t_min + float(baseline_post_delay_s)
    t1 = t0 + float(baseline_dur_s)

    v = _window_mean(df, time_col=time_col, sig_col=sig_col, t0=t0, t1=t1, min_samples=min_samples)
    if v is not None:
        return v, {"mode": "forward_after_min", "t0": float(t0), "t1": float(t1)}

    # fallback: use furthest possible window ending at last sample (but after min_time)
    t1b = t_end
    t0b = max(t_min, t1b - float(baseline_dur_s))

    v2 = _window_mean(df, time_col=time_col, sig_col=sig_col, t0=t0b, t1=t1b, min_samples=min_samples)
    if v2 is not None:
        return v2, {"mode": "backward_from_end", "t0": float(t0b), "t1": float(t1b)}

    # last resort: single-point
    last_val = float(df.loc[df[time_col].idxmax(), sig_col])
    return last_val, {"mode": "single_point_last_resort", "t0": float(t_end), "t1": float(t_end)}


def _local_baseline(
    df: pd.DataFrame,
    *,
    time_col: str,
    sig_col: str,
    onset_time: float,
    baseline_pre_s: float,
    baseline_post_s: float,
) -> Tuple[Optional[float], Optional[float], Dict[str, Any]]:
    """
    Baseline computed from a local window [onset - baseline_pre_s, onset - baseline_post_s].
    Returns (mean, std, diag). If insufficient data, returns (None, None,...)
    """
    t0 = onset_time - baseline_pre_s
    t1 = onset_time - baseline_post_s
    if t1 <= t0:
        return None, None, {"error": "Invalid baseline window", "t0": t0, "t1": t1}

    w = df[(df[time_col] >= t0) & (df[time_col] <= t1)]
    if w.empty or len(w) < 3:
        return None, None, {"error": "Insufficient baseline samples", "n": int(len(w)), "t0": t0, "t1": t1}

    m = float(w[sig_col].mean())
    s = float(w[sig_col].std()) if len(w) > 1 else 0.0
    return m, s, {"t0": float(t0), "t1": float(t1), "n": int(len(w))}


def detect_stimulation_onset(
    filtered_df: pd.DataFrame,
    emg_column: str = "Proximal EMG",
    stimulator_column: str = "Stimulator",
    stim_threshold: float = 4.9,
    emg_threshold_multiplier: float = 10.0,
    baseline_window: float = 0.01,  # kept for API compatibility
    time_col: str = "time_s",
    *,
    fs_hz: float = 2000.0,
    fallback_baseline_s: float = 0.02,
    max_emg_candidates: int = 5,
) -> Tuple[Optional[float], str, Dict[str, Any]]:
    """
    Robust onset detection:
      1) stim rising-edge candidates (preferred)
      2) EMG fallback candidates ranked by deviation magnitude (NOT earliest)

    Returns:
        (onset_time, detection_method, diagnostic_info)
    """
    if filtered_df is None or filtered_df.empty:
        return None, "failed", {"error": "Empty search window"}

    if time_col not in filtered_df.columns:
        return None, "failed", {"error": f"Missing time_col: {time_col}"}

    df = filtered_df.copy()
    t = df[time_col].to_numpy(dtype=float)

    diagnostic_info: Dict[str, Any] = {}

    # 1) stim rising-edge
    stim_candidates = np.array([], dtype=float)
    if stimulator_column in df.columns:
        stim = df[stimulator_column].to_numpy(dtype=float)
        stim_candidates = _rising_edges(t, stim, stim_threshold)
        if stim_candidates.size > 0:
            onset_time = float(stim_candidates.min())
            diagnostic_info.update({
                "method": "stimulator",
                "threshold": float(stim_threshold),
                "n_stim_edges": int(stim_candidates.size),
                "stim_first_edge_time": float(onset_time),
            })
            return onset_time, "stimulator", diagnostic_info

    # 2) EMG fallback — ranked deviation candidates
    if emg_column not in df.columns:
        return None, "failed", {"error": f"EMG column not found: {emg_column}"}

    t_start = float(np.nanmin(t))
    t_end = float(np.nanmax(t))
    baseline_end = t_start + min(float(fallback_baseline_s), max(0.001, 0.2 * (t_end - t_start)))
    base = df[df[time_col] <= baseline_end]
    if base.empty or len(base) < 3:
        base = df.head(max(3, len(df) // 10))

    mu = float(base[emg_column].mean())
    sd = float(base[emg_column].std()) if len(base) > 1 else 0.0

    if not np.isfinite(sd) or sd <= 0:
        return None, "failed", {"error": "Baseline SD invalid for EMG fallback", "baseline_std": float(sd)}

    dev = np.abs(df[emg_column].to_numpy(dtype=float) - mu)
    thr = sd * float(emg_threshold_multiplier)

    idx = np.where(dev > thr)[0]
    if idx.size == 0:
        diff = np.abs(np.diff(df[emg_column].to_numpy(dtype=float), prepend=np.nan))
        dthr = sd * float(emg_threshold_multiplier / 2.0)
        didx = np.where(diff > dthr)[0]
        if didx.size == 0:
            diagnostic_info.update({
                "error": "No artifact detected",
                "baseline_mean": float(mu),
                "baseline_std": float(sd),
                "deviation_threshold": float(thr),
                "diff_threshold": float(dthr),
                "max_deviation": float(np.nanmax(dev)),
                "n_stim_edges": int(stim_candidates.size),
            })
            return None, "failed", diagnostic_info

        ranked = didx[np.argsort(diff[didx])[::-1]][:max_emg_candidates]
        onset_time = float(t[int(ranked[0])])
        diagnostic_info.update({
            "method": "emg_derivative_fallback",
            "baseline_mean": float(mu),
            "baseline_std": float(sd),
            "diff_threshold": float(dthr),
            "picked_rank": 1,
            "n_candidates": int(ranked.size),
        })
        return onset_time, "emg_fallback", diagnostic_info

    ranked = idx[np.argsort(dev[idx])[::-1]][:max_emg_candidates]
    onset_time = float(t[int(ranked[0])])
    diagnostic_info.update({
        "method": "emg_fallback",
        "baseline_mean": float(mu),
        "baseline_std": float(sd),
        "deviation_threshold": float(thr),
        "max_deviation": float(np.nanmax(dev)),
        "picked_rank": 1,
        "n_candidates": int(ranked.size),
        "n_stim_edges": int(stim_candidates.size),
    })
    return onset_time, "emg_fallback", diagnostic_info


def _savefig(fig: plt.Figure, out_path: Optional[str], dpi: int = 92) -> None:
    if out_path is None:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


# =============================================================================
# Core analyser
# =============================================================================

def _analyze_single_channel_mwave(
    *,
    df_emg_mwave_filt: pd.DataFrame,
    UT_time_ranges: Dict[str, List[Tuple[float, float]]],
    results_ut: str,
    emg_col: str,
    stim_col: str = "Stimulator",
    time_col: str = "time_s",
    fs_hz: float = 2000.0,

    stim_threshold: float = 4.9,
    emg_threshold_multiplier: float = 5.0,

    baseline_pre_s: float = 0.015,
    baseline_post_s: float = 0.005,

    artifact_mode: str = "fixed",
    fixed_artifact_pre: float = 0.008,
    fixed_artifact_post: float = 0.007,
    artifact_overrides: Optional[Dict[str, Dict[str, Any]]] = None,

    derivative_search_window: float = 0.015,
    baseline_eps: float = 0.0,
    second_phase_min_after_max: bool = True,

    # QC guardrails
    min_first_amp_mV: float = 200.0,
    max_peak_latency_s: float = 0.30,

    # Manual onset override (time0 seconds)
    onset_overrides: Optional[Dict[Tuple[str, str], float]] = None,
    
    # second phase end override
    force_second_phase_end: bool = False,
    second_phase_max_dur_s: Optional[float] = None,  # e.g., 0.10

    show: bool = True,
    save: bool = True,
    dpi: int = 92,
    filename_prefix: str = "FT_UT_M_WAVE",
    dataset_name: str = "FT_UT_M_WAVE",
) -> pd.DataFrame:

    results_list: List[Dict[str, Any]] = []
    trial_id = 0

    # infer channel tag for overrides
    if "bipolar" in emg_col.lower():
        ch_tag = "Bipolar"
    elif "prox" in emg_col.lower():
        ch_tag = "Proximal"
    elif "dist" in emg_col.lower():
        ch_tag = "Distal"
    else:
        ch_tag = emg_col

    for set_index, time_ranges in UT_time_ranges.items():
        for start_time_abs, end_time_abs in time_ranges:
            trial_id += 1

            filtered_df_abs = df_emg_mwave_filt[
                (df_emg_mwave_filt[time_col] >= start_time_abs) &
                (df_emg_mwave_filt[time_col] <= end_time_abs)
            ].copy()

            if filtered_df_abs.empty:
                print(f"Warning: No data found for {set_index} ({start_time_abs} to {end_time_abs}). Skipping.")
                continue

            # ------------------------------------------------------------------
            # Time0 axis for consistency (LabChart export inconsistencies solved)
            # ------------------------------------------------------------------
            t0_abs = float(filtered_df_abs[time_col].min())
            filtered_df_abs["time0_s"] = filtered_df_abs[time_col].astype(float) - t0_abs
            tcol = "time0_s"

            # -------------------- onset detection (on time0) -------------------
            onset_time0, detection_method, diagnostic_info = detect_stimulation_onset(
                filtered_df_abs,
                emg_column=emg_col,
                stimulator_column=stim_col,
                stim_threshold=stim_threshold,
                emg_threshold_multiplier=emg_threshold_multiplier,
                baseline_window=0.01,
                time_col=tcol,  # IMPORTANT
                fs_hz=fs_hz,
            )

            if onset_time0 is None or pd.isna(onset_time0):
                print(f"⚠ Warning: No onset found in {set_index}. Skipping.")
                continue

            # Optional manual override (time0 seconds)
            manual_key = None
            if onset_overrides:

                # 1) exact channel tag (e.g., "Proximal"/"Distal"/"Bipolar")
                if (set_index, ch_tag) in onset_overrides:
                    manual_key = (set_index, ch_tag)

                # 2) global per-UT override
                elif (set_index, "all") in onset_overrides:
                    manual_key = (set_index, "all")

                # 3) fallback: allow exact emg_col name override too
                elif (set_index, emg_col) in onset_overrides:
                    manual_key = (set_index, emg_col)

                if manual_key is not None:
                    onset_time0 = float(onset_overrides[manual_key])
                    detection_method = f"manual_override:{manual_key[1]}"
                    diagnostic_info = {
                        **(diagnostic_info or {}),
                        "manual_onset_time0": float(onset_time0),
                        "manual_override_key": str(manual_key),
                    }

            # ---------------- local baseline (on time0) ------------------------
            baseline_signal, baseline_std, base_diag = _local_baseline(
                filtered_df_abs,
                time_col=tcol,
                sig_col=emg_col,
                onset_time=float(onset_time0),
                baseline_pre_s=float(baseline_pre_s),
                baseline_post_s=float(baseline_post_s),
            )
            if baseline_signal is None:
                print(f"⚠ Warning: No baseline window for {set_index} (Trial {trial_id}). Skipping.")
                continue

            eps = float(baseline_eps)

            # ---------------- artifact overrides (by set_index) ----------------
            _pre = float(fixed_artifact_pre)
            _post = float(fixed_artifact_post)

            if artifact_overrides and set_index in artifact_overrides:
                ovr = artifact_overrides.get(set_index) or {}

                merged: Dict[str, Any] = {}
                if isinstance(ovr, dict):
                    if isinstance(ovr.get("all"), dict):
                        merged.update(ovr["all"])
                    if isinstance(ovr.get(ch_tag), dict):
                        merged.update(ovr[ch_tag])
                    if "fixed_artifact_pre" in ovr or "fixed_artifact_post" in ovr:
                        merged.update({k: v for k, v in ovr.items() if k in ["fixed_artifact_pre", "fixed_artifact_post"]})

                _pre = float(merged.get("fixed_artifact_pre", _pre))
                _post = float(merged.get("fixed_artifact_post", _post))

            # ---------------- artifact window (time0) --------------------------
            equilibration_start_time0 = float(onset_time0) - _pre

            if artifact_mode.lower() == "fixed":
                equilibration_end_time0 = float(onset_time0) + _post
                artifact_removal_ms = (_pre + _post) * 1000.0
            else:
                post_df = filtered_df_abs[filtered_df_abs[tcol] > float(onset_time0)].copy()
                if len(post_df) < 10:
                    print(f"⚠ Warning: Insufficient data after onset for {set_index}. Skipping.")
                    continue

                dt = post_df[tcol].diff()
                de = post_df[emg_col].diff()
                post_df["emg_derivative"] = (de / dt).replace([np.inf, -np.inf], np.nan).fillna(0.0)

                search_end = float(onset_time0) + float(derivative_search_window)
                s = post_df[post_df[tcol] <= search_end]
                if s.empty or len(s) < 5:
                    print(f"⚠ Warning: Insufficient data in derivative search window for {set_index}. Skipping.")
                    continue

                settle_thr = float(baseline_std) * float(emg_threshold_multiplier)
                k = max(3, int(round(0.002 * fs_hz)))  # ~2 ms run
                below = (np.abs(s["emg_derivative"].to_numpy()) < settle_thr)

                settle_idx = None
                if below.size >= k:
                    for i in range(0, below.size - k + 1):
                        if below[i:i+k].all():
                            settle_idx = i
                            break

                if settle_idx is None:
                    equilibration_end_time0 = float(onset_time0) + _post
                else:
                    equilibration_end_time0 = float(s.iloc[int(settle_idx)][tcol])

                artifact_removal_ms = (equilibration_end_time0 - equilibration_start_time0) * 1000.0

            # --------------- NON-DESTRUCTIVE artifact flatten ------------------
            work_col = f"{emg_col}__work"
            filtered_df_abs[work_col] = filtered_df_abs[emg_col].to_numpy(dtype=float)

            art_mask = (filtered_df_abs[tcol] >= equilibration_start_time0) & (filtered_df_abs[tcol] <= equilibration_end_time0)
            filtered_df_abs.loc[art_mask, work_col] = float(baseline_signal)

            # ------------------- M-wave window (time0) -------------------------
            m_wave_window_df = filtered_df_abs[
                (filtered_df_abs[tcol] >= (float(onset_time0) - 0.05)) &
                (filtered_df_abs[tcol] <= (float(onset_time0) + float(max_peak_latency_s)))
            ].copy()

            if m_wave_window_df.empty:
                print(f"⚠ Warning: No data in M-wave window for {set_index}. Skipping.")
                continue

            # ------------------ peak/trough on WORK signal ---------------------
            max_idx = m_wave_window_df[work_col].idxmax()
            max_value = float(m_wave_window_df.loc[max_idx, work_col])
            max_time0 = float(m_wave_window_df.loc[max_idx, tcol])
            first_amplitude = max_value - float(baseline_signal)

            if second_phase_min_after_max:
                min_search_df = m_wave_window_df[m_wave_window_df[tcol] > max_time0]
                if min_search_df.empty:
                    print(f"⚠ Warning: No data after max for second phase ({emg_col}) in {set_index}. Skipping.")
                    continue
                min_idx = min_search_df[work_col].idxmin()
                min_value = float(min_search_df.loc[min_idx, work_col])
                min_time0 = float(min_search_df.loc[min_idx, tcol])
            else:
                min_idx = m_wave_window_df[work_col].idxmin()
                min_value = float(m_wave_window_df.loc[min_idx, work_col])
                min_time0 = float(m_wave_window_df.loc[min_idx, tcol])

            second_amplitude = abs(min_value - float(baseline_signal))

            # ------------------------ QC guardrails ----------------------------
            qc_flag = ""
            if float(first_amplitude) < float(min_first_amp_mV):
                qc_flag += "LOW_AMP; "
            if float(max_time0) <= float(equilibration_end_time0) + 0.002:
                qc_flag += "PEAK_TOO_CLOSE_TO_ARTIFACT; "
            if float(max_time0) - float(onset_time0) > float(max_peak_latency_s):
                qc_flag += "PEAK_TOO_LATE; "

            # ----------------- phase boundaries (time0) ------------------------
            before_max_df = m_wave_window_df[
                (m_wave_window_df[tcol] > float(equilibration_end_time0)) &
                (m_wave_window_df[tcol] < float(max_time0))
            ]
            if not before_max_df.empty:
                crosses_baseline = before_max_df[before_max_df[work_col] <= (float(baseline_signal) + eps)]
                first_phase_start0 = float(crosses_baseline.iloc[-1][tcol]) if not crosses_baseline.empty else float(equilibration_end_time0)
            else:
                first_phase_start0 = float(equilibration_end_time0)

            after_max_df = m_wave_window_df[m_wave_window_df[tcol] > float(max_time0)]
            crosses_after = after_max_df[after_max_df[work_col] <= (float(baseline_signal) + eps)]
            first_phase_end0 = float(crosses_after.iloc[0][tcol]) if not crosses_after.empty else float(max_time0)

            # -------------------------
            # SECOND PHASE END + AUC (keep Baseline_POST contingency + cap late return)
            # -------------------------
            second_phase_start0 = float(first_phase_end0)

            mw_full = m_wave_window_df  # full window = baseline_post source of truth

            # Cap end relative to trough (min_time0)
            cap_end0 = None
            if force_second_phase_end and second_phase_max_dur_s is not None:
                cap_end0 = float(min_time0) + float(second_phase_max_dur_s)

            # Window used for detecting end + integrating AUC (capped)
            if cap_end0 is not None:
                mw_cap = mw_full[mw_full[tcol] <= cap_end0].copy()
            else:
                mw_cap = mw_full

            after_min_full = mw_full[mw_full[tcol] > float(min_time0)]
            after_min_cap  = mw_cap[mw_cap[tcol] > float(min_time0)]

            # 1) Try baseline PRE crossing within capped region (physiological end)
            crosses_up_cap = after_min_cap[after_min_cap[work_col] >= (float(baseline_signal) - eps)]

            # Always defined so we can store safely
            baseline_dur_s = float(baseline_pre_s) - float(baseline_post_s)
            baseline_dur_s = max(baseline_dur_s, 1.0 / float(fs_hz))  # >= 1 sample

            use_baseline_post = False
            baseline_post = None
            baseline_post_diag: Dict[str, Any] = {}

            if not crosses_up_cap.empty:
                # Normal: returns to baseline_pre within physiological window
                second_phase_end0 = float(crosses_up_cap.iloc[0][tcol])

            else:
                # No baseline_pre return inside cap — could be:
                #   (a) never returns to baseline_pre  OR
                #   (b) returns very late (non-physiological)
                # Either way, we keep Baseline_POST contingency, but we cap the phase end.

                use_baseline_post = True

                # IMPORTANT: compute baseline_post from FULL window (not capped),
                # so the contingency remains valid even if cap is short.
                baseline_post, baseline_post_diag = _compute_baseline_post_adaptive(
                    mw_full,
                    time_col=tcol,
                    sig_col=work_col,
                    min_time=float(min_time0),
                    baseline_dur_s=float(baseline_dur_s),
                    baseline_post_delay_s=0.10,
                    min_samples=max(10, int(0.005 * fs_hz)),  # ~5 ms at 2 kHz
                )

                # Now define second_phase_end0:
                # - Prefer the first crossing to baseline_post within CAP (if it happens quickly)
                # - Otherwise end at CAP (forced) or window max (no cap)

                crosses_post_cap = pd.DataFrame()
                if baseline_post is not None and np.isfinite(float(baseline_post)):
                    crosses_post_cap = after_min_cap[after_min_cap[work_col] >= (float(baseline_post) - eps)]

                if not crosses_post_cap.empty:
                    second_phase_end0 = float(crosses_post_cap.iloc[0][tcol])
                else:
                    if cap_end0 is not None and np.isfinite(float(cap_end0)):
                        # ensure cap is not before the phase starts
                        second_phase_end0 = float(max(float(cap_end0), float(second_phase_start0)))
                        qc_flag += "FORCED_SECOND_PHASE_END; "
                    else:
                        second_phase_end0 = float(mw_full[tcol].max())

            
            second_phase_end0 = float(min(float(second_phase_end0), float(mw_cap[tcol].max()))) if cap_end0 is not None else float(second_phase_end0)

            # Single AUC reference baseline (SETS-style)
            ref_auc = float(baseline_post) if (use_baseline_post and baseline_post is not None) else float(baseline_signal)

            # Second phase AUC integrates ONLY within the capped window/end
            second_auc_df = mw_full[
                (mw_full[tcol] >= float(second_phase_start0)) &
                (mw_full[tcol] <= float(second_phase_end0))
            ]
            abs_second_auc = None
            if not second_auc_df.empty:
                neg = np.clip(ref_auc - second_auc_df[work_col].to_numpy(dtype=float), a_min=0.0, a_max=None)
                abs_second_auc = float(simpson(neg, second_auc_df[tcol].to_numpy(dtype=float)))

            # -------------------------
            # FIRST PHASE AUC (computed AFTER baseline_post decision)
            # - fixes “blank gap” by integrating down to ref_auc when baseline_post is used
            # -------------------------
            auc_df = m_wave_window_df[
                (m_wave_window_df[tcol] >= float(first_phase_start0)) &
                (m_wave_window_df[tcol] <= float(first_phase_end0))
            ]
            first_auc = None
            if not auc_df.empty:
                pos = np.clip(auc_df[work_col].to_numpy(dtype=float) - ref_auc, a_min=0.0, a_max=None)
                first_auc = float(simpson(pos, auc_df[tcol].to_numpy(dtype=float)))

            # ------------------------------ Plot -------------------------------
            fig, ax1 = plt.subplots(figsize=(12, 8))

            # raw + work
            ax1.plot(
                m_wave_window_df[tcol],
                m_wave_window_df[emg_col],
                marker=",", linestyle="-", lw=1.5, alpha=0.45, label=f"{emg_col} (raw)",
                color="royalblue",
            )
            ax1.plot(
                m_wave_window_df[tcol],
                m_wave_window_df[work_col],
                marker=",", linestyle="-", lw=2.0, alpha=0.9, label=f"{emg_col} (artifact-flat)",
                color="steelblue",
            )

            ax1.axvline(float(onset_time0), color="darkgreen", linestyle=":", lw=2.5,
                        label=f"Onset ({detection_method})", zorder=10)

            ax1.axvspan(float(equilibration_start_time0), float(equilibration_end_time0),
                        alpha=0.15, color="red",
                        label=f"Artifact Removed {artifact_removal_ms:.1f} ms", zorder=1)

            ax1.axhline(float(baseline_signal), color="mediumseagreen", linestyle="--", lw=2,
                        label=f"Baseline_PRE: {baseline_signal:.3f} mV")

            if use_baseline_post and baseline_post is not None:
                ax1.axhline(float(baseline_post), color="teal", linestyle="--", lw=2, alpha=0.9,
                            label=f"Baseline_POST: {baseline_post:.3f} mV")

                if baseline_post_diag and "t0" in baseline_post_diag and "t1" in baseline_post_diag:
                    ax1.axvspan(
                        float(baseline_post_diag["t0"]),
                        float(baseline_post_diag["t1"]),
                        color="teal",
                        alpha=0.10,
                        label=f"Baseline_POST window ({baseline_post_diag.get('mode','')})",
                        zorder=0,
                    )

            ax1.scatter(float(max_time0), float(max_value), color="black", s=80, zorder=8)
            ax1.scatter(float(min_time0), float(min_value), color="gray", s=80, zorder=8)

            ax1.axvline(float(first_phase_start0), color="saddlebrown", linestyle="--", lw=2, alpha=0.7, label="First_M START")
            ax1.axvline(float(first_phase_end0), color="brown", linestyle="--", lw=2, alpha=0.7, label="First_M END")
            ax1.axvline(float(second_phase_end0), color="firebrick", linestyle="--", lw=2, alpha=0.7, label="Second_M END")

            # First AUC shading down to ref_auc (fixes gap)
            if first_auc is not None and not auc_df.empty:
                ax1.fill_between(
                    auc_df[tcol],
                    auc_df[work_col],
                    ref_auc,
                    where=(auc_df[work_col] >= ref_auc),
                    color="lightskyblue",
                    alpha=0.4,
                    label=f"First_M AUC: {first_auc:.4f}",
                )

            # Second AUC shading down to ref_auc (already aligned)
            if abs_second_auc is not None and second_auc_df is not None and not second_auc_df.empty:
                ax1.fill_between(
                    second_auc_df[tcol],
                    second_auc_df[work_col],
                    ref_auc,
                    where=(second_auc_df[work_col] <= ref_auc),
                    color="lightgreen",
                    alpha=0.4,
                    label=f"Second_M AUC: {abs_second_auc:.4f}",
                )
                
            if "FORCED_SECOND_PHASE_END" in qc_flag:
                ax1.axvspan(float(second_phase_end0), float(m_wave_window_df[tcol].max()),
                            alpha=0.06, label="Post-cap (ignored for AUC)")

            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel(f"{emg_col} (mV)")
            ax1.grid(alpha=0.3)

            if stim_col in m_wave_window_df.columns:
                ax2 = ax1.twinx()

                # --- HARDEN stim to numeric float ---
                stim_y = pd.to_numeric(m_wave_window_df[stim_col], errors="coerce").to_numpy(dtype=float)
                stim_t = m_wave_window_df[tcol].to_numpy(dtype=float)

                # optional: drop NaNs so matplotlib doesn't do weirdness
                good = np.isfinite(stim_y) & np.isfinite(stim_t)
                stim_y = stim_y[good]
                stim_t = stim_t[good]

                # Turn OFF autoscaling BEFORE plotting (important for twinx)
                ax2.set_autoscale_on(False)

                ax2.plot(
                    stim_t,
                    stim_y,
                    linestyle="-",
                    alpha=0.7,
                    lw=1.5,
                    label="Stimulator",
                    color="firebrick",
                    clip_on=True,
                    zorder=0,
                )

                ax2.set_ylabel("Stimulator (V)")
                ax2.set_ylim(-1, 9)
                ax2.tick_params(axis="y")

                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, framealpha=1.0)

                # Re-assert limits at the end of the plotting block (belt + suspenders)
                ax2.set_autoscale_on(False)
                ax2.set_ylim(-1, 9)
            else:
                ax1.legend(loc="upper right", fontsize=8, framealpha=1.0)

            trial_label = _format_label_for_title(set_index)
            plt.title(
                f"{dataset_name} — {trial_label} | Set: {trial_id} | eps: {eps:.4g}\n"
                f"First Amp: {first_amplitude:.4f} mV | Second Amp: {second_amplitude:.4f} mV"
                + (f" | QC: {qc_flag.strip()}" if qc_flag else ""),
                fontweight="bold",
            )
            plt.tight_layout()

            fig_path = None
            if save:
                safe_key = _sanitize(set_index)
                fig_path = os.path.join(results_ut, f"{filename_prefix}_{safe_key}_Trial{trial_id:02d}_M_Wave.png")
                _savefig(fig, fig_path, dpi=dpi)

            if show:
                plt.show()
            else:
                plt.close(fig)

            # ---------------------- store results ------------------------------
            onset_time_abs = float(t0_abs + float(onset_time0))
            max_time_abs = float(t0_abs + float(max_time0))
            min_time_abs = float(t0_abs + float(min_time0))

            results_list.append({
                "Set": int(trial_id),
                "Set_Index": str(set_index),

                # absolute trial boundaries (original time axis)
                "Start_Time_Abs": float(start_time_abs),
                "End_Time_Abs": float(end_time_abs),

                # time0 basis
                "Trial_t0_Abs": float(t0_abs),
                "Onset_Time": float(onset_time0),          # TIME0 (kept name for downstream compatibility)
                "Onset_Time_Abs": float(onset_time_abs),

                "Detection_Method": str(detection_method),

                "Baseline_Signal": float(baseline_signal),
                "Baseline_STD": float(baseline_std),
                "Baseline_EPS": float(eps),
                "Baseline_Window_Start": float(base_diag.get("t0", np.nan)),
                "Baseline_Window_End": float(base_diag.get("t1", np.nan)),
                "Baseline_Window_N": int(base_diag.get("n", 0)),

                "First_Amplitude": float(first_amplitude),
                "Second_Amplitude": float(second_amplitude),

                "First_Time": float(max_time0),            # TIME0
                "Second_Time": float(min_time0),           # TIME0
                "First_Time_Abs": float(max_time_abs),
                "Second_Time_Abs": float(min_time_abs),

                "First_AUC": first_auc,
                "Second_AUC": abs_second_auc,

                "Artifact_Start": float(equilibration_start_time0),
                "Artifact_End": float(equilibration_end_time0),
                "M_Wave_Onset": float(equilibration_end_time0),

                "First_Phase_Start": float(first_phase_start0),
                "First_Phase_End": float(first_phase_end0),
                "Second_Phase_Start": float(second_phase_start0),
                "Second_Phase_End": float(second_phase_end0) if second_phase_end0 is not None else None,

                "Baseline_Post_Used": bool(use_baseline_post),
                "Baseline_Post": float(baseline_post) if (use_baseline_post and baseline_post is not None) else np.nan,
                "Baseline_Post_Window_Start": float(baseline_post_diag.get("t0", np.nan)) if use_baseline_post else np.nan,
                "Baseline_Post_Window_End": float(baseline_post_diag.get("t1", np.nan)) if use_baseline_post else np.nan,
                "Baseline_Post_Mode": str(baseline_post_diag.get("mode", "")) if use_baseline_post else "",
                "Baseline_Post_Window_Dur_s": float(baseline_dur_s) if use_baseline_post else np.nan,

                # single AUC reference used for BOTH phases
                "AUC_Ref_Baseline": float(ref_auc),

                "QC_Flag": qc_flag.strip(),
                "Figure_Path": fig_path,

                **diagnostic_info,
            })

    return pd.DataFrame(results_list)


# =============================================================================
# Channel wrappers
# =============================================================================

def analyze_proximal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **kwargs):
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=kwargs.pop("emg_col", "Proximal EMG"),
        filename_prefix=kwargs.pop("filename_prefix", "Proximal_EMG"),
        dataset_name=kwargs.pop("dataset_name", "M-wave (Proximal)"),
        **kwargs
    )

def analyze_distal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **kwargs):
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=kwargs.pop("emg_col", "Distal EMG"),
        filename_prefix=kwargs.pop("filename_prefix", "Distal_EMG"),
        dataset_name=kwargs.pop("dataset_name", "M-wave (Distal)"),
        **kwargs
    )

def analyze_bipolar_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, emg_col="Bipolar EMG", **kwargs):
    if emg_col not in df_emg_mwave_filt.columns:
        raise KeyError(f"'{emg_col}' not found in df_emg_mwave_filt. Compute it upstream or pass emg_col.")
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=emg_col,
        filename_prefix=kwargs.pop("filename_prefix", "Bipolar_EMG"),
        dataset_name=kwargs.pop("dataset_name", "M-wave (Bipolar)"),
        **kwargs
    )


# =============================================================================
# Latency & CV (unchanged maths; uses Set merge key)
# NOTE: It will now use time0 onset/peak times (consistent across df_1/2/3).
# If you want absolute-time latency, switch to *_Abs columns there.
# =============================================================================

def compute_latency_and_conduction_velocity(
    df_M_wave_proximal_results: pd.DataFrame,
    df_M_wave_distal_results: pd.DataFrame,
    df_M_wave_bipolar_results: Optional[pd.DataFrame] = None,
    results_ut: str = "",
    inter_distance_m: float = 0.03,
    save: bool = True,
    verbose: bool = True,
    make_plots: bool = True,
    show: bool = True,
    dpi: int = 150,
    return_fig: bool = False,
):
    """
    Merge proximal + distal and compute:
      - onset->peak latencies (ms)
      - proximal->distal peak delay (ms)
      - estimated conduction velocity (m/s)

    Bipolar metrics are merged descriptively ONLY (never used for CV maths).
    """
    if verbose:
        print("\n" + "=" * 70)
        print("LATENCY AND CONDUCTION VELOCITY ANALYSIS")
        print("=" * 70)

    merge_keys = []
    if "Set_Index" in df_M_wave_proximal_results.columns and "Set_Index" in df_M_wave_distal_results.columns:
        merge_keys.append("Set_Index")
    if "Set" in df_M_wave_proximal_results.columns and "Set" in df_M_wave_distal_results.columns:
        merge_keys.append("Set")

    if not merge_keys:
        raise KeyError("Need merge key: Set_Index and/or Set.")

    # Choose one primary key for selecting/plotting/left-joining bipolar
    key = "Set" if "Set" in merge_keys else "Set_Index"

    distal_required = [key, "Onset_Time", "First_Time", "First_Amplitude", "Detection_Method"]
    distal_optional = ["Second_Amplitude", "First_AUC", "Second_AUC", "QC_Flag"]
    distal_cols = [c for c in (distal_required + distal_optional) if c in df_M_wave_distal_results.columns]
    df_dist = df_M_wave_distal_results[distal_cols].copy()

    df_dist.rename(columns={
        "Onset_Time": "Distal_Onset_Time",
        "First_Time": "Distal_Peak_Time",
        "First_Amplitude": "Distal_Amplitude_First (mV)",
        "Second_Amplitude": "Distal_Amplitude_Second (mV)",
        "First_AUC": "Distal_AUC_First",
        "Second_AUC": "Distal_AUC_Second",
        "Detection_Method": "Distal_Detection_Method",
        "QC_Flag": "Distal_QC_Flag",
    }, inplace=True)

    proximal_required = [key, "Onset_Time", "First_Time", "First_Amplitude", "Detection_Method"]
    proximal_optional = ["Second_Amplitude", "First_AUC", "Second_AUC", "QC_Flag"]
    prox_cols = [c for c in (proximal_required + proximal_optional) if c in df_M_wave_proximal_results.columns]
    df_prox = df_M_wave_proximal_results[prox_cols].copy()

    df_prox.rename(columns={
        "Onset_Time": "Proximal_Onset_Time",
        "First_Time": "Proximal_Peak_Time",
        "First_Amplitude": "Proximal_Amplitude_First (mV)",
        "Second_Amplitude": "Proximal_Amplitude_Second (mV)",
        "First_AUC": "Proximal_AUC_First",
        "Second_AUC": "Proximal_AUC_Second",
        "Detection_Method": "Proximal_Detection_Method",
        "QC_Flag": "Proximal_QC_Flag",
    }, inplace=True)

    if verbose:
        print(f"\n✓ Distal data prepared ({len(df_dist)} trials)")
        print(f"✓ Proximal data prepared ({len(df_prox)} trials)")
         
    
    merge_on = "Set" if "Set" in merge_keys else "Set_Index"
    key = merge_on  # simplest; keep consistent

    df_combined = pd.merge(df_prox, df_dist, on=merge_on, how="inner")
    
    if df_combined.empty:
        if verbose:
            print("\n⚠ WARNING: No matching trials found between proximal and distal!")
        empty = pd.DataFrame()
        empty_summary = pd.DataFrame()
        if return_fig:
            return empty, empty_summary, plt.figure()
        return empty, empty_summary

    if verbose:
        print(f"✓ Datasets merged ({len(df_combined)} matched trials)")

    # Bipolar merge (descriptive only)
    if df_M_wave_bipolar_results is not None and not df_M_wave_bipolar_results.empty and key in df_M_wave_bipolar_results.columns:
        bipolar_required = [key, "First_Amplitude"]
        bipolar_optional = ["Second_Amplitude", "First_AUC", "Second_AUC", "QC_Flag"]
        bip_cols = [c for c in (bipolar_required + bipolar_optional) if c in df_M_wave_bipolar_results.columns]
        df_bip = df_M_wave_bipolar_results[bip_cols].copy()
        df_bip.rename(columns={
            "First_Amplitude": "Bipolar_Amplitude_First (mV)",
            "Second_Amplitude": "Bipolar_Amplitude_Second (mV)",
            "First_AUC": "Bipolar_AUC_First",
            "Second_AUC": "Bipolar_AUC_Second",
            "QC_Flag": "Bipolar_QC_Flag",
        }, inplace=True)
        df_combined = pd.merge(df_combined, df_bip, on=key, how="left")
        if verbose:
            print(f"✓ Bipolar data merged ({len(df_bip)} trials)")

    # Latency & CV (prox/dist only; onset from proximal)
    df_combined["Onset_Time"] = df_combined["Proximal_Onset_Time"]
    df_combined["Proximal_Latency (ms)"] = (df_combined["Proximal_Peak_Time"] - df_combined["Onset_Time"]) * 1000.0
    df_combined["Distal_Latency (ms)"] = (df_combined["Distal_Peak_Time"] - df_combined["Onset_Time"]) * 1000.0
    df_combined["Proximal_to_Distal_Delay (ms)"] = (df_combined["Distal_Peak_Time"] - df_combined["Proximal_Peak_Time"]) * 1000.0
    df_combined["Conduction_Velocity (m_per_s)"] = inter_distance_m / (df_combined["Proximal_to_Distal_Delay (ms)"] / 1000.0)

    # QC flags (kept)
    df_combined["QC_Flag"] = ""
    df_combined.loc[df_combined["Proximal_to_Distal_Delay (ms)"] < 0, "QC_Flag"] += "NEGATIVE_DELAY; "
    df_combined.loc[df_combined["Conduction_Velocity (m_per_s)"] > 8, "QC_Flag"] += "HIGH_CV; "
    df_combined.loc[df_combined["Conduction_Velocity (m_per_s)"] < 2, "QC_Flag"] += "LOW_CV; "
    df_combined.loc[df_combined["Proximal_Detection_Method"] != df_combined["Distal_Detection_Method"], "QC_Flag"] += "DIFF_DETECTION; "

    ensure_cols = [
        "Proximal_Amplitude_Second (mV)", "Proximal_AUC_First", "Proximal_AUC_Second",
        "Distal_Amplitude_Second (mV)", "Distal_AUC_First", "Distal_AUC_Second",
        "Bipolar_Amplitude_First (mV)", "Bipolar_Amplitude_Second (mV)", "Bipolar_AUC_First", "Bipolar_AUC_Second",
    ]
    for c in ensure_cols:
        if c not in df_combined.columns:
            df_combined[c] = np.nan

    output_columns = [
        key, "Onset_Time",
        "Proximal_Peak_Time", "Distal_Peak_Time",
        "Proximal_Latency (ms)", "Distal_Latency (ms)",
        "Proximal_to_Distal_Delay (ms)", "Conduction_Velocity (m_per_s)",
        "Proximal_Amplitude_First (mV)", "Proximal_Amplitude_Second (mV)", "Proximal_AUC_First", "Proximal_AUC_Second",
        "Distal_Amplitude_First (mV)", "Distal_Amplitude_Second (mV)", "Distal_AUC_First", "Distal_AUC_Second",
        "Bipolar_Amplitude_First (mV)", "Bipolar_Amplitude_Second (mV)", "Bipolar_AUC_First", "Bipolar_AUC_Second",
        "Proximal_Detection_Method", "Distal_Detection_Method",
        "Proximal_QC_Flag", "Distal_QC_Flag", "QC_Flag",
    ]
    df_m_wave_cv_amp = df_combined[[c for c in output_columns if c in df_combined.columns]].copy()

    df_clean = df_combined[df_combined["QC_Flag"] == ""].copy()
    df_summary = pd.DataFrame({
        "Metric": [
            "Proximal Latency (ms)",
            "Distal Latency (ms)",
            "Proximal-to-Distal Delay (ms)",
            "Conduction Velocity (m/s)",
        ],
        "Mean": [
            df_clean["Proximal_Latency (ms)"].mean(),
            df_clean["Distal_Latency (ms)"].mean(),
            df_clean["Proximal_to_Distal_Delay (ms)"].mean(),
            df_clean["Conduction_Velocity (m_per_s)"].mean(),
        ],
        "SD": [
            df_clean["Proximal_Latency (ms)"].std(),
            df_clean["Distal_Latency (ms)"].std(),
            df_clean["Proximal_to_Distal_Delay (ms)"].std(),
            df_clean["Conduction_Velocity (m_per_s)"].std(),
        ],
    })

    fig = None
    if make_plots:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        x = np.arange(len(df_combined))
        width = 0.35
        colors = ["red" if flag else "darkgreen" for flag in (df_combined["QC_Flag"] != "")]

        sets = df_combined[key].to_numpy()

        ax1 = axes[0, 0]
        ax1.bar(x - width/2, df_combined["Proximal_Latency (ms)"], width, label="Proximal", alpha=0.8)
        ax1.bar(x + width/2, df_combined["Distal_Latency (ms)"], width, label="Distal", alpha=0.8)
        ax1.set_xlabel(f"Trial ({key})")
        ax1.set_ylabel("Latency (ms)")
        ax1.set_title("Onset to Peak Latencies", fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(sets)
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2 = axes[0, 1]
        ax2.bar(x, df_combined["Proximal_to_Distal_Delay (ms)"], alpha=0.8)
        ax2.axhline(y=0, linestyle="--", linewidth=1, alpha=0.5)
        ax2.set_xlabel(f"Trial ({key})")
        ax2.set_ylabel("Delay (ms)")
        ax2.set_title("Proximal-to-Distal Peak Delay", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(sets)
        ax2.grid(alpha=0.3)

        ax3 = axes[1, 0]
        ax3.bar(x, df_combined["Conduction_Velocity (m_per_s)"], color=colors, alpha=0.8)
        ax3.set_xlabel(f"Trial ({key})")
        ax3.set_ylabel("Conduction Velocity (m/s)")
        ax3.set_title("Estimated Conduction Velocity\n(Red = Flagged)", fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels(sets)
        ax3.grid(alpha=0.3)

        ax4 = axes[1, 1]
        if "Proximal_Amplitude_First (mV)" in df_combined.columns and "Distal_Amplitude_First (mV)" in df_combined.columns:
            ax4.scatter(
                df_combined["Proximal_Amplitude_First (mV)"],
                df_combined["Distal_Amplitude_First (mV)"],
                c=colors, s=80, alpha=0.7, edgecolors="black", linewidth=0.5
            )
            ax4.set_xlabel("Proximal Amplitude First (mV)")
            ax4.set_ylabel("Distal Amplitude First (mV)")
            ax4.set_title("Proximal vs Distal Amplitude\n(Red = Flagged)", fontweight="bold")
            ax4.grid(alpha=0.3)

            max_amp = max(
                float(np.nanmax(df_combined["Proximal_Amplitude_First (mV)"].to_numpy())),
                float(np.nanmax(df_combined["Distal_Amplitude_First (mV)"].to_numpy())),
            )
            ax4.plot([0, max_amp], [0, max_amp], "k--", alpha=0.3, linewidth=1)
        else:
            ax4.text(0.5, 0.5, "Amplitude columns not available", ha="center", va="center")
            ax4.set_axis_off()

        plt.tight_layout()

        if save:
            os.makedirs(results_ut, exist_ok=True)
            fig_path = os.path.join(results_ut, "M_wave_latency_analysis.png")
            fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
            if verbose:
                print(f"\n✓ Visualization saved to: {fig_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

    if save:
        os.makedirs(results_ut, exist_ok=True)
        df_m_wave_cv_amp.to_csv(os.path.join(results_ut, "FT_UT_M_wave_latency_and_conduction_velocity.csv"), index=False)
        df_summary.to_csv(os.path.join(results_ut, "FT_UT_M_wave_summary_statistics.csv"), index=False)
        if verbose:
            print("\n✓ Saved latency/CV CSVs")

    if return_fig:
        if fig is None:
            fig = plt.figure()
        return df_m_wave_cv_amp, df_summary, fig
    return df_m_wave_cv_amp, df_summary


# =============================================================================
# Runner (same API + new optional onset_overrides)
# =============================================================================


# =============================================================================
# Runner (QIF sets)
# =============================================================================

def run_emg_m_wave_ft_ut(
    df_emg_mwave_filt: pd.DataFrame,
    UT_comments: pd.DataFrame,
    results_ut: str,

    # --- Detection ---
    stim_threshold: float = 4.9,
    emg_threshold_multiplier: float = 5.0,
    baseline_window: float = 0.01,  # kept for API compatibility (used inside detect_stimulation_onset fallback)

    # --- Artifact handling ---
    artifact_mode: str = "fixed",
    fixed_artifact_pre: float = 0.008,
    fixed_artifact_post: float = 0.008,
    artifact_overrides: Optional[Dict[str, Dict[str, Any]]] = None,

    # manual onset override per UT + channel (TIME0 seconds within the plotted window)
    # keys: (set_index, "Proximal"/"Distal"/"Bipolar") OR (set_index, emg_col)
    onset_overrides: Optional[Dict[Tuple[str, str], float]] = None,

    derivative_search_window: float = 0.015,
    baseline_eps: float = 0.0,
    second_phase_min_after_max: bool = True,
    
    # second-phase termination control (NEW)
    force_second_phase_end: bool = False,
    second_phase_max_dur_s: Optional[float] = None,

    # --- Channels ---
    include_bipolar: bool = True,
    bipolar_col: str = "Bipolar EMG",

    # --- Output ---
    show: bool = True,
    save: bool = True,
    save_csv: bool = True,

    # mirrors NMA
    fs_hz: float = 2000.0,
    baseline_pre_s: float = 0.015,
    baseline_post_s: float = 0.005,
    min_first_amp_mV: float = 200.0,
    max_peak_latency_s: float = 0.30,
) -> Dict[str, pd.DataFrame]:
    """
    Convenience runner for QIF M-waves across UT sets.

    This is a **direct port** of the M_WAVE_NMA runner, with one change:
      - UT windows are built from a single UT_comments dataframe
        using labels: UT_{i}_start / UT_{i}_end

    Notes
    -----
    - baseline_window is **NOT** the local baseline used for amplitude/AUC.
      Local baseline is defined by baseline_pre_s and baseline_post_s
      (window: [onset - baseline_pre_s, onset - baseline_post_s]).
      baseline_window only affects the fallback baseline used inside
      detect_stimulation_onset when stimulator edges are missing.
    - onset_overrides are TIME0 seconds (x-axis of the plot), per UT set + channel.
    """

    UT_time_ranges = build_ft_ut_ut_time_ranges(UT_comments)

    common_kwargs = dict(
        fs_hz=fs_hz,
        stim_threshold=stim_threshold,
        emg_threshold_multiplier=emg_threshold_multiplier,

        baseline_pre_s=baseline_pre_s,
        baseline_post_s=baseline_post_s,

        artifact_mode=artifact_mode,
        fixed_artifact_pre=fixed_artifact_pre,
        fixed_artifact_post=fixed_artifact_post,
        artifact_overrides=artifact_overrides,

        onset_overrides=onset_overrides,

        derivative_search_window=derivative_search_window,
        baseline_eps=baseline_eps,
        second_phase_min_after_max=second_phase_min_after_max,

        min_first_amp_mV=min_first_amp_mV,
        max_peak_latency_s=max_peak_latency_s,
        
        # second phase cap
        force_second_phase_end=force_second_phase_end,
        second_phase_max_dur_s=second_phase_max_dur_s,

        show=show,
        save=save,
    )
    
    _ = baseline_window  # keep it for API compatibility; do not forward

    df_prox = analyze_proximal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **common_kwargs)
    df_dist = analyze_distal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **common_kwargs)

    df_bip = pd.DataFrame()
    if include_bipolar:
        if bipolar_col in df_emg_mwave_filt.columns:
            df_bip = analyze_bipolar_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, emg_col=bipolar_col, **common_kwargs)
        else:
            print(f"⚠ Bipolar requested but '{bipolar_col}' not found. Skipping bipolar.")

    df_m_wave_cv_amp, df_summary, _fig = compute_latency_and_conduction_velocity(
        df_M_wave_proximal_results=df_prox,
        df_M_wave_distal_results=df_dist,
        df_M_wave_bipolar_results=(df_bip if not df_bip.empty else None),
        results_ut=results_ut,
        save=save_csv,
        verbose=True,
        make_plots=True,
        show=show,
        return_fig=True,
    )

    if save_csv:
        os.makedirs(results_ut, exist_ok=True)
        df_prox.to_csv(os.path.join(results_ut, "FT_UT_M_wave_proximal_results.csv"), index=False)
        df_dist.to_csv(os.path.join(results_ut, "FT_UT_M_wave_distal_results.csv"), index=False)
        if include_bipolar and not df_bip.empty:
            df_bip.to_csv(os.path.join(results_ut, "FT_UT_M_wave_bipolar_results.csv"), index=False)

    ut_ranges_df = pd.DataFrame(
        [(k, a, b) for k, ranges in UT_time_ranges.items() for (a, b) in ranges],
        columns=["set_key", "start_time", "end_time"]
    )

    out: Dict[str, pd.DataFrame] = {
        "ut_time_ranges": ut_ranges_df,
        "proximal": df_prox,
        "distal": df_dist,
        "m_wave_cv_amp": df_m_wave_cv_amp,
        "latency_summary": df_summary,
    }
    if include_bipolar:
        out["bipolar"] = df_bip

    return out
