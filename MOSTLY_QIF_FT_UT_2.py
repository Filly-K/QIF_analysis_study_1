# MOSTLY_QIF_FT_UT_v2.py  (PATCH / REFRACTOR)
# -----------------------------------------------------------------------------
# ✅ FIX REQUESTED:
#   - REMOVE onset selection based on arbitrary torque threshold (Nm)
#   - Fallback onset MUST be acceleration-based (Nm/s^2) 2nd-derivative method
#   - ALWAYS compute BOTH onsets if possible:
#       * Stim onset (if stim channel exists)
#       * Acceleration onset (2nd-deriv fallback)
#   - ALWAYS compute RTD FULL + RTD PEAK FULL for BOTH onsets and output both
#   - Primary onset for legacy fields remains: Stim if available else Fallback(2nd-deriv)
#   - Version: 2.0 (Study 1 compatible)
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
import re
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------------------------------
# Defaults (can be overridden per replicate)
# -------------------------------------------------------------------------
STIMULATOR_THRESHOLD_V = 4.9
BASELINE_WINDOW_SIZE = 10
MIN_TIME_INTERVAL_S = 0.001

DEFAULT_MIN_DURATION_S = 0.01
DEFAULT_MAX_DURATION_S = 10.0

ONSET_2ND_DERIV_WINDOW = 5
ONSET_2ND_DERIV_THRESHOLD_FACTOR = 3.0

__all__ = [
    "get_ut_replicates_from_comments",
    "detect_twitch_onset_second_derivative",
    "compute_half_relax_time",
    "detect_baseline_reset_time_physio_capped",
    "analyze_ft_ut_fibertype",
]


# -------------------------------------------------------------------------
# Utility: per-replicate override resolution
# -------------------------------------------------------------------------
def _resolve_rep_params(
    rep_idx: int,
    overrides: Optional[Dict[int, Dict[str, Any]]],
    defaults: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge defaults with overrides[rep_idx] if provided."""
    out = dict(defaults)
    if overrides and rep_idx in overrides:
        for k, v in overrides[rep_idx].items():
            if v is not None:
                out[k] = v
    return out


# -------------------------------------------------------------------------
# Twitch onset detector using second derivative (acceleration)
# -------------------------------------------------------------------------
def detect_twitch_onset_second_derivative(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    window_size: int = ONSET_2ND_DERIV_WINDOW,
    threshold_factor: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,
    # Optional: constrain search to an onset window relative to peak
    # (keeps semantics acceleration-based, just limits where we look)
    t_peak: Optional[float] = None,
    max_onset_lag_s: float = 0.20,
    min_pre_peak_gap_s: float = 0.005,
) -> Tuple[Optional[float], Optional[int]]:
    """
    Detect twitch onset based on 2nd derivative (Nm/s^2) of baseline-corrected torque.

    If t_peak is provided, the detector only searches within:
        [t_peak - max_onset_lag_s, t_peak - min_pre_peak_gap_s]
    This keeps "fallback = acceleration-based" but prevents ultra-early noise triggers.
    """

    if df_rep is None or df_rep.empty:
        return None, None
    if "Torque (Nm)" not in df_rep.columns or "time_s" not in df_rep.columns:
        return None, None

    w = int(max(window_size, 3))
    if len(df_rep) < max(w * 2, 6):
        return None, None

    # baseline-corrected
    corrected = (df_rep["Torque (Nm)"] - float(baseline_raw)).astype(float)

    # smooth a bit to stabilize derivatives
    smoothed = corrected.rolling(window=w, center=True, min_periods=1).mean()

    # derivatives
    t = df_rep["time_s"].astype(float)
    dt = t.diff()
    first_deriv = smoothed.diff() / dt
    second_deriv = first_deriv.diff() / dt

    # choose search region
    if t_peak is not None and np.isfinite(t_peak):
        t_start = float(t_peak) - float(max_onset_lag_s)
        t_end = float(t_peak) - float(min_pre_peak_gap_s)
        if t_end <= t_start:
            return None, None
        search_mask = (t >= t_start) & (t <= t_end)
        if not bool(search_mask.any()):
            return None, None
        sd_search = second_deriv.where(search_mask)
        fd_search = first_deriv.where(search_mask)
        # baseline region for noise: still use early part of the replicate (not the search window)
        baseline_region_size = min(int(len(df_rep) * 0.2), 50)
        baseline_region_size = max(baseline_region_size, 10)
        noise_std = float(second_deriv.iloc[:baseline_region_size].std(skipna=True))
    else:
        sd_search = second_deriv
        fd_search = first_deriv
        baseline_region_size = min(int(len(df_rep) * 0.2), 50)
        baseline_region_size = max(baseline_region_size, 10)
        noise_std = float(second_deriv.iloc[:baseline_region_size].std(skipna=True))

    if not np.isfinite(noise_std) or noise_std <= 0:
        return None, None

    thr = float(threshold_factor) * noise_std
    mask = sd_search > thr

    # if still nothing, allow a 1st-derivative threshold (still derivative-based, not torque-Nm)
    if not bool(mask.any()):
        fd_std = float(first_deriv.iloc[:baseline_region_size].std(skipna=True))
        if not np.isfinite(fd_std) or fd_std <= 0:
            return None, None
        mask = fd_search > (float(threshold_factor) * fd_std)
        if not bool(mask.any()):
            return None, None

    onset_index = int(mask.idxmax())  # first True in the (possibly masked) Series
    onset_t = float(df_rep.loc[onset_index, "time_s"])
    return onset_t, onset_index


# -------------------------------------------------------------------------
# Identify UT replicates from Study 1 comments (UT_1_start, UT_1_end, ...)
# -------------------------------------------------------------------------
def get_ut_replicates_from_comments(df_ut_comments: pd.DataFrame) -> Tuple[List[int], Dict[int, Tuple[float, float]]]:
    """Parse UT replicate IDs and time ranges from Study 1 UT comments."""

    if df_ut_comments is None or df_ut_comments.empty:
        print("⚠️ UT comments dataframe is empty or None.")
        return [], {}

    comment_col = next(
        (c for c in ["comments", "comment", "Comment", "Comments", "Text", "text"] if c in df_ut_comments.columns),
        None,
    )
    if comment_col is None:
        raise ValueError("No valid comment text column found in UT comments dataframe.")
    if "time_s" not in df_ut_comments.columns:
        raise ValueError("UT comments dataframe must contain 'time_s' column.")

    df_c = df_ut_comments.copy().sort_values("time_s").reset_index(drop=True)
    start_re = re.compile(r"UT_(\d+)_start", re.IGNORECASE)
    end_re = re.compile(r"UT_(\d+)_end", re.IGNORECASE)

    starts: Dict[int, float] = {}
    ends: Dict[int, float] = {}

    for _, row in df_c.iterrows():
        raw_txt = row.get(comment_col)
        if pd.isna(raw_txt):
            continue
        txt = str(raw_txt).strip()
        if not txt or txt.lower() == "nan":
            continue

        t = float(row["time_s"])
        m_s = start_re.fullmatch(txt)
        m_e = end_re.fullmatch(txt)

        if m_s:
            starts[int(m_s.group(1))] = t
        elif m_e:
            ends[int(m_e.group(1))] = t

    time_ranges: Dict[int, Tuple[float, float]] = {}
    for rep in sorted(set(starts.keys()) | set(ends.keys())):
        if rep not in starts or rep not in ends:
            print(f"⚠️ Incomplete UT markers for replicate {rep} (start or end missing).")
            continue
        t1, t2 = float(starts[rep]), float(ends[rep])
        if t2 <= t1:
            print(f"⚠️ UT_{rep}: end <= start ({t2:.3f} ≤ {t1:.3f}), skipping.")
            continue
        time_ranges[rep] = (t1, t2)

    reps = sorted(time_ranges.keys())
    print(f"\nDetected UT replicates from comments: {reps}")
    for rep in reps:
        t1, t2 = time_ranges[rep]
        print(f"  UT_{rep}: {t1:.3f} s → {t2:.3f} s (Δt = {t2 - t1:.3f} s)")

    return reps, time_ranges


# -------------------------------------------------------------------------
# Half-relax time (relative to tail baseline) and physio-capped reset
# -------------------------------------------------------------------------
def compute_half_relax_time(
    df_rep: pd.DataFrame,
    *,
    t_peak: float,
    peak_torque_raw: float,
    baseline_tail_raw: float,
    torque_col: str = "Torque (Nm)",
    min_search_delay_s: float = 0.002,
) -> float:
    """Half-relaxation time (s) from peak until torque reaches mid-way to tail baseline."""

    after = df_rep[df_rep["time_s"] >= (float(t_peak) + float(min_search_delay_s))].copy()
    if after.empty:
        return float("nan")

    target = float(baseline_tail_raw) + 0.5 * (float(peak_torque_raw) - float(baseline_tail_raw))
    hit = after[after[torque_col] <= target]
    if hit.empty:
        return float("nan")

    t_half = float(hit["time_s"].iloc[0])
    return float(t_half - float(t_peak))


def detect_baseline_reset_time_physio_capped(
    df_rep: pd.DataFrame,
    *,
    t_peak: float,
    baseline_tail_raw: float,
    peak_torque_raw: float,
    torque_col: str = "Torque (Nm)",
    reset_window_mult: float = 5.0,
    min_cap_s: float = 0.20,
    max_cap_s: float = 0.60,
    strict_grace_frac: float = 0.6,
    tol_mult: float = 0.02,
    tol_floor_nm: float = 0.05,
    hold_duration_s: float = 0.03,
    min_search_delay_s: float = 0.005,
) -> Dict[str, Any]:
    """Physiology-capped baseline reset time detection."""

    out: Dict[str, Any] = {
        "half_relax_s": np.nan,
        "cap_s": np.nan,
        "t_reset": np.nan,
        "idx_reset": None,
        "reset_reached": False,
        "stage": "not_reached",
        "tol_nm": np.nan,
    }

    if df_rep is None or df_rep.empty or torque_col not in df_rep.columns:
        return out

    half_relax_s = compute_half_relax_time(
        df_rep,
        t_peak=float(t_peak),
        peak_torque_raw=float(peak_torque_raw),
        baseline_tail_raw=float(baseline_tail_raw),
        torque_col=torque_col,
    )
    out["half_relax_s"] = float(half_relax_s) if np.isfinite(half_relax_s) else np.nan

    if np.isfinite(half_relax_s) and half_relax_s > 0:
        cap_s = float(reset_window_mult) * float(half_relax_s)
    else:
        cap_s = float(max_cap_s)

    cap_s = float(np.clip(cap_s, float(min_cap_s), float(max_cap_s)))
    out["cap_s"] = cap_s

    t_cap_end = float(t_peak) + cap_s

    after = df_rep[
        (df_rep["time_s"] >= (float(t_peak) + float(min_search_delay_s)))
        & (df_rep["time_s"] <= t_cap_end)
    ].copy()

    if after.empty:
        out["t_reset"] = t_cap_end
        return out

    t = after["time_s"].to_numpy(dtype=float)
    y = after[torque_col].to_numpy(dtype=float)

    dt_med = float(np.nanmedian(np.diff(t))) if len(t) > 3 else np.nan
    hold_n = (
        max(int(np.ceil(float(hold_duration_s) / dt_med)), 1)
        if np.isfinite(dt_med) and dt_med > 0
        else 1
    )

    def _first_sustained_index(mask: np.ndarray) -> Optional[int]:
        run = 0
        for i, ok in enumerate(mask):
            run = run + 1 if ok else 0
            if run >= hold_n:
                return i - hold_n + 1
        return None

    t_grace_end = float(t_peak) + float(strict_grace_frac) * cap_s

    strict_mask = (y <= float(baseline_tail_raw)) & (t <= t_grace_end)
    i0 = _first_sustained_index(strict_mask)
    if i0 is not None:
        out.update(
            t_reset=float(t[i0]),
            idx_reset=int(after.index[i0]),
            reset_reached=True,
            stage="strict",
            tol_nm=0.0,
        )
        return out

    tol_nm = max(float(tol_mult) * abs(float(baseline_tail_raw)), float(tol_floor_nm))
    out["tol_nm"] = tol_nm

    relaxed_mask = (y <= (float(baseline_tail_raw) + tol_nm)) & (t > t_grace_end)
    i1 = _first_sustained_index(relaxed_mask)
    if i1 is not None:
        out.update(
            t_reset=float(t[i1]),
            idx_reset=int(after.index[i1]),
            reset_reached=True,
            stage="relaxed",
        )
        return out

    out.update(
        t_reset=float(t_cap_end),
        idx_reset=int(after.index[-1]),
        reset_reached=False,
        stage="not_reached",
    )
    return out


# -------------------------------------------------------------------------
# Main analysis
# -------------------------------------------------------------------------
def analyze_ft_ut_fibertype(
    df_ut: pd.DataFrame,
    df_ut_comments: pd.DataFrame,
    results_ut: str,
    *,
    dataset_name: str = "FT_UT",
    baseline_window: int = BASELINE_WINDOW_SIZE,

    # GLOBAL accel-fallback controls (can still be overridden per rep via onset_overrides)
    onset_2nd_deriv_window: int = ONSET_2ND_DERIV_WINDOW,
    onset_2nd_deriv_threshold: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,

    # Per-replicate overrides
    onset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    duration_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    reset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,

    # Baseline tail estimation
    baseline_tail_frac: float = 0.2,
    baseline_tail_min_n: int = 10,

    # Optional: constrain accel-fallback to a pre-peak window
    max_onset_lag_s: float = 0.20,
    min_pre_peak_gap_s: float = 0.005,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    ✅ Corrected FT_UT logic:
      - No torque-Nm threshold onset logic exists anywhere.
      - Fallback onset = acceleration-based (2nd derivative) method.
      - Always compute BOTH:
          * Stim onset (if exists)
          * Fallback accel onset (if can be computed)
      - Compute RTD Full + RTD Peak Full for BOTH and export both.
      - Primary onset fields remain: Stim if present else Fallback
    """

    os.makedirs(results_ut, exist_ok=True)

    if df_ut is None or df_ut.empty:
        print("⚠️ df_ut is empty or None – no FT–UT analysis performed.")
        return None, None, None

    df_ut = df_ut.copy().sort_values("time_s").reset_index(drop=True)

    # Auto-convert common numeric columns
    for col in ["time_s", "Torque (Nm)", "Stimulator"]:
        if col in df_ut.columns and df_ut[col].dtype == "object":
            df_ut[col] = pd.to_numeric(df_ut[col], errors="coerce")

    if df_ut_comments is not None and not df_ut_comments.empty:
        df_ut_comments = df_ut_comments.copy()
        if "time_s" in df_ut_comments.columns and df_ut_comments["time_s"].dtype == "object":
            df_ut_comments["time_s"] = pd.to_numeric(df_ut_comments["time_s"], errors="coerce")

    reps, time_ranges = get_ut_replicates_from_comments(df_ut_comments)
    if not reps:
        print("⚠️ No valid UT replicates found in comments – aborting FT–UT analysis.")
        return None, None, None

    # ✅ onset defaults: only stim threshold + accel params (no torque_threshold_nm anywhere)
    onset_defaults = {
        "stim_threshold_v": STIMULATOR_THRESHOLD_V,
        "onset_2nd_deriv_window": onset_2nd_deriv_window,
        "onset_2nd_deriv_threshold": onset_2nd_deriv_threshold,
        "max_onset_lag_s": max_onset_lag_s,
        "min_pre_peak_gap_s": min_pre_peak_gap_s,
    }

    duration_defaults = {
        "min_duration_s": DEFAULT_MIN_DURATION_S,
        "max_duration_s": DEFAULT_MAX_DURATION_S,
    }

    reset_defaults = {
        "reset_window_mult": 5.0,
        "min_cap_s": 0.20,
        "max_cap_s": 0.60,
        "strict_grace_frac": 0.6,
        "tol_mult": 0.02,
        "tol_floor_nm": 0.05,
        "hold_duration_s": 0.03,
    }

    def _compute_rtd_full_and_peak_by_time(
        df_rep: pd.DataFrame,
        *,
        onset_t: Optional[float],
        t_peak: float,
        peak_torque_corr: float,
        min_time_interval_s: float = MIN_TIME_INTERVAL_S,
    ) -> Tuple[float, float, float]:
        """Return (onset_torque_corr, rtd_full, rtd_peak_full) for a given onset time."""
        if onset_t is None or (not np.isfinite(onset_t)):
            return float("nan"), float("nan"), float("nan")

        sub = df_rep[df_rep["time_s"] >= float(onset_t)]
        if sub.empty:
            return float("nan"), float("nan"), float("nan")
        onset_pos = int(sub.index[0])

        onset_torque_corr = float(df_rep.loc[onset_pos, "Corrected Torque (Nm)"])
        dt = float(t_peak - float(onset_t))

        rtd_full = (
            (float(peak_torque_corr) - onset_torque_corr) / dt
            if dt > float(min_time_interval_s)
            else float("nan")
        )

        roc = df_rep.loc[
            (df_rep["time_s"] >= float(onset_t)) & (df_rep["time_s"] <= float(t_peak)),
            "Rate of Change (Nm/s)",
        ]
        rtd_peak_full = float(roc.max()) if (not roc.empty and roc.notna().any()) else float("nan")
        return onset_torque_corr, rtd_full, rtd_peak_full

    results: List[Dict[str, Any]] = []

    for rep_idx in reps:
        t1, t2 = time_ranges[rep_idx]
        rep_duration = float(t2 - t1)

        dur_params = _resolve_rep_params(rep_idx, duration_overrides, duration_defaults)
        if rep_duration < float(dur_params["min_duration_s"]) or rep_duration > float(dur_params["max_duration_s"]):
            print(
                f"⚠️ UT_{rep_idx}: duration {rep_duration:.4f}s outside "
                f"[{dur_params['min_duration_s']}, {dur_params['max_duration_s']}] -> skip"
            )
            continue

        df_rep = df_ut[(df_ut["time_s"] >= t1) & (df_ut["time_s"] <= t2)].copy().reset_index(drop=True)
        if df_rep.empty:
            print(f"⚠️ UT_{rep_idx}: empty data in window {t1:.3f}–{t2:.3f}s, skipping.")
            continue

        # Baseline (RAW) from first N points
        n_baseline = int(min(int(baseline_window), len(df_rep)))
        baseline_raw = float(df_rep["Torque (Nm)"].iloc[:n_baseline].mean())
        df_rep["Corrected Torque (Nm)"] = df_rep["Torque (Nm)"] - baseline_raw

        # Peak anchored on corrected torque
        peak_pos = int(df_rep["Corrected Torque (Nm)"].to_numpy().argmax())
        t_peak = float(df_rep.loc[peak_pos, "time_s"])
        peak_torque_corr = float(df_rep.loc[peak_pos, "Corrected Torque (Nm)"])
        peak_torque_raw = float(df_rep.loc[peak_pos, "Torque (Nm)"])

        # Tail baseline (RAW)
        n_tail = max(int(len(df_rep) * float(baseline_tail_frac)), int(baseline_tail_min_n))
        tail_raw = df_rep["Torque (Nm)"].iloc[-n_tail:].to_numpy(dtype=float)
        baseline_tail_raw = float(np.nanmedian(tail_raw)) if tail_raw.size else float(df_rep["Torque (Nm)"].iloc[-1])
        baseline_tail_corr = baseline_tail_raw - baseline_raw

        # Twitch amplitude (peak-to-min, corrected)
        min_torque_corr = float(df_rep["Corrected Torque (Nm)"].min())
        torque_min_max = peak_torque_corr - min_torque_corr

        # ROC series (needed for RTD Peak variants)
        df_rep["Rate of Change (Nm/s)"] = df_rep["Corrected Torque (Nm)"].diff() / df_rep["time_s"].diff()

        # --- onset detection: ALWAYS compute stim + accel fallback ---
        oparams = _resolve_rep_params(rep_idx, onset_overrides, onset_defaults)

        stim_threshold_v = float(oparams["stim_threshold_v"])
        fb_w = int(oparams["onset_2nd_deriv_window"])
        fb_k = float(oparams["onset_2nd_deriv_threshold"])
        fb_maxlag = float(oparams["max_onset_lag_s"])
        fb_gap = float(oparams["min_pre_peak_gap_s"])

        # Stim onset (optional)
        onset_stim_t: Optional[float] = None
        if "Stimulator" in df_rep.columns:
            stim_hits = df_rep[df_rep["Stimulator"] > stim_threshold_v]
            if not stim_hits.empty:
                onset_stim_t = float(stim_hits["time_s"].iloc[0])

        # ✅ Fallback onset (acceleration-based only)
        onset_fb_t, onset_fb_i = detect_twitch_onset_second_derivative(
            df_rep,
            baseline_raw,
            window_size=fb_w,
            threshold_factor=fb_k,
            t_peak=t_peak,  # constrain to pre-peak window (recommended)
            max_onset_lag_s=fb_maxlag,
            min_pre_peak_gap_s=fb_gap,
        )
        onset_fb_method = "2nd Derivative"

        if onset_fb_t is None or onset_fb_i is None:
            print(f"⚠️ UT_{rep_idx}: could not detect fallback onset (2nd-deriv). Skipping.")
            continue

        # Primary onset (legacy behaviour)
        if onset_stim_t is not None and np.isfinite(onset_stim_t):
            onset_primary_t = float(onset_stim_t)
            onset_primary_method = "Stimulator"
        else:
            onset_primary_t = float(onset_fb_t)
            onset_primary_method = "2nd Derivative"

        # Compute RTD full variants
        onset_torque_primary, rtd_full_primary, rtd_peak_full_primary = _compute_rtd_full_and_peak_by_time(
            df_rep, onset_t=onset_primary_t, t_peak=t_peak, peak_torque_corr=peak_torque_corr
        )
        onset_torque_stim, rtd_full_stim, rtd_peak_full_stim = _compute_rtd_full_and_peak_by_time(
            df_rep, onset_t=onset_stim_t, t_peak=t_peak, peak_torque_corr=peak_torque_corr
        )
        onset_torque_fb, rtd_full_fb, rtd_peak_full_fb = _compute_rtd_full_and_peak_by_time(
            df_rep, onset_t=float(onset_fb_t), t_peak=t_peak, peak_torque_corr=peak_torque_corr
        )

        onset_delta_ms = (
            (float(onset_stim_t) - float(onset_fb_t)) * 1000.0
            if (onset_stim_t is not None and np.isfinite(onset_stim_t))
            else float("nan")
        )

        # 10/20/80/90% thresholds on corrected torque (unchanged)
        def _time_at_pct(p: float) -> float:
            val = float(p) * peak_torque_corr
            subset = df_rep[df_rep["Corrected Torque (Nm)"] >= val]
            return float(subset["time_s"].iloc[0]) if not subset.empty else float("nan")

        t10, t20, t80, t90 = map(_time_at_pct, [0.1, 0.2, 0.8, 0.9])
        rtd_10_90 = (
            ((0.9 - 0.1) * peak_torque_corr) / (t90 - t10)
            if np.isfinite(t10) and np.isfinite(t90) and (t90 - t10) > MIN_TIME_INTERVAL_S
            else float("nan")
        )
        rtd_20_80 = (
            ((0.8 - 0.2) * peak_torque_corr) / (t80 - t20)
            if np.isfinite(t20) and np.isfinite(t80) and (t80 - t20) > MIN_TIME_INTERVAL_S
            else float("nan")
        )

        def _peak_roc(t_a: float, t_b: float) -> float:
            if not (np.isfinite(t_a) and np.isfinite(t_b)):
                return float("nan")
            subset = df_rep.loc[(df_rep["time_s"] >= t_a) & (df_rep["time_s"] <= t_b), "Rate of Change (Nm/s)"]
            return float(subset.max()) if (not subset.empty and subset.notna().any()) else float("nan")

        rtd_peak_10_90 = _peak_roc(t10, t90)
        rtd_peak_20_80 = _peak_roc(t20, t80)

        # --- relaxation / reset (physio capped) ---
        rparams = _resolve_rep_params(rep_idx, reset_overrides, reset_defaults)
        reset = detect_baseline_reset_time_physio_capped(
            df_rep,
            t_peak=t_peak,
            baseline_tail_raw=baseline_tail_raw,
            peak_torque_raw=peak_torque_raw,
            torque_col="Torque (Nm)",
            reset_window_mult=float(rparams["reset_window_mult"]),
            min_cap_s=float(rparams["min_cap_s"]),
            max_cap_s=float(rparams["max_cap_s"]),
            strict_grace_frac=float(rparams["strict_grace_frac"]),
            tol_mult=float(rparams["tol_mult"]),
            tol_floor_nm=float(rparams["tol_floor_nm"]),
            hold_duration_s=float(rparams["hold_duration_s"]),
        )

        t_reset = float(reset["t_reset"]) if np.isfinite(reset["t_reset"]) else float("nan")
        reset_reached = bool(reset["reset_reached"])
        reset_stage = str(reset["stage"])

        drop_corr = float(peak_torque_corr - baseline_tail_corr)
        relax_dt = float(t_reset - t_peak)
        rtr_full = (drop_corr / relax_dt) if (relax_dt > MIN_TIME_INTERVAL_S and drop_corr > 0) else float("nan")

        rtr_roc = df_rep.loc[(df_rep["time_s"] >= t_peak) & (df_rep["time_s"] <= t_reset), "Rate of Change (Nm/s)"]
        rtr_peak_full = float(abs(rtr_roc.min())) if (not rtr_roc.empty and rtr_roc.notna().any()) else float("nan")

        # Half-relaxation time (ms)
        after_peak = df_rep[df_rep["time_s"] >= t_peak]
        half_relax_target_corr = baseline_tail_corr + 0.5 * (peak_torque_corr - baseline_tail_corr)
        half_df = after_peak[after_peak["Corrected Torque (Nm)"] <= half_relax_target_corr]
        t_half = float(half_df["time_s"].iloc[0]) if not half_df.empty else float("nan")
        relax_half_ms = (t_half - t_peak) * 1000.0 if np.isfinite(t_half) else float("nan")

        # ✅ Output columns aligned to your FT_UT output list
        results.append(
            {
                "Stage": "FT",
                "Replicate": rep_idx,

                "Onset_Method": onset_primary_method,
                "Onset_Time_s": float(onset_primary_t),
                "Onset torque (Nm)": onset_torque_primary,
                "RTD Full (Nm/s)": rtd_full_primary,
                "RTD Peak Full (Nm/s)": rtd_peak_full_primary,

                "Onset_Time_Stim_s": float(onset_stim_t) if (onset_stim_t is not None and np.isfinite(onset_stim_t)) else np.nan,
                "Onset_Time_Fallback_s": float(onset_fb_t),
                "Onset_Method_Fallback": onset_fb_method,
                "Onset_Delta_Stim_minus_Fallback_ms": onset_delta_ms,

                "Onset torque Stim (Nm)": onset_torque_stim,
                "RTD Full Stim (Nm/s)": rtd_full_stim,
                "RTD Peak Full Stim (Nm/s)": rtd_peak_full_stim,

                "Onset torque Fallback (Nm)": onset_torque_fb,
                "RTD Full Fallback (Nm/s)": rtd_full_fb,
                "RTD Peak Full Fallback (Nm/s)": rtd_peak_full_fb,

                "Baseline Torque (Nm)": baseline_raw,
                "Baseline Tail (Nm)": baseline_tail_raw,
                "Peak Torque (Nm)": peak_torque_corr,
                "Peak Torque RAW (Nm)": peak_torque_raw,
                "UT Torque (Nm)": torque_min_max,

                "RTD 10-90 (Nm/s)": rtd_10_90,
                "RTD 20-80 (Nm/s)": rtd_20_80,
                "RTD Peak (10-90%) (Nm/s)": rtd_peak_10_90,
                "RTD Peak (20-80%) (Nm/s)": rtd_peak_20_80,

                "RTR Full (Nm/s)": rtr_full,
                "RTR Peak Full (Nm/s)": rtr_peak_full,
                "Relaxation 1/2 time (ms)": relax_half_ms,
                "Half relaxation (Nm)": half_relax_target_corr,
                "Reset_Reached": reset_reached,
                "Reset_Stage": reset_stage,
                "Reset_Cap_s": float(reset["cap_s"]) if np.isfinite(reset["cap_s"]) else np.nan,
                "HalfRelax_s": float(reset["half_relax_s"]) if np.isfinite(reset["half_relax_s"]) else np.nan,
                "Reset_Tol_Nm": float(reset["tol_nm"]) if np.isfinite(reset["tol_nm"]) else np.nan,
            }
        )

        # Plot twitch (show BOTH onset lines if available)
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(df_rep["time_s"], df_rep["Corrected Torque (Nm)"], lw=1.4, label="Corrected Torque", color="navy")

        baseline_start_time = float(df_rep["time_s"].iloc[0])
        baseline_end_time = float(df_rep["time_s"].iloc[max(n_baseline - 1, 0)])
        ax1.axvspan(
            baseline_start_time,
            baseline_end_time,
            alpha=0.25,
            color="sandybrown",
            label=f"Baseline Window (n={n_baseline})",
        )

        # Fallback onset (accel) ALWAYS plotted
        ax1.axvline(float(onset_fb_t), color="green", ls=":", lw=2.0, label="Onset Fallback (2nd Deriv)", zorder=5)

        # Stim onset (if present)
        if onset_stim_t is not None and np.isfinite(onset_stim_t):
            ax1.axvline(float(onset_stim_t), color="limegreen", ls="--", lw=1.8, label="Onset Stim", zorder=5)

        ax1.axvline(t_peak, color="black", ls="--", lw=1.3, label="Peak")

        if np.isfinite(reset.get("cap_s", np.nan)):
            ax1.axvline(t_peak + float(reset["cap_s"]), color="grey", ls=":", lw=1.1, alpha=0.8, label="Reset cap")

        reset_label = f"Reset ({reset_stage})" if reset_reached else "Reset NOT reached"
        ax1.axvline(t_reset, color="darkred", ls="-", lw=1.3, label=reset_label)

        if np.isfinite(t_half):
            ax1.axvline(t_half, color="orange", ls="--", lw=1.2, label=f"½-Relax ({relax_half_ms:.1f} ms)")

        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Torque (Nm)")
        ax1.set_title(f"{dataset_name} – UT replicate {rep_idx}", fontweight="bold")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=9, loc="upper right")

        if "Stimulator" in df_rep.columns:
            ax2 = ax1.twinx()
            ax2.plot(df_rep["time_s"], df_rep["Stimulator"], color="firebrick", lw=0.7, alpha=0.6)
            ax2.set_ylabel("Stimulator (V)", color="firebrick")
            ax2.set_ylim(0, 9)

        plt.tight_layout()
        fig_path = os.path.join(results_ut, f"{dataset_name}_Rep_{rep_idx}.png")
        plt.savefig(fig_path, dpi=150)
        plt.show()
        plt.close()

    if not results:
        print("⚠️ No valid FT–UT results computed.")
        return None, None, None

    df_results = pd.DataFrame(results)

    # save
    df_mean = None
    df_best = None

    csv_path = os.path.join(results_ut, "FT_UT_results.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n✅ FT–UT per-replicate results saved → {os.path.basename(csv_path)}")

    # Mean row
    numeric_cols = df_results.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        avg_values = df_results[numeric_cols].mean(axis=0, numeric_only=True)
        avg_row = {col: np.nan for col in df_results.columns}
        avg_row.update(avg_values.to_dict())
        avg_row["Stage"] = "FT"
        avg_row["Replicate"] = "MEAN"
        avg_row["Onset_Method"] = "mean_of_reps"

        df_mean = pd.DataFrame([avg_row])
        df_with_mean = pd.concat([df_results, df_mean], ignore_index=True)
        mean_csv_path = os.path.join(results_ut, "FT_UT_results_with_mean.csv")
        df_with_mean.to_csv(mean_csv_path, index=False)
        print(f"✅ FT–UT results + mean row saved → {os.path.basename(mean_csv_path)}")

    # Best replicate: highest UT peak torque (min-to-max corrected)
    if "UT Torque (Nm)" in df_results.columns and not df_results["UT Torque (Nm)"].dropna().empty:
        best_idx = int(df_results["UT Torque (Nm)"].astype(float).idxmax())
        df_best = df_results.loc[[best_idx]].copy()
        df_best["Selection_Criterion"] = "Highest_UT_Torque"
        best_csv_path = os.path.join(results_ut, "FT_UT_best_replicate_results.csv")
        df_best.to_csv(best_csv_path, index=False)

        best_rep_num = df_best["Replicate"].values[0]
        best_peak = float(df_best["UT Torque (Nm)"].values[0])
        print(f"✅ Best replicate saved → {os.path.basename(best_csv_path)} (Rep {best_rep_num}, UT={best_peak:.2f} Nm)")

    return df_results, df_mean, df_best