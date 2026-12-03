# MOSTLY_QIF_UT_CORE.py
# -----------------------------------------------------------------------------
# Core UT "monster" engine shared by FT_UT / NMA_UT / QIFSETS_UT
#
# - Bulletproof onset detection:
#       stim -> peak-back threshold -> 2nd-deriv
# - Physio-capped baseline reset:
#       cap = reset_window_mult × halfRT (clipped to [min_cap_s, max_cap_s])
# - Computes RTD/RTR + anchor timestamps + debug payload
#
# IMPORTANT UPGRADE (apples-to-apples):
#   Even when stim onset exists, ALSO compute a deterministic fallback onset
#   (peak-back preferred; else 2nd-deriv), and compute FULL metrics for BOTH:
#       RTD Full Stim / RTD Peak Full Stim
#       RTD Full Fallback / RTD Peak Full Fallback
#   plus expose which onset was used for the "primary" metrics.
#
# Designed for importlib.reload() use (no caches).
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd


# -------------------------------------------------------------------------
# Defaults
# -------------------------------------------------------------------------
TORQUE_THRESHOLD_NM = 2.0
STIMULATOR_THRESHOLD_V = 4.9
BASELINE_WINDOW_SIZE = 10
MIN_TIME_INTERVAL_S = 0.001

ONSET_2ND_DERIV_WINDOW = 5
ONSET_2ND_DERIV_THRESHOLD_FACTOR = 3.0


# -------------------------------------------------------------------------
# Helper: second-derivative onset
# -------------------------------------------------------------------------
def detect_twitch_onset_second_derivative(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    window_size: int = ONSET_2ND_DERIV_WINDOW,
    threshold_factor: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,
) -> Tuple[Optional[float], Optional[int]]:
    """Detect twitch onset based on 2nd derivative of baseline-corrected torque."""
    if df_rep is None or df_rep.empty:
        return None, None
    if "Torque (Nm)" not in df_rep.columns or "time_s" not in df_rep.columns:
        return None, None
    if len(df_rep) < max(int(window_size) * 2, 6):
        return None, None

    corrected = (df_rep["Torque (Nm)"] - float(baseline_raw)).astype(float)
    smoothed = corrected.rolling(window=int(window_size), center=True, min_periods=1).mean()

    dt = df_rep["time_s"].diff()
    first_deriv = smoothed.diff() / dt
    second_deriv = first_deriv.diff() / dt

    baseline_region_size = min(int(len(df_rep) * 0.2), 50)
    baseline_region_size = max(baseline_region_size, 10)

    noise_std = float(second_deriv.iloc[:baseline_region_size].std(skipna=True))
    if not np.isfinite(noise_std) or noise_std <= 0:
        return None, None

    threshold = float(threshold_factor) * noise_std
    mask = second_deriv > threshold

    if not mask.any():
        # fallback: 1st derivative threshold (still "2nd-deriv family" fallback)
        fd_std = float(first_deriv.iloc[:baseline_region_size].std(skipna=True))
        if not np.isfinite(fd_std) or fd_std <= 0:
            return None, None
        mask = first_deriv > (float(threshold_factor) * fd_std)
        if not mask.any():
            return None, None

    onset_index = int(mask.idxmax())
    onset_t = float(df_rep.loc[onset_index, "time_s"])
    return onset_t, onset_index


# -------------------------------------------------------------------------
# Helper: peak-backwards threshold onset
# -------------------------------------------------------------------------
def detect_twitch_onset_from_peak_backwards(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    torque_threshold_nm: float = TORQUE_THRESHOLD_NM,
    max_onset_lag_s: float = 0.2,
    min_pre_peak_gap_s: float = 0.005,
) -> Tuple[Optional[float], Optional[int]]:
    """Detect onset by scanning backwards from peak within a time window."""
    if df_rep is None or df_rep.empty:
        return None, None
    if "Torque (Nm)" not in df_rep.columns or "time_s" not in df_rep.columns:
        return None, None

    t = df_rep["time_s"].to_numpy(dtype=float)
    y = df_rep["Torque (Nm)"].to_numpy(dtype=float) - float(baseline_raw)
    if np.all(~np.isfinite(y)):
        return None, None

    peak_pos = int(np.nanargmax(y))
    t_peak = float(t[peak_pos])

    t_start = t_peak - float(max_onset_lag_s)
    t_end = t_peak - float(min_pre_peak_gap_s)
    if t_end <= t_start:
        return None, None

    window = np.where((t >= t_start) & (t <= t_end))[0]
    if window.size < 3:
        return None, None

    thr = float(torque_threshold_nm)
    below = y[window] <= thr

    if not np.any(below):
        onset_pos = int(window[0])
        return float(t[onset_pos]), int(onset_pos)

    last_below_pos = int(window[np.where(below)[0][-1]])
    onset_pos = min(last_below_pos + 1, peak_pos)
    return float(t[onset_pos]), int(onset_pos)


# -------------------------------------------------------------------------
# Helper: half-relax time + physio-capped baseline reset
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
# Core analysis: one UT window
# -------------------------------------------------------------------------
def analyze_ut_window_monster(
    df_rep: pd.DataFrame,
    *,
    rep_id: Any = None,
    baseline_window: int = BASELINE_WINDOW_SIZE,
    stim_threshold_v: float = STIMULATOR_THRESHOLD_V,
    torque_threshold_nm: float = TORQUE_THRESHOLD_NM,
    max_onset_lag_s: float = 0.2,
    min_pre_peak_gap_s: float = 0.005,
    onset_2nd_deriv_window: int = ONSET_2ND_DERIV_WINDOW,
    onset_2nd_deriv_threshold: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,
    baseline_tail_frac: float = 0.2,
    baseline_tail_min_n: int = 10,
    reset_window_mult: float = 5.0,
    min_cap_s: float = 0.20,
    max_cap_s: float = 0.60,
    strict_grace_frac: float = 0.6,
    tol_mult: float = 0.02,
    tol_floor_nm: float = 0.05,
    hold_duration_s: float = 0.03,
    min_time_interval_s: float = MIN_TIME_INTERVAL_S,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    """
    One-window UT analysis.
    Returns:
      metrics: dict of computed metrics
      df_rep_enriched: df with corrected torque + ROC col
      debug: dict with onset/reset indices/times + candidate onsets
    """
    dbg: Dict[str, Any] = {"Replicate": rep_id}

    if df_rep is None or df_rep.empty:
        return {}, df_rep, {**dbg, "error": "empty_window"}

    # Defensive numeric conversion
    df_rep = df_rep.copy().sort_values("time_s").reset_index(drop=True)
    for col in ("time_s", "Torque (Nm)", "Stimulator"):
        if col in df_rep.columns and df_rep[col].dtype == "object":
            df_rep[col] = pd.to_numeric(df_rep[col], errors="coerce")

    if "time_s" not in df_rep.columns or "Torque (Nm)" not in df_rep.columns:
        return {}, df_rep, {**dbg, "error": "missing_columns"}

    # --- baseline (RAW) ---
    n_baseline = int(min(int(baseline_window), len(df_rep)))
    baseline_raw = float(df_rep["Torque (Nm)"].iloc[:n_baseline].mean())
    df_rep["Corrected Torque (Nm)"] = df_rep["Torque (Nm)"] - baseline_raw

    # --- peak ---
    peak_pos = int(df_rep["Corrected Torque (Nm)"].to_numpy().argmax())
    t_peak = float(df_rep.loc[peak_pos, "time_s"])
    peak_torque_corr = float(df_rep.loc[peak_pos, "Corrected Torque (Nm)"])
    peak_torque_raw = float(df_rep.loc[peak_pos, "Torque (Nm)"])

    # --- tail baseline (RAW) ---
    n_tail = max(int(len(df_rep) * float(baseline_tail_frac)), int(baseline_tail_min_n))
    tail_raw = df_rep["Torque (Nm)"].iloc[-n_tail:].to_numpy(dtype=float)
    baseline_tail_raw = float(np.nanmedian(tail_raw)) if tail_raw.size else float(df_rep["Torque (Nm)"].iloc[-1])
    baseline_tail_corr = baseline_tail_raw - baseline_raw

    # --- amplitude (peak-to-min corrected) ---
    min_torque_corr = float(df_rep["Corrected Torque (Nm)"].min())
    ut_torque = float(peak_torque_corr - min_torque_corr)

    dbg.update(
        baseline_raw=baseline_raw,
        baseline_tail_raw=baseline_tail_raw,
        peak_pos=peak_pos,
        t_peak=t_peak,
    )

    # --- candidate onsets (ALWAYS compute all three) ---
    stim_t: Optional[float] = None
    stim_pos: Optional[int] = None
    if "Stimulator" in df_rep.columns:
        stim_hits = df_rep[df_rep["Stimulator"] > float(stim_threshold_v)]
        if not stim_hits.empty:
            stim_t = float(stim_hits["time_s"].iloc[0])
            stim_pos = int(stim_hits.index[0])

    peakback_t, peakback_pos = detect_twitch_onset_from_peak_backwards(
        df_rep,
        baseline_raw,
        torque_threshold_nm=float(torque_threshold_nm),
        max_onset_lag_s=float(max_onset_lag_s),
        min_pre_peak_gap_s=float(min_pre_peak_gap_s),
    )

    second_t, second_pos = detect_twitch_onset_second_derivative(
        df_rep,
        baseline_raw,
        window_size=int(onset_2nd_deriv_window),
        threshold_factor=float(onset_2nd_deriv_threshold),
    )

    # deterministic fallback = peakback if available else second-deriv
    fallback_t: Optional[float] = None
    fallback_pos: Optional[int] = None
    fallback_method: Optional[str] = None
    if peakback_t is not None and peakback_pos is not None:
        fallback_t, fallback_pos, fallback_method = float(peakback_t), int(peakback_pos), "PeakBackThreshold"
    elif second_t is not None and second_pos is not None:
        fallback_t, fallback_pos, fallback_method = float(second_t), int(second_pos), "2nd Derivative"

    # primary onset = stim if available else fallback
    if stim_t is not None and stim_pos is not None:
        onset_t, onset_pos, onset_method = float(stim_t), int(stim_pos), "Stimulator"
    elif fallback_t is not None and fallback_pos is not None:
        onset_t, onset_pos, onset_method = float(fallback_t), int(fallback_pos), str(fallback_method)
    else:
        return {}, df_rep, {**dbg, "error": "no_onset"}

    dbg.update(
        onset_t=onset_t,
        onset_pos=onset_pos,
        onset_method=onset_method,
        stim_t=stim_t,
        stim_pos=stim_pos,
        peakback_t=peakback_t,
        peakback_pos=peakback_pos,
        second_t=second_t,
        second_pos=second_pos,
        fallback_t=fallback_t,
        fallback_pos=fallback_pos,
        fallback_method=fallback_method,
    )

    # --- ROC series ---
    df_rep["Rate of Change (Nm/s)"] = df_rep["Corrected Torque (Nm)"].diff() / df_rep["time_s"].diff()

    def _rtd_full(o_t: Optional[float], o_pos: Optional[int]) -> Tuple[float, float, float]:
        """
        Returns:
          onset_corr (Nm), rtd_full (Nm/s), rtd_peak_full (Nm/s)
        """
        if o_t is None or o_pos is None:
            return float("nan"), float("nan"), float("nan")

        dt = float(t_peak - float(o_t))
        if not np.isfinite(dt) or dt <= float(min_time_interval_s):
            return float("nan"), float("nan"), float("nan")

        onset_corr = float(df_rep.loc[int(o_pos), "Corrected Torque (Nm)"])
        rtd_full_val = float((peak_torque_corr - onset_corr) / dt)

        roc_seg = df_rep.loc[
            (df_rep["time_s"] >= float(o_t)) & (df_rep["time_s"] <= float(t_peak)),
            "Rate of Change (Nm/s)"
        ]
        rtd_peak_full_val = float(roc_seg.max()) if (not roc_seg.empty and roc_seg.notna().any()) else float("nan")
        return onset_corr, rtd_full_val, rtd_peak_full_val

    # primary onset full
    onset_corr, rtd_full, rtd_peak_full = _rtd_full(onset_t, onset_pos)

    # stim full (if stim exists)
    onset_corr_stim, rtd_full_stim, rtd_peak_full_stim = _rtd_full(stim_t, stim_pos)

    # fallback full (if fallback exists)
    onset_corr_fb, rtd_full_fb, rtd_peak_full_fb = _rtd_full(fallback_t, fallback_pos)

    # --- RTD 10/20/80/90 anchored on peak ---
    def _time_at_pct(p: float) -> float:
        val = float(p) * peak_torque_corr
        subset = df_rep[df_rep["Corrected Torque (Nm)"] >= val]
        return float(subset["time_s"].iloc[0]) if not subset.empty else float("nan")

    t10, t20, t80, t90 = map(_time_at_pct, [0.1, 0.2, 0.8, 0.9])

    rtd_10_90 = (
        ((0.9 - 0.1) * peak_torque_corr) / (t90 - t10)
        if np.isfinite(t10) and np.isfinite(t90) and (t90 - t10) > float(min_time_interval_s)
        else float("nan")
    )
    rtd_20_80 = (
        ((0.8 - 0.2) * peak_torque_corr) / (t80 - t20)
        if np.isfinite(t20) and np.isfinite(t80) and (t80 - t20) > float(min_time_interval_s)
        else float("nan")
    )

    def _peak_roc(t_a: float, t_b: float) -> float:
        if not (np.isfinite(t_a) and np.isfinite(t_b)):
            return float("nan")
        subset = df_rep.loc[(df_rep["time_s"] >= t_a) & (df_rep["time_s"] <= t_b), "Rate of Change (Nm/s)"]
        return float(subset.max()) if (not subset.empty and subset.notna().any()) else float("nan")

    rtd_peak_10_90 = _peak_roc(t10, t90)
    rtd_peak_20_80 = _peak_roc(t20, t80)

    # --- reset / relaxation ---
    reset = detect_baseline_reset_time_physio_capped(
        df_rep,
        t_peak=t_peak,
        baseline_tail_raw=baseline_tail_raw,
        peak_torque_raw=peak_torque_raw,
        torque_col="Torque (Nm)",
        reset_window_mult=float(reset_window_mult),
        min_cap_s=float(min_cap_s),
        max_cap_s=float(max_cap_s),
        strict_grace_frac=float(strict_grace_frac),
        tol_mult=float(tol_mult),
        tol_floor_nm=float(tol_floor_nm),
        hold_duration_s=float(hold_duration_s),
    )

    t_reset = float(reset["t_reset"]) if np.isfinite(reset.get("t_reset", np.nan)) else float("nan")
    reset_reached = bool(reset.get("reset_reached", False))
    reset_stage = str(reset.get("stage", "not_reached"))

    dbg.update(
        t_reset=t_reset,
        reset_reached=reset_reached,
        reset_stage=reset_stage,
        reset_cap_s=reset.get("cap_s"),
        reset_half_relax_s=reset.get("half_relax_s"),
    )

    drop_corr = float(peak_torque_corr - baseline_tail_corr)
    relax_dt = float(t_reset - t_peak)
    rtr_full = (
        (drop_corr / relax_dt)
        if (reset_reached and np.isfinite(relax_dt) and relax_dt > float(min_time_interval_s) and drop_corr > 0)
        else float("nan")
    )

    rtr_roc = df_rep.loc[(df_rep["time_s"] >= t_peak) & (df_rep["time_s"] <= t_reset), "Rate of Change (Nm/s)"]
    rtr_peak_full = (
        float(abs(rtr_roc.min()))
        if (reset_reached and not rtr_roc.empty and rtr_roc.notna().any())
        else float("nan")
    )

    # Half-relax time (ms) relative to corrected tail baseline
    after_peak = df_rep[df_rep["time_s"] >= t_peak]
    half_relax_target_corr = baseline_tail_corr + 0.5 * (peak_torque_corr - baseline_tail_corr)
    half_df = after_peak[after_peak["Corrected Torque (Nm)"] <= half_relax_target_corr]
    t_half = float(half_df["time_s"].iloc[0]) if not half_df.empty else float("nan")
    relax_half_ms = (t_half - t_peak) * 1000.0 if np.isfinite(t_half) else float("nan")

    dbg["t_half"] = t_half

    # ---------------------------------------------------------------------
    # METRICS (match FT_UT upgraded columns)
    # ---------------------------------------------------------------------
    metrics: Dict[str, Any] = {
        "Replicate": rep_id,

        # Primary onset used for default metrics
        "Onset_Method": onset_method,
        "Onset_Time_s": float(onset_t),
        "Onset torque (Nm)": float(onset_corr),
        "RTD Full (Nm/s)": float(rtd_full),
        "RTD Peak Full (Nm/s)": float(rtd_peak_full),

        # Apples-to-apples candidates
        "Onset_Time_Stim_s": float(stim_t) if stim_t is not None else np.nan,
        "Onset_Time_Fallback_s": float(fallback_t) if fallback_t is not None else np.nan,
        "Onset_Method_Fallback": fallback_method if fallback_method is not None else np.nan,
        "Onset_Delta_Stim_minus_Fallback_ms": (
            (float(stim_t) - float(fallback_t)) * 1000.0
            if (stim_t is not None and fallback_t is not None)
            else np.nan
        ),

        "Onset torque Stim (Nm)": float(onset_corr_stim),
        "RTD Full Stim (Nm/s)": float(rtd_full_stim),
        "RTD Peak Full Stim (Nm/s)": float(rtd_peak_full_stim),

        "Onset torque Fallback (Nm)": float(onset_corr_fb),
        "RTD Full Fallback (Nm/s)": float(rtd_full_fb),
        "RTD Peak Full Fallback (Nm/s)": float(rtd_peak_full_fb),

        # Baseline/peak/amplitude
        "Baseline Torque (Nm)": float(baseline_raw),
        "Baseline Tail (Nm)": float(baseline_tail_raw),
        "Peak Torque (Nm)": float(peak_torque_corr),
        "Peak Torque RAW (Nm)": float(peak_torque_raw),
        "UT Torque (Nm)": float(ut_torque),

        # Peak-anchored RTDs
        "RTD 10-90 (Nm/s)": float(rtd_10_90),
        "RTD 20-80 (Nm/s)": float(rtd_20_80),
        "RTD Peak (10-90%) (Nm/s)": float(rtd_peak_10_90),
        "RTD Peak (20-80%) (Nm/s)": float(rtd_peak_20_80),

        # Relaxation/reset
        "RTR Full (Nm/s)": float(rtr_full),
        "RTR Peak Full (Nm/s)": float(rtr_peak_full),
        "Relaxation 1/2 time (ms)": float(relax_half_ms),
        "Half relaxation (Nm)": float(half_relax_target_corr),
        "Reset_Reached": bool(reset_reached),
        "Reset_Stage": reset_stage,
        "Reset_Cap_s": float(reset["cap_s"]) if np.isfinite(reset.get("cap_s", np.nan)) else np.nan,
        "HalfRelax_s": float(reset["half_relax_s"]) if np.isfinite(reset.get("half_relax_s", np.nan)) else np.nan,
        "Reset_Tol_Nm": float(reset["tol_nm"]) if np.isfinite(reset.get("tol_nm", np.nan)) else np.nan,

        # Anchor times (for plotting)
        "Peak_Time_s": float(t_peak),
        "Reset_Time_s": float(t_reset),
        "HalfRelax_Time_s": float(t_half) if np.isfinite(t_half) else np.nan,
    }

    return metrics, df_rep, dbg