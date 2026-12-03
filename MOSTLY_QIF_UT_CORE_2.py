# MOSTLY_QIF_UT_CORE.py
# -----------------------------------------------------------------------------
# Core UT "monster" engine shared by FT_UT / NMA_UT / QIFSETS_UT
#
# Key design goals (Study 1+2 compatibility):
# - Bulletproof onset detection:
#     1) Stimulator onset (if channel exists and crosses threshold)
#     2) Fallback onset = ACCELERATION-based (2nd derivative of corrected torque)
#        searched BACKWARDS from the twitch PEAK within a physiologic window.
#     3) If peak-back accel fails, use global accel onset (first threshold exceed).
#
# IMPORTANT (apples-to-apples):
# - Even when stim onset exists, we ALWAYS compute the fallback onset and compute:
#     * RTD Full / RTD Peak Full using the PRIMARY onset (Stim if present else Fallback)
#     * RTD Full Stim / RTD Peak Full Stim (NaN if stim missing)
#     * RTD Full Fallback / RTD Peak Full Fallback (NaN if fallback missing)
# - We always expose both onset timestamps + the delta (stim - fallback, ms).
#
# Reset logic:
# - Physiology-capped baseline reset using cap = reset_window_mult × halfRT (clipped).
# - Strict reset first (<= tail baseline) then relaxed reset (tail + tol) after grace.
#
# This module is importlib.reload()-friendly (no caches).
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# Defaults (can be overridden by caller per replicate/set)
# -------------------------------------------------------------------------
STIMULATOR_THRESHOLD_V = 4.9
BASELINE_WINDOW_SIZE = 10
MIN_TIME_INTERVAL_S = 0.001

ONSET_2ND_DERIV_WINDOW = 5
ONSET_2ND_DERIV_THRESHOLD_FACTOR = 3.0

# Peak-backwards accel onset window (physiologic)
DEFAULT_MAX_ONSET_LAG_S = 0.10
DEFAULT_MIN_PRE_PEAK_GAP_S = 0.005


# -------------------------------------------------------------------------
# Helper: build smoothed corrected torque + derivatives
# -------------------------------------------------------------------------
def _build_derivatives(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    window_size: int,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Returns (smoothed_corrected, first_deriv, second_deriv) as pandas Series.
    Assumes df_rep has 'time_s' and 'Torque (Nm)' and is sorted by time.
    """
    corrected = (df_rep["Torque (Nm)"] - float(baseline_raw)).astype(float)
    smoothed = corrected.rolling(window=int(window_size), center=True, min_periods=1).mean()

    dt = df_rep["time_s"].diff()
    first_deriv = smoothed.diff() / dt
    second_deriv = first_deriv.diff() / dt
    return smoothed, first_deriv, second_deriv


def _noise_std_from_prefix(x: pd.Series, n: int) -> float:
    n = int(max(n, 10))
    n = int(min(n, len(x)))
    if n < 5:
        return float("nan")
    v = float(x.iloc[:n].std(skipna=True))
    return v


# -------------------------------------------------------------------------
# Helper: global accel-based onset (2nd derivative)
# -------------------------------------------------------------------------
def detect_twitch_onset_second_derivative_global(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    window_size: int = ONSET_2ND_DERIV_WINDOW,
    threshold_factor: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,
) -> Tuple[Optional[float], Optional[int], Dict[str, Any]]:
    """
    Detect twitch onset based on 2nd derivative (acceleration) of baseline-corrected torque.
    Global strategy = first threshold exceed anywhere in the window.
    """
    dbg: Dict[str, Any] = {
        "accel_threshold": np.nan,
        "accel_noise_std": np.nan,
        "accel_method": "2ndDeriv_Global",
    }

    if df_rep is None or df_rep.empty:
        return None, None, {**dbg, "error": "empty_window"}
    if "Torque (Nm)" not in df_rep.columns or "time_s" not in df_rep.columns:
        return None, None, {**dbg, "error": "missing_columns"}
    if len(df_rep) < max(int(window_size) * 2, 6):
        return None, None, {**dbg, "error": "too_short"}

    _, first_deriv, second_deriv = _build_derivatives(df_rep, baseline_raw, window_size=int(window_size))

    baseline_region_size = min(int(len(df_rep) * 0.2), 50)
    baseline_region_size = max(baseline_region_size, 10)

    noise_std = _noise_std_from_prefix(second_deriv, baseline_region_size)
    dbg["accel_noise_std"] = noise_std
    if not np.isfinite(noise_std) or noise_std <= 0:
        return None, None, {**dbg, "error": "bad_noise_std"}

    thr = float(threshold_factor) * float(noise_std)
    dbg["accel_threshold"] = thr

    mask = second_deriv > thr

    if not mask.any():
        # optional fallback: 1st-derivative threshold using same factor
        fd_std = _noise_std_from_prefix(first_deriv, baseline_region_size)
        if not np.isfinite(fd_std) or fd_std <= 0:
            return None, None, {**dbg, "error": "no_crossing"}
        thr_fd = float(threshold_factor) * float(fd_std)
        mask = first_deriv > thr_fd
        dbg["accel_method"] = "1stDeriv_Global"

        if not mask.any():
            return None, None, {**dbg, "error": "no_crossing"}

    onset_pos = int(mask.idxmax())
    onset_t = float(df_rep.loc[onset_pos, "time_s"])
    return onset_t, onset_pos, dbg


# -------------------------------------------------------------------------
# Helper: PEAK-backwards accel onset (2nd derivative searched back from peak)
# -------------------------------------------------------------------------
def detect_twitch_onset_second_derivative_peakback(
    df_rep: pd.DataFrame,
    baseline_raw: float,
    *,
    window_size: int = ONSET_2ND_DERIV_WINDOW,
    threshold_factor: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,
    max_onset_lag_s: float = DEFAULT_MAX_ONSET_LAG_S,
    min_pre_peak_gap_s: float = DEFAULT_MIN_PRE_PEAK_GAP_S,
    hold_n: int = 2,  # sustained samples above threshold
    require_positive_slope: bool = True,
) -> Tuple[Optional[float], Optional[int], Dict[str, Any]]:
    """
    Fallback onset detector using derivatives of baseline-corrected torque, constrained to a
    physiologic pre-peak window.

    Strategy:
      1) Compute smoothed corrected torque, then 1st and 2nd derivatives.
      2) Estimate derivative noise from an early prefix of the window (baseline-like region).
      3) Define a pre-peak search window: [t_peak - max_onset_lag_s, t_peak - min_pre_peak_gap_s]
      4) Prefer 2nd-derivative (acceleration) thresholding in that window:
           onset = first sustained (>= hold_n) samples where accel > thr
           optionally also require 1st-derivative > 0 (rising limb)
      5) If accel never crosses threshold, fall back to 1st-derivative thresholding with same factor.

    Returns
    -------
    onset_t : float | None
        Onset time (s) within df_rep window.
    onset_pos : int | None
        Row index position within df_rep (0-based after reset_index in caller).
    dbg : dict
        Debug info including thresholds, window bounds, method chosen, and errors if any.
    """
    dbg: Dict[str, Any] = {
        "accel_threshold": np.nan,
        "accel_noise_std": np.nan,
        "accel_method": "2ndDeriv_PeakBack",
        "t_peak": np.nan,
        "t_start": np.nan,
        "t_end": np.nan,
        "hold_n": int(hold_n),
        "require_positive_slope": bool(require_positive_slope),
    }

    if df_rep is None or df_rep.empty:
        return None, None, {**dbg, "error": "empty_window"}
    if "Torque (Nm)" not in df_rep.columns or "time_s" not in df_rep.columns:
        return None, None, {**dbg, "error": "missing_columns"}

    wsize = int(max(window_size, 3))
    if len(df_rep) < max(wsize * 2, 6):
        return None, None, {**dbg, "error": "too_short"}

    # Peak based on corrected torque (raw - baseline)
    corrected = (df_rep["Torque (Nm)"] - float(baseline_raw)).to_numpy(dtype=float)
    if not np.isfinite(corrected).any():
        return None, None, {**dbg, "error": "all_nan_corrected"}

    peak_pos = int(np.nanargmax(corrected))
    t_peak = float(df_rep.loc[peak_pos, "time_s"])
    dbg["t_peak"] = t_peak

    # Derivatives (smoothed corrected torque)
    _, first_deriv, second_deriv = _build_derivatives(df_rep, baseline_raw, window_size=wsize)

    # Noise estimate from early prefix
    baseline_region_size = min(int(len(df_rep) * 0.2), 50)
    baseline_region_size = max(baseline_region_size, 10)

    noise_std = _noise_std_from_prefix(second_deriv, baseline_region_size)
    dbg["accel_noise_std"] = float(noise_std) if np.isfinite(noise_std) else noise_std
    if not np.isfinite(noise_std) or noise_std <= 0:
        return None, None, {**dbg, "error": "bad_noise_std"}

    thr_acc = float(threshold_factor) * float(noise_std)
    dbg["accel_threshold"] = thr_acc

    # Pre-peak search window bounds
    t_start = float(t_peak) - float(max_onset_lag_s)
    t_end = float(t_peak) - float(min_pre_peak_gap_s)
    dbg["t_start"] = t_start
    dbg["t_end"] = t_end
    if t_end <= t_start:
        return None, None, {**dbg, "error": "bad_window"}

    # Indices inside window
    t = df_rep["time_s"].to_numpy(dtype=float)
    win_idx = np.where((t >= t_start) & (t <= t_end))[0]
    if win_idx.size < 3:
        return None, None, {**dbg, "error": "window_too_small"}

    # Helper: first sustained run in a boolean vector
    def _first_sustained_true(mask: np.ndarray, n: int) -> Optional[int]:
        n = int(max(n, 1))
        run = 0
        for j, ok in enumerate(mask):
            run = run + 1 if ok else 0
            if run >= n:
                return int(j - n + 1)
        return None

    hold_n = int(max(hold_n, 1))

    # --- Try 2nd-derivative thresholding in window ---
    accel = second_deriv.to_numpy(dtype=float)
    fd = first_deriv.to_numpy(dtype=float)

    above = accel[win_idx] > thr_acc
    if require_positive_slope:
        above = above & (fd[win_idx] > 0)

    onset_local = _first_sustained_true(above, hold_n)

    # --- If accel fails, fall back to 1st-derivative thresholding ---
    if onset_local is None:
        fd_std = _noise_std_from_prefix(first_deriv, baseline_region_size)
        if not np.isfinite(fd_std) or fd_std <= 0:
            return None, None, {**dbg, "error": "no_crossing"}

        thr_fd = float(threshold_factor) * float(fd_std)
        dbg["accel_method"] = "1stDeriv_PeakBack"
        dbg["accel_threshold"] = thr_fd

        above_fd = fd[win_idx] > thr_fd
        if require_positive_slope:
            above_fd = above_fd & (fd[win_idx] > 0)  # redundant but explicit

        onset_local = _first_sustained_true(above_fd, hold_n)
        if onset_local is None:
            return None, None, {**dbg, "error": "no_crossing"}

    onset_pos = int(win_idx[onset_local])
    onset_t = float(df_rep.loc[onset_pos, "time_s"])
    return onset_t, onset_pos, dbg


# -------------------------------------------------------------------------
# Half-relax time + physio-capped baseline reset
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

    cap_s = float(reset_window_mult) * float(half_relax_s) if (np.isfinite(half_relax_s) and half_relax_s > 0) else float(max_cap_s)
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
    hold_n = max(int(np.ceil(float(hold_duration_s) / dt_med)), 1) if (np.isfinite(dt_med) and dt_med > 0) else 1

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

    # NOTE: torque_threshold_nm kept for backward compatibility with older wrappers,
    # but onset selection is now ACCELERATION-based, not torque-threshold based.
    torque_threshold_nm: float = 2.0,  # unused (kept to avoid breaking calls)

    # Peak-back accel onset window
    max_onset_lag_s: float = DEFAULT_MAX_ONSET_LAG_S,
    min_pre_peak_gap_s: float = DEFAULT_MIN_PRE_PEAK_GAP_S,

    # Acceleration onset parameters
    onset_2nd_deriv_window: int = ONSET_2ND_DERIV_WINDOW,
    onset_2nd_deriv_threshold: float = ONSET_2ND_DERIV_THRESHOLD_FACTOR,

    # Baseline tail estimation
    baseline_tail_frac: float = 0.2,
    baseline_tail_min_n: int = 10,

    # Reset parameters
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
      debug: dict with onset/reset indices/times + both-onset info
    """
    dbg: Dict[str, Any] = {"Replicate": rep_id}

    if df_rep is None or df_rep.empty:
        return {}, df_rep, {**dbg, "error": "empty_window"}

    df_rep = df_rep.copy().sort_values("time_s").reset_index(drop=True)

    # Defensive numeric conversion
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
    peak_pos = int(df_rep["Corrected Torque (Nm)"].to_numpy(dtype=float).argmax())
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
    ut_torque = peak_torque_corr - min_torque_corr

    dbg.update(
        t_peak=t_peak,
        peak_pos=peak_pos,
        baseline_raw=baseline_raw,
        baseline_tail_raw=baseline_tail_raw,
        n_baseline=n_baseline,
    )

    # --- ROC series (needed for RTD Peak variants) ---
    df_rep["Rate of Change (Nm/s)"] = df_rep["Corrected Torque (Nm)"].diff() / df_rep["time_s"].diff()

    # ------------------------------------------------------------------
    # Onset candidates (ALWAYS compute stim + fallback)
    # ------------------------------------------------------------------
    stim_onset_t: Optional[float] = None
    stim_onset_pos: Optional[int] = None
    if "Stimulator" in df_rep.columns:
        stim_hits = df_rep[df_rep["Stimulator"] > float(stim_threshold_v)]
        if not stim_hits.empty:
            stim_onset_t = float(stim_hits["time_s"].iloc[0])
            stim_onset_pos = int(stim_hits.index[0])

    # Fallback onset (accel peak-back) -> accel global
    fb_t, fb_pos, fb_dbg = detect_twitch_onset_second_derivative_peakback(
        df_rep,
        baseline_raw,
        window_size=int(onset_2nd_deriv_window),
        threshold_factor=float(onset_2nd_deriv_threshold),
        max_onset_lag_s=float(max_onset_lag_s),
        min_pre_peak_gap_s=float(min_pre_peak_gap_s),
    )

    fb_method = "2ndDeriv_PeakBack"
    if fb_t is None or fb_pos is None:
        fb_t, fb_pos, fb_dbg2 = detect_twitch_onset_second_derivative_global(
            df_rep,
            baseline_raw,
            window_size=int(onset_2nd_deriv_window),
            threshold_factor=float(onset_2nd_deriv_threshold),
        )
        fb_dbg = {**fb_dbg, **{f"global_{k}": v for k, v in fb_dbg2.items()}}
        fb_method = "2ndDeriv_Global" if fb_t is not None else "2ndDeriv_Failed"

    # Primary onset = stim if present else fallback
    if stim_onset_t is not None and stim_onset_pos is not None:
        onset_t, onset_pos, onset_method = float(stim_onset_t), int(stim_onset_pos), "Stimulator"
    elif fb_t is not None and fb_pos is not None:
        onset_t, onset_pos, onset_method = float(fb_t), int(fb_pos), str(fb_method)
    else:
        return {}, df_rep, {**dbg, **fb_dbg, "error": "no_onset"}

    dbg.update(
        onset_t=onset_t,
        onset_pos=onset_pos,
        onset_method=onset_method,
        stim_onset_t=stim_onset_t,
        stim_onset_pos=stim_onset_pos,
        fallback_onset_t=fb_t,
        fallback_onset_pos=fb_pos,
        fallback_onset_method=fb_method,
        **{f"fallback_{k}": v for k, v in fb_dbg.items()},
    )

    # ------------------------------------------------------------------
    # Full RTD helper (from any onset)
    # ------------------------------------------------------------------
    def _rtd_full_from_onset(o_t: Optional[float], o_pos: Optional[int]) -> Tuple[float, float, float]:
        """
        Returns:
          onset_torque_corr, rtd_full, rtd_peak_full
        """
        if o_t is None or o_pos is None:
            return float("nan"), float("nan"), float("nan")
        dt = float(t_peak - float(o_t))
        if dt <= float(min_time_interval_s):
            return float("nan"), float("nan"), float("nan")

        onset_corr = float(df_rep.loc[int(o_pos), "Corrected Torque (Nm)"])
        rtd_full_val = (peak_torque_corr - onset_corr) / dt

        roc_seg = df_rep.loc[(df_rep["time_s"] >= float(o_t)) & (df_rep["time_s"] <= t_peak), "Rate of Change (Nm/s)"]
        rtd_peak_full_val = float(roc_seg.max()) if (not roc_seg.empty and roc_seg.notna().any()) else float("nan")
        return float(onset_corr), float(rtd_full_val), float(rtd_peak_full_val)

    onset_torque_primary, rtd_full, rtd_peak_full = _rtd_full_from_onset(onset_t, onset_pos)
    onset_torque_stim, rtd_full_stim, rtd_peak_full_stim = _rtd_full_from_onset(stim_onset_t, stim_onset_pos)
    onset_torque_fb, rtd_full_fb, rtd_peak_full_fb = _rtd_full_from_onset(fb_t, fb_pos)

    onset_delta_ms = (
        (float(stim_onset_t) - float(fb_t)) * 1000.0
        if (stim_onset_t is not None and fb_t is not None and np.isfinite(stim_onset_t) and np.isfinite(fb_t))
        else float("nan")
    )

    # ------------------------------------------------------------------
    # Peak-anchored RTD 10/20/80/90 (unchanged)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Reset / relaxation (physio capped)
    # ------------------------------------------------------------------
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
        if (reset_reached and relax_dt > float(min_time_interval_s) and drop_corr > 0)
        else float("nan")
    )

    rtr_roc = df_rep.loc[(df_rep["time_s"] >= t_peak) & (df_rep["time_s"] <= t_reset), "Rate of Change (Nm/s)"]
    rtr_peak_full = (
        float(abs(rtr_roc.min()))
        if (reset_reached and not rtr_roc.empty and rtr_roc.notna().any())
        else float("nan")
    )

    after_peak = df_rep[df_rep["time_s"] >= t_peak]
    half_relax_target_corr = baseline_tail_corr + 0.5 * (peak_torque_corr - baseline_tail_corr)
    half_df = after_peak[after_peak["Corrected Torque (Nm)"] <= half_relax_target_corr]
    t_half = float(half_df["time_s"].iloc[0]) if not half_df.empty else float("nan")
    relax_half_ms = (t_half - t_peak) * 1000.0 if np.isfinite(t_half) else float("nan")

    dbg.update(t_half=t_half)

    # ------------------------------------------------------------------
    # Metrics payload (matches FT_UT outputs / NMA_UT plotting expectations)
    # ------------------------------------------------------------------
    metrics: Dict[str, Any] = {
        "Replicate": rep_id,

        # Baseline/peak/amplitude
        "Baseline Torque (Nm)": baseline_raw,
        "Baseline Tail (Nm)": baseline_tail_raw,
        "Peak Torque (Nm)": peak_torque_corr,
        "Peak Torque RAW (Nm)": peak_torque_raw,
        "UT Torque (Nm)": ut_torque,

        # Primary onset (used for RTD Full, etc.)
        "Onset_Method": onset_method,
        "Onset_Time_s": float(onset_t),
        "Onset torque (Nm)": onset_torque_primary,

        # Full RTD (primary)
        "RTD Full (Nm/s)": rtd_full,
        "RTD Peak Full (Nm/s)": rtd_peak_full,

        # Dual-onset audit fields
        "Onset_Time_Stim_s": float(stim_onset_t) if (stim_onset_t is not None and np.isfinite(stim_onset_t)) else np.nan,
        "Onset_Time_Fallback_s": float(fb_t) if (fb_t is not None and np.isfinite(fb_t)) else np.nan,
        "Onset_Method_Fallback": fb_method if (fb_t is not None) else np.nan,
        "Onset_Delta_Stim_minus_Fallback_ms": onset_delta_ms,

        "Onset torque Stim (Nm)": onset_torque_stim,
        "RTD Full Stim (Nm/s)": rtd_full_stim,
        "RTD Peak Full Stim (Nm/s)": rtd_peak_full_stim,

        "Onset torque Fallback (Nm)": onset_torque_fb,
        "RTD Full Fallback (Nm/s)": rtd_full_fb,
        "RTD Peak Full Fallback (Nm/s)": rtd_peak_full_fb,

        # Peak time (for plotting)
        "Peak_Time_s": float(t_peak),

        # Peak-anchored RTD metrics
        "RTD 10-90 (Nm/s)": rtd_10_90,
        "RTD 20-80 (Nm/s)": rtd_20_80,
        "RTD Peak (10-90%) (Nm/s)": rtd_peak_10_90,
        "RTD Peak (20-80%) (Nm/s)": rtd_peak_20_80,

        # Reset / relaxation
        "Reset_Reached": reset_reached,
        "Reset_Stage": reset_stage,
        "Reset_Cap_s": float(reset["cap_s"]) if np.isfinite(reset.get("cap_s", np.nan)) else np.nan,
        "HalfRelax_s": float(reset["half_relax_s"]) if np.isfinite(reset.get("half_relax_s", np.nan)) else np.nan,
        "Reset_Tol_Nm": float(reset["tol_nm"]) if np.isfinite(reset.get("tol_nm", np.nan)) else np.nan,
        "Reset_Time_s": float(t_reset),

        "RTR Full (Nm/s)": rtr_full,
        "RTR Peak Full (Nm/s)": rtr_peak_full,

        "Relaxation 1/2 time (ms)": relax_half_ms,
        "Half relaxation (Nm)": half_relax_target_corr,
        "HalfRelax_Time_s": float(t_half) if np.isfinite(t_half) else np.nan,
    }

    return metrics, df_rep, dbg
