"""
MOSTLY_QIF_NIRS_CALI_KINETICS.py
================================

Kinetics of NIRS responses DURING the ischaemic calibration window.

Combines utilities from:
- MOSTLY_QIF_NIRS_CALIBRATION
- MOSTLY_QIF_NIRS_KINETICS
- MOSTLY_QIF_NIRS_MVIC

Goals
-----
For each NIRS signal (per calibrated dataframe):

1) Use the ischaemic calibration window defined in df_minmax:
   - window_start_s
   - window_end_s
   - min_used
   - max_used

2) Within that window, find:
   - t_min, y_min  (time/value of global minimum)
   - t_max, y_max  (time/value of global maximum)

3) Define two phases (per signal):

   Signals that FALL during occlusion:
       SmO2, O2Hb, THb, O2Hb_over_THb
         occlusion:   [max(occlusion_onset_s, window_start_s), t_min]
         reperfusion: [t_min, t_max]

   Signals that RISE during occlusion:
       HHb, HHb_over_THb
         occlusion:   [max(occlusion_onset_s, window_start_s), t_max]
         reperfusion: [t_max, t_min]

4) Fits per signal × phase:
   - Logistic (4-parameter) for ALL signals/phases → rate param = k
   - Mono-exponential (A, tau, C) for ASCENDING segments (if signal in
     monoexp_signals) → rate param = tau_s_monoexp

Outputs
-------
- df_kinetics: one row per signal × phase ("occlusion" / "reperfusion")
  Columns (key ones):
    signal, phase, t_start, t_end, segment_duration_s, segment_direction,
    t_min, y_min, t_max, y_max,
    success_logistic, bottom, top, x0, k, r2_logistic,
    success_monoexp, baseline_monoexp, A_monoexp, tau_s_monoexp, C_monoexp

- saved_plots: one QC plot per signal × dataset:
  full calibration window with min & max marked and occlusion/reperfusion
  segments shaded; fits overlaid.

Public entry points
-------------------
- run_cali_kinetics_single(...)
- run_cali_kinetics_suite(...)

Author: Filip & AI
"""

from __future__ import annotations

import os
from typing import Dict, Any, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------
# Helpers: time-column detection
# ---------------------------------------------------------------------
def _detect_time_column(df: pd.DataFrame) -> str:
    """
    Prefer 'time_I', then 'time_s', then first column starting with 'time'.

    Matches your NIRS convention:
        - df_fyer_prepared_calibrated_thb  -> 'time_s'
        - df_fyer_hampel_calibrated_thb   -> 'time_I'
        - df_fyer_smoothed_calibrated_thb -> 'time_I'
    """
    for c in ["time_I", "time_s"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if str(c).lower().startswith("time"):
            return c
    raise ValueError("No suitable time column found in dataframe.")


# ---------------------------------------------------------------------
# Models: logistic & mono-exponential
# ---------------------------------------------------------------------
def logistic_decay(t: np.ndarray, bottom: float, top: float, x0: float, k: float) -> np.ndarray:
    """
    4-parameter logistic:

        y(t) = bottom + (top - bottom) / (1 + exp((t - x0) / k))

    With k > 0 and top > bottom this often describes a decaying
    or sigmoidal response (but is flexible enough to capture rises too).
    """
    z = (t - x0) / k
    z = np.clip(z, -50, 50)
    return bottom + (top - bottom) / (1.0 + np.exp(z))


def monoexponential_model(t: np.ndarray, A: float, tau: float, C: float) -> np.ndarray:
    """
    Standard 3-parameter mono-exponential:

        y(t) = A * (1 - exp(-t / tau)) + C
    """
    return A * (1.0 - np.exp(-t / tau)) + C


# ---------------------------------------------------------------------
# Core helpers: min/max + segments
# ---------------------------------------------------------------------
def _find_minmax_times_for_signal(
    df: pd.DataFrame,
    time_column: str,
    signal: str,
    window_start_s: float,
    window_end_s: float,
) -> Dict[str, float]:
    """
    Within [window_start_s, window_end_s], find argmin/argmax for `signal`.
    Returns dict with t_min, y_min, t_max, y_max.
    """
    df = df.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column, signal])

    win = df[(df[time_column] >= window_start_s) & (df[time_column] <= window_end_s)]
    if win.empty:
        return {
            "success": False,
            "reason": "empty_window",
            "t_min": np.nan,
            "y_min": np.nan,
            "t_max": np.nan,
            "y_max": np.nan,
        }

    idx_min = win[signal].idxmin()
    idx_max = win[signal].idxmax()

    t_min = float(df.loc[idx_min, time_column])
    y_min = float(df.loc[idx_min, signal])
    t_max = float(df.loc[idx_max, time_column])
    y_max = float(df.loc[idx_max, signal])

    return {
        "success": True,
        "reason": "",
        "t_min": t_min,
        "y_min": y_min,
        "t_max": t_max,
        "y_max": y_max,
    }


def _build_segments_for_signal(
    signal: str,
    occlusion_onset_s: float,
    t_min: float,
    t_max: float,
    window_start_s: float,
    window_end_s: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Define occlusion & reperfusion segments per signal using physiological
    expectations:

    Signals that FALL during occlusion:
        SmO2, O2Hb, THb, O2Hb_over_THb
          occlusion:   [max(occlusion_onset_s, window_start_s), t_min]
          reperfusion: [t_min, t_max]

    Signals that RISE during occlusion:
        HHb, HHb_over_THb
          occlusion:   [max(occlusion_onset_s, window_start_s), t_max]
          reperfusion: [t_max, t_min]

    Both segments are further clamped to [window_start_s, window_end_s].
    """
    ascending_in_occlusion = {"HHb", "HHb_over_THb"}
    descending_in_occlusion = {"SmO2", "O2Hb", "THb", "O2Hb_over_THb"}

    # Default: treat unknowns like descending SmO2-type signals
    if signal in ascending_in_occlusion:
        occ_ext = t_max
        rep_ext = t_min
    else:
        occ_ext = t_min
        rep_ext = t_max

    # Clamp onset to window
    occ_start = max(occlusion_onset_s, window_start_s)
    occ_end = min(occ_ext, window_end_s)

    # Ensure occlusion window is not inverted
    if occ_end < occ_start:
        occ_end = occ_start

    rep_start = max(occ_end, window_start_s)
    rep_end = min(rep_ext, window_end_s)

    if rep_end < rep_start:
        rep_end = rep_start

    return (occ_start, occ_end), (rep_start, rep_end)


# ---------------------------------------------------------------------
# Fitting helpers: logistic & mono-exponential on a segment
# ---------------------------------------------------------------------
def _fit_logistic_segment(
    df_seg: pd.DataFrame,
    time_column: str,
    signal: str,
    min_points: int = 15,
) -> Dict[str, Any]:
    """
    Fit 4-parameter logistic model to a time-limited segment.
    Returns dict with bottom, top, x0, k, r2, success flag.
    """
    df_seg = df_seg.dropna(subset=[time_column, signal]).copy()
    n_pts = len(df_seg)
    if n_pts < min_points:
        return {
            "success": False,
            "reason": "not_enough_points",
            "n_points": n_pts,
            "bottom": np.nan,
            "top": np.nan,
            "x0": np.nan,
            "k": np.nan,
            "r2": np.nan,
        }

    t0 = float(df_seg[time_column].min())
    df_seg["t_rel"] = df_seg[time_column] - t0

    t = df_seg["t_rel"].values
    y = df_seg[signal].values

    bottom0 = float(y.min())
    top0 = float(y.max())
    x0_0 = float(np.median(t))
    dt = float(t.max() - t.min())
    k0 = dt / 4.0 if dt > 0 else 1.0

    p0 = [bottom0, top0, x0_0, k0]

    lower_bounds = [
        bottom0 - abs(top0 - bottom0) * 2.0,  # bottom
        bottom0,                               # top >= bottom
        t.min() - dt,                          # x0
        1e-3,                                  # k > 0
    ]
    upper_bounds = [
        top0 + abs(top0 - bottom0) * 2.0,      # bottom upper-ish
        top0 + abs(top0 - bottom0) * 2.0,      # top
        t.max() + dt,                          # x0
        dt * 10.0 if dt > 0 else 10.0,         # k
    ]

    try:
        popt, _ = curve_fit(
            logistic_decay,
            t,
            y,
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
            maxfev=10000,
        )
        bottom, top, x0, k = [float(v) for v in popt]
        y_fit = logistic_decay(t, bottom, top, x0, k)

        ss_res = float(np.sum((y - y_fit) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        return {
            "success": True,
            "reason": "",
            "n_points": n_pts,
            "bottom": bottom,
            "top": top,
            "x0": x0,
            "k": k,
            "r2": r2,
        }
    except Exception as e:
        return {
            "success": False,
            "reason": f"logistic_fit_error: {e}",
            "n_points": n_pts,
            "bottom": np.nan,
            "top": np.nan,
            "x0": np.nan,
            "k": np.nan,
            "r2": np.nan,
        }


def _fit_monoexp_segment(
    df_seg: pd.DataFrame,
    time_column: str,
    signal: str,
    min_points: int = 15,
) -> Dict[str, Any]:
    """
    Fit mono-exponential (A, tau, C) to a time-limited segment.

    Baseline is defined as the MIN within the segment, and we fit the
    baseline-shifted signal.
    """
    df_seg = df_seg.dropna(subset=[time_column, signal]).copy()
    n_pts = len(df_seg)
    if n_pts < min_points:
        return {
            "success": False,
            "reason": "not_enough_points",
            "baseline": np.nan,
            "A": np.nan,
            "tau_s": np.nan,
            "C": np.nan,
        }

    t0 = float(df_seg[time_column].min())
    df_seg["time_reindexed"] = df_seg[time_column] - t0

    baseline = float(df_seg[signal].min())
    adj = df_seg[signal] - baseline

    A0 = float(adj.max())
    if A0 <= 0:
        A0 = 1.0

    initial_guess = [A0, 30.0, 0.0]
    bounds = (0, [np.inf, np.inf, np.inf])

    try:
        params, _ = curve_fit(
            monoexponential_model,
            df_seg["time_reindexed"].values,
            adj.values,
            p0=initial_guess,
            bounds=bounds,
            maxfev=10000,
        )
        A_fit, tau_fit, C_fit = [float(p) for p in params]

        return {
            "success": True,
            "reason": "",
            "baseline": baseline,
            "A": A_fit,
            "tau_s": tau_fit,
            "C": C_fit,
        }
    except Exception as e:
        return {
            "success": False,
            "reason": f"monoexp_fit_error: {e}",
            "baseline": np.nan,
            "A": np.nan,
            "tau_s": np.nan,
            "C": np.nan,
        }


# ---------------------------------------------------------------------
# Plot helper: full calibration window + shaded segments
# ---------------------------------------------------------------------
def _plot_cali_window_debug(
    df: pd.DataFrame,
    time_column: str,
    signal: str,
    window_start_s: float,
    window_end_s: float,
    t_min: float,
    y_min: float,
    t_max: float,
    y_max: float,
    occ_seg: Tuple[float, float],
    rep_seg: Tuple[float, float],
    log_occ: Dict[str, Any],
    log_rep: Dict[str, Any],
    mono_occ: Dict[str, Any] | None,
    dataset_label: str,
    source_color: str,
    results_path: str | None,
    save_plots: bool,
    show_plots: bool,
) -> str | None:
    """
    QC plot: full calibration window for one signal, with:
      - min/max points
      - occlusion & reperfusion shaded
      - logistic & monoexp fits overlaid where applicable.
    """
    df = df.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column, signal])

    win = df[(df[time_column] >= window_start_s) & (df[time_column] <= window_end_s)].copy()
    if win.empty:
        return None

    # Reindex time relative to window start for nicer x-axis
    win["t_rel"] = win[time_column] - window_start_s
    t = win["t_rel"].values
    y = win[signal].values

    plt.figure(figsize=(9, 4))
    plt.plot(t, y, color=source_color, label=f"{signal} ({dataset_label})", alpha=0.7)

    # Shade occlusion & reperfusion segments
    occ_start, occ_end = occ_seg
    rep_start, rep_end = rep_seg

    plt.axvspan(
        occ_start - window_start_s,
        occ_end - window_start_s,
        color="grey",
        alpha=0.15,
        label="Occlusion window",
    )
    plt.axvspan(
        rep_start - window_start_s,
        rep_end - window_start_s,
        color="gold",
        alpha=0.12,
        label="Reperfusion window",
    )

    # Mark min / max
    plt.scatter(
        [t_min - window_start_s],
        [y_min],
        color="black",
        marker="v",
        s=50,
        zorder=5,
        label="Min",
    )
    plt.scatter(
        [t_max - window_start_s],
        [y_max],
        color="black",
        marker="^",
        s=50,
        zorder=5,
        label="Max",
    )

    # Logistic fits (occlusion + reperfusion)
    # Rebuild per-phase t-range
    def _plot_log_fit(seg, log_res, label_suffix):
        if not log_res or not log_res.get("success", False):
            return
        seg_start, seg_end = seg
        m = (win[time_column] >= seg_start) & (win[time_column] <= seg_end)
        if not np.any(m):
            return
        t_seg = win.loc[m, "t_rel"].values
        y_fit = logistic_decay(
            t_seg,
            log_res["bottom"],
            log_res["top"],
            log_res["x0"],
            log_res["k"],
        )
        plt.plot(
            t_seg,
            y_fit,
            linestyle="--",
            linewidth=2,
            label=f"logistic {label_suffix} (k={log_res['k']:.2f})",
        )

    _plot_log_fit(occ_seg, log_occ, "occ")
    _plot_log_fit(rep_seg, log_rep, "rep")

    # Monoexp (occ only)
    if mono_occ is not None and mono_occ.get("success", False):
        seg_start, seg_end = occ_seg
        m = (win[time_column] >= seg_start) & (win[time_column] <= seg_end)
        if np.any(m):
            t_seg = win.loc[m, "t_rel"].values
            y_seg = win.loc[m, signal].values
            baseline = mono_occ["baseline"]
            y_fit = monoexponential_model(
                t_seg - t_seg.min(),
                mono_occ["A"],
                mono_occ["tau_s"],
                mono_occ["C"],
            )
            plt.plot(
                t_seg,
                baseline + y_fit,
                linewidth=2,
                color="black",
                alpha=0.8,
                label=f"monoexp occ (τ={mono_occ['tau_s']:.1f}s)",
            )

    plt.xlabel("Time within calibration window (s)")
    plt.ylabel(signal)
    plt.title(f"Calibration kinetics — {signal} — {dataset_label}")
    plt.grid(alpha=0.3)
    plt.legend(frameon=True, loc="best")
    plt.tight_layout()

    saved = None
    if save_plots and results_path:
        os.makedirs(results_path, exist_ok=True)
        safe_label = str(dataset_label).replace(" ", "_")
        safe_sig = signal.replace("/", "_over_").replace(" ", "_")
        fname = f"NIRS_cali_kinetics_{safe_label}_{safe_sig}.png"
        saved = os.path.join(results_path, fname)
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close()

    return saved


# ---------------------------------------------------------------------
# PUBLIC: single calibrated dataset
# ---------------------------------------------------------------------
def run_cali_kinetics_single(
    df_calibrated: pd.DataFrame,
    df_minmax: pd.DataFrame,
    occlusion_onset_s: float,
    time_column: str | None = None,
    logistic_signals: Sequence[str] = (
        "SmO2", "O2Hb", "THb", "O2Hb_over_THb", "HHb", "HHb_over_THb"
    ),
    monoexp_signals: Sequence[str] = (
        "HHb", "HHb_over_THb", "SmO2", "O2Hb", "O2Hb_over_THb", "THb"
    ),
    results_path: str | None = None,
    dataset_label: str = "NIRS_calibrated",
    source_color: str = "black",
    save_plots: bool = True,
    show_plots: bool = True,
    min_points_segment: int = 15,
) -> Dict[str, Any]:
    """
    Run calibration-window kinetics on a SINGLE calibrated NIRS dataframe.

    df_minmax is the per-signal summary from ischaemic_calibration(...).

    'source_color' is used for plotting (e.g. sienna / blue / green).
    """
    if df_calibrated is None or df_calibrated.empty:
        raise ValueError("run_cali_kinetics_single: df_calibrated is empty.")

    if df_minmax is None or df_minmax.empty:
        raise ValueError("run_cali_kinetics_single: df_minmax is empty.")

    df = df_calibrated.copy()

    if time_column is None:
        time_column = _detect_time_column(df)

    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column]).sort_values(time_column).reset_index(drop=True)

    if "signal" not in df_minmax.columns or "window_start_s" not in df_minmax.columns:
        raise ValueError(
            "run_cali_kinetics_single: df_minmax must have at least "
            "['signal','window_start_s','window_end_s'] columns."
        )

    signals_available = [s for s in logistic_signals if s in df.columns]
    if not signals_available:
        raise ValueError(
            "run_cali_kinetics_single: none of logistic_signals present in df_calibrated.\n"
            f"Available: {df.columns.tolist()}"
        )

    # Map for _over_THb → base signal for window boundaries
    over_thb_parent = {
        "HHb_over_THb": "HHb",
        "O2Hb_over_THb": "O2Hb",
    }

    rows = []
    saved_plots: Dict[str, str | None] = {}

    for sig in signals_available:
        # ---- get calibration window for this signal ----
        mm = df_minmax[df_minmax["signal"] == sig]

        # If not directly available (e.g. *_over_THb), borrow parent window
        if mm.empty and sig in over_thb_parent:
            parent_sig = over_thb_parent[sig]
            mm = df_minmax[df_minmax["signal"] == parent_sig]

        if mm.empty:
            # no calibration window info for this signal
            for phase in ["occlusion", "reperfusion"]:
                rows.append(
                    {
                        "signal": sig,
                        "phase": phase,
                        "t_start": np.nan,
                        "t_end": np.nan,
                        "segment_duration_s": np.nan,
                        "segment_direction": "",
                        "t_min": np.nan,
                        "y_min": np.nan,
                        "t_max": np.nan,
                        "y_max": np.nan,
                        "success_logistic": False,
                        "reason_logistic": "no_minmax_for_signal",
                        "bottom": np.nan,
                        "top": np.nan,
                        "x0": np.nan,
                        "k": np.nan,
                        "r2_logistic": np.nan,
                        "success_monoexp": False,
                        "reason_monoexp": "no_minmax_for_signal",
                        "baseline_monoexp": np.nan,
                        "A_monoexp": np.nan,
                        "tau_s_monoexp": np.nan,
                        "C_monoexp": np.nan,
                    }
                )
            continue

        window_start_s = float(mm["window_start_s"].iloc[0])
        window_end_s = float(mm["window_end_s"].iloc[0])

        # 1) min/max times for THIS signal (inside window)
        mm_times = _find_minmax_times_for_signal(df, time_column, sig, window_start_s, window_end_s)
        if not mm_times.get("success", False):
            reason = mm_times.get("reason", "unknown")
            for phase in ["occlusion", "reperfusion"]:
                rows.append(
                    {
                        "signal": sig,
                        "phase": phase,
                        "t_start": np.nan,
                        "t_end": np.nan,
                        "segment_duration_s": np.nan,
                        "segment_direction": "",
                        "t_min": np.nan,
                        "y_min": np.nan,
                        "t_max": np.nan,
                        "y_max": np.nan,
                        "success_logistic": False,
                        "reason_logistic": reason,
                        "bottom": np.nan,
                        "top": np.nan,
                        "x0": np.nan,
                        "k": np.nan,
                        "r2_logistic": np.nan,
                        "success_monoexp": False,
                        "reason_monoexp": reason,
                        "baseline_monoexp": np.nan,
                        "A_monoexp": np.nan,
                        "tau_s_monoexp": np.nan,
                        "C_monoexp": np.nan,
                    }
                )
            continue

        t_min = mm_times["t_min"]
        y_min = mm_times["y_min"]
        t_max = mm_times["t_max"]
        y_max = mm_times["y_max"]

        # 2) define occlusion & reperfusion segments per signal
        occ_seg, rep_seg = _build_segments_for_signal(
            signal=sig,
            occlusion_onset_s=occlusion_onset_s,
            t_min=t_min,
            t_max=t_max,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
        )
        occ_start, occ_end = occ_seg
        rep_start, rep_end = rep_seg

        # 3) create subsets
        df_occ = df[(df[time_column] >= occ_start) & (df[time_column] <= occ_end)].copy()
        df_rep = df[(df[time_column] >= rep_start) & (df[time_column] <= rep_end)].copy()

        # determine segment directions (ascending/descending)
        def _segment_direction(dseg: pd.DataFrame) -> str:
            # use the loop variable `sig` from the outer scope
            dseg = dseg.dropna(subset=[sig])
            if len(dseg) < 2:
                return ""
            y0 = float(dseg[sig].iloc[0])
            y1 = float(dseg[sig].iloc[-1])
            if y1 > y0:
                return "ascending"
            elif y1 < y0:
                return "descending"
            else:
                return "flat"


        dir_occ = _segment_direction(df_occ)
        dir_rep = _segment_direction(df_rep)

        # 4) fits: occlusion
        log_occ = _fit_logistic_segment(df_occ, time_column, sig, min_points=min_points_segment)

        mono_occ = None
        if (dir_occ == "ascending") and (sig in monoexp_signals):
            mono_occ = _fit_monoexp_segment(df_occ, time_column, sig, min_points=min_points_segment)

        rows.append(
            {
                "signal": sig,
                "phase": "occlusion",
                "t_start": occ_start,
                "t_end": occ_end,
                "segment_duration_s": occ_end - occ_start,
                "segment_direction": dir_occ,
                "t_min": t_min,
                "y_min": y_min,
                "t_max": t_max,
                "y_max": y_max,
                "success_logistic": log_occ["success"],
                "reason_logistic": log_occ["reason"],
                "bottom": log_occ["bottom"],
                "top": log_occ["top"],
                "x0": log_occ["x0"],
                "k": log_occ["k"],
                "r2_logistic": log_occ["r2"],
                "success_monoexp": bool(mono_occ and mono_occ["success"]),
                "reason_monoexp": mono_occ["reason"] if mono_occ is not None else "",
                "baseline_monoexp": mono_occ["baseline"] if mono_occ is not None else np.nan,
                "A_monoexp": mono_occ["A"] if mono_occ is not None else np.nan,
                "tau_s_monoexp": mono_occ["tau_s"] if mono_occ is not None else np.nan,
                "C_monoexp": mono_occ["C"] if mono_occ is not None else np.nan,
            }
        )

        # 5) fits: reperfusion (logistic always, monoexp only if ascending & in monoexp_signals)
        log_rep = _fit_logistic_segment(df_rep, time_column, sig, min_points=min_points_segment)

        mono_rep = None
        if (dir_rep == "ascending") and (sig in monoexp_signals):
            mono_rep = _fit_monoexp_segment(df_rep, time_column, sig, min_points=min_points_segment)

        rows.append(
            {
                "signal": sig,
                "phase": "reperfusion",
                "t_start": rep_start,
                "t_end": rep_end,
                "segment_duration_s": rep_end - rep_start,
                "segment_direction": dir_rep,
                "t_min": t_min,
                "y_min": y_min,
                "t_max": t_max,
                "y_max": y_max,
                "success_logistic": log_rep["success"],
                "reason_logistic": log_rep["reason"],
                "bottom": log_rep["bottom"],
                "top": log_rep["top"],
                "x0": log_rep["x0"],
                "k": log_rep["k"],
                "r2_logistic": log_rep["r2"],
                "success_monoexp": bool(mono_rep and mono_rep["success"]),
                "reason_monoexp": mono_rep["reason"] if mono_rep is not None else "",
                "baseline_monoexp": mono_rep["baseline"] if mono_rep is not None else np.nan,
                "A_monoexp": mono_rep["A"] if mono_rep is not None else np.nan,
                "tau_s_monoexp": mono_rep["tau_s"] if mono_rep is not None else np.nan,
                "C_monoexp": mono_rep["C"] if mono_rep is not None else np.nan,
            }
        )

        # 6) QC plot: full calibration window with shading & fits
        saved_path = _plot_cali_window_debug(
            df=df,
            time_column=time_column,
            signal=sig,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
            t_min=t_min,
            y_min=y_min,
            t_max=t_max,
            y_max=y_max,
            occ_seg=occ_seg,
            rep_seg=rep_seg,
            log_occ=log_occ,
            log_rep=log_rep,
            mono_occ=mono_occ,
            dataset_label=dataset_label,
            source_color=source_color,
            results_path=results_path,
            save_plots=save_plots,
            show_plots=show_plots,
        )
        saved_plots[f"{sig}"] = saved_path

    df_kinetics = pd.DataFrame(rows)

    out = {
        "params": {
            "time_column": time_column,
            "occlusion_onset_s": occlusion_onset_s,
            "logistic_signals": list(logistic_signals),
            "monoexp_signals": list(monoexp_signals),
            "min_points_segment": min_points_segment,
            "dataset_label": dataset_label,
        },
        "df_kinetics": df_kinetics,
        "saved_plots": saved_plots,
    }

    return out


# ---------------------------------------------------------------------
# PUBLIC: suite wrapper (prepared / hampel / smoothed THb dfs)
# ---------------------------------------------------------------------
def run_cali_kinetics_suite(
    nirs_cali_out: Dict[str, Any],
    occlusion_onset_s: float,
    # THb-based calibrated dfs (with *_over_THb columns)
    df_prepared_thb: pd.DataFrame | None = None,
    df_hampel_thb: pd.DataFrame | None = None,
    df_smoothed_thb: pd.DataFrame | None = None,
    results_nirs: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
    min_points_segment: int = 15,
) -> Dict[str, Any]:
    """
    Convenience wrapper that runs calibration-window kinetics for:
        - prepared/raw THb-calibrated data
        - hampel THb-calibrated data
        - smoothed/uniform THb-calibrated data

    nirs_cali_out is the dict from run_ischaemic_calibration_suite(...),
    which should at least contain the minmax tables:
        - minmax_prepared
        - minmax_hampel
        - minmax_smoothed

    df_prepared_thb / df_hampel_thb / df_smoothed_thb
    are the dataframes that contain the *_over_THb signals.

    Colour mapping:
        prepared/raw   → sienna
        hampel         → royalblue
        smoothed/uniform → forestgreen
    """
    out: Dict[str, Any] = {}
    combined_rows = []

    # Fallback: if THb dfs not explicitly passed, try to find them in nirs_cali_out
    if df_prepared_thb is None:
        df_prepared_thb = nirs_cali_out.get("df_fyer_prepared_calibrated_thb", None)
    if df_hampel_thb is None:
        df_hampel_thb = nirs_cali_out.get("df_fyer_hampel_calibrated_thb", None)
    if df_smoothed_thb is None:
        df_smoothed_thb = nirs_cali_out.get("df_fyer_smoothed_calibrated_thb", None)

    minmax_prepared = nirs_cali_out.get("minmax_prepared", None)
    minmax_hampel = nirs_cali_out.get("minmax_hampel", None)
    minmax_smoothed = nirs_cali_out.get("minmax_smoothed", None)

    def _run_source(
        df_cal: pd.DataFrame | None,
        df_mm: pd.DataFrame | None,
        source_name: str,
        color: str,
    ):
        if df_cal is None or df_mm is None or df_cal.empty or df_mm.empty:
            return

        sub_results_path = None
        if results_nirs:
            sub_results_path = os.path.join(results_nirs, f"NIRS_cali_kinetics_{source_name}")

        res = run_cali_kinetics_single(
            df_calibrated=df_cal,
            df_minmax=df_mm,
            occlusion_onset_s=occlusion_onset_s,
            time_column=None,
            results_path=sub_results_path,
            dataset_label=source_name.upper(),
            source_color=color,
            save_plots=save_plots,
            show_plots=show_plots,
            min_points_segment=min_points_segment,
        )

        df_k = res["df_kinetics"].copy()
        df_k["source"] = source_name
        combined_rows.append(df_k)
        out[source_name] = res

    # prepared/raw
    _run_source(df_prepared_thb, minmax_prepared, source_name="prepared", color="sienna")

    # hampel
    _run_source(df_hampel_thb, minmax_hampel, source_name="hampel", color="royalblue")

    # smoothed/uniform
    _run_source(df_smoothed_thb, minmax_smoothed, source_name="smoothed", color="forestgreen")

    if combined_rows:
        out["combined_df"] = pd.concat(combined_rows, ignore_index=True)
    else:
        out["combined_df"] = pd.DataFrame()

    return out
