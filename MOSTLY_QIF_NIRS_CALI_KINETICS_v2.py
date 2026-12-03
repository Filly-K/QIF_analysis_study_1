"""
MOSTLY_QIF_NIRS_CALI_KINETICS_v3.py
===================================

Kinetics of NIRS signals during ischaemic calibration.

This module combines logic from:
- MOSTLY_QIF_NIRS_CALIBRATION (min/max & windows)
- KINETICS-style mono-exponential fits (tau)
- MVIC-style sigmoidal fits (k)

Concept
-------
We assume you already ran the ischaemic calibration suite:

    import MOSTLY_QIF_NIRS_CALIBRATION as nirs_cali
    nirs_cal_out = nirs_cali.run_ischaemic_calibration_suite(...)

which returns, among other things:

    nirs_cal_out["df_fyer_prepared_calibrated"]
    nirs_cal_out["minmax_prepared"]
    nirs_cal_out["df_fyer_hampel_calibrated"]
    nirs_cal_out["minmax_hampel"]
    nirs_cal_out["df_fyer_smoothed_calibrated"]
    nirs_cal_out["minmax_smoothed"]

You ALSO have THb-calibrated dataframes **with ratios**:

    df_fyer_prepared_calibrated_thb
    df_fyer_hampel_calibrated_thb
    df_fyer_smoothed_calibrated_thb

These are passed into run_cali_kinetics_suite so we can fit
HHb_over_THb and O2Hb_over_THb as well.

Workflow
--------
For each source (PREPARED / HAMPEL / SMOOTHED) and each signal:

    signals_default = (
        "SmO2",
        "O2Hb",
        "HHb",
        "THb",
        "HHb_over_THb",
        "O2Hb_over_THb",
    )

1) Determine calibration window [w0, w1] from df_minmax
   (we use 'window_start_s' and 'window_end_s' from any row – it is
    common to all signals in the cali suite).

2) Restrict to t ∈ [w0, w1]; then, within t ≥ occlusion_onset_s, find:
   - For "descending-then-ascending" signals:
        SmO2, O2Hb, THb, O2Hb_over_THb
        * min point = occlusion extremum
        * max point = reperfusion extremum

   - For "ascending-then-descending" signals:
        HHb, HHb_over_THb
        * max point = occlusion extremum
        * min point = reperfusion extremum

3) Define segments:
   - Occlusion segment  : [occlusion_onset_s, first extremum]
   - Reperfusion segment: [first extremum, second extremum]

4) Fit:
   - descending segments with 4-param logistic_decay → k
   - ascending segments with monoexp_rise → tau

5) Plot QC per (source, signal):
   - full calibration window
   - vertical dashed lines at:
        occlusion_onset_s, extremum1, extremum2
   - shaded occlusion & reperfusion
   - min/max marked with triangles
   - fitted curves overlaid (if success)
   - legend shows k or tau + R²

6) Return a nested dict:

    {
      "prepared": {
          "df_kinetics": DataFrame,
          "qc_plots": {signal: path or None}
      },
      "hampel": {...},
      "smoothed": {...},
    }

Each df_kinetics has one row per segment & signal:

    ["source", "signal", "segment", "direction",
     "t_start_s", "t_end_s", "duration_s", "n_points",
     "y_start", "y_end", "y_min", "y_max",
     "model", "A", "tau", "C", "bottom", "top", "x0", "k", "r2"]

Author: Filip & AI, v3
"""

from __future__ import annotations

import os
from typing import Dict, Any, Sequence, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------
def _detect_time_column(df: pd.DataFrame) -> str:
    """
    Prefer 'time_I', then 'time_s', then first column starting with 'time'.
    """
    for c in ("time_I", "time_s"):
        if c in df.columns:
            return c
    for c in df.columns:
        if str(c).lower().startswith("time"):
            return c
    raise ValueError("No suitable time column found in dataframe.")


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------
def logistic_decay(t: np.ndarray, bottom: float, top: float, x0: float, k: float) -> np.ndarray:
    """
    4-parameter logistic decay:

        y(t) = bottom + (top - bottom) / (1 + exp((t - x0) / k))

    For k > 0 and top > bottom, this often describes a DECREASING curve
    when going from left to right if we're in the falling part of the curve.
    """
    z = (t - x0) / k
    z = np.clip(z, -50, 50)  # avoid overflow
    return bottom + (top - bottom) / (1.0 + np.exp(z))


def monoexp_rise(t_rel: np.ndarray, A: float, tau: float, C: float) -> np.ndarray:
    """
    Classic mono-exponential approach-to-asymptote for an ASCENDING signal:

        y(t_rel) = C + A * (1 - exp(-t_rel / tau))

    where t_rel = t - t_start (segment-local time).
    """
    return C + A * (1.0 - np.exp(-t_rel / tau))


# ---------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------
def _fit_logistic_segment(t: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """
    Fit logistic_decay to segment t, y.
    Returns dict with bottom/top/x0/k/r2 and success flag.
    """
    out = {
        "model": "logistic_decay",
        "bottom": np.nan,
        "top": np.nan,
        "x0": np.nan,
        "k": np.nan,
        "r2": np.nan,
        "success": False,
        "reason": "",
    }

    if len(t) < 5:
        out["reason"] = "not_enough_points"
        return out

    y = np.asarray(y, float)
    t = np.asarray(t, float)

    bottom0 = float(np.min(y))
    top0 = float(np.max(y))
    x0_0 = float(np.median(t))
    dt = float(t.max() - t.min()) if len(t) > 1 else 1.0
    k0 = dt / 4.0 if dt > 0 else 1.0

    p0 = [bottom0, top0, x0_0, k0]

    # loose bounds
    width = abs(top0 - bottom0) if not np.isnan(top0 - bottom0) else 1.0
    lower_bounds = [
        bottom0 - 2 * width,  # bottom
        bottom0,              # top >= bottom
        t.min() - dt,         # x0
        1e-3,                 # k > 0
    ]
    upper_bounds = [
        top0 + 2 * width,
        top0 + 2 * width,
        t.max() + dt,
        dt * 10.0 if dt > 0 else 10.0,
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
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        out.update(
            bottom=bottom,
            top=top,
            x0=x0,
            k=k,
            r2=r2,
            success=True,
        )
    except Exception as e:
        out["reason"] = f"logistic_fit_error: {e}"

    return out


def _fit_monoexp_segment(t: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """
    Fit monoexp_rise to segment t, y.

    We shift to t_rel = t - t[0] before fitting.
    Returns dict with A/tau/C/r2 and success flag.
    """
    out = {
        "model": "monoexp_rise",
        "A": np.nan,
        "tau": np.nan,
        "C": np.nan,
        "r2": np.nan,
        "success": False,
        "reason": "",
    }

    if len(t) < 5:
        out["reason"] = "not_enough_points"
        return out

    t = np.asarray(t, float)
    y = np.asarray(y, float)

    t_rel = t - t[0]
    if np.allclose(t_rel, t_rel[0]):
        out["reason"] = "no_time_variation"
        return out

    A0 = float(y[-1] - y[0])
    C0 = float(y[0])
    tau0 = float(t_rel.max() / 2.0) if t_rel.max() > 0 else 1.0

    p0 = [A0, tau0, C0]
    lower_bounds = [-np.inf, 1e-3, -np.inf]
    upper_bounds = [np.inf, np.inf, np.inf]

    try:
        popt, _ = curve_fit(
            monoexp_rise,
            t_rel,
            y,
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
            maxfev=10000,
        )
        A, tau, C = [float(v) for v in popt]
        y_fit = monoexp_rise(t_rel, A, tau, C)
        ss_res = float(np.sum((y - y_fit) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        out.update(A=A, tau=tau, C=C, r2=r2, success=True)
    except Exception as e:
        out["reason"] = f"monoexp_fit_error: {e}"

    return out


# ---------------------------------------------------------------------
# Main per-signal analysis
# ---------------------------------------------------------------------
def _analyse_signal_cali_kinetics(
    df: pd.DataFrame,
    signal: str,
    time_column: str,
    occlusion_onset_s: float,
    window_start_s: float,
    window_end_s: float,
    min_points_segment: int = 10,
) -> Dict[str, Any]:
    """
    Analyse kinetics for a single signal during calibration.

    Returns a dict:
        {
          "signal": signal,
          "segments": {
             "occlusion": {... fit info ...},
             "reperfusion": {... fit info ...},
          },
          "extrema": {
             "min_time": ..., "min_value": ...,
             "max_time": ..., "max_value": ...,
          }
        }
    or {} if not enough data.
    """

    if signal not in df.columns:
        return {}

    df = df.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column, signal])

    # Restrict to calibration window
    df = df[(df[time_column] >= window_start_s) & (df[time_column] <= window_end_s)]
    if df.empty:
        return {}

    t = df[time_column].values
    y = df[signal].values

    # Only look for extrema AFTER occlusion onset
    mask_occ_search = (t >= occlusion_onset_s)
    df_occ = df[mask_occ_search]
    if df_occ.empty:
        return {}

    t_occ = df_occ[time_column].values
    y_occ = df_occ[signal].values

    # Min & max within [onset, window_end]
    try:
        idx_min = int(np.nanargmin(y_occ))
        idx_max = int(np.nanargmax(y_occ))
    except ValueError:
        return {}

    t_min = float(t_occ[idx_min])
    y_min = float(y_occ[idx_min])
    t_max = float(t_occ[idx_max])
    y_max = float(y_occ[idx_max])

    if not np.isfinite(t_min) or not np.isfinite(t_max):
        return {}

    # Signal classes:
    descending_then_ascending = {"SmO2", "O2Hb", "THb", "O2Hb_over_THb"}
    ascending_then_descending = {"HHb", "HHb_over_THb"}

    segments: Dict[str, Any] = {}

    # Determine which extremum defines the end of occlusion
    if signal in descending_then_ascending:
        # SmO2 / O2Hb / THb / O2Hb_over_THb: drop -> min (occlusion), then recover -> max
        occ_start = occlusion_onset_s
        occ_end = t_min
        rep_start = t_min
        rep_end = t_max
        occ_direction = "down"
        rep_direction = "up"
    elif signal in ascending_then_descending:
        # HHb / HHb_over_THb: rises to max (occlusion), then drop after release
        occ_start = occlusion_onset_s
        occ_end = t_max
        rep_start = t_max
        rep_end = t_min
        occ_direction = "up"
        rep_direction = "down"
    else:
        # Fallback: just treat like descending_then_ascending
        occ_start = occlusion_onset_s
        occ_end = t_min
        rep_start = t_min
        rep_end = t_max
        occ_direction = "down"
        rep_direction = "up"

    # Ensure the segment boundaries are ordered
    # (for the ascending-then-descending case, rep_end might be > rep_start already)
    if occ_end <= occ_start:
        # No occlusion segment
        occ_segment = None
    else:
        occ_segment = (occ_start, occ_end)

    # For reperfusion, we want increasing time from start to end
    if rep_start >= rep_end:
        # swap if inverted
        rep_start, rep_end = rep_end, rep_start

    if rep_end <= rep_start:
        rep_segment = None
    else:
        rep_segment = (rep_start, rep_end)

    # Helper to extract segment data
    def _extract_segment(seg: Optional[Tuple[float, float]]) -> Tuple[np.ndarray, np.ndarray]:
        if seg is None:
            return np.array([]), np.array([])
        s0, s1 = seg
        dseg = df[(df[time_column] >= s0) & (df[time_column] <= s1)]
        dseg = dseg.dropna(subset=[signal])
        return dseg[time_column].values.astype(float), dseg[signal].values.astype(float)

    # --- Occlusion fit ---
    occ_fit = {}
    if occ_segment is not None:
        t_occ_seg, y_occ_seg = _extract_segment(occ_segment)
        if len(t_occ_seg) >= min_points_segment:
            if occ_direction == "down":
                # logistic decay
                fd = _fit_logistic_segment(t_occ_seg, y_occ_seg)
                fd.update(
                    segment="occlusion",
                    direction="down",
                    t_start_s=float(occ_segment[0]),
                    t_end_s=float(occ_segment[1]),
                    duration_s=float(occ_segment[1] - occ_segment[0]),
                    n_points=int(len(t_occ_seg)),
                    y_start=float(y_occ_seg[0]),
                    y_end=float(y_occ_seg[-1]),
                )
                occ_fit = fd
            else:
                # mono-exponential rise
                fd = _fit_monoexp_segment(t_occ_seg, y_occ_seg)
                fd.update(
                    segment="occlusion",
                    direction="up",
                    t_start_s=float(occ_segment[0]),
                    t_end_s=float(occ_segment[1]),
                    duration_s=float(occ_segment[1] - occ_segment[0]),
                    n_points=int(len(t_occ_seg)),
                    y_start=float(y_occ_seg[0]),
                    y_end=float(y_occ_seg[-1]),
                    bottom=np.nan,
                    top=np.nan,
                    x0=np.nan,
                    k=np.nan,
                )
                occ_fit = fd

    # --- Reperfusion fit ---
    rep_fit = {}
    if rep_segment is not None:
        t_rep_seg, y_rep_seg = _extract_segment(rep_segment)
        if len(t_rep_seg) >= min_points_segment:
            if rep_direction == "up":
                fd = _fit_monoexp_segment(t_rep_seg, y_rep_seg)
                fd.update(
                    segment="reperfusion",
                    direction="up",
                    t_start_s=float(rep_segment[0]),
                    t_end_s=float(rep_segment[1]),
                    duration_s=float(rep_segment[1] - rep_segment[0]),
                    n_points=int(len(t_rep_seg)),
                    y_start=float(y_rep_seg[0]),
                    y_end=float(y_rep_seg[-1]),
                    bottom=np.nan,
                    top=np.nan,
                    x0=np.nan,
                    k=np.nan,
                )
                rep_fit = fd
            else:
                fd = _fit_logistic_segment(t_rep_seg, y_rep_seg)
                fd.update(
                    segment="reperfusion",
                    direction="down",
                    t_start_s=float(rep_segment[0]),
                    t_end_s=float(rep_segment[1]),
                    duration_s=float(rep_segment[1] - rep_segment[0]),
                    n_points=int(len(t_rep_seg)),
                    y_start=float(y_rep_seg[0]),
                    y_end=float(y_rep_seg[-1]),
                )
                rep_fit = fd

    segments["occlusion"] = occ_fit
    segments["reperfusion"] = rep_fit

    return {
        "signal": signal,
        "segments": segments,
        "extrema": {
            "min_time": t_min,
            "min_value": y_min,
            "max_time": t_max,
            "max_value": y_max,
        },
        "window": {
            "start_s": window_start_s,
            "end_s": window_end_s,
        },
        "occlusion_onset_s": occlusion_onset_s,
    }


# ---------------------------------------------------------------------
# Plotting QC per source+signal
# ---------------------------------------------------------------------
def _plot_cali_kinetics_qc(
    df: pd.DataFrame,
    time_column: str,
    signal: str,
    analysis: Dict[str, Any],
    dataset_label: str,
    source_color: str,
    results_path: Optional[str] = None,
    save_plots: bool = True,
    show_plots: bool = True,
) -> Optional[str]:
    """
    QC plot for a single source+signal:
    - full calibration window
    - occlusion/reperfusion shading
    - min/max triangles
    - fitted curves with k/tau in legend
    """

    if not analysis or "segments" not in analysis:
        return None

    segments = analysis["segments"]
    extrema = analysis["extrema"]
    w = analysis["window"]
    onset = analysis["occlusion_onset_s"]

    w0 = float(w["start_s"])
    w1 = float(w["end_s"])

    df = df.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column, signal])
    df = df[(df[time_column] >= w0) & (df[time_column] <= w1)]
    if df.empty:
        return None

    t = df[time_column].values.astype(float)
    y = df[signal].values.astype(float)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Base signal trace
    ax.plot(t, y, color="black", linewidth=1.2, label=f"{signal} data")

    # Extrema
    t_min = extrema["min_time"]
    y_min = extrema["min_value"]
    t_max = extrema["max_time"]
    y_max = extrema["max_value"]

    # Shading colours (fixed, independent of source)
    occ_color = (0.8, 0.2, 0.2, 0.15)   # reddish transparent
    rep_color = (0.2, 0.6, 0.2, 0.15)   # greenish transparent

    # Vertical lines & shading:
    # Occlusion onset
    ax.axvline(onset, color="red", linestyle="--", linewidth=1.0, label="Occlusion onset")

    # first & second extrema as general window boundaries
    # (we don't know which is first chronologically without checking)
    t_e1 = min(t_min, t_max)
    t_e2 = max(t_min, t_max)

    ax.axvline(t_e1, color="orange", linestyle="--", linewidth=1.0, label="First extremum")
    ax.axvline(t_e2, color="green", linestyle="--", linewidth=1.0, label="Second extremum")

    # Shaded occlusion and reperfusion windows
    ax.axvspan(onset, t_e1, color=occ_color, label="Occlusion segment")
    ax.axvspan(t_e1, t_e2, color=rep_color, label="Reperfusion segment")

    # Mark min/max with triangles
    ax.scatter(t_min, y_min, marker="v", color="red", s=70, zorder=5, label="Min point")
    ax.scatter(t_max, y_max, marker="^", color="green", s=70, zorder=5, label="Max point")

    # Overlay fits
    for seg_name, seg_fit in segments.items():
        if not seg_fit or not seg_fit.get("success", False):
            continue

        t0 = seg_fit["t_start_s"]
        t1 = seg_fit["t_end_s"]

        t_line = np.linspace(t0, t1, 200)

        model = seg_fit.get("model", "")
        label_extra = ""
        if model == "logistic_decay":
            bottom = seg_fit.get("bottom", np.nan)
            top = seg_fit.get("top", np.nan)
            x0 = seg_fit.get("x0", np.nan)
            k = seg_fit.get("k", np.nan)
            y_line = logistic_decay(t_line, bottom, top, x0, k)
            label_extra = f"{seg_name} logistic (k={k:.3f}, R²={seg_fit.get('r2', np.nan):.3f})"
        elif model == "monoexp_rise":
            # reconstruct using t_rel
            A = seg_fit.get("A", np.nan)
            tau = seg_fit.get("tau", np.nan)
            C = seg_fit.get("C", np.nan)
            t_rel = t_line - t0
            y_line = monoexp_rise(t_rel, A, tau, C)
            label_extra = f"{seg_name} monoexp (τ={tau:.3f}s, R²={seg_fit.get('r2', np.nan):.3f})"
        else:
            continue

        ax.plot(
            t_line,
            y_line,
            color=source_color,
            linewidth=2.0,
            linestyle="--",
            label=label_extra,
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(signal)
    ax.set_title(f"NIRS calibration kinetics — {dataset_label} — {signal}")
    ax.grid(alpha=0.3)

    # Deduplicate legend labels
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    new_handles = []
    new_labels = []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = True
            new_handles.append(h)
            new_labels.append(l)

    ax.legend(new_handles, new_labels, loc="upper right", frameon=True)
    fig.tight_layout()

    save_path = None
    if results_path and save_plots:
        os.makedirs(results_path, exist_ok=True)
        safe_sig = signal.replace("/", "_over_").replace(" ", "_")
        fname = f"NIRS_cali_kinetics_{dataset_label}_{safe_sig}.png"
        save_path = os.path.join(results_path, fname)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return save_path


# ---------------------------------------------------------------------
# Per-source wrapper (prepared / hampel / smoothed)
# ---------------------------------------------------------------------
def run_cali_kinetics_single(
    df_calibrated: pd.DataFrame,
    df_minmax: pd.DataFrame,
    occlusion_onset_s: float,
    time_column: str | None = None,
    signals: Sequence[str] = (
        "SmO2",
        "O2Hb",
        "HHb",
        "THb",
        "HHb_over_THb",
        "O2Hb_over_THb",
    ),
    results_path: str | None = None,
    dataset_label: str = "PREPARED",
    source_color: str = "sienna",
    save_plots: bool = True,
    show_plots: bool = True,
    min_points_segment: int = 10,
) -> Dict[str, Any] | None:
    """
    Analyse calibration kinetics for *one* source (prepared/hampel/smoothed).

    - df_calibrated: NIRS dataframe (with time column and all signals)
    - df_minmax: per-signal min/max summary from calibration suite
                 (we only use window_start_s/window_end_s to get [w0, w1])
    """

    if df_calibrated is None or df_minmax is None or df_minmax.empty:
        print(f"⚠️ run_cali_kinetics_single: missing data for {dataset_label}.")
        return None

    df_minmax = df_minmax.copy()
    if "window_start_s" not in df_minmax.columns or "window_end_s" not in df_minmax.columns:
        raise KeyError(
            "df_minmax must contain 'window_start_s' and 'window_end_s'. "
            "Please check MOSTLY_QIF_NIRS_CALIBRATION output."
        )

    # Use first row's window as calibration window (common to all signals)
    w0 = float(df_minmax["window_start_s"].iloc[0])
    w1 = float(df_minmax["window_end_s"].iloc[0])

    df_calibrated = df_calibrated.copy()
    if time_column is None:
        time_column = _detect_time_column(df_calibrated)

    # Ensure sorted by time
    df_calibrated[time_column] = pd.to_numeric(df_calibrated[time_column], errors="coerce")
    df_calibrated = df_calibrated.dropna(subset=[time_column])
    df_calibrated = df_calibrated.sort_values(time_column).reset_index(drop=True)

    rows = []
    qc_plots: Dict[str, Optional[str]] = {}

    for sig in signals:
        if sig not in df_calibrated.columns:
            print(f"  ⚠️ {dataset_label}: signal '{sig}' not in dataframe, skipping.")
            continue

        analysis = _analyse_signal_cali_kinetics(
            df=df_calibrated,
            signal=sig,
            time_column=time_column,
            occlusion_onset_s=occlusion_onset_s,
            window_start_s=w0,
            window_end_s=w1,
            min_points_segment=min_points_segment,
        )
        if not analysis:
            print(f"  ⚠️ {dataset_label}: could not analyse '{sig}' (no valid segments).")
            continue

        # QC plot for this signal
        qc_path = _plot_cali_kinetics_qc(
            df=df_calibrated,
            time_column=time_column,
            signal=sig,
            analysis=analysis,
            dataset_label=dataset_label,
            source_color=source_color,
            results_path=results_path,
            save_plots=save_plots,
            show_plots=show_plots,
        )
        qc_plots[sig] = qc_path

        # Flatten segments into rows
        for seg_name, seg_fit in analysis["segments"].items():
            if not seg_fit:
                continue

            seg_row = {
                "source": dataset_label,
                "signal": sig,
                "segment": seg_name,
                "direction": seg_fit.get("direction", ""),
                "t_start_s": seg_fit.get("t_start_s", np.nan),
                "t_end_s": seg_fit.get("t_end_s", np.nan),
                "duration_s": seg_fit.get("duration_s", np.nan),
                "n_points": seg_fit.get("n_points", np.nan),
                "y_start": seg_fit.get("y_start", np.nan),
                "y_end": seg_fit.get("y_end", np.nan),
                "y_min": analysis["extrema"]["min_value"],
                "y_max": analysis["extrema"]["max_value"],
                "model": seg_fit.get("model", ""),
                "A": seg_fit.get("A", np.nan),
                "tau": seg_fit.get("tau", np.nan),
                "C": seg_fit.get("C", np.nan),
                "bottom": seg_fit.get("bottom", np.nan),
                "top": seg_fit.get("top", np.nan),
                "x0": seg_fit.get("x0", np.nan),
                "k": seg_fit.get("k", np.nan),
                "r2": seg_fit.get("r2", np.nan),
            }
            rows.append(seg_row)

    if not rows:
        print(f"⚠️ run_cali_kinetics_single: no valid segments fitted for {dataset_label}.")
        return None

    df_kinetics = pd.DataFrame(rows)

    if results_path:
        os.makedirs(results_path, exist_ok=True)
        csv_path = os.path.join(results_path, f"NIRS_cali_kinetics_{dataset_label}.csv")
        df_kinetics.to_csv(csv_path, index=False)
        print(f"✓ Saved {dataset_label} cali kinetics to: {csv_path}")

    return {
        "df_kinetics": df_kinetics,
        "qc_plots": qc_plots,
        "window": (w0, w1),
        "occlusion_onset_s": float(occlusion_onset_s),
        "time_column": time_column,
    }


# ---------------------------------------------------------------------
# High-level suite: prepared + hampel + smoothed
# ---------------------------------------------------------------------
def run_cali_kinetics_suite(
    nirs_cali_out: dict,
    occlusion_onset_s: float,
    df_prepared_thb: pd.DataFrame | None = None,
    df_hampel_thb: pd.DataFrame | None = None,
    df_smoothed_thb: pd.DataFrame | None = None,
    results_nirs: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
    min_points_segment: int = 10,
) -> Dict[str, Any]:
    """
    Top-level convenience wrapper.

    Parameters
    ----------
    nirs_cali_out : dict
        Output from MOSTLY_QIF_NIRS_CALIBRATION.run_ischaemic_calibration_suite(...).
        Must contain:
            - "df_fyer_prepared_calibrated"
            - "minmax_prepared"
            - "df_fyer_hampel_calibrated"
            - "minmax_hampel"
            - "df_fyer_smoothed_calibrated"
            - "minmax_smoothed"
    occlusion_onset_s : float
        Time (s) where you consider the occlusion to begin (manual).
    df_prepared_thb, df_hampel_thb, df_smoothed_thb : DataFrame, optional
        OPTIONAL replacements that contain *_over_THb columns. If provided,
        these override the 'df_fyer_*_calibrated' from nirs_cali_out for the
        kinetics analysis (but we still use minmax_* from nirs_cali_out).
    results_nirs : str, optional
        Base results folder; we will create subfolders:
            NIRS_cali_kinetics_prepared/
            NIRS_cali_kinetics_hampel/
            NIRS_cali_kinetics_smoothed/
    """

    if nirs_cali_out is None:
        raise ValueError("run_cali_kinetics_suite: nirs_cali_out is None.")

    out: Dict[str, Any] = {}

    # 1) PREPARED
    try:
        df_cal_prepared = (
            df_prepared_thb
            if df_prepared_thb is not None
            else nirs_cali_out["df_fyer_prepared_calibrated"]
        )
        mm_prepared = nirs_cali_out["minmax_prepared"]
        sub_path = (
            os.path.join(results_nirs, "NIRS_cali_kinetics_prepared")
            if results_nirs else None
        )
        res_prepared = run_cali_kinetics_single(
            df_calibrated=df_cal_prepared,
            df_minmax=mm_prepared,
            occlusion_onset_s=occlusion_onset_s,
            time_column=None,
            results_path=sub_path,
            dataset_label="PREPARED",
            source_color="sienna",
            save_plots=save_plots,
            show_plots=show_plots,
            min_points_segment=min_points_segment,
        )
        if res_prepared is not None:
            out["prepared"] = res_prepared
    except KeyError as e:
        print(f"⚠️ PREPARED: missing key in nirs_cali_out: {e}")

    # 2) HAMPEL
    try:
        df_cal_hampel = (
            df_hampel_thb
            if df_hampel_thb is not None
            else nirs_cali_out.get("df_fyer_hampel_calibrated", None)
        )
        mm_hampel = nirs_cali_out.get("minmax_hampel", None)
        if df_cal_hampel is not None and mm_hampel is not None:
            sub_path = (
                os.path.join(results_nirs, "NIRS_cali_kinetics_hampel")
                if results_nirs else None
            )
            res_hampel = run_cali_kinetics_single(
                df_calibrated=df_cal_hampel,
                df_minmax=mm_hampel,
                occlusion_onset_s=occlusion_onset_s,
                time_column=None,
                results_path=sub_path,
                dataset_label="HAMPEL",
                source_color="royalblue",
                save_plots=save_plots,
                show_plots=show_plots,
                min_points_segment=min_points_segment,
            )
            if res_hampel is not None:
                out["hampel"] = res_hampel
    except KeyError as e:
        print(f"⚠️ HAMPEL: missing key in nirs_cali_out: {e}")

    # 3) SMOOTHED
    try:
        df_cal_smoothed = (
            df_smoothed_thb
            if df_smoothed_thb is not None
            else nirs_cali_out.get("df_fyer_smoothed_calibrated", None)
        )
        mm_smoothed = nirs_cali_out.get("minmax_smoothed", None)
        if df_cal_smoothed is not None and mm_smoothed is not None:
            sub_path = (
                os.path.join(results_nirs, "NIRS_cali_kinetics_smoothed")
                if results_nirs else None
            )
            res_smoothed = run_cali_kinetics_single(
                df_calibrated=df_cal_smoothed,
                df_minmax=mm_smoothed,
                occlusion_onset_s=occlusion_onset_s,
                time_column=None,
                results_path=sub_path,
                dataset_label="SMOOTHED",
                source_color="seagreen",
                save_plots=save_plots,
                show_plots=show_plots,
                min_points_segment=min_points_segment,
            )
            if res_smoothed is not None:
                out["smoothed"] = res_smoothed
    except KeyError as e:
        print(f"⚠️ SMOOTHED: missing key in nirs_cali_out: {e}")

    if not out:
        print("⚠️ run_cali_kinetics_suite: no sources produced valid kinetics output.")

    return out


# ---------------------------------------------------------------------
# Main guard
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print(
        "MOSTLY_QIF_NIRS_CALI_KINETICS_v3 is intended to be imported "
        "and run from your master notebook."
    )
