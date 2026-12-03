"""
MOSTLY_QIF_NIRS_MVIC.py
=======================

NIRS responses during MVICs (NMA + QIF) using a SINGLE comments dataframe.

This module:

- Uses df_qif_comments to detect:
    * NMA MVICs:  NMA_1_MVIC_start / NMA_1_MVIC_end, NMA_2_MVIC_start, ...
    * QIF MVICs:  MVIC_1_start / MVIC_1_end, MVIC_2_start, ...
- Works on a single NIRS dataframe (e.g. df_fyer_hampel_calibrated_thb)
- Fits, per MVIC window and per signal:
    * Linear trend (slope, intercept, R²)
    * Sigmoidal/logistic decay ONLY for O2Hb and O2Hb_over_THb
- Computes baseline, max, min, delta_from_baseline
- Plots all signals for each MVIC window.

Public entry:
    run_nirs_mvic_analysis(...)

Author: Filip & AI
"""

from __future__ import annotations

import os
import re
from typing import Dict, Any, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.max_open_warning'] = 200
from scipy.optimize import curve_fit
from scipy.stats import linregress


# ---------------------------------------------------------------------
# Helpers: detect time & comment columns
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


def _detect_comment_column(df: pd.DataFrame) -> str:
    """Return name of comment-text column (defaults to 'comments' if present)."""
    if "comments" in df.columns:
        return "comments"
    for c in ["Text", "Comment", "Comments", "text", "comment"]:
        if c in df.columns:
            return c
    raise ValueError("No suitable comment column found in dataframe.")


# ---------------------------------------------------------------------
# Sigmoidal / logistic decay model (Bohr-effect exploration)
# ---------------------------------------------------------------------
def logistic_decay(t: np.ndarray, bottom: float, top: float, x0: float, k: float) -> np.ndarray:
    """
    4-parameter logistic decay:

        y(t) = bottom + (top - bottom) / (1 + exp((t - x0) / k))

    For k > 0 this typically describes a DECREASING curve when top > bottom,
    fitting the idea that O2Hb or O2Hb_over_THb drop during isometric occlusion.
    """
    # Clip argument to avoid overflow in exp
    z = (t - x0) / k
    z = np.clip(z, -50, 50)
    return bottom + (top - bottom) / (1.0 + np.exp(z))



# ---------------------------------------------------------------------
# Extract MVIC windows from a nma_comments dataframe
# ---------------------------------------------------------------------
def extract_nma_mvic_windows_from_dict(
    nma_comments: Dict[str, pd.DataFrame],
) -> Dict[str, Dict[str, float]]:
    """
    Extract NMA MVIC windows from a dict of dataframes:

        nma_comments = {
            "NMA_1": df_NMA1_comments,
            "NMA_2": df_NMA2_comments,
            ...
        }

    Each df is expected to contain rows like:
        NMA_1_MVIC_start / NMA_1_MVIC_end

    Returns
    -------
    windows : dict
        {
          "NMA_1_MVIC": {
              "source": "NMA",
              "t_start": ...,
              "t_end": ...,
              "duration_s": ...
          },
          ...
        }
    """
    windows: Dict[str, Dict[str, float]] = {}

    if not nma_comments:
        return windows

    for nma_label, df_comm in nma_comments.items():
        if df_comm is None or df_comm.empty:
            continue

        # Detect time + comment columns inside each NMA df
        com_col = _detect_comment_column(df_comm)
        t_col = _detect_time_column(df_comm)

        df = df_comm.copy()
        df[t_col] = pd.to_numeric(df[t_col], errors="coerce")
        df = df.dropna(subset=[t_col])

        # Pattern e.g. "NMA_1_MVIC_start" / "NMA_1_MVIC_end"
        pattern = re.compile(rf"^({nma_label})_MVIC_(start|end)$", re.IGNORECASE)

        t_start = None
        t_end = None

        for _, row in df.iterrows():
            txt = str(row[com_col]).strip()
            t = float(row[t_col])

            m = pattern.match(txt)
            if not m:
                continue

            tag = m.group(2).lower()  # start / end
            if tag == "start":
                t_start = t
            elif tag == "end":
                t_end = t

        if t_start is None or t_end is None:
            continue
        if t_end <= t_start:
            continue

        mvic_label = f"{nma_label}_MVIC"   # e.g. "NMA_1_MVIC"
        windows[mvic_label] = {
            "source": "NMA",
            "t_start": t_start,
            "t_end": t_end,
            "duration_s": t_end - t_start,
        }

    return windows


def extract_qif_mvic_windows_from_comments(
    df_qif_comments: pd.DataFrame,
    max_mvics: int = 10,
) -> Dict[str, Dict[str, float]]:
    """
    Search df_qif_comments for QIF MVIC markers:

        "MVIC_1_start", "MVIC_1_end", ..., "MVIC_k_start"/"MVIC_k_end"

    Returns
    -------
    windows : dict
        {
            "MVIC_1": {
                "source": "QIF",
                "t_start": ...,
                "t_end": ...,
                "duration_s": ...
            },
            ...
        }
    """
    windows: Dict[str, Dict[str, float]] = {}

    if df_qif_comments is None or df_qif_comments.empty:
        return windows

    com_col = _detect_comment_column(df_qif_comments)
    t_col = _detect_time_column(df_qif_comments)

    df = df_qif_comments.copy()
    df[t_col] = pd.to_numeric(df[t_col], errors="coerce")
    df = df.dropna(subset=[t_col])

    pattern = re.compile(r"^MVIC_(\d+)_(start|end)$", re.IGNORECASE)

    starts: Dict[int, float] = {}
    ends: Dict[int, float] = {}

    for _, row in df.iterrows():
        txt = str(row[com_col]).strip()
        t = float(row[t_col])

        m = pattern.match(txt)
        if not m:
            continue

        mvic_idx = int(m.group(1))
        if mvic_idx > max_mvics:
            continue

        tag = m.group(2).lower()
        if tag == "start":
            starts[mvic_idx] = t
        elif tag == "end":
            ends[mvic_idx] = t

    for mvic_idx in sorted(starts.keys()):
        if mvic_idx not in ends:
            continue
        t0 = float(starts[mvic_idx])
        t1 = float(ends[mvic_idx])
        if t1 <= t0:
            continue

        label = f"MVIC_{mvic_idx}"
        windows[label] = {
            "source": "QIF",
            "t_start": t0,
            "t_end": t1,
            "duration_s": t1 - t0,
        }

    return windows


def infer_top_mvic_label_from_results(
    results_mvic_dir: str,
    prefer_phase: str = "NMA",
) -> str | None:
    """
    Infer the 'top' baseline MVIC label from MVIC_results.csv in results_mvic_dir,
    based on the largest 'Delta Peak Torque (Nm)'.

    We **prefer** rows where phase/source == 'NMA' to choose a baseline MVIC
    from the NMA block (for combining with QIF MVICs).

    This version does NOT require an explicit mvic_label column – it will
    reconstruct something like 'NMA_1_MVIC' or 'MVIC_1' from whatever
    phase/index columns are available.
    """
    if results_mvic_dir is None:
        return None

    csv_path = os.path.join(results_mvic_dir, "MVIC_results.csv")
    if not os.path.exists(csv_path):
        print(f"⚠️ infer_top_mvic_label_from_results: file not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    if df.empty:
        print("⚠️ infer_top_mvic_label_from_results: MVIC_results.csv is empty.")
        return None

    # ---------- 1) Find torque column ----------
    torque_candidates = [
        "Delta Peak Torque (Nm)",
        "Delta Peak (Nm)",
        "delta_peak_nm",
    ]
    torque_col = None
    for c in torque_candidates:
        if c in df.columns:
            torque_col = c
            break

    if torque_col is None:
        print("⚠️ infer_top_mvic_label_from_results: no torque column found.")
        print(f"Available columns: {df.columns.tolist()}")
        return None

    # ---------- 2) Prefer NMA rows if phase/source is present ----------
    phase_col = None
    for c in ["phase", "Phase", "source", "Source"]:
        if c in df.columns:
            phase_col = c
            break

    subset = df
    if phase_col is not None and prefer_phase is not None:
        sub = df[df[phase_col].astype(str).str.upper() == prefer_phase.upper()]
        if not sub.empty:
            subset = sub

    # ---------- 3) Pick row with largest torque ----------
    idx = subset[torque_col].astype(float).idxmax()
    row = subset.loc[idx]

    # ---------- 4) If an explicit label column exists, just use it ----------
    label_col = None
    for c in ["mvic_label", "MVIC_label", "label", "MVIC", "name"]:
        if c in df.columns:
            label_col = c
            break

    if label_col is not None:
        label = str(row[label_col])
        print(f"✓ Top baseline MVIC inferred from label column: {label}")
        return label

    # ---------- 5) Otherwise, reconstruct a label ----------
    # Try to find some notion of MVIC index / set number
    idx_col = None
    for c in [
        "mvic_idx",
        "MVIC_idx",
        "mvic_number",
        "MVIC_number",
        "set_idx",
        "MVIC_set",
        "MVIC_index",
    ]:
        if c in df.columns:
            idx_col = c
            break

    if idx_col is not None:
        try:
            mvic_idx = int(row[idx_col])
        except Exception:
            mvic_idx = 1
    else:
        mvic_idx = 1  # fallback

    # Build something that matches your comment labels:
    #   NMA_1_MVIC, NMA_2_MVIC, ... or MVIC_1, MVIC_2, ...
    if phase_col is not None:
        phase_val = str(row[phase_col]).upper()

        # If phase already looks like "NMA_1" etc, keep it as base
        if re.match(r"NMA_\d+", phase_val):
            base = phase_val
        elif phase_val.startswith("NMA"):
            base = f"NMA_{mvic_idx}"
        else:
            base = f"MVIC_{mvic_idx}"
    else:
        base = f"MVIC_{mvic_idx}"

    label = f"{base}_MVIC" if base.startswith("NMA_") else base

    print(
        f"✓ Top baseline MVIC reconstructed as: {label} "
        f"(torque={row[torque_col]}, phase={row.get(phase_col, 'NA')}, idx={mvic_idx})"
    )

    return label


# ---------------------------------------------------------------------
# Core analysis for one MVIC window
# ---------------------------------------------------------------------
def _analyse_single_mvic_window(
    df_nirs: pd.DataFrame,
    time_column: str,
    t_start: float,
    t_end: float,
    signals: Sequence[str],
    baseline_window_s: float = 0.5,
    sigmoid_signals: Sequence[str] = ("O2Hb", "O2Hb_over_THb"),
    min_points: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Slice df_nirs between [t_start, t_end], reindex time from 0 (t_rel),
    and compute linear + sigmoidal metrics for selected signals.

    Returns
    -------
    df_metrics : DataFrame
        One row per signal.
    debug_dict : dict
        Placeholder for extra info if you want to expand later.
    """
    df = df_nirs.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column])
    df = df[(df[time_column] >= t_start) & (df[time_column] <= t_end)].copy()

    if df.empty or len(df) < min_points:
        rows = []
        for sig in signals:
            rows.append(
                {
                    "signal": sig,
                    "success_linear": False,
                    "reason_linear": "not_enough_points",
                    "success_sigmoid": False,
                    "reason_sigmoid": "not_enough_points",
                    "n_points": len(df),
                    "baseline": np.nan,
                    "max_value": np.nan,
                    "min_value": np.nan,
                    "delta_from_baseline": np.nan,
                    "slope": np.nan,
                    "intercept": np.nan,
                    "r2_linear": np.nan,
                    "bottom": np.nan,
                    "top": np.nan,
                    "x0": np.nan,
                    "k": np.nan,
                    "r2_sigmoid": np.nan,
                }
            )
        return pd.DataFrame(rows), {}

    # Reindex time from 0
    t0 = float(df[time_column].min())
    df["t_rel"] = df[time_column] - t0

    rows = []

    for sig in signals:
        if sig not in df.columns:
            rows.append(
                {
                    "signal": sig,
                    "success_linear": False,
                    "reason_linear": "signal_not_in_df",
                    "success_sigmoid": False,
                    "reason_sigmoid": "signal_not_in_df",
                    "n_points": 0,
                    "baseline": np.nan,
                    "max_value": np.nan,
                    "min_value": np.nan,
                    "delta_from_baseline": np.nan,
                    "slope": np.nan,
                    "intercept": np.nan,
                    "r2_linear": np.nan,
                    "bottom": np.nan,
                    "top": np.nan,
                    "x0": np.nan,
                    "k": np.nan,
                    "r2_sigmoid": np.nan,
                }
            )
            continue

        sub = df[["t_rel", sig]].dropna()
        n_pts = len(sub)
        if n_pts < min_points:
            rows.append(
                {
                    "signal": sig,
                    "success_linear": False,
                    "reason_linear": "not_enough_points",
                    "success_sigmoid": False,
                    "reason_sigmoid": "not_enough_points",
                    "n_points": n_pts,
                    "baseline": np.nan,
                    "max_value": np.nan,
                    "min_value": np.nan,
                    "delta_from_baseline": np.nan,
                    "slope": np.nan,
                    "intercept": np.nan,
                    "r2_linear": np.nan,
                    "bottom": np.nan,
                    "top": np.nan,
                    "x0": np.nan,
                    "k": np.nan,
                    "r2_sigmoid": np.nan,
                }
            )
            continue

        t = sub["t_rel"].values
        y = sub[sig].values

        # Baseline = mean of first baseline_window_s seconds
        if baseline_window_s > 0:
            mask_base = t <= baseline_window_s
            if not np.any(mask_base):
                mask_base = t == t.min()
            baseline = float(np.mean(y[mask_base]))
        else:
            baseline = float(y.min())

        max_val = float(np.max(y))
        min_val = float(np.min(y))
        delta = max_val - baseline

        # Linear fit
        try:
            slope, intercept = np.polyfit(t, y, 1)
            y_pred = slope * t + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2_lin = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            success_linear = True
            reason_linear = ""
        except Exception as e:
            slope = np.nan
            intercept = np.nan
            r2_lin = np.nan
            success_linear = False
            reason_linear = f"linear_fit_error: {e}"

        # Sigmoidal fit (Bohr effect exploration) for selected signals
        bottom = np.nan
        top = np.nan
        x0 = np.nan
        k = np.nan
        r2_sig = np.nan
        success_sigmoid = False
        reason_sigmoid = ""

        if sig in sigmoid_signals:
            try:
                bottom0 = float(y.min())
                top0 = float(y.max())
                x0_0 = float(np.median(t))
                dt = float(t.max() - t.min())
                k0 = dt / 4.0 if dt > 0 else 1.0

                p0 = [bottom0, top0, x0_0, k0]

                # Loose but sane bounds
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
                ss_res = np.sum((y - y_fit) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r2_sig = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

                success_sigmoid = True
            except Exception as e:
                success_sigmoid = False
                reason_sigmoid = f"sigmoid_fit_error: {e}"

        rows.append(
            {
                "signal": sig,
                "success_linear": success_linear,
                "reason_linear": reason_linear,
                "success_sigmoid": success_sigmoid,
                "reason_sigmoid": reason_sigmoid,
                "n_points": n_pts,
                "baseline": baseline,
                "max_value": max_val,
                "min_value": min_val,
                "delta_from_baseline": delta,
                "slope": float(slope) if success_linear else np.nan,
                "intercept": float(intercept) if success_linear else np.nan,
                "r2_linear": float(r2_lin) if success_linear else np.nan,
                "bottom": bottom,
                "top": top,
                "x0": x0,
                "k": k,
                "r2_sigmoid": r2_sig,
            }
        )

    return pd.DataFrame(rows), {}


# ---------------------------------------------------------------------
# Plot helper (per-MVIC, multi-signal)
# ---------------------------------------------------------------------
def _plot_mvic_signals(
    df_nirs: pd.DataFrame,
    time_column: str,
    t_start: float,
    t_end: float,
    signals: Sequence[str],
    mvic_label: str,
    source_label: str,
    results_path: str | None = None,
    show_plots: bool = True,
    save_plots: bool = True,
) -> str | None:
    """
    Line plot of all available signals within a MVIC window.
    Ratios (HHb_over_THb, O2Hb_over_THb) go on a secondary y-axis.
    """
    df = df_nirs.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column])
    df = df[(df[time_column] >= t_start) & (df[time_column] <= t_end)].copy()

    if df.empty:
        return None

    t0 = float(df[time_column].min())
    df["t_rel"] = df[time_column] - t0

    # Colour map
    color_map = {
        "SmO2": "forestgreen",
        "O2Hb": "indianred",
        "HHb": "skyblue",
        "THb": "dimgray",
        "HHb_over_THb": "darkblue",
        "O2Hb_over_THb": "darkorange",
    }

    ratio_signals = {"HHb_over_THb", "O2Hb_over_THb"}

    primary_signals = [s for s in signals if s in df.columns and s not in ratio_signals]
    secondary_signals = [s for s in signals if s in df.columns and s in ratio_signals]

    fig, ax1 = plt.subplots(figsize=(9, 5))

    # Primary axis
    for sig in primary_signals:
        ax1.plot(df["t_rel"], df[sig], label=sig, color=color_map.get(sig, None))

    ax1.set_xlabel("Time within MVIC (s)")
    ax1.set_ylabel("Primary NIRS signals (SmO2, O2Hb, HHb, THb)")
    ax1.grid(alpha=0.3)

    # Secondary axis for ratios
    if secondary_signals:
        ax2 = ax1.twinx()
        for sig in secondary_signals:
            ax2.plot(
                df["t_rel"],
                df[sig],
                label=sig,
                color=color_map.get(sig, None),
                linestyle="--",
            )
        ax2.set_ylabel("Ratio signals (HHb/THb, O2Hb/THb)")

        # Combined legend (outside plot, right side)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()

        fig.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),   # push legend outside right edge
            borderaxespad=0.5,
            frameon=True,
        )
        plt.tight_layout(rect=(0, 0, 0.82, 1.0))  # leave space for legend

    else:
        ax1.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        )
    
    plt.tight_layout(rect=(0, 0, 0.82, 1.0))


    plt.title(f"NIRS during MVIC — {mvic_label} ({source_label})")
    plt.tight_layout()

    saved = None
    if save_plots and results_path:
        os.makedirs(results_path, exist_ok=True)
        safe_label = mvic_label.replace(" ", "_")
        saved = os.path.join(
            results_path,
            f"NIRS_MVIC_{source_label}_{safe_label}.png",
        )
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return saved


# ---------------------------------------------------------------------
# PUBLIC: run_nirs_mvic_analysis
# ---------------------------------------------------------------------
def run_nirs_mvic_analysis(
    df_nirs: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    nma_comments: dict | None = None,
    time_column: str | None = None,
    signals: Sequence[str] = ("SmO2", "O2Hb", "HHb", "THb", "HHb_over_THb", "O2Hb_over_THb"),
    baseline_window_s: float = 0.5,
    sigmoid_signals: Sequence[str] = ("O2Hb", "O2Hb_over_THb"),
    results_path: str | None = None,
    results_mvic_dir: str | None = None,
    top_mvic_label: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
    verbose: bool = True,
    min_points: int = 10,
    make_param_trend_plots: bool = True,
) -> Dict[str, Any]:
    """
    Main entry point for NIRS MVIC analysis using:
        - df_qif_comments  (for QIF MVICs: MVIC_1_start/end)
        - nma_comments dict (for NMA_x_MVIC_start/end)

    One call does:
        1) Detect NMA + QIF MVIC windows
        2) Compute linear + sigmoid metrics for all signals
        3) Plot multi-signal MVIC windows
        4) (Optional) Plot param vs MVIC set + LR stats, using top_mvic_label
    """

    if df_nirs is None or df_nirs.empty:
        raise ValueError("run_nirs_mvic_analysis: df_nirs is empty.")

    df = df_nirs.copy()
    if time_column is None:
        time_column = _detect_time_column(df)

    # -----------------------------
    # 1) Find NMA windows (from dict)
    # -----------------------------
    if nma_comments:
        # nma_comments: dict like {"NMA_1": df_NMA1_comments, ...}
        nma_windows = extract_nma_mvic_windows_from_dict(nma_comments)
    else:
        # No NMA comments supplied → no NMA MVICs
        nma_windows = {}

    # -----------------------------
    # 2) Find QIF windows (from df_qif_comments)
    # -----------------------------
    qif_windows = extract_qif_mvic_windows_from_comments(df_qif_comments)

    if verbose:
        print(f"Found {len(nma_windows)} NMA MVIC window(s).")
        print(f"Found {len(qif_windows)} QIF MVIC window(s).")

    per_mvic_plots: Dict[str, str | None] = {}

    def _analyse_window_collection(
        windows: Dict[str, Dict[str, float]],
        source_label: str,
    ) -> pd.DataFrame:
        out_rows = []
        for mvic_label, info in sorted(windows.items(), key=lambda x: x[1]["t_start"]):
            t_start = info["t_start"]
            t_end = info["t_end"]

            df_metrics, _ = _analyse_single_mvic_window(
                df_nirs=df,
                time_column=time_column,
                t_start=t_start,
                t_end=t_end,
                signals=signals,
                baseline_window_s=baseline_window_s,
                sigmoid_signals=sigmoid_signals,
                min_points=min_points,
            )

            df_metrics["mvic_label"] = mvic_label
            df_metrics["source"] = source_label
            df_metrics["t_start"] = t_start
            df_metrics["t_end"] = t_end
            df_metrics["duration_s"] = t_end - t_start
            out_rows.append(df_metrics)

            # Multi-signal plot for this MVIC
            plot_path = _plot_mvic_signals(
                df_nirs=df,
                time_column=time_column,
                t_start=t_start,
                t_end=t_end,
                signals=signals,
                mvic_label=mvic_label,
                source_label=source_label,
                results_path=results_path,
                show_plots=show_plots,
                save_plots=save_plots,
            )
            per_mvic_plots[mvic_label] = plot_path

        if out_rows:
            return pd.concat(out_rows, ignore_index=True)
        else:
            return pd.DataFrame(
                columns=[
                    "mvic_label",
                    "source",
                    "signal",
                    "success_linear",
                    "reason_linear",
                    "success_sigmoid",
                    "reason_sigmoid",
                    "n_points",
                    "baseline",
                    "max_value",
                    "min_value",
                    "delta_from_baseline",
                    "slope",
                    "intercept",
                    "r2_linear",
                    "bottom",
                    "top",
                    "x0",
                    "k",
                    "r2_sigmoid",
                    "t_start",
                    "t_end",
                    "duration_s",
                ]
            )

    df_nma = _analyse_window_collection(nma_windows, source_label="NMA")
    df_qif = _analyse_window_collection(qif_windows, source_label="QIF")

    if not df_nma.empty:
        df_nma["phase"] = "NMA"
    if not df_qif.empty:
        df_qif["phase"] = "QIF"

    df_all = pd.concat([df_nma, df_qif], ignore_index=True, sort=False)

    if verbose:
        print("\nNIRS MVIC summary (all windows):")
        print(df_all)

    # -----------------------------
    # 3) Auto-infer top_mvic_label if not provided
    # -----------------------------
    if top_mvic_label is None and results_mvic_dir is not None:
        top_mvic_label = infer_top_mvic_label_from_results(results_mvic_dir)

    # -----------------------------
    # 4) Param-trend plots + LR stats (optional)
    # -----------------------------
    param_trend_results: Dict[tuple, dict] = {}

    if (
        make_param_trend_plots
        and results_path is not None
        and top_mvic_label is not None
        and not df_all.empty
    ):
        # linear: baseline, max_value, min_value, delta_from_baseline, slope, r2_linear
        # sigmoid: top, x0, k, r2_sigmoid
        param_list = [
            "baseline",
            "max_value",
            "min_value",
            "delta_from_baseline",
            "slope",
            "r2_linear",
            "top",
            "x0",
            "k",
            "r2_sigmoid",
        ]

        for sig in signals:
            if sig not in df_all["signal"].unique():
                continue

            for p in param_list:
                if p not in df_all.columns:
                    continue

                stats = _plot_mvic_params_by_signal(
                    df_all=df_all,
                    signal=sig,
                    param=p,
                    top_mvic_label=top_mvic_label,
                    results_path=results_path,
                    save_plots=save_plots,
                    show_plots=show_plots,
                )
                if stats:
                    param_trend_results[(sig, p)] = stats

    return {
        "params": {
            "time_column": time_column,
            "signals": list(signals),
            "baseline_window_s": baseline_window_s,
            "sigmoid_signals": list(sigmoid_signals),
            "results_path": results_path,
            "results_mvic_dir": results_mvic_dir,
            "top_mvic_label": top_mvic_label,
        },
        "windows": {
            "NMA": nma_windows,
            "QIF": qif_windows,
        },
        "results": {
            "NMA": df_nma,
            "QIF": df_qif,
            "all": df_all,
        },
        "plots_per_mvic": per_mvic_plots,
        "param_trends": param_trend_results,
    }


def _plot_mvic_params_by_signal(
    df_all: pd.DataFrame,
    signal: str,
    param: str,
    top_mvic_label: str,
    results_path: str | None = None,
    save_plots: bool = False,
    show_plots: bool = True,
) -> dict:
    """
    INTERNAL: Plot a given parameter (e.g. 'baseline', 'slope', 'top', 'k', etc.)
    vs MVIC set for a single signal, using:

        - Baseline point from the *top* NMA MVIC (top_mvic_label)
        - All QIF MVICs: MVIC_1, MVIC_2, ...

    X-axis:
        Baseline, 1, 2, ...     (labelled "MVIC Set")

    Scatter colour:
        from MVIC NIRS colour map (by signal)

    Regression:
        black line fit across all available points.
        LR stats (slope, r, r², p) saved to CSV in results_path.
    """

    # -----------------------------------------
    # Colour map consistent with _plot_mvic_signals
    # -----------------------------------------
    color_map = {
        "SmO2": "forestgreen",
        "O2Hb": "indianred",
        "HHb": "skyblue",
        "THb": "dimgray",
        "HHb_over_THb": "darkblue",
        "O2Hb_over_THb": "darkorange",
    }
    sig_color = color_map.get(signal, "black")

    if df_all is None or df_all.empty:
        return {}

    df_sig = df_all[df_all["signal"] == signal].copy()
    if df_sig.empty:
        return {}

    # 1) Baseline from top NMA MVIC
    #print(f"\n  🔍 Looking for baseline: signal={signal}, param={param}, top_mvic={top_mvic_label}")
    #print(f"     Available mvic_labels in df_sig: {df_sig['mvic_label'].unique().tolist()}")
    #print(f"     Available phases in df_sig: {df_sig.get('phase', pd.Series()).unique().tolist()}")

    # Try with phase filter first
    base_row = df_sig[
        (df_sig.get("phase") == "NMA") &
        (df_sig["mvic_label"] == top_mvic_label)
    ]

    # If empty, try without phase filter
    if base_row.empty:
        print(f"     ⚠️  No match with phase='NMA', trying without phase filter...")
        base_row = df_sig[df_sig["mvic_label"] == top_mvic_label]

    if base_row.empty:
        print(f"     ❌ SKIP: Can't find mvic_label '{top_mvic_label}' for signal '{signal}'")
        return {}

    if param not in base_row.columns:
        print(f"     ❌ SKIP: param '{param}' not in columns")
        print(f"     Available columns: {base_row.columns.tolist()}")
        return {}

    #print(f"     ✓ Found baseline row, {param} = {float(base_row[param].iloc[0]):.3f}")
    base_val = float(base_row[param].iloc[0])


    # 2) QIF MVICs
    df_qif = df_sig[df_sig.get("phase") == "QIF"].copy()
    if df_qif.empty:
        # Only a baseline point → no LR possible, but still plot single point
        x_vals = np.array([0.0])
        y_vals = np.array([base_val])
    else:
        def _mvic_idx_from_label(lbl: str) -> int:
            m = re.search(r"MVIC_(\d+)", str(lbl))
            return int(m.group(1)) if m else 999

        df_qif["mvic_idx"] = df_qif["mvic_label"].apply(_mvic_idx_from_label)
        df_qif = df_qif.sort_values("mvic_idx")

        x_vals = [0.0]
        y_vals = [base_val]

        for _, row in df_qif.iterrows():
            idx = int(row["mvic_idx"])
            if param not in row or pd.isna(row[param]):
                continue
            x_vals.append(float(idx))
            y_vals.append(float(row[param]))

        x_vals = np.array(x_vals, dtype=float)
        y_vals = np.array(y_vals, dtype=float)

    # Clean NaNs
    mask = np.isfinite(x_vals) & np.isfinite(y_vals)
    x_vals = x_vals[mask]
    y_vals = y_vals[mask]

    if len(x_vals) == 0:
        return {}

    # 3) Linear regression (if ≥ 2 points)
    slope = intercept = r_value = p_value = r2 = np.nan
    if len(x_vals) >= 2:
        lr = linregress(x_vals, y_vals)
        slope = float(lr.slope)
        intercept = float(lr.intercept)
        r_value = float(lr.rvalue)
        p_value = float(lr.pvalue)
        r2 = r_value ** 2

    # 4) Plot
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(x_vals, y_vals, color=sig_color, s=50, label=f"{signal} ({param})")

    if len(x_vals) >= 2 and np.isfinite(slope) and np.isfinite(intercept):
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_line = intercept + slope * x_line
        ax.plot(x_line, y_line, color="black", linestyle="-", label="Linear fit")

    # X ticks: Baseline, 1, 2, ...
    x_tick_positions = [0.0] + [x for x in sorted(set(x_vals) - {0.0})]
    x_tick_labels = ["Baseline"] + [str(int(x)) for x in x_tick_positions[1:]]

    ax.set_xticks(x_tick_positions)
    ax.set_xticklabels(x_tick_labels)

    ax.set_xlabel("MVIC Set")
    ax.set_ylabel(param)
    ax.set_title(f"{signal} — {param} vs MVIC set\nBaseline = {top_mvic_label}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True, loc="best")
    plt.tight_layout()

    fig_path = None
    stats_path = None

    if results_path:
        os.makedirs(results_path, exist_ok=True)
        safe_signal = signal.replace("/", "_over_").replace(" ", "_")
        safe_param = param.replace("/", "_over_").replace(" ", "_")

        fig_name = f"NIRS_MVIC_{safe_signal}_{safe_param}_vs_MVICset.png"
        fig_path = os.path.join(results_path, fig_name)

        if save_plots:
            plt.savefig(fig_path, dpi=150, bbox_inches="tight")
            
            #plt.close()  # Free memory

        stats = {
            "signal": signal,
            "param": param,
            "top_mvic_label": top_mvic_label,
            "n_points": int(len(x_vals)),
            "slope": slope,
            "intercept": intercept,
            "r": r_value,
            "r2": r2,
            "p_value": p_value,
        }
        stats_df = pd.DataFrame([stats])
        stats_name = f"NIRS_MVIC_{safe_signal}_{safe_param}_LR_stats.csv"
        stats_path = os.path.join(results_path, stats_name)
        stats_df.to_csv(stats_path, index=False)

    if not show_plots:
        plt.close(fig)

    return {
        "fig_path": fig_path,
        "stats_path": stats_path,
        "slope": slope,
        "intercept": intercept,
        "r": r_value,
        "r2": r2,
        "p_value": p_value,
        "n_points": int(len(x_vals)),
    }


