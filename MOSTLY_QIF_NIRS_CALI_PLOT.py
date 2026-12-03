"""
MOSTLY_QIF_NIRS_CALI_PLOT
========================

Visual inspection utilities for deciding ischaemic calibration window
(START vs END of protocol).

Purpose:
- Plot SmO2 vs time for RAW / HAMPEL / UNIFORM data
- Inspect FIRST or LAST N minutes
- Mark min/max SmO2 with time + index labels
- Human-in-the-loop decision support ONLY (no calibration applied)

Author: Filip & AI
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------------
# Core plotting helper
# ------------------------------------------------------------------
def _plot_smO2_window(
    df: pd.DataFrame,
    label: str,
    cali_plot: str,
    minutes: float,
    time_col: str,
    smo2_col: str = "SmO2",
    results_path: str | None = None,
    save: bool = True,
    show: bool = True,
    # NEW: enforce colour semantics
    series_key: str | None = None,   # "raw" | "hampel" | "uniform"
):
    df = df.copy()

    if time_col not in df.columns or smo2_col not in df.columns:
        raise ValueError(f"{label}: required columns missing")

    df = df[[time_col, smo2_col]].dropna().sort_values(time_col)

    t0 = df[time_col].min()
    t1 = df[time_col].max()
    window_s = minutes * 60

    if cali_plot == "start":
        w0, w1 = t0, t0 + window_s
    elif cali_plot == "end":
        w0, w1 = t1 - window_s, t1
    else:
        raise ValueError("cali_plot must be 'start' or 'end'")

    win = df[(df[time_col] >= w0) & (df[time_col] <= w1)]
    if win.empty:
        raise ValueError(f"{label}: empty window")

    idx_min = win[smo2_col].idxmin()
    idx_max = win[smo2_col].idxmax()

    t_min, y_min = df.loc[idx_min, [time_col, smo2_col]]
    t_max, y_max = df.loc[idx_max, [time_col, smo2_col]]

    # ------------------------------------------------------------------
    # ✅ Color convention: raw=sienna, hampel=blue, uniform=green
    # ------------------------------------------------------------------
    NIRS_SIGNAL_COLORS = {"raw": "sienna", "hampel": "blue", "uniform": "green"}

    if series_key is None:
        # fallback inference from label (safe default)
        lab = label.lower()
        if "hampel" in lab:
            series_key = "hampel"
        elif "uniform" in lab or "smoothed" in lab:
            series_key = "uniform"
        else:
            series_key = "raw"

    trace_color = NIRS_SIGNAL_COLORS.get(series_key, "black")

    plt.figure(figsize=(12, 6))

    # trace
    plt.plot(win[time_col], win[smo2_col], lw=1.6, color=trace_color, label=label)

    # min/max markers
    plt.scatter(
        [t_min], [y_min],
        s=110, marker="o",
        facecolor="firebrick", edgecolor="black", linewidth=0.8,
        label=f"MIN idx={idx_min} | t={t_min:.1f}s | SmO2={y_min:.1f}",
        zorder=5,
    )
    plt.scatter(
        [t_max], [y_max],
        s=110, marker="o",
        facecolor="lightgreen", edgecolor="black", linewidth=0.8,
        label=f"MAX idx={idx_max} | t={t_max:.1f}s | SmO2={y_max:.1f}",
        zorder=5,
    )

    plt.title(rf"$SmO_2$ calibration window ({label}) — {cali_plot.upper()} {minutes:.0f} min")
    plt.xlabel("Time (s)")
    plt.ylabel(r"$SmO_2$ (%)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()

    saved = None
    if save and results_path:
        os.makedirs(results_path, exist_ok=True)
        saved = os.path.join(
            results_path,
            f"SmO2_{label.replace(' ', '_')}_{cali_plot}_{int(minutes)}min.png"
        )
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()

    print(f"\n🔎 {label} ({cali_plot}, {minutes} min)")
    print(f"   MIN → idx={idx_min}, t={t_min:.2f}s, SmO2={y_min:.2f}")
    print(f"   MAX → idx={idx_max}, t={t_max:.2f}s, SmO2={y_max:.2f}")

    return {
        "label": label,
        "series_key": series_key,
        "cali_plot": cali_plot,
        "minutes": minutes,
        "min": {"idx": int(idx_min), "t": float(t_min), "SmO2": float(y_min)},
        "max": {"idx": int(idx_max), "t": float(t_max), "SmO2": float(y_max)},
        "saved": saved,
    }



# ------------------------------------------------------------------
# Public wrapper — call this from notebook
# ------------------------------------------------------------------
def plot_cali_decision_suite(
    df_fyer_prepared: pd.DataFrame,
    df_fyer_hampel_interpolated: pd.DataFrame | None = None,
    df_fyer_smoothed_interpolated: pd.DataFrame | None = None,
    cali_plot: str = "start",
    minutes: float = 15,
    results_nirs: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
):
    """
    Plot SmO2 calibration decision windows for RAW, HAMPEL, UNIFORM data.
    """
    out = {}

    out["raw"] = _plot_smO2_window(
        df_fyer_prepared,
        label="Raw",
        series_key="raw",
        cali_plot=cali_plot,
        minutes=minutes,
        time_col="time_s",
        results_path=results_nirs,
        save=save_plots,
        show=show_plots,
    )

    if df_fyer_hampel_interpolated is not None:
        out["hampel"] = _plot_smO2_window(
            df_fyer_hampel_interpolated,
            label="Hampel filtered",
            series_key="hampel",
            cali_plot=cali_plot,
            minutes=minutes,
            time_col="time_I",
            results_path=results_nirs,
            save=save_plots,
            show=show_plots,
        )

    if df_fyer_smoothed_interpolated is not None:
        out["uniform"] = _plot_smO2_window(
            df_fyer_smoothed_interpolated,
            label="Uniform filtered",
            series_key="uniform",
            cali_plot=cali_plot,
            minutes=minutes,
            time_col="time_I",
            results_path=results_nirs,
            save=save_plots,
            show=show_plots,
        )

    return out

