
# MOSTLY_QIF_EMG_M_WAVE_FATIGUE_FIXED_FINAL.py
"""
MOSTLY_QIF_EMG_M_WAVE_FATIGUE

Fatigue-characterisation utilities for EMG M-wave metrics across QIF sets.

This module is designed to work with:

    df_M_wave_complete_results

…which is typically created in your notebook by concatenating:
- a representative baseline (NMA) M-wave row with Set == 0
- QIF UT M-wave rows with Set == 1..N

Key difference vs RMS fatigue:
M-wave amplitudes/AUCs can either increase OR decrease with accumulating fatigue (and may do so non‑monotonically).
Therefore, this module reports BOTH:
- signed changes (direction matters)

Outputs:
- df_m_wave_fatigue: per-metric fatigue descriptor table (wide)
- df_m_wave_long: tidy long table (Set/Metric/Value), optional
- optional per-metric plots across sets

Conventions:
- set_col identifies the set index (baseline is typically 0)
- "%change" uses (curr - prev) / prev * 100  (signed)

Notes (Filip conventions):
- Keep plotting labels + general styling consistent with prior modules.
- Colours intentionally match your existing scheme:
    - progression line: lightseagreen
    - baseline line in bar chart: red
    - bars: aquamarine with black edge
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

__all__ = [
    "EMGMWaveFatigueConfig",
    "DEFAULT_M_WAVE_METRICS",
    "analyse_m_wave_metric_over_sets",
    "build_m_wave_fatigue_table",
    "build_long_table",
    "plot_metric_over_sets",
    "plot_fatigue_summary_bars",
    "run_emg_m_wave_fatigue",
]

# =============================================================================
# Config
# =============================================================================

@dataclass
class EMGMWaveFatigueConfig:
    make_plots: bool = True
    show_plots: bool = True
    save_plots: bool = True
    dpi: int = 200
    save_long_table: bool = True

    baseline_label: str = "Baseline"
    include_baseline_in_extremes: bool = True

# =============================================================================
# Helpers
# =============================================================================

def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def _safe_pct_change(prev_val: float, curr_val: float) -> float:
    """Signed percent change (curr-prev)/prev*100."""
    if not np.isfinite(prev_val) or abs(prev_val) < 1e-12:
        return np.nan
    return (curr_val - prev_val) / prev_val * 100.0

def _safe_slope(y0: float, y1: float, x0: float, x1: float) -> float:
    if not (np.isfinite(y0) and np.isfinite(y1) and np.isfinite(x0) and np.isfinite(x1)):
        return np.nan
    dx = x1 - x0
    if abs(dx) < 1e-12:
        return np.nan
    return (y1 - y0) / dx

def _progression_pct(set_idx: float, n_sets_completed: float) -> float:
    """Progression into test: idx/n_sets_completed * 100 (baseline idx=0 => 0%)."""
    if not (np.isfinite(set_idx) and np.isfinite(n_sets_completed)) or n_sets_completed <= 0:
        return np.nan
    return (float(set_idx) / float(n_sets_completed)) * 100.0

def _sanitise_filename(x: str) -> str:
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(x))
    x = x.strip("_")
    return x[:180]  # keep paths sane on Windows

def _infer_units_from_metric(metric: str) -> str:
    m = str(metric)
    if "(mV)" in m:
        return "mV"
    # AUC columns typically are mV·s, but your naming doesn't include units for AUC
    if "AUC" in m:
        return "mV·s"
    return ""

def _prepare_df(df_full: pd.DataFrame, *, set_col: str, metric_col: str) -> pd.DataFrame:
    df = df_full[[set_col, metric_col]].copy()
    df[set_col] = pd.to_numeric(df[set_col], errors="coerce")
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=[set_col]).sort_values(set_col).reset_index(drop=True)
    return df

# =============================================================================
# Core computation (per metric)
# =============================================================================

def analyse_m_wave_metric_over_sets(
    df_full: pd.DataFrame,
    *,
    set_col: str,
    metric_col: str,
    baseline_set_value: int = 0,
    include_baseline_in_extremes: bool = True,
) -> Dict[str, Any]:
    """
    Compute fatigue descriptors for ONE M-wave metric over sets.

    Assumptions:
      - baseline row is identified by Set == baseline_set_value (default 0) when present
      - data are sortable by set_col to represent progression
      - "penultimate" refers to the second-last row AFTER sorting (typically Set N-1)
    """
    if set_col not in df_full.columns:
        return {"Metric": metric_col, "Error": f"Missing set column '{set_col}'"}
    if metric_col not in df_full.columns:
        return {"Metric": metric_col, "Error": "Column missing in df_full"}

    df = _prepare_df(df_full, set_col=set_col, metric_col=metric_col)

    if len(df) < 2:
        return {"Metric": metric_col, "N_rows": int(len(df)), "Error": "Need baseline + >=1 set"}

    # Put the baseline_set_value row first if it exists (keep the remainder in set order)
    if (df[set_col] == baseline_set_value).any():
        df_base = df[df[set_col] == baseline_set_value].copy()
        df_rest = df[df[set_col] != baseline_set_value].copy().sort_values(set_col)
        df = pd.concat([df_base, df_rest], ignore_index=True).reset_index(drop=True)

    x = df[set_col].to_numpy(dtype=float)
    y = df[metric_col].to_numpy(dtype=float)

    if np.all(~np.isfinite(y)):
        return {"Metric": metric_col, "N_rows": int(len(df)), "Error": "All values non-finite"}

    baseline_set = float(x[0])
    baseline_val = float(y[0])
    last_set = float(x[-1])
    last_val = float(y[-1])

    # n sets completed: max set index (baseline assumed 0)
    x_finite = x[np.isfinite(x)]
    n_sets_completed = float(np.nanmax(x_finite)) if x_finite.size else np.nan

    # Penultimate -> last (second last row -> last row)
    second_last_set = float(x[-2]) if len(x) >= 2 else np.nan
    second_last_val = float(y[-2]) if len(y) >= 2 else np.nan

    # Extremes: optionally exclude baseline from max/min searches
    if include_baseline_in_extremes:
        x_ext, y_ext = x, y
    else:
        x_ext, y_ext = (x[1:], y[1:]) if len(x) > 1 else (x, y)

    # max/min ignoring non-finite
    y_for_max = np.where(np.isfinite(y_ext), y_ext, -np.inf)
    max_pos = int(np.argmax(y_for_max))
    max_val = float(y_ext[max_pos])
    max_set = float(x_ext[max_pos])

    y_for_min = np.where(np.isfinite(y_ext), y_ext, np.inf)
    min_pos = int(np.argmin(y_for_min))
    min_val = float(y_ext[min_pos])
    min_set = float(x_ext[min_pos])

    # Maximum absolute deviation from baseline (computed over ALL rows, incl baseline)
    dev = np.where(np.isfinite(y), np.abs(y - baseline_val), -np.inf)
    maxdev_pos = int(np.argmax(dev))
    maxdev_val = float(y[maxdev_pos])
    maxdev_set = float(x[maxdev_pos])
    maxdev_abs = float(dev[maxdev_pos]) if np.isfinite(dev[maxdev_pos]) else np.nan
    maxdev_signed = float(maxdev_val - baseline_val) if np.isfinite(maxdev_val) else np.nan

    # Direction baseline -> last
    if np.isfinite(last_val) and np.isfinite(baseline_val):
        if last_val > baseline_val:
            dir_baseline_to_last = "increase"
        elif last_val < baseline_val:
            dir_baseline_to_last = "decrease"
        else:
            dir_baseline_to_last = "no_change"
    else:
        dir_baseline_to_last = "no_change_or_nan"

    # Slopes (signed, per set)
    slope_baseline_to_last = _safe_slope(baseline_val, last_val, baseline_set, last_set)
    slope_maxdev_to_last = _safe_slope(maxdev_val, last_val, maxdev_set, last_set)
    slope_max_to_min = _safe_slope(max_val, min_val, max_set, min_set)

    return {
        "Metric": metric_col,
        "Units": _infer_units_from_metric(metric_col),
        "N_rows": int(len(df)),
        "N_sets_completed": int(n_sets_completed) if np.isfinite(n_sets_completed) else np.nan,

        "Baseline_Set": int(baseline_set) if np.isfinite(baseline_set) else np.nan,
        "Baseline_Value": baseline_val,

        "Last_Set": int(last_set) if np.isfinite(last_set) else np.nan,
        "Last_Value": last_val,

        # Signed changes
        "%change baseline→last": _safe_pct_change(baseline_val, last_val),
        "%change max→last": _safe_pct_change(max_val, last_val),
        "%change max→min": _safe_pct_change(max_val, min_val),
        "%change second_last→last": _safe_pct_change(second_last_val, last_val),

        "Direction baseline→last": dir_baseline_to_last,

        # Extremes
        "Max_Set": int(max_set) if np.isfinite(max_set) else np.nan,
        "Max_Value": max_val,
        "Max_Progression_pct": _progression_pct(max_set, n_sets_completed),

        "Min_Set": int(min_set) if np.isfinite(min_set) else np.nan,
        "Min_Value": min_val,
        "Min_Progression_pct": _progression_pct(min_set, n_sets_completed),

        # Max deviation from baseline
        "MaxDev_Set": int(maxdev_set) if np.isfinite(maxdev_set) else np.nan,
        "MaxDev_Value": maxdev_val,
        "MaxDev_Abs": maxdev_abs,
        "MaxDev_Signed": maxdev_signed,
        "%change baseline→MaxDev": _safe_pct_change(baseline_val, maxdev_val),
        "MaxDev_Progression_pct": _progression_pct(maxdev_set, n_sets_completed),

        # Slopes
        "Slope_Baseline_to_Last_perSet": slope_baseline_to_last,
        "Slope_MaxDev_to_Last_perSet": slope_maxdev_to_last,
        "Slope_Max_to_Min_perSet": slope_max_to_min,
    }

def build_m_wave_fatigue_table(
    df_full: pd.DataFrame,
    *,
    set_col: str,
    metric_cols: List[str],
    baseline_set_value: int = 0,
    include_baseline_in_extremes: bool = True,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for c in metric_cols:
        rows.append(
            analyse_m_wave_metric_over_sets(
                df_full,
                set_col=set_col,
                metric_col=c,
                baseline_set_value=baseline_set_value,
                include_baseline_in_extremes=include_baseline_in_extremes,
            )
        )
    return pd.DataFrame(rows)

def build_long_table(
    df_full: pd.DataFrame,
    *,
    set_col: str,
    metric_cols: List[str],
) -> pd.DataFrame:
    if set_col not in df_full.columns:
        raise KeyError(f"Missing set column '{set_col}'")

    keep = [set_col] + [c for c in metric_cols if c in df_full.columns]
    df = df_full[keep].copy()
    df[set_col] = pd.to_numeric(df[set_col], errors="coerce")
    df = df.dropna(subset=[set_col]).sort_values(set_col).reset_index(drop=True)

    out = df.melt(
        id_vars=[set_col],
        value_vars=[c for c in metric_cols if c in df.columns],
        var_name="Metric",
        value_name="Value",
    )
    out.rename(columns={set_col: "Set"}, inplace=True)
    out["Value"] = pd.to_numeric(out["Value"], errors="coerce")
    return out

# =============================================================================
# Plotting
# =============================================================================

def plot_metric_over_sets(
    df_full: pd.DataFrame,
    *,
    set_col: str,
    metric_col: str,
    title: str,
    units: Optional[str] = None,
    baseline_label: str = "Baseline",
    baseline_set_value: int = 0,
    out_png: Optional[str] = None,
    show: bool = True,
    dpi: int = 200,
):
    df = _prepare_df(df_full, set_col=set_col, metric_col=metric_col)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(df[set_col], df[metric_col], marker="o", linewidth=3, alpha=0.9, color="lightseagreen")

    ax.set_xlabel("Set (Baseline = 0)", fontsize=14)
    ylab = metric_col if units is None else f"{metric_col} ({units})"
    if units and f"({units})" in metric_col:
        ylab = metric_col
    ax.set_ylabel(ylab, fontsize=14)
    ax.set_title(title, fontweight="bold", fontsize=16, pad=20)
    ax.grid(True, alpha=0.25)

    xs = df[set_col].to_numpy(dtype=float)
    if np.all(np.isfinite(xs)) and np.all(np.abs(xs - np.round(xs)) < 1e-9):
        xs_int = xs.astype(int)
        labels = [baseline_label if i == baseline_set_value else str(i) for i in xs_int]
        ax.set_xticks(xs_int)
        ax.set_xticklabels(labels, fontsize=14)

    plt.tight_layout()

    if out_png:
        plt.savefig(out_png, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_png

def plot_fatigue_summary_bars(
    df_fatigue: pd.DataFrame,
    *,
    metric: str,
    value_cols: List[str],
    title: str,
    out_png: Optional[str] = None,
    show: bool = True,
    dpi: int = 200,
):
    """Bar summary for a single metric row and selected descriptor columns."""
    row = df_fatigue.loc[df_fatigue["Metric"] == metric]
    if row.empty:
        raise ValueError(f"Metric '{metric}' not found")

    vals = row[value_cols].iloc[0].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(value_cols))
    bars = ax.bar(x, vals, color="aquamarine", edgecolor="black", alpha=0.85)

    ax.axhline(0, color="red", linewidth=2, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(value_cols, rotation=30, ha="right", fontsize=14)
    ax.set_ylabel("Percent (%)", fontsize=14)
    ax.set_title(title, fontweight="bold", fontsize=16, pad=20)
    ax.grid(True, axis="y", alpha=0.25)

    # Annotate bars
    max_abs = float(np.nanmax(np.abs(vals))) if np.isfinite(np.nanmax(np.abs(vals))) else 0.0
    offset = 0.03 * max_abs if max_abs > 0 else 0.5

    for b, v in zip(bars, vals):
        if not np.isfinite(v):
            label = "nan"
            y_plot = 0.0
        else:
            label = f"{v:.1f}%"
            y_plot = float(v)

        ax.text(
            b.get_x() + b.get_width() / 2,
            y_plot + offset if y_plot >= 0 else y_plot - offset,
            label,
            ha="center",
            va="bottom" if y_plot >= 0 else "top",
            fontsize=14,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.92])  
    if out_png:
        plt.savefig(out_png, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_png

# =============================================================================
# Runner
# =============================================================================

DEFAULT_M_WAVE_METRICS: List[str] = [
    # Proximal signals
    "Proximal_Amplitude_First (mV)",
    "Proximal_Amplitude_Second (mV)",
    "Proximal_AUC_First",
    "Proximal_AUC_Second",
    "Proximal_Amplitude_Full (mV)",
    "Proximal_AUC_Full",

    # Distal signals
    "Distal_Amplitude_First (mV)",
    "Distal_Amplitude_Second (mV)",
    "Distal_AUC_First",
    "Distal_AUC_Second",
    "Distal_Amplitude_Full (mV)",
    "Distal_AUC_Full",

    # Bipolar signals (NEW)
    "Bipolar_Amplitude_First (mV)",
    "Bipolar_Amplitude_Second (mV)",
    "Bipolar_AUC_First",
    "Bipolar_AUC_Second",
    "Bipolar_Amplitude_Full (mV)",
    "Bipolar_AUC_Full",
]

def run_emg_m_wave_fatigue(
    *,
    df_M_wave_complete_results: pd.DataFrame,
    results_ut: Optional[str] = None,
    cfg: Optional[EMGMWaveFatigueConfig] = None,
    metrics: Optional[List[str]] = None,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    show: bool = True,   # alias: overrides cfg.show_plots if provided
    save: bool = True,   # alias: controls saving to results_ut
    make_plots: bool = True,  # alias: overrides cfg.make_plots
    dpi: int = 150,      # alias: overrides cfg.dpi
    tag: str = "",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Compute fatigue descriptors for EMG M-wave metrics across QIF sets.

    Returns dict:
        - df_m_wave_fatigue (wide summary)
        - df_m_wave_long (tidy long table or None)
        - results_dir (or None)
        - saved_files (list)
    """
    if cfg is None:
        cfg = EMGMWaveFatigueConfig()

    # Apply aliases (keep backwards compatible with older notebooks)
    cfg = EMGMWaveFatigueConfig(
        make_plots=bool(make_plots),
        show_plots=bool(show),
        save_plots=bool(cfg.save_plots and save),
        dpi=int(dpi),
        save_long_table=bool(cfg.save_long_table),
        baseline_label=str(cfg.baseline_label),
        include_baseline_in_extremes=bool(cfg.include_baseline_in_extremes),
    )

    metrics = DEFAULT_M_WAVE_METRICS if metrics is None else list(metrics)

    results_dir = None
    saved_files: List[str] = []
    if results_ut and save:
        results_dir = _ensure_dir(str(results_ut))

    # Summary table (tolerant of missing columns; errors in rows)
    df_m_wave_fatigue = build_m_wave_fatigue_table(
        df_M_wave_complete_results,
        set_col=set_col,
        metric_cols=metrics,
        baseline_set_value=baseline_set_value,
        include_baseline_in_extremes=cfg.include_baseline_in_extremes,
    )

    # Save summary
    if results_dir:
        csv_path = os.path.join(results_dir, f"{tag}M_wave_fatigue_summary.csv")
        df_m_wave_fatigue.to_csv(csv_path, index=False)
        saved_files.append(csv_path)

    # Long table
    df_long = None
    if cfg.save_long_table:
        df_long = build_long_table(df_M_wave_complete_results, set_col=set_col, metric_cols=metrics)
        if results_dir:
            long_path = os.path.join(results_dir, f"{tag}M_wave_fatigue_long.csv")
            df_long.to_csv(long_path, index=False)
            saved_files.append(long_path)

    # Plots
    if cfg.make_plots:
        for metric in metrics:
            if metric not in df_M_wave_complete_results.columns:
                continue

            # progression plot
            out_png = None
            if results_dir and cfg.save_plots:
                out_png = os.path.join(results_dir, f"{tag}M_wave_{_sanitise_filename(metric)}_vs_set.png")

            plot_metric_over_sets(
                df_M_wave_complete_results,
                set_col=set_col,
                metric_col=metric,
                title=f"EMG M-wave: {metric}",
                units=None,
                baseline_label=cfg.baseline_label,
                baseline_set_value=baseline_set_value,
                out_png=out_png,
                show=cfg.show_plots,
                dpi=cfg.dpi,
            )
            if out_png:
                saved_files.append(out_png)

            # bar summary
            bar_cols = [
                "%change baseline→last",
                "%change baseline→MaxDev",
"%change second_last→last",
                
            ]
            out_bar = None
            if results_dir and cfg.save_plots:
                out_bar = os.path.join(results_dir, f"{tag}M_wave_{_sanitise_filename(metric)}_fatigue_bars.png")
            try:
                plot_fatigue_summary_bars(
                    df_m_wave_fatigue,
                    metric=metric,
                    value_cols=bar_cols,
                    title=f"Fatigue descriptors: {metric}",
                    out_png=out_bar,
                    show=cfg.show_plots,
                    dpi=cfg.dpi,
                )
                if out_bar:
                    saved_files.append(out_bar)
            except Exception as e:
                if verbose:
                    print(f"⚠ Skipping bar summary for '{metric}': {e}")

    if verbose:
        present = sum(m in df_M_wave_complete_results.columns for m in metrics)
        missing = [m for m in metrics if m not in df_M_wave_complete_results.columns]
        print("\n" + "=" * 70)
        print("M-WAVE FATIGUE COMPLETE")
        print(f"Metrics requested: {len(metrics)} | present in df: {present}")
        if missing:
            print(f"Missing metrics ({len(missing)}): {missing}")
        if results_dir:
            print(f"Saved outputs to: {results_dir}")
            if saved_files:
                print(f"Saved files: {len(saved_files)}")
        print("=" * 70)

    return {
        "df_m_wave_fatigue": df_m_wave_fatigue,
        "fatigue_table": df_m_wave_fatigue,  # alias for notebook

        "df_m_wave_long": df_long,
        "results_dir": results_dir,
        "saved_files": saved_files,
    }
