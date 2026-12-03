
"""
MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE

Fatigue-characterisation utilities for post-QIF MVIC/MVDC RMS metrics.

Inputs:
- df_MVIC_full: baseline (Set=0) + post-set MVIC rows (Set=1..N)
- df_MVDC_full: baseline (Set=0) + post-set MVDC rows (Set=1..N)

Outputs:
- Per-metric fatigue summary tables (MVIC + MVDC) and optional plots,
  saved to results_paths['results_fatigue'].

Design rules (aligned to your manual pipeline):
- "MVIC Set" / "MVDC Set" are integer indices (baseline=0).
- %decline is reported as a POSITIVE number when the value decreases
  (e.g., baseline->last = (baseline - last)/baseline * 100).
- Progression into QIF is reported as a percentage of completed sets:
    n_sets_completed = max(Set)  (since baseline is 0)
    progression_pct = (set_index / n_sets_completed) * 100
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# Column conventions (as provided)
# =============================================================================

MVIC_COLS_DEFAULT = [
    "Mean Proximal RMS (mV)",
    "Mean Distal RMS (mV)",
    "Mean Bipolar RMS (mV)",
    "Max_Mean Proximal RMS (mV)",
    "Max_Mean Distal RMS (mV)",
    "Max_Mean Bipolar RMS (mV)",
    "Peak Proximal RMS (mV)",
    "Peak Distal RMS (mV)",
    "Peak Bipolar RMS (mV)",
]

MVDC_COLS_DEFAULT = [
    "MVDC Max_Mean Proximal RMS (mV)",
    "MVDC Max_Mean Distal RMS (mV)",
    "MVDC Max_Mean Bipolar RMS (mV)",
    "MVDC Peak Proximal RMS (mV)",
    "MVDC Peak Distal RMS (mV)",
    "MVDC Peak Bipolar RMS (mV)",
]


# =============================================================================
# Config
# =============================================================================

@dataclass
class EMGRMSFatigueConfig:
    make_plots: bool = True
    show_plots: bool = True
    save_plots: bool = True
    dpi: int = 200
    save_long_tables: bool = True  # tidy table (Group/Set/Metric/Value)


# =============================================================================
# Helpers
# =============================================================================

def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _get_results_dir(results_paths: Optional[Dict[str, str]]) -> str:
    if results_paths is None or "results_fatigue" not in results_paths:
        raise ValueError("results_paths must contain key 'results_fatigue'")
    return str(results_paths["results_fatigue"])


def _to_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _safe_pct_decline(from_val: float, to_val: float) -> float:
    """Positive when decline (from_val > to_val)."""
    if not np.isfinite(from_val) or abs(from_val) < 1e-12:
        return np.nan
    return (from_val - to_val) / from_val * 100.0


def _safe_pct_change(prev_val: float, curr_val: float) -> float:
    """Standard percent change (curr-prev)/prev*100."""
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


def _progression_pct(set_idx: int, n_sets_completed: int) -> float:
    """Progression into test: idx/n_sets_completed * 100 (baseline idx=0 => 0%)."""
    if n_sets_completed <= 0:
        return np.nan
    return (float(set_idx) / float(n_sets_completed)) * 100.0


def _sanitise_filename(x: str) -> str:
    x = x.replace(" ", "_").replace("/", "_")
    x = x.replace("(", "").replace(")", "")
    x = x.replace("%", "pct")
    return x


# =============================================================================
# Core computation
# =============================================================================


def analyse_metric_over_sets(
    df_full: pd.DataFrame,
    *,
    set_col: str,
    metric_col: str,
) -> Dict[str, Any]:
    """Computes fatigue descriptors for ONE metric over sets (baseline=0).

    Conventions:
    - baseline = first row after sorting by set_col (typically set 0)
    - %change uses (curr - prev) / prev * 100 via _safe_pct_change
      -> negative = decline, positive = increase
    """
    if set_col not in df_full.columns:
        raise KeyError(f"Missing set column '{set_col}'")
    if metric_col not in df_full.columns:
        raise KeyError(f"Missing metric column '{metric_col}'")

    df = df_full[[set_col, metric_col]].copy()
    df[set_col] = pd.to_numeric(df[set_col], errors="coerce")
    df = df.dropna(subset=[set_col]).sort_values(set_col).reset_index(drop=True)

    if len(df) < 2:
        return {"Metric": metric_col, "N_rows": int(len(df)), "Error": "Need baseline + >=1 set"}

    # numeric metric series (keeps NaN for non-numeric)
    y = _to_numeric_series(df[metric_col]).to_numpy(dtype=float)
    x = df[set_col].to_numpy(dtype=float)

    if np.all(~np.isfinite(y)):
        return {
            "Metric": metric_col,
            "N_rows": int(len(df)),
            "Baseline_Value": np.nan,
            "Last_Value": np.nan,
            "Error": "All values non-finite",
        }

    baseline_set = int(x[0]) if np.isfinite(x[0]) else np.nan
    last_set     = int(x[-1]) if np.isfinite(x[-1]) else np.nan

    baseline_val = float(y[0])
    last_val     = float(y[-1])

    # max/min ignoring non-finite
    y_for_max = np.where(np.isfinite(y), y, -np.inf)
    max_pos = int(np.argmax(y_for_max))
    max_val = float(y[max_pos])
    max_set = int(x[max_pos]) if np.isfinite(x[max_pos]) else np.nan

    y_for_min = np.where(np.isfinite(y), y, np.inf)
    min_pos = int(np.argmin(y_for_min))
    min_val = float(y[min_pos])
    min_set = int(x[min_pos]) if np.isfinite(x[min_pos]) else np.nan

    # number of completed sets (assumes baseline=0 and last set index = completed sets)
    x_finite = x[np.isfinite(x)]
    n_sets_completed = int(np.nanmax(x_finite)) if x_finite.size else np.nan

    # second last value (for last-step change)
    second_last_val = float(y[-2]) if len(y) >= 2 else np.nan

    return {
        "Metric": metric_col,
        "N_rows": int(len(df)),
        "N_sets_completed": int(n_sets_completed) if np.isfinite(n_sets_completed) else np.nan,

        "Baseline_Set": baseline_set,
        "Baseline_Value": baseline_val,

        "Last_Set": last_set,
        "Last_Value": last_val,

        # 1) % change baseline -> last
        "%change baseline→last": _safe_pct_change(baseline_val, last_val),

        # 2) where max
        "Max_Set": max_set,
        "Max_Value": max_val,

        # 3) % change max -> last
        "%change max→last": _safe_pct_change(max_val, last_val),

        # 4) progression for max
        "Max_Progression_pct": _progression_pct(int(max_set), int(n_sets_completed))
        if (np.isfinite(max_set) and np.isfinite(n_sets_completed))
        else np.nan,

        # 5) where min
        "Min_Set": min_set,
        "Min_Value": min_val,

        # 6) % change max -> min
        "%change max→min": _safe_pct_change(max_val, min_val),

        # 7) progression for min
        "Min_Progression_pct": _progression_pct(int(min_set), int(n_sets_completed))
        if (np.isfinite(min_set) and np.isfinite(n_sets_completed))
        else np.nan,

        # 8) % change second last -> last
        "%change second_last→last": _safe_pct_change(second_last_val, last_val),

        # 9) slope baseline -> last
        "Slope_Baseline_to_Last_perSet": _safe_slope(baseline_val, last_val, float(x[0]), float(x[-1])),

        # 10) slope max -> last
        "Slope_Max_to_Last_perSet": _safe_slope(max_val, last_val, float(max_set), float(x[-1])),

        # 11) slope max -> min
        "Slope_Max_to_Min_perSet": _safe_slope(max_val, min_val, float(max_set), float(min_set)),
    }



def build_fatigue_table(df_full: pd.DataFrame, *, set_col: str, metric_cols: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for c in metric_cols:
        if c not in df_full.columns:
            rows.append({"Metric": c, "Error": "Column missing in df_full"})
            continue
        rows.append(analyse_metric_over_sets(df_full, set_col=set_col, metric_col=c))
    return pd.DataFrame(rows)


def build_long_table(df_full: pd.DataFrame, *, set_col: str, metric_cols: List[str], group_name: str) -> pd.DataFrame:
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
    out.insert(0, "Group", group_name)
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
    out_png: Optional[str] = None,
    show: bool = True,
    dpi: int = 200,
):
    df = df_full[[set_col, metric_col]].copy()
    df[set_col] = pd.to_numeric(df[set_col], errors="coerce")
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=[set_col]).sort_values(set_col)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df[set_col], df[metric_col], marker="o", linewidth=3, alpha=0.9, color='royalblue')
    ax.set_xlabel("QIF Set (Baseline NMA = 0)")
    ax.set_ylabel("RMS (mV)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()

    if out_png:
        plt.savefig(out_png, dpi=dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_pct_change_summary(
    df_fatigue: pd.DataFrame,
    *,
    rms_metric: str,
    results_paths: dict,
    title_prefix: str = "",
    save: bool = True,
    show: bool = True,
):
    """
    Bar chart summarising %change fatigue descriptors for ONE RMS metric.

    Intended for:
        - df_mvic_fatigue
        - df_mvdc_fatigue

    Outputs saved to:
        results_paths['results_fatigue']
    """

    # -----------------------------
    # Required %change columns
    # -----------------------------
    pct_cols = [
        "%change baseline→last",
        "%change max→last",
        "%change max→min",
        "%change second_last→last",
    ]

    missing = [c for c in pct_cols if c not in df_fatigue.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # -----------------------------
    # Select metric row
    # -----------------------------
    row = df_fatigue.loc[df_fatigue["Metric"] == rms_metric]
    if row.empty:
        raise ValueError(f"Metric '{rms_metric}' not found in dataframe")

    values = row[pct_cols].iloc[0].astype(float).to_numpy()

    # -----------------------------
    # Plot
    # -----------------------------
    fig, ax = plt.subplots(figsize=(12, 8))

    x = np.arange(len(pct_cols))
    bars = ax.bar(
        x,
        values,
        edgecolor="black",
        alpha=0.85,
    )

    ax.axhline(0, color="red", linewidth=2)
    ax.set_ylabel("Change (%)", fontsize=14)

    # Title
    ax.set_title(f"{title_prefix}{rms_metric} – % Change Summary", fontsize=16)
    
    y_vals = values.astype(float)
    y_max = np.nanmax(y_vals)
    y_min = np.nanmin(y_vals)

    pad = 0.15 * max(abs(y_max), abs(y_min))  # 15% headroom

    ax.set_ylim(
        y_min - pad if y_min < 0 else -pad,
        y_max + pad
        )

    # Ticks (fixes the set_ticklabels warning)
    ax.set_xticks(x)
    ax.set_xticklabels(
        pct_cols,
        rotation=30,
        ha="right",
        fontsize=14
    )

    # Annotate bars
    for b in bars:
        y = float(b.get_height())
        if not np.isfinite(y):
            label = "nan"
            y_plot = 0.0
        else:
            label = f"{y:.1f}%"
            y_plot = y

        offset = 0.03 * np.nanmax(np.abs(values))  # 3% of max bar height

        ax.text(
            b.get_x() + b.get_width() / 2,
            y_plot + offset if y_plot >= 0 else y_plot - offset,
            label,
            ha="center",
            va="bottom" if y_plot >= 0 else "top",
            fontsize=14,
        )

    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()

    # -----------------------------
    # Save / show
    # -----------------------------
    saved_path = None
    if save:
        out_dir = results_paths["results_fatigue"]
        os.makedirs(out_dir, exist_ok=True)

        safe_metric = rms_metric.replace(" ", "_").replace("/", "_")
        safe_prefix = title_prefix.replace(" ", "_").replace("/", "_")

        fname = f"{safe_prefix}{safe_metric}_pct_change_summary.png"
        saved_path = os.path.join(out_dir, fname)
        plt.savefig(saved_path, dpi=200)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def plot_slope_summary(
    df_fatigue: pd.DataFrame,
    *,
    rms_metric: str,
    results_paths: dict,
    title_prefix: str = "",
    save: bool = True,
    show: bool = True,
):
    """
    Bar chart summarising slope fatigue descriptors for ONE RMS metric.

    Intended for:
        - df_mvic_fatigue
        - df_mvdc_fatigue

    Outputs saved to:
        results_paths['results_fatigue']
    """

    slope_cols = [
        "Slope_Baseline_to_Last_perSet",
        "Slope_Max_to_Last_perSet",
        "Slope_Max_to_Min_perSet",
    ]

    missing = [c for c in slope_cols if c not in df_fatigue.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    row = df_fatigue.loc[df_fatigue["Metric"] == rms_metric]
    if row.empty:
        raise ValueError(f"Metric '{rms_metric}' not found in dataframe")

    values = row[slope_cols].iloc[0].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(slope_cols))
    bars = ax.bar(
        x,
        values,
        color='lightgreen',
        edgecolor="black",
        alpha=0.85,
    )

    ax.axhline(0, color="red", linewidth=2)
    ax.set_ylabel("Slope (mV per set)", fontsize=14)
    ax.set_title(f"{title_prefix}{rms_metric} – Slope Summary", fontsize=16)
    
    y_vals = values.astype(float)
    y_max = np.nanmax(y_vals)
    y_min = np.nanmin(y_vals)

    pad = 0.15 * max(abs(y_max), abs(y_min))  # 15% headroom

    ax.set_ylim(
        y_min - pad if y_min < 0 else -pad,
        y_max + pad
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        slope_cols,
        rotation=30,
        ha="right",
        fontsize=14
    )

    for b in bars:
        y = float(b.get_height())
        if not np.isfinite(y):
            label = "nan"
            y_plot = 0.0
        else:
            label = f"{y:.4f}"
            y_plot = y

        offset = 0.03 * np.nanmax(np.abs(values))  # 3% of max bar height

        ax.text(
            b.get_x() + b.get_width() / 2,
            y_plot + offset if y_plot >= 0 else y_plot - offset,
            label,
            ha="center",
            va="bottom" if y_plot >= 0 else "top",
            fontsize=14,
        )

    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()

    saved_path = None
    if save:
        out_dir = results_paths["results_fatigue"]
        os.makedirs(out_dir, exist_ok=True)

        safe_metric = rms_metric.replace(" ", "_").replace("/", "_")
        safe_prefix = title_prefix.replace(" ", "_").replace("/", "_")
        fname = f"{safe_prefix}{safe_metric}_slope_summary.png"
        saved_path = os.path.join(out_dir, fname)
        plt.savefig(saved_path, dpi=200)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path

    
# =============================================================================
# Runner
# =============================================================================

def run_emg_rms_fatigue(
    *,
    df_mvic_full: pd.DataFrame,
    df_mvdc_full: pd.DataFrame,
    results_paths: Dict[str, str],
    cfg: Optional[EMGRMSFatigueConfig] = None,
    participant_code: str = "",
    visit: str = "",
    mvic_cols: Optional[List[str]] = None,
    mvdc_cols: Optional[List[str]] = None,
    tag: str = "",
) -> Dict[str, Any]:
    """
    Computes fatigue descriptors for MVIC and MVDC RMS metrics across sets.

    Saves:
    - {tag}MVIC_RMS_fatigue_summary.csv
    - {tag}MVDC_RMS_fatigue_summary.csv
    - (optional) {tag}RMS_fatigue_long.csv
    - (optional) per-metric plots in results_fatigue
    """
    if cfg is None:
        cfg = EMGRMSFatigueConfig()

    out_dir = _ensure_dir(_get_results_dir(results_paths))
    saved_files: List[str] = []

    mvic_cols = MVIC_COLS_DEFAULT if mvic_cols is None else mvic_cols
    mvdc_cols = MVDC_COLS_DEFAULT if mvdc_cols is None else mvdc_cols

    df_mvic_fatigue = build_fatigue_table(df_mvic_full, set_col="MVIC Set", metric_cols=mvic_cols)
    df_mvdc_fatigue = build_fatigue_table(df_mvdc_full, set_col="MVDC Set", metric_cols=mvdc_cols)

    for df in (df_mvic_fatigue, df_mvdc_fatigue):
        df.insert(0, "Visit", visit)
        df.insert(0, "Participant", participant_code)

    mvic_csv = os.path.join(out_dir, f"{tag}MVIC_RMS_fatigue_summary.csv")
    mvdc_csv = os.path.join(out_dir, f"{tag}MVDC_RMS_fatigue_summary.csv")
    df_mvic_fatigue.to_csv(mvic_csv, index=False)
    df_mvdc_fatigue.to_csv(mvdc_csv, index=False)
    saved_files.extend([mvic_csv, mvdc_csv])

    df_long = None
    if cfg.save_long_tables:
        mvic_long = build_long_table(df_mvic_full, set_col="MVIC Set", metric_cols=mvic_cols, group_name="MVIC")
        mvdc_long = build_long_table(df_mvdc_full, set_col="MVDC Set", metric_cols=mvdc_cols, group_name="MVDC")
        df_long = pd.concat([mvic_long, mvdc_long], ignore_index=True)
        long_csv = os.path.join(out_dir, f"{tag}RMS_fatigue_long.csv")
        df_long.to_csv(long_csv, index=False)
        saved_files.append(long_csv)

    if cfg.make_plots:
        for c in mvic_cols:
            if c not in df_mvic_full.columns:
                continue
            out_png = os.path.join(out_dir, f"{tag}MVIC_{_sanitise_filename(c)}_vs_set.png") if cfg.save_plots else None
            plot_metric_over_sets(
                df_mvic_full,
                set_col="MVIC Set",
                metric_col=c,
                title=f"{participant_code} {visit} MVIC: {c}",
                out_png=out_png,
                show=cfg.show_plots,
                dpi=cfg.dpi,
            )
            if out_png:
                saved_files.append(out_png)

        for c in mvdc_cols:
            if c not in df_mvdc_full.columns:
                continue
            out_png = os.path.join(out_dir, f"{tag}MVDC_{_sanitise_filename(c)}_vs_set.png") if cfg.save_plots else None
            plot_metric_over_sets(
                df_mvdc_full,
                set_col="MVDC Set",
                metric_col=c,
                title=f"{participant_code} {visit} MVDC: {c}",
                out_png=out_png,
                show=cfg.show_plots,
                dpi=cfg.dpi,
            )
            if out_png:
                saved_files.append(out_png)

    return {
        "df_mvic_fatigue": df_mvic_fatigue,
        "df_mvdc_fatigue": df_mvdc_fatigue,
        "df_long": df_long,
        "results_dir": out_dir,
        "saved_files": saved_files,
    }
