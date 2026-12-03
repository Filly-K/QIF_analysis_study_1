# MOSTLY_QIF_EMG_M_WAVE_EXPLORE_FIXED_NO_DERIVE.py
# ------------------------------------------------------------
# Explore EMG M-wave metrics across Baseline + QIF UT sets using linear regression.
#
# IMPORTANT:
#   - This version does NOT derive *_Full metrics internally.
#   - Provide an input dataframe that already contains the desired columns,
#     e.g. df_M_wave_complete_results_full from MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS.
#
# Keeps the existing plotting colour scheme used in the original EXPLORE module:
#   - single-metric plot: black (with baseline) + grey (QIF only)
#   - twin-y: amplitude royalblue/lightskyblue + AUC darkgreen/limegreen
# ------------------------------------------------------------

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# =============================================================================
# Data containers
# =============================================================================

@dataclass
class RegressionResult:
    metric: str
    n: int
    slope_per_set: float
    intercept: float
    r: float
    r2: float
    p_value: float
    stderr: float
    includes_baseline: bool


# =============================================================================
# Helpers
# =============================================================================

def _ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _as_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def _metric_units_default(metric: str) -> str:
    m = metric.lower()
    if "amplitude" in m:
        return "mV"
    if "auc" in m:
        return "mV·s"
    if "latency" in m:
        return "ms"
    if "velocity" in m or "m_per_s" in m or "m/s" in m:
        return "m/s"
    return ""


def _fit_linregress(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, float]:
    res = stats.linregress(x, y)
    return float(res.slope), float(res.intercept), float(res.rvalue), float(res.pvalue), float(res.stderr)


def _build_x(df: pd.DataFrame, set_col: str) -> np.ndarray:
    if set_col in df.columns:
        x = pd.to_numeric(df[set_col], errors="coerce").to_numpy(dtype=float)
    else:
        x = np.arange(len(df), dtype=float)
    return x


def _split_baseline(
    df: pd.DataFrame,
    set_col: str,
    baseline_set_value: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df_with_baseline, df_without_baseline)."""
    if set_col not in df.columns:
        df_full = df.copy()
        df_no_base = df.iloc[1:].copy() if len(df) > 1 else df.iloc[0:0].copy()
        return df_full, df_no_base

    df_full = df.copy()
    df_no_base = df[df[set_col] != baseline_set_value].copy()
    return df_full, df_no_base


def _make_set_labels(
    df: pd.DataFrame,
    set_col: str,
    baseline_label: str = "Baseline",
    baseline_set_value: int = 0,
) -> List[str]:
    if set_col in df.columns:
        labels: List[str] = []
        for v in df[set_col].tolist():
            if pd.isna(v):
                labels.append("")
            elif int(v) == baseline_set_value:
                labels.append(baseline_label)
            else:
                labels.append(str(int(v)))
        return labels
    return [baseline_label] + [str(i) for i in range(1, len(df))]


def _resolve_full_metric_names(df: pd.DataFrame) -> Dict[str, str]:
    """Map logical keys to actual column names for FULL metrics.

    Returns keys:
        proximal_amp, proximal_auc, distal_amp, distal_auc, bipolar_amp, bipolar_auc
    Values are column names or '' if missing.
    """
    mapping = {
        "proximal_amp": "Proximal_Amplitude_Full (mV)" if "Proximal_Amplitude_Full (mV)" in df.columns else "",
        "proximal_auc": "Proximal_AUC_Full" if "Proximal_AUC_Full" in df.columns else "",
        "distal_amp": "Distal_Amplitude_Full (mV)" if "Distal_Amplitude_Full (mV)" in df.columns else "",
        "distal_auc": "Distal_AUC_Full" if "Distal_AUC_Full" in df.columns else "",
        "bipolar_amp": "Bipolar_Amplitude_Full (mV)" if "Bipolar_Amplitude_Full (mV)" in df.columns else "",
        "bipolar_auc": "Bipolar_AUC_Full" if "Bipolar_AUC_Full" in df.columns else "",
    }
    return mapping


# =============================================================================
# Core: single-metric regression + plot
# =============================================================================

def regression_with_and_without_baseline(
    df: pd.DataFrame,
    metric: str,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    baseline_label: str = "Baseline",
    metric_units: Optional[str] = None,
    title_prefix: str = "M-wave",
    save_dir: Optional[str] = None,
    filename_prefix: str = "M_wave",
    dpi: int = 150,
    show: bool = True,
) -> Dict[str, Any]:
    """Fit linear regression of `metric` vs set twice (with baseline & QIF-only) and plot."""
    if metric not in df.columns:
        return {"df_reg": pd.DataFrame(), "fig": None, "ax": None, "error": f"Missing column: {metric}"}

    df_metric = df.copy()

    # Split baseline
    df_full, df_no_base = _split_baseline(df_metric, set_col=set_col, baseline_set_value=baseline_set_value)

    # Arrays
    x_full = _build_x(df_full, set_col=set_col)
    y_full = _as_float_series(df_full[metric]).to_numpy()

    x_nb = _build_x(df_no_base, set_col=set_col)
    y_nb = _as_float_series(df_no_base[metric]).to_numpy()

    # Drop NaNs pairwise
    m_full = np.isfinite(x_full) & np.isfinite(y_full)
    x_full2, y_full2 = x_full[m_full], y_full[m_full]

    m_nb = np.isfinite(x_nb) & np.isfinite(y_nb)
    x_nb2, y_nb2 = x_nb[m_nb], y_nb[m_nb]

    rows: List[RegressionResult] = []

    # With baseline
    if len(x_full2) >= 2:
        slope, intercept, r, p, stderr = _fit_linregress(x_full2, y_full2)
        rows.append(RegressionResult(metric, int(len(x_full2)), slope, intercept, r, r * r, p, stderr, True))

    # Without baseline
    if len(x_nb2) >= 2:
        slope2, intercept2, r2, p2, stderr2 = _fit_linregress(x_nb2, y_nb2)
        rows.append(RegressionResult(metric, int(len(x_nb2)), slope2, intercept2, r2, r2 * r2, p2, stderr2, False))

    df_reg = pd.DataFrame([r.__dict__ for r in rows])

    # Naming preference: make the QIF-only regression row visually distinct
    if not df_reg.empty and {"includes_baseline", "metric"}.issubset(df_reg.columns):
        mask = df_reg["includes_baseline"] == False
        df_reg.loc[mask, "metric"] = "QIF_" + df_reg.loc[mask, "metric"].astype(str)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Scatter
    ax.scatter(x_full2, y_full2, s=90, color="midnightblue", label=f"{metric} (with baseline)")

    # With baseline line
    if len(x_full2) >= 2:
        rr = df_reg[df_reg["includes_baseline"] == True].iloc[0]
        xx = np.linspace(float(np.nanmin(x_full2)), float(np.nanmax(x_full2)), 100)
        ax.plot(xx, rr["slope_per_set"] * xx + rr["intercept"], linestyle="-", color='midnightblue',
                label=f"With baseline: slope={rr['slope_per_set']:.4g}/set, r={rr['r']:.2f}")

    # QIF-only scatter
    if len(x_nb2) > 0:
        ax.scatter(x_nb2, y_nb2, s=90, color="lightskyblue", label=f"{metric} (QIF only)")

    # QIF-only line
    if len(x_nb2) >= 2:
        rr2 = df_reg[df_reg["includes_baseline"] == False].iloc[0]
        xx = np.linspace(float(np.nanmin(x_nb2)), float(np.nanmax(x_nb2)), 100)
        ax.plot(xx, rr2["slope_per_set"] * xx + rr2["intercept"], linestyle="-", color='lightskyblue',
                label=f"QIF only: slope={rr2['slope_per_set']:.4g}/set, r={rr2['r']:.2f}")

    units = metric_units if metric_units is not None else _metric_units_default(metric)
    ax.set_title(f"{title_prefix}: {metric} vs Set\nRegression with and without baseline", fontweight="bold")
    ax.set_xlabel("Set")
    ax.set_ylabel(f"{metric} ({units})" if units else metric)

    # x tick labels
    if set_col in df_full.columns:
        ordered = df_full[[set_col]].copy()
        ordered[set_col] = pd.to_numeric(ordered[set_col], errors="coerce")
        ordered = ordered.dropna().sort_values(set_col)
        x_ticks = ordered[set_col].to_numpy(dtype=float)
        labels = [baseline_label if int(v) == baseline_set_value else str(int(v)) for v in x_ticks]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(labels)
    else:
        labels = _make_set_labels(df_full, set_col=set_col, baseline_label=baseline_label, baseline_set_value=baseline_set_value)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)

    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, framealpha=1.0)
    plt.tight_layout()

    out_path = None
    if save_dir:
        _ensure_dir(save_dir)
        safe_metric = re.sub(r"[^A-Za-z0-9_\-]+", "_", metric)
        out_path = os.path.join(save_dir, f"{filename_prefix}_{safe_metric}_regression.png")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {"df_reg": df_reg, "fig": fig, "ax": ax, "figure_path": out_path}


# =============================================================================
# Core: combined plots (twin y-axes) for full amplitude + full AUC
# =============================================================================

def twin_y_amp_auc_regression(
    df: pd.DataFrame,
    amp_metric: str,
    auc_metric: str,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    baseline_label: str = "Baseline",
    title: str = "M-wave Full Amplitude and AUC",
    amp_units: str = "mV",
    auc_units: str = "mV·s",
    save_dir: Optional[str] = None,
    filename: str = "M_wave_fullAmp_fullAUC_twinY.png",
    dpi: int = 150,
    show: bool = True,
) -> Dict[str, Any]:
    """Twin-y plot: amplitude (left) and AUC (right) with with/without baseline regressions."""
    missing = [c for c in [amp_metric, auc_metric] if c not in df.columns]
    if missing:
        return {"fig": None, "ax1": None, "ax2": None, "error": f"Missing columns: {missing}"}

    df_full, df_no_base = _split_baseline(df, set_col=set_col, baseline_set_value=baseline_set_value)

    def _fit(df_in: pd.DataFrame, metric: str) -> Optional[RegressionResult]:
        x = _build_x(df_in, set_col)
        y = _as_float_series(df_in[metric]).to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        x2, y2 = x[m], y[m]
        if len(x2) < 2:
            return None
        slope, intercept, r, p, stderr = _fit_linregress(x2, y2)
        return RegressionResult(metric, int(len(x2)), slope, intercept, r, r * r, p, stderr, df_in is df_full)

    amp_full = _fit(df_full, amp_metric)
    amp_nb = _fit(df_no_base, amp_metric)
    auc_full = _fit(df_full, auc_metric)
    auc_nb = _fit(df_no_base, auc_metric)

    x_full = _build_x(df_full, set_col)
    y_amp_full = _as_float_series(df_full[amp_metric]).to_numpy()
    y_auc_full = _as_float_series(df_full[auc_metric]).to_numpy()

    x_nb = _build_x(df_no_base, set_col)
    y_amp_nb = _as_float_series(df_no_base[amp_metric]).to_numpy()
    y_auc_nb = _as_float_series(df_no_base[auc_metric]).to_numpy()

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax2 = ax1.twinx()

    # Amplitude (existing colour scheme)
    m1 = np.isfinite(x_full) & np.isfinite(y_amp_full)
    ax1.scatter(x_full[m1], y_amp_full[m1], s=80, color="royalblue", label=f"{amp_metric} (with baseline)")
    if amp_full and np.any(m1):
        xx = np.linspace(float(np.nanmin(x_full[m1])), float(np.nanmax(x_full[m1])), 100)
        ax1.plot(xx, amp_full.slope_per_set * xx + amp_full.intercept, color="royalblue",
                 label=f"Amp (with baseline): slope={amp_full.slope_per_set:.4g} {amp_units}/set, r={amp_full.r:.2f}")

    m2 = np.isfinite(x_nb) & np.isfinite(y_amp_nb)
    ax1.scatter(x_nb[m2], y_amp_nb[m2], s=80, color="lightskyblue", label=f"{amp_metric} (QIF only)")
    if amp_nb and np.any(m2):
        xx = np.linspace(float(np.nanmin(x_nb[m2])), float(np.nanmax(x_nb[m2])), 100)
        ax1.plot(xx, amp_nb.slope_per_set * xx + amp_nb.intercept, color="lightskyblue",
                 label=f"Amp (QIF only): slope={amp_nb.slope_per_set:.4g} {amp_units}/set, r={amp_nb.r:.2f}")

    ax1.set_ylabel(f"Amplitude ({amp_units})")
    ax1.set_xlabel("Set")

    # AUC (existing colour scheme)
    m3 = np.isfinite(x_full) & np.isfinite(y_auc_full)
    ax2.scatter(x_full[m3], y_auc_full[m3], s=80, color="darkgreen", label=f"{auc_metric} (with baseline)")
    if auc_full and np.any(m3):
        xx = np.linspace(float(np.nanmin(x_full[m3])), float(np.nanmax(x_full[m3])), 100)
        ax2.plot(xx, auc_full.slope_per_set * xx + auc_full.intercept, color="darkgreen",
                 label=f"AUC (with baseline): slope={auc_full.slope_per_set:.4g} {auc_units}/set, r={auc_full.r:.2f}")

    m4 = np.isfinite(x_nb) & np.isfinite(y_auc_nb)
    ax2.scatter(x_nb[m4], y_auc_nb[m4], s=80, color="limegreen", label=f"{auc_metric} (QIF only)")
    if auc_nb and np.any(m4):
        xx = np.linspace(float(np.nanmin(x_nb[m4])), float(np.nanmax(x_nb[m4])), 100)
        ax2.plot(xx, auc_nb.slope_per_set * xx + auc_nb.intercept, color="limegreen",
                 label=f"AUC (QIF only): slope={auc_nb.slope_per_set:.4g} {auc_units}/set, r={auc_nb.r:.2f}")

    ax2.set_ylabel(f"AUC ({auc_units})")

    # x ticks
    if set_col in df_full.columns:
        ordered = df_full[[set_col]].copy()
        ordered[set_col] = pd.to_numeric(ordered[set_col], errors="coerce")
        ordered = ordered.dropna().sort_values(set_col)
        x_ticks = ordered[set_col].to_numpy(dtype=float)
        labels = [baseline_label if int(v) == baseline_set_value else str(int(v)) for v in x_ticks]
        ax1.set_xticks(x_ticks)
        ax1.set_xticklabels(labels)

    ax1.grid(alpha=0.3)
    ax1.set_title(title, fontweight="bold")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, framealpha=1.0, loc="upper right", ncol=2)

    plt.tight_layout()

    out_path = None
    if save_dir:
        _ensure_dir(save_dir)
        out_path = os.path.join(save_dir, filename)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    # Regression table
    reg_rows: List[Dict[str, Any]] = []
    for rr in [amp_full, amp_nb, auc_full, auc_nb]:
        if rr:
            reg_rows.append(rr.__dict__)
    df_reg = pd.DataFrame(reg_rows)

    return {"df_reg": df_reg, "fig": fig, "ax1": ax1, "ax2": ax2, "figure_path": out_path}


# =============================================================================
# Runner
# =============================================================================

def run_emg_m_wave_explore(
    df_M_wave_complete_results_full: pd.DataFrame,
    results_ut: Optional[str] = None,
    metrics: Optional[List[str]] = None,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    baseline_label: str = "Baseline",
    metric_units: Optional[Dict[str, str]] = None,
    make_twinY_plots: bool = True,
    show: bool = True,
    save: bool = True,
    dpi: int = 150,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Explore M-wave metrics across sets.

    This runner expects `df_M_wave_complete_results_full` already contains:

        Proximal_Amplitude_First (mV)
        Proximal_Amplitude_Second (mV)
        Proximal_AUC_First
        Proximal_AUC_Second
        Distal_Amplitude_First (mV)
        Distal_Amplitude_Second (mV)
        Distal_AUC_First
        Distal_AUC_Second
        Bipolar_Amplitude_First (mV)
        Bipolar_Amplitude_Second (mV)
        Bipolar_AUC_First
        Bipolar_AUC_Second
        Proximal_Amplitude_Full (mV)
        Proximal_AUC_Full
        Distal_Amplitude_Full (mV)
        Distal_AUC_Full
        Bipolar_Amplitude_Full (mV)
        Bipolar_AUC_Full

    (Any subset is fine; missing metrics are reported.)
    """

    if metrics is None:
        metrics = [
            # Proximal
            "Proximal_Amplitude_First (mV)",
            "Proximal_Amplitude_Second (mV)",
            "Proximal_AUC_First",
            "Proximal_AUC_Second",
            "Proximal_Amplitude_Full (mV)",
            "Proximal_AUC_Full",
            # Distal
            "Distal_Amplitude_First (mV)",
            "Distal_Amplitude_Second (mV)",
            "Distal_AUC_First",
            "Distal_AUC_Second",
            "Distal_Amplitude_Full (mV)",
            "Distal_AUC_Full",
            # Bipolar
            "Bipolar_Amplitude_First (mV)",
            "Bipolar_Amplitude_Second (mV)",
            "Bipolar_AUC_First",
            "Bipolar_AUC_Second",
            "Bipolar_Amplitude_Full (mV)",
            "Bipolar_AUC_Full",
        ]

    df_work = df_M_wave_complete_results_full.copy()
    metric_units = metric_units or {}

    save_dir = results_ut if (save and results_ut) else None
    if save_dir:
        _ensure_dir(save_dir)

    all_rows: List[pd.DataFrame] = []
    fig_paths: Dict[str, str] = {}
    missing: List[str] = []

    for metric in metrics:
        if metric not in df_work.columns:
            missing.append(metric)
            continue

        units = metric_units.get(metric)
        out = regression_with_and_without_baseline(
            df=df_work,
            metric=metric,
            set_col=set_col,
            baseline_set_value=baseline_set_value,
            baseline_label=baseline_label,
            metric_units=units,
            title_prefix="EMG M-wave",
            save_dir=save_dir,
            filename_prefix="M_wave",
            dpi=dpi,
            show=show,
        )

        df_reg = out.get("df_reg")
        if isinstance(df_reg, pd.DataFrame) and not df_reg.empty:
            all_rows.append(df_reg)

        if out.get("figure_path"):
            fig_paths[metric] = out["figure_path"]

        if verbose and isinstance(df_reg, pd.DataFrame) and not df_reg.empty:
            for _, r in df_reg.iterrows():
                tag = "with baseline" if bool(r["includes_baseline"]) else "QIF only"
                print(
                    f"[{metric}] {tag}: slope={r['slope_per_set']:.6g}/set, r={r['r']:.3f}, "
                    f"p={r['p_value']:.3g}, n={int(r['n'])}"
                )

    regression_table = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()

    # Save regression table
    reg_path = None
    if save_dir and not regression_table.empty:
        reg_path = os.path.join(save_dir, "M_wave_regression_summary.csv")
        regression_table.to_csv(reg_path, index=False)

    # Twin-Y combined regressions (Full Amp + Full AUC)
    twinY_out: Dict[str, Any] = {}
    if make_twinY_plots:
        names = _resolve_full_metric_names(df_work)

        # Proximal
        if names["proximal_amp"] and names["proximal_auc"]:
            twinY_out["proximal_full"] = twin_y_amp_auc_regression(
                df=df_work,
                amp_metric=names["proximal_amp"],
                auc_metric=names["proximal_auc"],
                set_col=set_col,
                baseline_set_value=baseline_set_value,
                baseline_label=baseline_label,
                title="Proximal M-wave Full Amplitude and Full AUC",
                amp_units=metric_units.get(names["proximal_amp"], "mV"),
                auc_units=metric_units.get(names["proximal_auc"], "mV·s"),
                save_dir=save_dir,
                filename="M_wave_Proximal_FullAmp_FullAUC_twinY.png",
                dpi=dpi,
                show=show,
            )

        # Distal
        if names["distal_amp"] and names["distal_auc"]:
            twinY_out["distal_full"] = twin_y_amp_auc_regression(
                df=df_work,
                amp_metric=names["distal_amp"],
                auc_metric=names["distal_auc"],
                set_col=set_col,
                baseline_set_value=baseline_set_value,
                baseline_label=baseline_label,
                title="Distal M-wave Full Amplitude and Full AUC",
                amp_units=metric_units.get(names["distal_amp"], "mV"),
                auc_units=metric_units.get(names["distal_auc"], "mV·s"),
                save_dir=save_dir,
                filename="M_wave_Distal_FullAmp_FullAUC_twinY.png",
                dpi=dpi,
                show=show,
            )

        # Bipolar
        if names["bipolar_amp"] and names["bipolar_auc"]:
            twinY_out["bipolar_full"] = twin_y_amp_auc_regression(
                df=df_work,
                amp_metric=names["bipolar_amp"],
                auc_metric=names["bipolar_auc"],
                set_col=set_col,
                baseline_set_value=baseline_set_value,
                baseline_label=baseline_label,
                title="Bipolar M-wave Full Amplitude and Full AUC",
                amp_units=metric_units.get(names["bipolar_amp"], "mV"),
                auc_units=metric_units.get(names["bipolar_auc"], "mV·s"),
                save_dir=save_dir,
                filename="M_wave_Bipolar_FullAmp_FullAUC_twinY.png",
                dpi=dpi,
                show=show,
            )

    if verbose:
        print("\n" + "=" * 70)
        print("M-WAVE EXPLORE COMPLETE")
        if missing:
            print(f"Missing metrics ({len(missing)}): {missing}")
        if reg_path:
            print(f"Regression summary saved: {reg_path}")
        if save_dir and fig_paths:
            print(f"Saved {len(fig_paths)} regression figures to: {save_dir}")
        print("=" * 70)

    return {
        "regression_table": regression_table,
        "regression_csv": reg_path,
        "missing_metrics": missing,
        "fig_paths": fig_paths,
        "twinY": twinY_out,
    }
