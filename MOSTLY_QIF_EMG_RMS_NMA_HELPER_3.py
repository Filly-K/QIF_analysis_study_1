"""
MOSTLY_QIF_EMG_RMS_NMA_HELPER

Helper utilities for comparing NMA MVIC vs NMA MVDC RMS metrics
and visualising RMS / normalised RMS time-series.

Design rules (per manual pipeline):
- "MVIC Set" and "MVDC Set" are just the NMA index (1..N)
- MVIC mean RMS values are REAL and must be kept
- MVDC mean RMS values do not exist → filled with 0.0
- Safe against missing columns
- SAVES outputs + plots to results_paths['results_fatigue'] (per user request)
"""

from __future__ import annotations

from MOSTLY_QIF_EMG_M_WAVE_NORMAL_3 import (
    build_set_time_ranges,
    _find_time_for_label,
)

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Union, Any, Optional


# =============================================================================
# Column conventions
# =============================================================================

MVIC_METRICS = [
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

# Map MVIC-style metric names to MVDC column names (MVDC lacks Mean RMS)
MVDC_METRICS_MAP = {
    "Max_Mean Proximal RMS (mV)": "MVDC Max_Mean Proximal RMS (mV)",
    "Max_Mean Distal RMS (mV)":   "MVDC Max_Mean Distal RMS (mV)",
    "Max_Mean Bipolar RMS (mV)":  "MVDC Max_Mean Bipolar RMS (mV)",
    "Peak Proximal RMS (mV)":     "MVDC Peak Proximal RMS (mV)",
    "Peak Distal RMS (mV)":       "MVDC Peak Distal RMS (mV)",
    "Peak Bipolar RMS (mV)":      "MVDC Peak Bipolar RMS (mV)",
}


# =============================================================================
# Utilities
# =============================================================================

def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def as_single_row_df(x: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
    """Ensure Series or DataFrame becomes a 1-row DataFrame."""
    if isinstance(x, pd.Series):
        return x.to_frame().T.reset_index(drop=True)
    if isinstance(x, pd.DataFrame):
        # allow 1-row df or multi-row df; caller may have already filtered
        return x.reset_index(drop=True)
    raise TypeError("Expected Series or DataFrame")


def _safe_val(df: pd.DataFrame, idx: int, col: str) -> float:
    if df is None or col is None or col not in df.columns or idx not in df.index:
        return np.nan
    return float(pd.to_numeric(df.loc[idx, col], errors="coerce"))


def _coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _get_results_dir(results_paths) -> str:
    """
    Accept either:
      - a directory path string (your normal pipeline style), OR
      - a dict with key 'results_fatigue'
    """
    if results_paths is None:
        raise ValueError("results_paths is None (expected str path or dict).")

    if isinstance(results_paths, str):
        return results_paths

    if isinstance(results_paths, dict) and "results_fatigue" in results_paths:
        return str(results_paths["results_fatigue"])

    raise KeyError("results_paths must be either a path string or a dict containing key 'results_fatigue'")


# =============================================================================
# Core builders
# =============================================================================

def build_paired_nma_table(
    df_MVIC_RMS: pd.DataFrame,
    df_MVDC_RMS: pd.DataFrame,
    *,
    fill_mvdc_means_zero: bool = True,
) -> pd.DataFrame:
    """
    Row i = NMA_i
    Columns = MVIC metrics + MVDC metrics (mean MVDC filled with 0.0)
    """

    mvic = df_MVIC_RMS.set_index("MVIC Set") if "MVIC Set" in df_MVIC_RMS.columns else df_MVIC_RMS.copy()
    mvdc = df_MVDC_RMS.set_index("MVDC Set") if "MVDC Set" in df_MVDC_RMS.columns else df_MVDC_RMS.copy()

    indices = sorted(set(mvic.index) | set(mvdc.index))
    rows: List[Dict[str, Any]] = []

    for i in indices:
        row: Dict[str, Any] = {"NMA_Index": int(i)}

        # MVIC metrics
        for m in MVIC_METRICS:
            row[f"MVIC {m}"] = _safe_val(mvic, i, m)

        # MVDC metrics (mean filled 0)
        for m in MVIC_METRICS:
            if m.startswith("Mean "):
                row[f"MVDC {m}"] = 0.0 if fill_mvdc_means_zero else np.nan
            else:
                mvdc_col = MVDC_METRICS_MAP.get(m)
                row[f"MVDC {m}"] = _safe_val(mvdc, i, mvdc_col)

        rows.append(row)

    return pd.DataFrame(rows).sort_values("NMA_Index").reset_index(drop=True)


def build_group_summary(
    df_MVIC_RMS: pd.DataFrame,
    df_MVDC_RMS: pd.DataFrame,
) -> pd.DataFrame:
    """Global summary across all MVICs and MVDCs."""

    rows = []

    # MVIC includes means
    for m in MVIC_METRICS:
        if m in df_MVIC_RMS.columns:
            s = _coerce_numeric(df_MVIC_RMS[m])
            rows.append({
                "Group": "MVIC",
                "Metric": m,
                "Mean": float(s.mean()),
                "Max": float(s.max()),
                "N": int(s.notna().sum()),
            })

    # MVDC only has mapped metrics (no mean RMS)
    for base_m, mvdc_m in MVDC_METRICS_MAP.items():
        if mvdc_m in df_MVDC_RMS.columns:
            s = _coerce_numeric(df_MVDC_RMS[mvdc_m])
            rows.append({
                "Group": "MVDC",
                "Metric": base_m,
                "Mean": float(s.mean()),
                "Max": float(s.max()),
                "N": int(s.notna().sum()),
            })

    return pd.DataFrame(rows)


def compare_top_rows(
    top_mvic: Union[pd.Series, pd.DataFrame],
    top_mvdc: Union[pd.Series, pd.DataFrame],
    *,
    fill_mvdc_means_zero: bool = True,
) -> pd.DataFrame:
    """Top MVIC vs Top MVDC comparison (MVDC means filled with 0.0)."""

    mvic = as_single_row_df(top_mvic)
    mvdc = as_single_row_df(top_mvdc)

    rows = []
    for m in MVIC_METRICS:
        mvic_val = float(pd.to_numeric(mvic[m].iloc[0], errors="coerce")) if m in mvic.columns else np.nan

        if m.startswith("Mean "):
            mvdc_val = 0.0 if fill_mvdc_means_zero else np.nan
        else:
            mvdc_col = MVDC_METRICS_MAP.get(m)
            mvdc_val = float(pd.to_numeric(mvdc[mvdc_col].iloc[0], errors="coerce")) if (mvdc_col in mvdc.columns) else np.nan

        rows.append({
            "Metric": m,
            "Top MVIC": mvic_val,
            "Top MVDC": mvdc_val,
            "MVDC - MVIC": (mvdc_val - mvic_val) if (np.isfinite(mvic_val) and np.isfinite(mvdc_val)) else np.nan,
        })

    return pd.DataFrame(rows)


def build_nma_rms_comparison(
    df_MVIC_RMS: pd.DataFrame,
    df_MVDC_RMS: pd.DataFrame,
    top_mvic: Union[pd.Series, pd.DataFrame],
    top_mvdc: Union[pd.Series, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """One-shot comparison builder."""
    return {
        "df_paired": build_paired_nma_table(df_MVIC_RMS, df_MVDC_RMS),
        "df_summary": build_group_summary(df_MVIC_RMS, df_MVDC_RMS),
        "df_top_compare": compare_top_rows(top_mvic, top_mvdc),
    }


# =============================================================================
# Saving helpers (per your request)
# =============================================================================

def save_comparison_outputs(
    pkg: Dict[str, pd.DataFrame],
    results_paths: Dict[str, str],
    *,
    tag: str = "",
) -> List[str]:
    """
    Saves:
      - df_paired.csv
      - df_summary.csv
      - df_top_compare.csv
    Returns list of saved file paths.
    """
    out_dir = _ensure_dir(_get_results_dir(results_paths))
    saved: List[str] = []

    def _save_df(df: pd.DataFrame, name: str):
        path = os.path.join(out_dir, f"{tag}{name}.csv")
        df.to_csv(path, index=False)
        saved.append(path)

    _save_df(pkg["df_paired"], "NMA_RMS_paired")
    _save_df(pkg["df_summary"], "NMA_RMS_summary")
    _save_df(pkg["df_top_compare"], "NMA_RMS_top_compare")

    return saved


# =============================================================================
# Plotting (UPDATED to your rules)
# =============================================================================

def plot_top_compare(
    df_top_compare: pd.DataFrame,
    *,
    results_paths: Optional[Dict[str, str]] = None,
    save: bool = True,
    show: bool = True,
    drop_mean: bool = False,
    tag: str = "",
) -> Optional[str]:
    """Bar comparison of top MVIC vs MVDC RMS metrics. Optionally saves to results_fatigue."""
    df = df_top_compare.copy()
    if drop_mean:
        df = df[~df["Metric"].str.startswith("Mean ")]

    x = np.arange(len(df))
    w = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, df["Top MVIC"], w, label="Top MVIC")
    ax.bar(x + w / 2, df["Top MVDC"], w, label="Top MVDC")

    ax.set_xticks(x)
    ax.set_xticklabels(df["Metric"], rotation=45, ha="right")
    ax.set_ylabel("RMS (mV)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(edgecolor="black", loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()

    saved_path = None
    if save and results_paths is not None:
        out_dir = _ensure_dir(_get_results_dir(results_paths))
        saved_path = os.path.join(out_dir, f"{tag}TOP_MVIC_vs_TOP_MVDC_RMS.png")
        plt.savefig(saved_path, dpi=200)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def plot_norm_timeseries_existing(
    df_emg_amp_rms_norm: pd.DataFrame,
    *,
    channel: str,
    norm_col: str,
    time_col: str = "time_s",
    results_paths: Optional[Dict[str, str]] = None,
    save: bool = True,
    show: bool = True,
    tag: str = "",
):
    """
    YOUR RULES:
    - plot only ONE normalisation column per plot
    - two y-axes:
        left: RMS (mV)
        right: Normalised RMS (%)
    - saves to results_paths['results_fatigue'] if provided
    """

    raw_col = f"{channel} EMG_RMS"
    if raw_col not in df_emg_amp_rms_norm.columns:
        raise KeyError(f"Missing raw RMS column: '{raw_col}'")

    if norm_col not in df_emg_amp_rms_norm.columns:
        raise KeyError(f"Missing normalisation column: '{norm_col}'")

    if time_col not in df_emg_amp_rms_norm.columns:
        raise KeyError(f"Missing time column: '{time_col}'")

    t = df_emg_amp_rms_norm[time_col]
    rms = df_emg_amp_rms_norm[raw_col]
    norm = df_emg_amp_rms_norm[norm_col]

    fig, ax1 = plt.subplots(figsize=(12, 4))

    # Left axis: RMS (mV) — keep your “manual pipeline vibe” (blue-ish default)
    ax1.plot(t, rms, linewidth=0.8, alpha=0.85, label=raw_col, color="blue")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("EMG RMS (mV)")
    ax1.set_ylim(0, rms.max() + 100)
    ax1.grid(True, alpha=0.25)

    # Right axis: Normalised (%)
    ax2 = ax1.twinx()
    ax2.plot(t, norm, linewidth=0.8, alpha=0.85, label=norm_col, color="aquamarine")
    ax2.set_ylabel("Normalised RMS (%)")
    ax2.set_ylim(0, norm.max() + 400)

    # Legend combined
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        edgecolor="black",
        loc="upper left",
        bbox_to_anchor=(1.05, 1),
    )

    plt.title(f"{channel} RMS vs {norm_col}")
    plt.tight_layout()

    saved_path = None
    if save and results_paths is not None:
        out_dir = _ensure_dir(_get_results_dir(results_paths))
        safe_norm = norm_col.replace(" ", "_").replace("/", "_")
        saved_path = os.path.join(out_dir, f"{tag}{channel}_RMS_vs_{safe_norm}.png")
        plt.savefig(saved_path, dpi=200)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path
    
    
def get_norm_columns(
    df: pd.DataFrame,
    *,
    channel: str,
) -> list[str]:
    """
    Return all normalisation columns for a given EMG channel.
    """
    out = []
    for c in df.columns:
        if channel in c and (
            "Norm" in c or "Normal" in c
        ):
            out.append(c)
    return sorted(out)


def plot_norm_comparison_by_set(
    df_emg_amp_rms_norm: pd.DataFrame,
    df_emg_m_wave_norm: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    *,
    norm_col: str,
    channel: str = "Bipolar",          # "Proximal" | "Distal" | "Bipolar"
    mwave_mode: str = "first",         # "first" | "full"
    m_convert_ratio: float = 300,
    time_col: str = "time_s",
    comment_col: str = "comments",
    results_paths: Optional[Dict[str, str]] = None,
    save: bool = True,
    show: bool = True,
    tag: str = "",
    dpi: int = 200,
):
    """
    Compare set-wise:
      - Raw RMS (mV) from df_emg_amp_rms_norm (left y-axis)
      - RMS normalised column from df_emg_amp_rms_norm (right y-axis, %)
      - M-wave normalised RMS from df_emg_m_wave_norm (right y-axis, converted to %)

    Slicing is done ONLY via set_time_ranges from df_qif_comments (set_{i}_start/end),
    because df_emg_amp_rms_norm does not have a Set column.
    """

    # Build set windows from comments (re-use your existing build_set_time_ranges if available)
    set_time_ranges = build_set_time_ranges(
        df_qif_comments,
        time_col=time_col,
        comment_col=comment_col,
        verbose=True,
    )

    raw_col = f"{channel} EMG_RMS"
    mwave_col = f"{channel} EMG_RMS_mwave_{mwave_mode}_norm"

    # Checks
    for c in [time_col, raw_col, norm_col]:
        if c not in df_emg_amp_rms_norm.columns:
            raise KeyError(f"df_emg_amp_rms_norm missing '{c}'")
    for c in [time_col, mwave_col]:
        if c not in df_emg_m_wave_norm.columns:
            raise KeyError(f"df_emg_m_wave_norm missing '{c}'")

    out_dir = None
    if save and results_paths is not None:
        out_dir = _ensure_dir(_get_results_dir(results_paths))

    saved = []

    for set_idx, (st, en) in sorted(set_time_ranges.items()):
        # Slice RMS df by time
        seg_rms = df_emg_amp_rms_norm.loc[
            (df_emg_amp_rms_norm[time_col] >= st) & (df_emg_amp_rms_norm[time_col] <= en)
        ].copy()
        if seg_rms.empty:
            continue

        # Slice M-wave df by time window too (and optionally Set if present)
        seg_mw = df_emg_m_wave_norm.loc[
            (df_emg_m_wave_norm[time_col] >= st) & (df_emg_m_wave_norm[time_col] <= en)
        ].copy()
        if seg_mw.empty:
            continue

        t = pd.to_numeric(seg_rms[time_col], errors="coerce").to_numpy()
        rms_raw = pd.to_numeric(seg_rms[raw_col], errors="coerce").to_numpy()
        rms_norm = pd.to_numeric(seg_rms[norm_col], errors="coerce").to_numpy()

        t2 = pd.to_numeric(seg_mw[time_col], errors="coerce").to_numpy()
        mw_norm = pd.to_numeric(seg_mw[mwave_col], errors="coerce").to_numpy()
        mw_norm_pct = m_convert_ratio * mw_norm  # convert ratio -> %

        fig, ax1 = plt.subplots(figsize=(12, 4))

        # Left axis: raw RMS (mV) — keep your manual vibe
        ax1.plot(t, rms_raw, linewidth=0.8, alpha=0.85, label=raw_col, color="blue")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("EMG RMS (mV)")
        ax1.set_ylim(0, rms_raw.max() + 100)
        ax1.grid(True, alpha=0.25)

        # Right axis: both normalisations (%)
        ax2 = ax1.twinx()
        ax2.plot(t, rms_norm, linewidth=0.9, alpha=0.85, label=norm_col, color="aquamarine")
        ax2.plot(t2, mw_norm_pct, linewidth=0.9, alpha=0.85, label=mwave_col + f" x {m_convert_ratio}", color="darkgreen")
        ax2.set_ylabel("Normalised (%)")
        ax2.set_ylim(0, 130)

        # Legend combined
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(
            lines1 + lines2,
            labels1 + labels2,
            edgecolor="black",
            loc="upper left",
            bbox_to_anchor=(1.05, 1),
        )

        plt.title(f"{channel} — Set {set_idx}: RMS vs {norm_col} vs M-wave ({mwave_mode})")
        plt.tight_layout()

        if out_dir:
            safe_norm = norm_col.replace(" ", "_").replace("/", "_")
            fname = f"{tag}{channel}_Set{set_idx}_RMS_vs_{safe_norm}_vs_MWAVE_{mwave_mode}.png"
            p = os.path.join(out_dir, fname)
            plt.savefig(p, dpi=dpi, bbox_inches="tight")
            saved.append(p)

        if show:
            plt.show()
        else:
            plt.close(fig)

    return saved
