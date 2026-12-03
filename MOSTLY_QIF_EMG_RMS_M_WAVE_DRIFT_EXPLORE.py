"""
MOSTLY_QIF_EMG_RMS_M_WAVE_DRIFT_EXPLORE_v2.py

Exploration + visualisation utilities for M-wave normalised RMS drift tables,
where the drift table columns already encode:
- MWAVE type (FIRST/FULL)
- Channel (Proximal/Distal/Bipolar)
- Drift metric (Δ5/Δ10/ΔHalf as %)
- RMS metric (Mean/Peak/Max0.2s)

Example column:
  "M_WAVE_FIRST Proximal - ΔHalf (%) (Mean)"

This module focuses ONLY on % delta drift metrics (Δ5/Δ10/ΔHalf) to avoid:
- empty heatmaps from incorrect name construction
- uninformative absolute drift slopes on tiny MWAVE-normalised signals
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ---------------------------
# Helpers
# ---------------------------

def _safe_makedirs(path: Optional[str]) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _sanitize_filename(s: str) -> str:
    return (
        s.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("%", "pct")
        .replace(":", "")
        .replace("|", "_")
    )


def set_plot_style(dpi: int = 110, font_size: int = 10) -> None:
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["font.size"] = font_size


def _get_sets(results_df: pd.DataFrame) -> pd.Series:
    if "Set" in results_df.columns:
        return pd.to_numeric(results_df["Set"], errors="coerce")
    return pd.Series(np.arange(1, len(results_df) + 1), name="Set")


def build_mwave_col(
    mwave_tag: str, channel: str, drift_metric: str, metric: str
) -> str:
    """
    Column builder for MWAVE drift tables.

    drift_metric supported:
      - "Δ5 (%)" | "Δ10 (%)" | "ΔHalf (%)"
      - "Drift Slope"
    """
    drift_metric = drift_metric.strip()

    if drift_metric == "Drift Slope":
        return f"{mwave_tag} {channel} - Drift Slope ({metric})"

    # percent deltas
    return f"{mwave_tag} {channel} - {drift_metric} ({metric})"



def available_cols(results_df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    return [c for c in cols if c in results_df.columns]


def _num(results_df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(results_df[col], errors="coerce")


# ---------------------------
# Console summary (fast + relevant)
# ---------------------------

def explore_mwave_pct_drift(
    results_df: pd.DataFrame,
    *,
    mwave_tag: str,
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    metrics: Sequence[str] = ("Mean", "Peak", "Max0.2s"),
    drift_metrics: Sequence[str] = ("Drift Slope", "Δ5 (%)", "Δ10 (%)", "ΔHalf (%)"),
    save_dir: Optional[str] = None,
    tag: str = "",
) -> pd.DataFrame:
    """
    Prints basic overview + summary stats for % delta drift columns only.
    Optionally saves a snapshot CSV to save_dir with a safe filename.
    """
    print("=" * 80)
    print("MWAVE RMS DRIFT EXPLORE (PERCENT DELTAS ONLY)")
    print("=" * 80)
    print(f"MWAVE tag: {mwave_tag}")
    print(f"Sets: {len(results_df)} | Columns: {len(results_df.columns)}")

    if "Extension Repetitions (raw)" in results_df.columns:
        print("Reps per set:", results_df["Extension Repetitions (raw)"].tolist())

    # Summaries
    print("\nSummary stats (mean ± SD) for % drift metrics:")
    for ch in channels:
        for m in metrics:
            for d in drift_metrics:
                col = build_mwave_col(mwave_tag, ch, d, m)
                if col in results_df.columns:
                    vals = _num(results_df, col).dropna()
                    if len(vals) > 0:
                        is_pct = ("%" in d)
                        unit = "%" if is_pct else ""  # slope has no percent unit
                        print(f"  {col:50s} = {vals.mean():>7.4f}{unit} ± {vals.std():>7.4f}{unit}  (min {vals.min():.4f}, max {vals.max():.4f})"
                             )


    # Save snapshot
    if save_dir:
        _safe_makedirs(save_dir)
        out = os.path.join(save_dir, f"{tag}mwave_pct_drift_snapshot_{_sanitize_filename(mwave_tag)}.csv")
        results_df.to_csv(out, index=False)
        print(f"\n💾 Saved snapshot: {out}")

    print("\n" + "=" * 80 + "\n")
    return results_df


# ---------------------------
# Heatmap: channels x sets (matplotlib-only)
# ---------------------------

def plot_mwave_pct_heatmap(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    mwave_tag: str,
    metric: str = "Mean",
    drift_metric: str = "ΔHalf (%)",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    vmin: float = -50,
    vmax: float = 50,
    show: bool = True,
    tag: str = "",
) -> Optional[str]:

    _safe_makedirs(save_dir)
    sets = _get_sets(results_df)
    sets_labels = [str(int(s)) if np.isfinite(s) else "" for s in sets.to_numpy()]

    mat = []
    used = []
    for ch in channels:
        col = build_mwave_col(mwave_tag, ch, drift_metric, metric)
        if col in results_df.columns:
            mat.append(_num(results_df, col).to_numpy(dtype=float))
            used.append(ch)

    # ---- after collecting all channels ----
    if len(mat) == 0:
        print(f"⚠️ No columns found for heatmap: {mwave_tag} / {drift_metric} / {metric}")
        return None

    mat = np.vstack(mat).astype(float)

    # Auto-scale for slope heatmaps (robust)
    if drift_metric == "Drift Slope":
        finite = mat[np.isfinite(mat)]
        if finite.size > 0:
            v = float(np.nanpercentile(np.abs(finite), 95))  # robust
            if v > 0:
                vmin, vmax = -v, v

    fig = plt.figure(figsize=(10, 4))
    ax = plt.gca()
    im = ax.imshow(mat, aspect="auto", vmin=vmin, vmax=vmax, cmap="RdBu_r")

    ax.set_yticks(np.arange(len(used)))
    ax.set_yticklabels(used)
    ax.set_xticks(np.arange(len(sets_labels)))
    ax.set_xticklabels(sets_labels)
    ax.set_xlabel("Set")
    ax.set_title(f"{mwave_tag} | {drift_metric} ({metric})", fontweight="bold")
    ax.grid(False)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(drift_metric)

    # annotate
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9)

    plt.tight_layout()
    out = os.path.join(
        save_dir,
        f"{tag}heatmap_{_sanitize_filename(mwave_tag)}_{_sanitize_filename(drift_metric)}_{metric}.png",
    )
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"✅ Saved: {out}")
    return out



# ---------------------------
# Simple trend plots across sets (optional, lightweight)
# ---------------------------

def plot_mwave_pct_trends(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    mwave_tag: str,
    drift_metric: str = "ΔHalf (%)",
    metrics: Sequence[str] = ("Mean", "Peak", "Max0.2s"),
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
    tag: str = "",
) -> Optional[str]:
    """
    Line plots vs Set for each channel, with three lines = Mean/Peak/Max0.2s.
    """
    _safe_makedirs(save_dir)
    sets = _get_sets(results_df)

    fig, axes = plt.subplots(1, len(channels), figsize=(16, 4))
    if len(channels) == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        plotted_any = False
        for m in metrics:
            col = build_mwave_col(mwave_tag, ch, drift_metric, m)
            if col in results_df.columns:
                ax.plot(sets, _num(results_df, col), "o-", linewidth=2, markersize=6, label=m)
                plotted_any = True

        ax.axhline(0, linestyle="--", alpha=0.35)
        ax.set_title(f"{ch} | {drift_metric}", fontweight="bold")
        ax.set_xlabel("Set")
        ax.set_ylabel("% change")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.25)
        if plotted_any:
            ax.legend()

    plt.suptitle(f"{mwave_tag} | {drift_metric} trends", fontweight="bold", y=1.05)
    plt.tight_layout()

    out = os.path.join(save_dir, f"{tag}trends_{_sanitize_filename(mwave_tag)}_{_sanitize_filename(drift_metric)}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"✅ Saved: {out}")
    return out


# ---------------------------
# Full runner (reduced compute)
# ---------------------------

def run_full_mwave_pct_exploration(
    results_df: pd.DataFrame,
    *,
    save_dir: str,
    mwave_tag: str,
    tag: str = "",
    show_plots: bool = True,
    make_heatmaps: bool = True,
    heatmap_drift_metrics: Sequence[str] = ("Drift Slope", "ΔHalf (%)", "Δ5 (%)", "Δ10 (%)"),
    heatmap_metrics: Sequence[str] = ("Mean", "Peak", "Max0.2s"),
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    vmin: float = -50,
    vmax: float = 50,
) -> None:
    """
    Efficient MWAVE exploration:
      1) prints + saves snapshot
      2) (optional) heatmaps for % deltas only
      3) (optional) trend plots for each drift metric
    """
    _safe_makedirs(save_dir)
    set_plot_style()

    explore_mwave_pct_drift(
        results_df,
        mwave_tag=mwave_tag,
        channels=channels,
        save_dir=save_dir,
        tag=tag,
    )

    if make_heatmaps:
        for d in heatmap_drift_metrics:
            for m in heatmap_metrics:
                plot_mwave_pct_heatmap(
                    results_df,
                    save_dir,
                    mwave_tag=mwave_tag,
                    metric=m,
                    drift_metric=d,
                    channels=channels,
                    vmin=vmin,
                    vmax=vmax,
                    show=show_plots,
                    tag=tag,
                )

    # lightweight trends
    for d in heatmap_drift_metrics:
        plot_mwave_pct_trends(
            results_df,
            save_dir,
            mwave_tag=mwave_tag,
            drift_metric=d,
            channels=channels,
            show=show_plots,
            tag=tag,
        )
