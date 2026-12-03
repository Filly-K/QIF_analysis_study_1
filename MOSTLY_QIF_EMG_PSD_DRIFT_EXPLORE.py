"""MOSTLY_QIF_PSD_DRIFT_EXPLORE

Utilities to *explore and visualise* EMG Power Spectral Density (PSD) drift outputs
produced by the QIF PSD pipeline (e.g., :mod:`MOSTLY_QIF_EMG_PSD_DRIFT_v4_extensions`).

What this module provides
- Console exploration of the PSD drift results table (missingness + summary stats).
- Automated, high-level interpretation of LTMU vs HTMU recruitment/fatigue patterns.
- Publication-style plots saved to disk (and optionally shown in-notebook):
  - Heatmaps across sets for multiple drift metrics (Slope, ΔHalf, ΔHalf %, Δ10, Δ10 %)
  - LTMU (Lower, 20–100 Hz) vs HTMU (Higher, 200–500 Hz) comparisons
  - Mean Power Frequency (MPF) drift plots
  - Per-channel, all-band drift (B1–B5) for Slope / ΔHalf / ΔHalf %
- A convenience runner that replicates the typical notebook execution sequence.

Expected input
- ``results_psd_drift``: a pandas DataFrame with one row per set and columns like:
  ``'Set'``, ``'Total_Reps'``, and per-channel metrics following the naming scheme:
  ``'{Channel}_{Metric}_{Stat}'`` (e.g., ``'Proximal EMG_Lower_Slope'``,
  ``'Bipolar EMG_MPF_ΔHalf_%'``, ``'Distal EMG_B3_Δ10'``).

Notes
- This module does not compute PSD/FFT itself; it only explores/plots existing outputs.
- Seaborn is used for heatmaps when available; if not installed, heatmaps are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ---------------------------
# Small helpers
# ---------------------------

def _safe_makedirs(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _try_import_seaborn():
    try:
        import seaborn as sns  # type: ignore
        return sns
    except Exception:
        return None


def _set_plot_style() -> None:
    """Apply lightweight plotting defaults (safe in notebooks)."""
    plt.rcParams["figure.dpi"] = 92
    plt.rcParams["font.size"] = 10


# ---------------------------
# Core: console exploration
# ---------------------------

def explore_psd_drift(results_psd_drift: pd.DataFrame, save_dir: Optional[str] = None) -> pd.DataFrame:
    """Print a structured console summary of PSD drift outputs and optionally save CSV."""
    if results_psd_drift is None or results_psd_drift.empty:
        raise ValueError("results_psd_drift is empty; nothing to explore.")

    print("=" * 80)
    print("PSD DRIFT ANALYSIS - DATA EXPLORATION")
    print("=" * 80)

    # 1. Basic info
    print(f"\n1️⃣ Dataset Overview:")
    print(f"   Number of sets: {len(results_psd_drift)}")
    print(f"   Total columns: {len(results_psd_drift.columns)}")
    if "Total_Reps" in results_psd_drift.columns:
        print(f"   Reps per set: {results_psd_drift['Total_Reps'].tolist()}")

    # 2. Show first few rows
    print(f"\n2️⃣ Sample Data (first 5 columns):")
    print(results_psd_drift.iloc[:, :5])

    # 3. Missing data summary
    missing_counts = results_psd_drift.isna().sum()
    missing_pct = (missing_counts / len(results_psd_drift) * 100)

    print(f"\n3️⃣ Missing Data Summary:")
    total_missing = int(missing_counts.sum())
    if total_missing == 0:
        print(f"   ✅ NO MISSING DATA! All {len(results_psd_drift.columns)} columns are complete.")
    else:
        print(f"   ⚠️ Total missing values: {total_missing}")
        print(f"   Columns with missing data:")
        missing_cols = missing_pct[missing_pct > 0].sort_values(ascending=False)
        for col, pct in missing_cols.items():
            print(f"      {col:40s}: {pct:5.1f}% ({int(missing_counts[col])} values)")

    # 4. Summary statistics
    channels = ["Proximal EMG", "Distal EMG", "Bipolar EMG"]

    print(f"\n4️⃣ Summary Statistics:")
    print("\n   📈 SLOPE (rate of change per window):")
    print(f"   {'Metric':<40s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 74)
    for ch in channels:
        for metric in ["Lower", "Higher", "MPF"]:
            col = f"{ch}_{metric}_Slope"
            if col in results_psd_drift.columns:
                vals = pd.to_numeric(results_psd_drift[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<40s} {vals.mean():>10.4f} {vals.std():>10.4f} "
                        f"{vals.min():>10.4f} {vals.max():>10.4f}"
                    )

    print("\n   📊 ΔHalf % (second half vs first half):")
    print(f"   {'Metric':<40s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 74)
    for ch in channels:
        for metric in ["Lower", "Higher", "MPF"]:
            col = f"{ch}_{metric}_ΔHalf_%"
            if col in results_psd_drift.columns:
                vals = pd.to_numeric(results_psd_drift[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<40s} {vals.mean():>9.2f}% {vals.std():>9.2f}% "
                        f"{vals.min():>9.2f}% {vals.max():>9.2f}%"
                    )

    # Δ10 metrics
    print("\n   📊 Δ10 % (last vs first window):")
    print(f"   {'Metric':<40s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 74)
    for ch in channels:
        for metric in ["Lower", "Higher", "MPF"]:
            col = f"{ch}_{metric}_Δ10_%"
            if col in results_psd_drift.columns:
                vals = pd.to_numeric(results_psd_drift[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<40s} {vals.mean():>9.2f}% {vals.std():>9.2f}% "
                        f"{vals.min():>9.2f}% {vals.max():>9.2f}%"
                    )

    print("\n   📈 Δ10 (absolute change):")
    print(f"   {'Metric':<40s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 74)
    for ch in channels:
        for metric in ["Lower", "Higher", "MPF"]:
            col = f"{ch}_{metric}_Δ10"
            if col in results_psd_drift.columns:
                vals = pd.to_numeric(results_psd_drift[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<40s} {vals.mean():>10.4f} {vals.std():>10.4f} "
                        f"{vals.min():>10.4f} {vals.max():>10.4f}"
                    )

    # 5. Quick interpretation
    print(f"\n5️⃣ Quick Interpretation:")
    for ch in channels:
        lower_col = f"{ch}_Lower_Slope"
        higher_col = f"{ch}_Higher_Slope"
        mpf_col = f"{ch}_MPF_Slope"
        if lower_col not in results_psd_drift.columns or higher_col not in results_psd_drift.columns or mpf_col not in results_psd_drift.columns:
            continue

        lower_slope = pd.to_numeric(results_psd_drift[lower_col], errors="coerce").mean()
        higher_slope = pd.to_numeric(results_psd_drift[higher_col], errors="coerce").mean()
        mpf_slope = pd.to_numeric(results_psd_drift[mpf_col], errors="coerce").mean()

        print(f"\n   {ch}:")
        if (lower_slope > 0) and (higher_slope < 0):
            print(f"      🔴 FATIGUE PATTERN: Lower↑ ({lower_slope:.4f}), Higher↓ ({higher_slope:.4f})")
        elif (lower_slope < 0) and (higher_slope > 0):
            print(f"      🟢 RECRUITMENT PATTERN: Lower↓ ({lower_slope:.4f}), Higher↑ ({higher_slope:.4f})")
        elif (lower_slope > 0) and (higher_slope > 0):
            print(f"      🟡 MIXED: Both increasing - Lower↑ ({lower_slope:.4f}), Higher↑ ({higher_slope:.4f})")
        else:
            print(f"      ⚪ COMPLEX: Lower={lower_slope:.4f}, Higher={higher_slope:.4f}")

        if mpf_slope < 0:
            print(f"      📉 MPF decreasing ({mpf_slope:.4f} Hz/window) - consistent with fatigue")
        else:
            print(f"      📈 MPF increasing ({mpf_slope:.4f} Hz/window) - recruitment effect?")

    print(f"\n{'=' * 80}\n")

    if save_dir:
        _safe_makedirs(save_dir)
        out_path = os.path.join(save_dir, "QIF_PSD_Drift_Exploration.csv")
        results_psd_drift.to_csv(out_path, index=False)
        print(f"✅ PSD drift exploration summary saved to: {out_path}\n")

    return results_psd_drift


# ---------------------------
# Plotting
# ---------------------------

def plot_psd_drift_heatmap(
    results_psd_drift: pd.DataFrame,
    save_dir: str,
    *,
    metric_type: str = "ΔHalf_%",
    channels: Sequence[str] = ("Proximal EMG", "Distal EMG", "Bipolar EMG"),
    show: bool = True,
) -> None:
    """Heatmap of PSD drift metrics across sets."""
    sns = _try_import_seaborn()
    if sns is None:
        raise ImportError("seaborn is required for heatmaps but is not installed.")

    metrics = ["B1", "B2", "B3", "B4", "B5", "Lower", "Higher", "MPF"]

    fig, axes = plt.subplots(1, len(channels), figsize=(6 * len(channels), 6))
    if len(channels) == 1:
        axes = [axes]

    if "%" in metric_type:
        vmin, vmax, fmt = -50, 50, ".1f"
    else:
        vmin, vmax, fmt = None, None, ".2f"

    for idx, ch in enumerate(channels):
        cols = [f"{ch}_{m}_{metric_type}" for m in metrics]
        available_cols = [c for c in cols if c in results_psd_drift.columns]
        if not available_cols:
            print(f"⚠️ Skipping {ch}: no matching columns for {metric_type}")
            continue

        data = results_psd_drift[["Set"] + available_cols].set_index("Set")
        clean_cols = [c.split("_")[1] for c in available_cols]
        data.columns = clean_cols

        sns.heatmap(
            data.T,
            annot=True,
            fmt=fmt,
            cmap="RdBu_r",
            center=0,
            cbar_kws={"label": metric_type.replace("_", " ")},
            ax=axes[idx],
            vmin=vmin,
            vmax=vmax,
        )
        axes[idx].set_title(f"{ch}", fontsize=14, fontweight="bold")
        axes[idx].set_xlabel("Set", fontsize=12)
        axes[idx].set_ylabel("PSD Metric", fontsize=12)

    plt.suptitle(
        f"PSD Drift Across Sets ({metric_type.replace('_', ' ')})",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    _safe_makedirs(save_dir)
    out_path = os.path.join(save_dir, f"psd_drift_heatmap_{metric_type}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ Heatmap saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_ltmu_vs_htmu_drift(
    results_psd_drift: pd.DataFrame,
    save_dir: str,
    *,
    channels: Sequence[str] = ("Proximal EMG", "Distal EMG", "Bipolar EMG"),
    show: bool = True,
) -> None:
    """Compare drift in LTMU (Lower, 20–100 Hz) vs HTMU (Higher, 200–500 Hz) across sets."""

    fig, axes = plt.subplots(3, len(channels), figsize=(6 * len(channels), 12))
    if len(channels) == 1:
        axes = np.array(axes).reshape(3, 1)

    sets = results_psd_drift["Set"]
    x = np.arange(len(sets))
    width = 0.35

    for idx, ch in enumerate(channels):
        # Row 1: slope
        ax1 = axes[0, idx]
        lower_slope = pd.to_numeric(results_psd_drift.get(f"{ch}_Lower_Slope"), errors="coerce")
        higher_slope = pd.to_numeric(results_psd_drift.get(f"{ch}_Higher_Slope"), errors="coerce")

        ax1.plot(sets, lower_slope, "o-", label="Lower (LTMU 20–100 Hz)", linewidth=2, markersize=8)
        ax1.plot(sets, higher_slope, "s-", label="Higher (HTMU 200–500 Hz)", linewidth=2, markersize=8)
        ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax1.set_title(f"{ch} - Linear Drift (Slope)")
        ax1.set_ylabel("Drift Slope (units/window)")
        ax1.legend()
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Row 2: ΔHalf %
        ax2 = axes[1, idx]
        lower_pct = pd.to_numeric(results_psd_drift.get(f"{ch}_Lower_ΔHalf_%"), errors="coerce")
        higher_pct = pd.to_numeric(results_psd_drift.get(f"{ch}_Higher_ΔHalf_%"), errors="coerce")

        ax2.bar(x - width / 2, lower_pct, width, label="Lower (LTMU)")
        ax2.bar(x + width / 2, higher_pct, width, label="Higher (HTMU)")
        ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(sets)
        ax2.set_title(f"{ch} - ΔHalf % Change")
        ax2.set_ylabel("ΔHalf (%)")
        ax2.legend()
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Row 3: ΔHalf absolute
        ax3 = axes[2, idx]
        lower_abs = pd.to_numeric(results_psd_drift.get(f"{ch}_Lower_ΔHalf"), errors="coerce")
        higher_abs = pd.to_numeric(results_psd_drift.get(f"{ch}_Higher_ΔHalf"), errors="coerce")

        ax3.bar(x - width / 2, lower_abs, width, label="Lower (LTMU)")
        ax3.bar(x + width / 2, higher_abs, width, label="Higher (HTMU)")
        ax3.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax3.set_xticks(x)
        ax3.set_xticklabels(sets)
        ax3.set_title(f"{ch} - ΔHalf Absolute Change")
        ax3.set_ylabel("ΔHalf (Power Units)")
        ax3.legend()
        ax3.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.suptitle(
        "LTMU vs HTMU Recruitment Drift (Slope, %Change, Absolute)",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    _safe_makedirs(save_dir)
    out_path = os.path.join(save_dir, "ltmu_vs_htmu_drift_full.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ LTMU vs HTMU drift plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_mpf_drift(
    results_psd_drift: pd.DataFrame,
    save_dir: str,
    *,
    channels: Sequence[str] = ("Proximal EMG", "Distal EMG", "Bipolar EMG"),
    show: bool = True,
) -> None:
    """Plot Mean Power Frequency (MPF) drift across sets (Slope + ΔHalf metrics)."""

    fig, axes = plt.subplots(2, len(channels), figsize=(6 * len(channels), 10))
    if len(channels) == 1:
        axes = np.array(axes).reshape(2, 1)

    sets = results_psd_drift["Set"]
    x = np.arange(len(sets))
    width = 0.35

    for idx, ch in enumerate(channels):
        # Top: slope
        ax1 = axes[0, idx]
        slope = pd.to_numeric(results_psd_drift.get(f"{ch}_MPF_Slope"), errors="coerce")
        ax1.plot(sets, slope, "o-", linewidth=3, markersize=8, label=ch)
        ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax1.set_title(f"{ch} - MPF Linear Drift", fontsize=13, fontweight="bold")
        ax1.set_ylabel("Slope (Hz/window)")
        ax1.set_xlabel("Set")
        ax1.legend()
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Bottom: ΔHalf Hz and %
        ax2 = axes[1, idx]
        mpf_mag = pd.to_numeric(results_psd_drift.get(f"{ch}_MPF_ΔHalf"), errors="coerce")
        mpf_pct = pd.to_numeric(results_psd_drift.get(f"{ch}_MPF_ΔHalf_%"), errors="coerce")

        ax2.bar(x - width / 2, mpf_mag, width, label="ΔHalf (Hz)", alpha=0.8)
        ax2.bar(x + width / 2, mpf_pct, width, label="ΔHalf (%)", alpha=0.8)
        ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(sets)
        ax2.set_title(f"{ch} - 2nd Half vs 1st Half", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Set")
        ax2.set_ylabel("Change")
        ax2.legend()
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.suptitle("Mean Power Frequency Drift Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    _safe_makedirs(save_dir)
    out_path = os.path.join(save_dir, "mpf_drift.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ MPF drift plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_all_bands_drift(
    results_psd_drift: pd.DataFrame,
    save_dir: str,
    *,
    channel: str,
    show: bool = True,
) -> None:
    """Plot drift across all frequency bands (B1–B5) for one channel."""

    bands = ["B1", "B2", "B3", "B4", "B5"]
    sets = results_psd_drift["Set"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    # 1) Slope
    ax1 = axes[0]
    for band in bands:
        col = f"{channel}_{band}_Slope"
        if col in results_psd_drift.columns:
            ax1.plot(sets, pd.to_numeric(results_psd_drift[col], errors="coerce"), "o-", label=band, linewidth=2, markersize=8)
    ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax1.set_title(f"{channel} - Band Drift (Slope)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Slope (units/window)")
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 2) ΔHalf raw
    ax2 = axes[1]
    x = np.arange(len(sets))
    width = 0.15
    for i, band in enumerate(bands):
        col = f"{channel}_{band}_ΔHalf"
        if col in results_psd_drift.columns:
            ax2.bar(x + i * width - 2 * width, pd.to_numeric(results_psd_drift[col], errors="coerce"), width, label=band, alpha=0.8)
    ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax2.set_title(f"{channel} - Band Drift (ΔHalf Power)", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sets)
    ax2.set_ylabel("ΔHalf Power")
    ax2.legend()
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 3) ΔHalf %
    ax3 = axes[2]
    for i, band in enumerate(bands):
        col = f"{channel}_{band}_ΔHalf_%"
        if col in results_psd_drift.columns:
            ax3.bar(x + i * width - 2 * width, pd.to_numeric(results_psd_drift[col], errors="coerce"), width, label=band, alpha=0.8)
    ax3.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax3.set_title(f"{channel} - Band Drift (ΔHalf %)", fontsize=13, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(sets)
    ax3.set_ylabel("ΔHalf (%)")
    ax3.legend()
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.suptitle(f"All Bands Drift - {channel}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    _safe_makedirs(save_dir)
    out_path = os.path.join(save_dir, f"{channel.replace(' ', '_')}_bands_drift.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ All bands drift plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------
# Convenience runner (matches your notebook execution)
# ---------------------------

def run_full_psd_drift_exploration(
    results_psd_drift: pd.DataFrame,
    *,
    save_dir: str,
    channels: Sequence[str] = ("Proximal EMG", "Distal EMG", "Bipolar EMG"),
    heatmap_metric_types: Sequence[str] = ("ΔHalf", "ΔHalf_%", "Slope", "Δ10_%", "Δ10"),
    show_plots: bool = True,
    make_heatmaps: bool = True,
) -> None:
    """One-call wrapper that replicates the typical notebook 'explore + plots' workflow."""

    _set_plot_style()
    _safe_makedirs(save_dir)

    # 1) Explore
    explore_psd_drift(results_psd_drift, save_dir=save_dir)

    # 2) Heatmaps
    if make_heatmaps:
        for mt in heatmap_metric_types:
            try:
                plot_psd_drift_heatmap(results_psd_drift, save_dir, metric_type=mt, channels=channels, show=show_plots)
            except ImportError as e:
                print(f"⚠️ Heatmaps skipped: {e}")
                break

    # 3) LTMU vs HTMU
    plot_ltmu_vs_htmu_drift(results_psd_drift, save_dir, channels=channels, show=show_plots)

    # 4) MPF drift
    plot_mpf_drift(results_psd_drift, save_dir, channels=channels, show=show_plots)

    # 5) Per-channel all-band drift
    for ch in channels:
        plot_all_bands_drift(results_psd_drift, save_dir, channel=ch, show=show_plots)
