
"""
MOSTLY_QIF_EMG_RMS_DRIFT_EXPLORE.py

Exploration + visualisation utilities for EMG RMS drift outputs produced by your
QIF EMG RMS drift pipeline (set-level table with within-set drift metrics).

Key columns assumed (examples):
- 'Set'
- 'Extension Repetitions (raw)'
- '{NORM} {CHANNEL} - Drift Slope ({METRIC})'
- '{NORM} {CHANNEL} - Δ5 (%) ({METRIC})'
- '{NORM} {CHANNEL} - Δ10 (%) ({METRIC})'
- '{NORM} {CHANNEL} - ΔHalf (%) ({METRIC})'

Where:
  NORM   ∈ {'MVIC_Max','MVIC_Peak','MVDC_Max','MVDC_Peak'} (or your own)
  CHANNEL∈ {'Proximal','Distal','Bipolar'} (or your own)
  METRIC ∈ {'Mean','Peak','Max0.2s'}

This module is standalone (only needs numpy/pandas/matplotlib; seaborn optional).

Author: Filip & AI
"""

from __future__ import annotations

import os
from typing import List, Optional, Dict, Sequence

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import seaborn as sns

# ---------------------------
# Style helper
# ---------------------------

def set_plot_style(dpi: int = 92, font_size: int = 10, seaborn_whitegrid: bool = True) -> None:
    """
    Apply a consistent plotting style.
    Tries to enable seaborn's whitegrid if available.
    """
    if seaborn_whitegrid:
        try:
            import seaborn as sns  # optional
            sns.set_style("whitegrid")
        except Exception:
            # Fall back silently; matplotlib defaults are fine
            pass

    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["font.size"] = font_size


# ---------------------------
# Console exploration summary
# ---------------------------

def explore_rms_drift(results_df: pd.DataFrame, save_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Explore EMG RMS drift analysis results with automated interpretation.

    - Prints an overview, missingness, and some summary stats for MVDC_Peak.
    - Optionally saves `results_df` as 'qif_emg_rms_drift_summary.csv' in save_dir.

    Notes:
      This does NOT modify the dataframe.
    """
    print("=" * 80)
    print("EMG RMS DRIFT ANALYSIS - DATA EXPLORATION")
    print("=" * 80)

    # 1. Basic info
    print("\n1️⃣ Dataset Overview:")
    print(f"   Number of sets: {len(results_df)}")
    print(f"   Total columns: {len(results_df.columns)}")

    if "Extension Repetitions (raw)" in results_df.columns:
        print(f"   Reps per set: {results_df['Extension Repetitions (raw)'].tolist()}")
    else:
        print("   ⚠️ Column 'Extension Repetitions (raw)' not found.")

    # 2. Show first few rows
    print("\n2️⃣ Sample Data (first 5 columns):")
    if results_df.shape[1] >= 5:
        print(results_df.iloc[:, :5])
    else:
        print(results_df)

    # 3. Check for missing data
    missing_counts = results_df.isna().sum()
    missing_pct = (missing_counts / max(len(results_df), 1) * 100)

    print("\n3️⃣ Missing Data Summary:")
    total_missing = int(missing_counts.sum())
    if total_missing == 0:
        print(f"   ✅ NO MISSING DATA! All {len(results_df.columns)} columns are complete.")
    else:
        print(f"   ⚠️ Total missing values: {total_missing}")
        print("   Columns with missing data:")
        missing_cols = missing_pct[missing_pct > 0].sort_values(ascending=False)
        for col, pct in missing_cols.head(10).items():
            print(f"      {col:60s}: {pct:5.1f}% ({int(missing_counts[col])} values)")

    # 4. Summary statistics - focus on MVDC normalization
    channels = ["Proximal", "Distal", "Bipolar"]
    metrics = ["Mean", "Peak", "Max0.2s"]

    print("\n4️⃣ Summary Statistics (MVDC_Peak Normalization):")
    print("\n   📈 SLOPE (rate of change per rep):")
    print(f"   {'Metric':<50s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 84)

    for ch in channels:
        for metric in metrics:
            col = f"MVDC_Peak {ch} - Drift Slope ({metric})"
            if col in results_df.columns:
                vals = pd.to_numeric(results_df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<50s} {vals.mean():>10.4f} {vals.std():>10.4f} {vals.min():>10.4f} {vals.max():>10.4f}"
                    )

    print("\n   📊 ΔHalf % (second half vs first half):")
    print(f"   {'Metric':<50s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
    print("   " + "-" * 84)

    for ch in channels:
        for metric in metrics:
            col = f"MVDC_Peak {ch} - ΔHalf (%) ({metric})"
            if col in results_df.columns:
                vals = pd.to_numeric(results_df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(
                        f"   {col:<50s} {vals.mean():>9.2f}% {vals.std():>9.2f}% {vals.min():>9.2f}% {vals.max():>9.2f}%"
                    )

    # 5. Quick interpretation
    print("\n5️⃣ Quick Interpretation (MVDC_Peak, Mean RMS):")
    for ch in channels:
        col = f"MVDC_Peak {ch} - ΔHalf (%) (Mean)"
        if col in results_df.columns:
            avg_drift = pd.to_numeric(results_df[col], errors="coerce").mean()
            print(f"\n   {ch}:")
            if pd.isna(avg_drift):
                print("      ⚠️ Not enough data for interpretation.")
            elif avg_drift > 10:
                print(f"      🔴 FATIGUE PATTERN: +{avg_drift:.1f}% (RMS increasing within sets)")
                print("         → Additional motor unit recruitment to compensate for fatigue")
            elif avg_drift < -10:
                print(f"      🔵 PACING PATTERN: {avg_drift:.1f}% (RMS decreasing within sets)")
                print("         → Conservative strategy or central regulation")
            else:
                print(f"      🟢 STABLE PATTERN: {avg_drift:.1f}% (RMS relatively constant)")
                print("         → Good pacing, sustainable recruitment")

    print(f"\n{'=' * 80}\n")

    # Save to CSV (non-intrusive)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, "qif_emg_rms_drift_summary.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"💾 RMS drift summary saved to: {csv_path}\n")

    return results_df


# ---------------------------
# Plot helpers
# ---------------------------

def _safe_makedirs(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _sanitize_filename(s: str) -> str:
    s = s.replace("/", "_").replace("\\", "_")
    s = s.replace(" ", "_")
    s = s.replace("(", "").replace(")", "")
    s = s.replace("%", "pct")
    return s


def plot_rms_drift_heatmap(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    norm_type: str = "MVDC_Peak",
    metric: str = "Mean",
    drift_metric: str = "ΔHalf (%)",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    vmin: float = -50,
    vmax: float = 50,
    show: bool = True,
) -> None:
    """
    Create heatmap showing RMS drift across sets.

    Requires seaborn. If seaborn isn't installed, raises a helpful ImportError.
    """
    try:
        import seaborn as sns
    except Exception as e:
        raise ImportError("plot_rms_drift_heatmap requires seaborn. Install seaborn or skip heatmaps.") from e

    _safe_makedirs(save_dir)

    # Extract data
    data_dict: Dict[str, np.ndarray] = {}
    for ch in channels:
        col = f"{norm_type} {ch} - {drift_metric} ({metric})"
        if col in results_df.columns:
            data_dict[ch] = pd.to_numeric(results_df[col], errors="coerce").values

    if len(data_dict) == 0:
        print("⚠️ No matching columns found for heatmap. Nothing plotted.")
        return

    data = pd.DataFrame(data_dict, index=results_df["Set"] if "Set" in results_df.columns else np.arange(1, len(results_df) + 1))

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    sns.heatmap(
        data.T,
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": drift_metric},
        ax=ax,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(
        f"EMG RMS Drift Across Sets\n{norm_type} - {metric} RMS - {drift_metric}",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Set", fontsize=12)
    ax.set_ylabel("Channel", fontsize=12)

    plt.tight_layout()
    fname = f"rms_drift_heatmap_{norm_type}_{metric}_{_sanitize_filename(drift_metric)}.png"
    out_path = os.path.join(save_dir, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ RMS heatmap saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_rms_drift_comparison(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    norm_type: str = "MVDC_Peak",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
) -> None:
    """
    Compare drift across Mean, Peak, and Max0.2s RMS metrics for each channel.
    """
    _safe_makedirs(save_dir)

    metrics = ["Mean", "Peak", "Max0.2s"]
    colors = ["#2E86AB", "#A23B72", "#F18F01"]

    sets = results_df["Set"] if "Set" in results_df.columns else pd.Series(np.arange(1, len(results_df) + 1))

    fig, axes = plt.subplots(2, len(channels), figsize=(18, 10))
    if len(channels) == 1:
        axes = axes.reshape(-1, 1)

    for idx, ch in enumerate(channels):
        # --- Slope plot
        ax1 = axes[0, idx]
        for metric, color in zip(metrics, colors):
            col = f"{norm_type} {ch} - Drift Slope ({metric})"
            if col in results_df.columns:
                slope = pd.to_numeric(results_df[col], errors="coerce")
                ax1.plot(sets, slope, "o-", label=f"{metric} RMS", linewidth=2, markersize=8, color=color)

        ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax1.set_xlabel("Set", fontsize=11)
        ax1.set_ylabel("Slope (change per rep)", fontsize=11)
        ax1.set_title(f"{ch} - Linear Drift", fontsize=12, fontweight="bold")
        ax1.legend(fontsize=9)
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.grid(True, alpha=0.3)

        # --- Percentage change plot
        ax2 = axes[1, idx]
        x = np.arange(len(sets))
        width = 0.25
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            col = f"{norm_type} {ch} - ΔHalf (%) ({metric})"
            if col in results_df.columns:
                pct = pd.to_numeric(results_df[col], errors="coerce")
                ax2.bar(x + i * width - width, pct, width, label=f"{metric} RMS", color=color, alpha=0.8)

        ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax2.set_xlabel("Set", fontsize=11)
        ax2.set_ylabel("ΔHalf (%)", fontsize=11)
        ax2.set_title(f"{ch} - 2nd Half vs 1st Half", fontsize=12, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(list(sets))
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle(f"EMG RMS Drift Comparison ({norm_type})", fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"rms_drift_comparison_{norm_type}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ RMS comparison plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_rms_normalization_comparison(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    channel: str = "Proximal",
    metric: str = "Mean",
    norm_types: Sequence[str] = ("MVIC_Max", "MVIC_Peak", "MVDC_Max", "MVDC_Peak"),
    show: bool = True,
) -> None:
    """
    Compare drift across different normalization methods for one channel + RMS metric.
    """
    _safe_makedirs(save_dir)

    colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261"]
    sets = results_df["Set"] if "Set" in results_df.columns else pd.Series(np.arange(1, len(results_df) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Plot 1: Slope
    ax1 = axes[0]
    for norm, color in zip(norm_types, colors):
        col = f"{norm} {channel} - Drift Slope ({metric})"
        if col in results_df.columns:
            slope = pd.to_numeric(results_df[col], errors="coerce")
            ax1.plot(sets, slope, "o-", label=norm, linewidth=2, markersize=8, color=color)

    ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax1.set_xlabel("Set", fontsize=12)
    ax1.set_ylabel("Slope (change per rep)", fontsize=12)
    ax1.set_title(f"{channel} {metric} RMS - Linear Drift", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)

    # --- Plot 2: ΔHalf %
    ax2 = axes[1]
    x = np.arange(len(sets))
    width = 0.2

    for i, (norm, color) in enumerate(zip(norm_types, colors)):
        col = f"{norm} {channel} - ΔHalf (%) ({metric})"
        if col in results_df.columns:
            pct = pd.to_numeric(results_df[col], errors="coerce")
            ax2.bar(x + i * width - 1.5 * width, pct, width, label=norm, color=color, alpha=0.8)

    ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax2.set_xlabel("Set", fontsize=12)
    ax2.set_ylabel("ΔHalf (%)", fontsize=12)
    ax2.set_title(f"{channel} {metric} RMS - 2nd Half vs 1st Half", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(list(sets))
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle(f"Normalization Method Comparison - {channel} {metric} RMS", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"rms_normalization_comparison_{channel}_{metric}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ Normalization comparison plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_rms_channels_comparison(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    norm_type: str = "MVDC_Peak",
    metric: str = "Mean",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
) -> None:
    """
    Compare drift across channels for one norm + RMS metric.
    """
    _safe_makedirs(save_dir)

    colors = ["#E63946", "#457B9D", "#2A9D8F"]
    sets = results_df["Set"] if "Set" in results_df.columns else pd.Series(np.arange(1, len(results_df) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Plot 1: Slope
    ax1 = axes[0]
    for ch, color in zip(channels, colors):
        col = f"{norm_type} {ch} - Drift Slope ({metric})"
        if col in results_df.columns:
            slope = pd.to_numeric(results_df[col], errors="coerce")
            ax1.plot(sets, slope, "o-", label=ch, linewidth=2, markersize=8, color=color)

    ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax1.set_xlabel("Set", fontsize=12)
    ax1.set_ylabel("Slope (change per rep)", fontsize=12)
    ax1.set_title(f"{metric} RMS - Linear Drift", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)

    # --- Plot 2: ΔHalf %
    ax2 = axes[1]
    x = np.arange(len(sets))
    width = 0.25
    for i, (ch, color) in enumerate(zip(channels, colors)):
        col = f"{norm_type} {ch} - ΔHalf (%) ({metric})"
        if col in results_df.columns:
            pct = pd.to_numeric(results_df[col], errors="coerce")
            ax2.bar(x + i * width - width, pct, width, label=ch, color=color, alpha=0.8)

    ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax2.set_xlabel("Set", fontsize=12)
    ax2.set_ylabel("ΔHalf (%)", fontsize=12)
    ax2.set_title(f"{metric} RMS - 2nd Half vs 1st Half", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(list(sets))
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle(f"Channel Comparison - {norm_type} {metric} RMS", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"rms_channels_comparison_{norm_type}_{metric}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ Channel comparison plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_rms_all_drift_metrics(
    results_df: pd.DataFrame,
    save_dir: str,
    *,
    norm_type: str = "MVDC_Peak",
    channel: str = "Proximal",
    metric: str = "Mean",
    show: bool = True,
) -> None:
    """
    Plot all drift metrics (Slope, Δ5%, Δ10%, ΔHalf%) for one configuration.
    """
    _safe_makedirs(save_dir)

    sets = results_df["Set"] if "Set" in results_df.columns else pd.Series(np.arange(1, len(results_df) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Slope
    ax1 = axes[0, 0]
    col = f"{norm_type} {channel} - Drift Slope ({metric})"
    if col in results_df.columns:
        ax1.plot(sets, pd.to_numeric(results_df[col], errors="coerce"), "o-", linewidth=2, markersize=8, color="#E63946")
        ax1.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax1.set_xlabel("Set", fontsize=11)
        ax1.set_ylabel("Slope (change per rep)", fontsize=11)
        ax1.set_title("Linear Drift (Slope)", fontsize=12, fontweight="bold")
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.grid(True, alpha=0.3)
    else:
        ax1.set_axis_off()

    # Plot 2: Δ5%
    ax2 = axes[0, 1]
    col = f"{norm_type} {channel} - Δ5 (%) ({metric})"
    if col in results_df.columns:
        ax2.bar(sets, pd.to_numeric(results_df[col], errors="coerce"), color="#457B9D", alpha=0.8)
        ax2.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax2.set_xlabel("Set", fontsize=11)
        ax2.set_ylabel("Δ5 (%)", fontsize=11)
        ax2.set_title("Last 5 vs First 5 Reps", fontsize=12, fontweight="bold")
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.grid(True, alpha=0.3, axis="y")
    else:
        ax2.set_axis_off()

    # Plot 3: Δ10%
    ax3 = axes[1, 0]
    col = f"{norm_type} {channel} - Δ10 (%) ({metric})"
    if col in results_df.columns:
        ax3.bar(sets, pd.to_numeric(results_df[col], errors="coerce"), color="#2A9D8F", alpha=0.8)
        ax3.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax3.set_xlabel("Set", fontsize=11)
        ax3.set_ylabel("Δ10 (%)", fontsize=11)
        ax3.set_title("Last 10 vs First 10 Reps", fontsize=12, fontweight="bold")
        ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax3.grid(True, alpha=0.3, axis="y")
    else:
        ax3.set_axis_off()

    # Plot 4: ΔHalf%
    ax4 = axes[1, 1]
    col = f"{norm_type} {channel} - ΔHalf (%) ({metric})"
    if col in results_df.columns:
        ax4.bar(sets, pd.to_numeric(results_df[col], errors="coerce"), color="#F4A261", alpha=0.8)
        ax4.axhline(0, color="black", linestyle="--", alpha=0.3)
        ax4.set_xlabel("Set", fontsize=11)
        ax4.set_ylabel("ΔHalf (%)", fontsize=11)
        ax4.set_title("2nd Half vs 1st Half", fontsize=12, fontweight="bold")
        ax4.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax4.grid(True, alpha=0.3, axis="y")
    else:
        ax4.set_axis_off()

    plt.suptitle(f"All Drift Metrics - {norm_type} {channel} {metric}", fontsize=15, fontweight="bold", y=0.995)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"rms_all_drift_metrics_{norm_type}_{channel}_{metric}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ All drift metrics plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------
# Convenience runner (matches your notebook execution)
# ---------------------------

def run_full_rms_drift_exploration(
    results_df: pd.DataFrame,
    *,
    save_dir: str,
    norm_types: Sequence[str] = ("MVIC_Max", "MVIC_Peak", "MVDC_Max", "MVDC_Peak"),
    metrics: Sequence[str] = ("Mean", "Peak", "Max0.2s"),
    heatmap_drift_metrics: Sequence[str] = ("ΔHalf (%)", "Δ5 (%)", "Δ10 (%)"),
    heatmap_norm_type: str = "MVDC_Peak",
    show_plots: bool = True,
    make_heatmaps: bool = True,
) -> None:
    """
    One-call wrapper that replicates the notebook's "Step 1..6" execution.
    """
    _safe_makedirs(save_dir)

    # Step 1
    explore_rms_drift(results_df, save_dir=save_dir)

    # Step 2
    for nt in norm_types:
        plot_rms_drift_comparison(results_df, save_dir, norm_type=nt, show=show_plots)

    # Step 3
    for m in metrics:
        plot_rms_channels_comparison(results_df, save_dir, norm_type=heatmap_norm_type, metric=m, show=show_plots)

    # Step 4
    for m in metrics:
        plot_rms_all_drift_metrics(results_df, save_dir, norm_type=heatmap_norm_type, channel="Bipolar", metric=m, show=show_plots)

    # Step 5
    for m in metrics:
        plot_rms_normalization_comparison(results_df, save_dir, channel="Bipolar", metric=m, show=show_plots)

    # Step 6
    if make_heatmaps:
        for m in metrics:
            for d in heatmap_drift_metrics:
                try:
                    plot_rms_drift_heatmap(results_df, save_dir, norm_type=heatmap_norm_type, metric=m, drift_metric=d, show=show_plots)
                except ImportError as e:
                    print(f"⚠️ Heatmaps skipped: {e}")
                    return
