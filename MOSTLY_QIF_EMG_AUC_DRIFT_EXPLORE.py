"""
MOSTLY_QIF_EMG_AUC_DRIFT_EXPLORE
--------------------------------
Exploration + plotting helpers for the QIF extension EMG AUC (integral) drift outputs.

Designed to work with:
    out_emg_auc_drift = MOSTLY_QIF_EMG_AUC_DRIFT_UPDATED.run_emg_auc_drift_with_figures(...)
    df_auc_drift = out_emg_auc_drift["df_auc"]

No normalisation types here (raw-only), just 3 channels: Proximal / Distal / Bipolar.
"""

from __future__ import annotations

from typing import Sequence, Optional, Dict
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# seaborn is optional (used only for heatmaps + styling)
try:
    import seaborn as sns  # type: ignore
    _HAS_SEABORN = True
except Exception:
    sns = None  # type: ignore
    _HAS_SEABORN = False


def set_plot_style(*, dpi: int = 92, font_size: int = 10, seaborn_whitegrid: bool = True) -> None:
    """Notebook-like plot style. If seaborn missing, silently falls back."""
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["font.size"] = font_size
    if seaborn_whitegrid and _HAS_SEABORN:
        sns.set_style("whitegrid")  # type: ignore


def explore_auc_drift(results_df: pd.DataFrame, *, save_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Explore AUC drift analysis results and (optionally) save a summary CSV.
    Keeps the original print formatting vibe.
    """
    print("=" * 80)
    print("EMG AUC DRIFT ANALYSIS - DATA EXPLORATION")
    print("=" * 80)

    print(f"\n1️⃣ Dataset Overview:")
    print(f"   Number of sets: {len(results_df)}")
    print(f"   Total columns: {len(results_df.columns)}")
    print(f"   Columns include: {', '.join(results_df.columns[:6])} ...")

    missing_counts = results_df.isna().sum()
    missing_pct = (missing_counts / max(len(results_df), 1) * 100)
    total_missing = int(missing_counts.sum())

    print(f"\n2️⃣ Missing Data Summary:")
    if total_missing == 0:
        print(f"   ✅ No missing data — all {len(results_df.columns)} columns complete.")
    else:
        print(f"   ⚠️ Total missing values: {total_missing}")
        missing_cols = missing_pct[missing_pct > 0].sort_values(ascending=False)
        print(f"   Columns with missing data (top 10):")
        for col, pct in missing_cols.head(10).items():
            print(f"      {col:55s} {pct:5.1f}% ({int(missing_counts[col])} missing)")

    drift_metrics = [
        "Drift Slope (AUC)",
        "ΔHalf avg (%) (AUC)", "ΔHalf total (%) (AUC)",
        "Δ10 avg (%) (AUC)", "Δ10 total (%) (AUC)",
        "Δ5 avg (%) (AUC)", "Δ5 total (%) (AUC)",
    ]
    channels = ["Proximal", "Distal", "Bipolar"]

    print(f"\n3️⃣ Summary Statistics (Mean ± SD across sets):")
    print("   " + "-" * 70)
    for ch in channels:
        for metric in drift_metrics:
            col = f"{ch} - {metric}"
            if col in results_df.columns:
                vals = pd.to_numeric(results_df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    print(f"   {col:55s} {vals.mean():>7.2f} ± {vals.std():<6.2f}")

    print(f"\n4️⃣ Quick Interpretation (based on ΔHalf avg %):")
    for ch in channels:
        col = f"{ch} - ΔHalf avg (%) (AUC)"
        if col in results_df.columns:
            avg_drift = float(pd.to_numeric(results_df[col], errors="coerce").mean())
            print(f"\n   {ch}:")
            if avg_drift > 10:
                print(f"      🔴 INCREASING AUC (+{avg_drift:.1f}%) → recruitment drift or prolonged activation")
            elif avg_drift < -10:
                print(f"      🔵 DECREASING AUC ({avg_drift:.1f}%) → reduced activation amplitude / early fatigue onset")
            else:
                print(f"      🟢 STABLE AUC ({avg_drift:.1f}%) → consistent contraction effort")

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, "qif_emg_integral_auc_drift_summary.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"\n💾 AUC drift summary saved to: {csv_path}")

    print(f"\n{'=' * 80}\n")
    return results_df


def plot_auc_drift_heatmap(
    results_df: pd.DataFrame,
    *,
    save_dir: str,
    drift_metric: str = "ΔHalf avg (%) (AUC)",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
    vmin: float = -50,
    vmax: float = 50,
) -> None:
    """Heatmap across sets (requires seaborn)."""
    if not _HAS_SEABORN:
        raise ImportError("seaborn is required for heatmaps. Install it (pip install seaborn) or set make_heatmaps=False.")

    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    data_dict: Dict[str, np.ndarray] = {}
    for ch in channels:
        col = f"{ch} - {drift_metric}"
        if col in results_df.columns:
            data_dict[ch] = pd.to_numeric(results_df[col], errors="coerce").values

    if len(data_dict) == 0:
        raise ValueError(f"No matching columns found for drift_metric='{drift_metric}'.")

    idx = results_df["Set"] if "Set" in results_df.columns else range(1, len(results_df) + 1)
    data = pd.DataFrame(data_dict, index=idx)

    sns.heatmap(  # type: ignore
        data.T, annot=True, fmt=".1f", cmap="RdBu_r", center=0,
        cbar_kws={"label": drift_metric}, ax=ax, vmin=vmin, vmax=vmax
    )

    ax.set_title(f"EMG AUC Drift Across Sets\n{drift_metric}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Set", fontsize=12)
    ax.set_ylabel("Channel", fontsize=12)

    plt.tight_layout()
    drift_clean = drift_metric.replace(" ", "_").replace("(", "").replace(")", "").replace("%", "pct").replace("Δ", "Delta")
    out_path = os.path.join(save_dir, f"auc_drift_heatmap_{drift_clean}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ AUC heatmap saved to: {out_path}")
    if show:
        plt.show()
    plt.close()


def plot_auc_drift_comparison(
    results_df: pd.DataFrame,
    *,
    save_dir: str,
    drift_metric: str = "ΔHalf",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
) -> None:
    """
    Compare avg vs total drift across channels for one family (Δ5, Δ10, ΔHalf).
    """
    os.makedirs(save_dir, exist_ok=True)

    sets = results_df["Set"].values if "Set" in results_df.columns else np.arange(1, len(results_df) + 1)
    x = np.arange(len(sets))
    width = 0.12

    colors = {
        "Proximal": "#E63946",
        "Distal": "#457B9D",
        "Bipolar": "#2A9D8F",
    }

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    any_bars = False
    for i, ch in enumerate(channels):
        avg_col = f"{ch} - {drift_metric} avg (%) (AUC)"
        tot_col = f"{ch} - {drift_metric} total (%) (AUC)"
        if avg_col in results_df.columns and tot_col in results_df.columns:
            any_bars = True
            ch_offset = (i - 1) * (2 * width)
            ax.bar(x + ch_offset - width / 2, pd.to_numeric(results_df[avg_col], errors="coerce").values,
                   width, label=f"{ch} Avg %", color=colors.get(ch, "gray"), alpha=0.6)
            ax.bar(x + ch_offset + width / 2, pd.to_numeric(results_df[tot_col], errors="coerce").values,
                   width, label=f"{ch} Total %", color=colors.get(ch, "gray"), alpha=1.0, hatch="//")

    if not any_bars:
        raise ValueError(f"No avg/total columns found for drift_metric='{drift_metric}'. "
                         f"Expected e.g. 'Proximal - {drift_metric} avg (%) (AUC)'.")

    ax.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(sets)
    ax.set_title(f"AUC Drift Comparison Across Channels - {drift_metric}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Set")
    ax.set_ylabel("% change")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=9, ncol=3, frameon=True)

    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    drift_clean = drift_metric.replace(" ", "_").replace("(", "").replace(")", "").replace("Δ", "Delta")
    out_path = os.path.join(save_dir, f"auc_drift_comparison_{drift_clean}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ AUC drift comparison saved: {out_path}")
    if show:
        plt.show()
    plt.close()


def plot_auc_channels_comparison(
    results_df: pd.DataFrame,
    *,
    save_dir: str,
    drift_metric: str = "ΔHalf avg (%) (AUC)",
    channels: Sequence[str] = ("Proximal", "Distal", "Bipolar"),
    show: bool = True,
) -> None:
    """Line plot comparison across channels for a single drift metric."""
    os.makedirs(save_dir, exist_ok=True)

    sets = results_df["Set"] if "Set" in results_df.columns else pd.Series(range(1, len(results_df) + 1))
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = ["#E63946", "#457B9D", "#2A9D8F"]

    any_plotted = False
    for ch, color in zip(channels, colors):
        col = f"{ch} - {drift_metric}"
        if col in results_df.columns:
            y = pd.to_numeric(results_df[col], errors="coerce")
            ax.plot(sets, y, "o-", label=ch, linewidth=2, markersize=8, color=color)
            any_plotted = True

    if not any_plotted:
        raise ValueError(f"No matching columns found for drift_metric='{drift_metric}'.")

    ax.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax.set_xlabel("Set", fontsize=12)
    ax.set_ylabel(drift_metric, fontsize=12)
    ax.set_title(f"AUC Drift Comparison Across Channels\n{drift_metric}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xticks(list(sets))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    drift_clean = drift_metric.replace(" ", "_").replace("(", "").replace(")", "").replace("%", "pct").replace("Δ", "Delta")
    out_path = os.path.join(save_dir, f"auc_channels_comparison_{drift_clean}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"✅ Channel comparison plot saved to: {out_path}")
    if show:
        plt.show()
    plt.close()


def run_full_auc_drift_exploration(
    df_auc_drift: pd.DataFrame,
    *,
    save_dir: str,
    show_plots: bool = True,
    make_heatmaps: bool = True,
) -> None:
    """
    One-call runner mirroring your original workflow:
      1) explore console summary
      2) channel comparisons for each drift metric
      3) avg vs total comparisons for Δ5/Δ10/ΔHalf
      4) heatmaps for each drift metric (optional, requires seaborn)
    """
    os.makedirs(save_dir, exist_ok=True)

    explore_auc_drift(df_auc_drift, save_dir=save_dir)

    auc_drift_metrics = [
        "Drift Slope (AUC)",
        "Δ5 avg (%) (AUC)", "Δ5 total (%) (AUC)",
        "Δ10 avg (%) (AUC)", "Δ10 total (%) (AUC)",
        "ΔHalf avg (%) (AUC)", "ΔHalf total (%) (AUC)",
    ]
    channels = ["Proximal", "Distal", "Bipolar"]

    for dm in auc_drift_metrics:
        try:
            plot_auc_channels_comparison(df_auc_drift, save_dir=save_dir, drift_metric=dm, channels=channels, show=show_plots)
        except Exception as e:
            print(f"⚠️ Skipping plot_auc_channels_comparison for '{dm}': {e}")

    for dm in ["Δ5", "Δ10", "ΔHalf"]:
        try:
            plot_auc_drift_comparison(df_auc_drift, save_dir=save_dir, drift_metric=dm, channels=channels, show=show_plots)
        except Exception as e:
            print(f"⚠️ Skipping plot_auc_drift_comparison for '{dm}': {e}")

    if make_heatmaps:
        if not _HAS_SEABORN:
            print("⚠️ seaborn not installed → skipping heatmaps (set make_heatmaps=False to silence).")
        else:
            for dm in auc_drift_metrics:
                try:
                    plot_auc_drift_heatmap(df_auc_drift, save_dir=save_dir, drift_metric=dm, channels=channels, show=show_plots)
                except Exception as e:
                    print(f"⚠️ Skipping heatmap for '{dm}': {e}")
