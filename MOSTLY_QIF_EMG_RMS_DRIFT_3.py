"""
MOSTLY_QIF_EMG_RMS_DRIFT

Purpose
-------
Characterise neuromuscular fatigue accumulation across the QIF test using EMG RMS.

This module was adapted from your manual-analysis notebook and is designed to:
1) Build set-level EMG RMS tables (extension-isolated reps) with within-set drift metrics
2) Produce the same core figures as the manual notebook (display + save)
3) Generate per-metric linear-regression plots vs set index (+ stats CSV)

Key design choices (matches your notebook)
------------------------------------------
- Comment-driven segmentation: set_i_start/end from df_qif_comments
- Extension reps detected from Torque direction < threshold
- Drift metrics computed within each set (across reps) and disabled after first short set (<20 reps)
- "Detector fill" totals only when 96–99 reps detected (filled to 100 using mean per-rep mean)

Defaults
--------
- DEFAULT_FS = 2000 Hz (your Study 1 acquisition rate)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd

# plotting
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from scipy.stats import linregress

# ---------------------------
# Public constant defaults
# ---------------------------

DEFAULT_FS: float = 2000.0

# Default colour scheme (matches the notebook)
COLOR_MAP = {
    'Bipolar': 'green',
    'Proximal': 'blue',
    'Distal': 'orange',
}


# ---------------------------
# Small utilities
# ---------------------------

def safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def safe_pct_change(a: float, b: float) -> float:
    return float(((b - a) / a * 100.0)) if a not in (0.0, -0.0) and not np.isnan(a) else float("nan")


def _ensure_dir(d: Optional[str]) -> None:
    if d:
        os.makedirs(d, exist_ok=True)


def _sanitize_filename(s: str) -> str:
    return (
        s.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(":", "")
        .replace("|", "_")
    )


# ---------------------------
# Segmentation: sets + reps
# ---------------------------

def get_set_time_ranges(
    df_qif_comments: pd.DataFrame,
    *,
    completed_sets: int,
    comment_col: str = "comments",
    time_col: str = "time_s",
    set_prefix: str = "set",
) -> List[Tuple[float, float]]:
    """
    Returns a list of (start_s, end_s) for Set 1..completed_sets, using comment labels:
      set_1_start / set_1_end, ..., set_N_start / set_N_end
    """
    if df_qif_comments is None or df_qif_comments.empty:
        raise ValueError("df_qif_comments is empty or None.")

    ranges: List[Tuple[float, float]] = []
    for i in range(1, int(completed_sets) + 1):
        start_lbl = f"{set_prefix}_{i}_start"
        end_lbl = f"{set_prefix}_{i}_end"

        start_row = df_qif_comments.loc[df_qif_comments[comment_col] == start_lbl, time_col]
        end_row = df_qif_comments.loc[df_qif_comments[comment_col] == end_lbl, time_col]

        if start_row.empty or end_row.empty:
            print(f"⚠️ Missing time data for {start_lbl} or {end_lbl}; skipping this set.")
            continue

        start_s = float(start_row.values[0])
        end_s = float(end_row.values[0])
        if end_s <= start_s:
            print(f"⚠️ Non-positive set duration for Set {i} ({start_s:.3f}–{end_s:.3f}); skipping.")
            continue

        ranges.append((start_s, end_s))

    return ranges


def split_df_into_sets(
    df: pd.DataFrame,
    set_ranges: List[Tuple[float, float]],
    *,
    time_col: str = "time_s",
) -> List[pd.DataFrame]:
    """Slices df into per-set DataFrames using time_col and set_ranges."""
    if df is None or df.empty:
        raise ValueError("Input df is empty or None.")
    if time_col not in df.columns:
        raise KeyError(f"time_col '{time_col}' not found in df columns.")

    df_sets: List[pd.DataFrame] = []
    for (start_s, end_s) in set_ranges:
        df_set = df[(df[time_col] >= start_s) & (df[time_col] < end_s)].reset_index(drop=True)
        df_sets.append(df_set)

    return df_sets


@dataclass(frozen=True)
class RepWindow:
    start_idx: int
    end_idx: int
    duration_s: float


def detect_extension_rep_windows(
    df_set: pd.DataFrame,
    *,
    time_col: str = "time_s",
    torque_dir_col: str = "Torque direction",
    threshold: float = 4.96,
    min_duration_s: float = 0.5,
) -> List[RepWindow]:
    """
    Detects extension reps in a set as contiguous regions where torque_dir_col < threshold.
    Returns index windows (start_idx, end_idx) within df_set.

    Note: end_idx is EXCLUSIVE (like Python slicing).
    """
    if df_set is None or df_set.empty:
        return []
    if torque_dir_col not in df_set.columns:
        raise KeyError(f"'{torque_dir_col}' not found in df_set columns.")

    ext_mask = df_set[torque_dir_col] < threshold

    # transitions
    starts = df_set.index[(ext_mask) & (df_set[torque_dir_col].shift(1) >= threshold)].tolist()
    ends = df_set.index[(~ext_mask) & (df_set[torque_dir_col].shift(1) < threshold)].tolist()

    # if starts in extension
    if bool(ext_mask.iloc[0]):
        starts.insert(0, int(df_set.index[0]))

    rep_windows: List[RepWindow] = []

    # pair each start with the first end > start (matches your "break" logic)
    for s in starts:
        for e in ends:
            if e > s:
                duration = float(df_set[time_col].iloc[e] - df_set[time_col].iloc[s])
                if duration >= float(min_duration_s):
                    rep_windows.append(RepWindow(start_idx=int(s), end_idx=int(e), duration_s=duration))
                break

    return rep_windows


# ---------------------------
# Per-rep metrics
# ---------------------------

def compute_rep_metrics_for_col(
    df_set: pd.DataFrame,
    rep_windows: List[RepWindow],
    *,
    col: str,
    window_size: int,
) -> Dict[str, np.ndarray]:
    """
    For each rep window, compute:
    - mean over rep
    - peak over rep
    - max 0.2s mean (sliding window) over rep
    - sd over rep
    - cv over rep
    - total (sum) over rep
    """
    means: List[float] = []
    peaks: List[float] = []
    max02: List[float] = []
    sds: List[float] = []
    cvs: List[float] = []
    totals: List[float] = []

    for w in rep_windows:
        values = pd.to_numeric(df_set[col].iloc[w.start_idx:w.end_idx], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue

        peak = float(np.max(values))
        mean = float(np.mean(values))
        sd = float(np.std(values))
        cv = float(sd / mean * 100.0) if mean != 0 else 0.0
        total = float(np.sum(values))

        if values.size >= window_size and window_size > 1:
            # sliding mean window
            # efficient: cumulative sum
            csum = np.cumsum(np.insert(values, 0, 0.0))
            window_means = (csum[window_size:] - csum[:-window_size]) / float(window_size)
            max_02 = float(np.max(window_means)) if window_means.size else float(np.mean(values))
        else:
            max_02 = float(np.mean(values))

        means.append(mean)
        peaks.append(peak)
        max02.append(max_02)
        sds.append(sd)
        cvs.append(cv)
        totals.append(total)

    return {
        "mean": np.asarray(means, dtype=float),
        "peak": np.asarray(peaks, dtype=float),
        "max0.2s": np.asarray(max02, dtype=float),
        "sd": np.asarray(sds, dtype=float),
        "cv": np.asarray(cvs, dtype=float),
        "total": np.asarray(totals, dtype=float),
    }


def compute_within_set_drift_metrics(arr: np.ndarray) -> Dict[str, float]:
    """Matches your notebook drift metrics for one vector (per-rep measure)."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return {"slope": np.nan, "d5": np.nan, "d5_pct": np.nan, "d10": np.nan, "d10_pct": np.nan, "dhalf": np.nan, "dhalf_pct": np.nan}

    reps = np.arange(1, n + 1, dtype=float)
    slope, intercept, r, p, se = linregress(reps, arr)

    first5 = safe_mean(arr[:5])
    last5 = safe_mean(arr[-5:])
    first10 = safe_mean(arr[:10])
    last10 = safe_mean(arr[-10:])
    half = n // 2
    first_half = safe_mean(arr[:half]) if half > 0 else float("nan")
    second_half = safe_mean(arr[half:]) if half > 0 else float("nan")

    return {
        "slope": float(slope),
        "d5": float(last5 - first5) if np.isfinite(first5) and np.isfinite(last5) else np.nan,
        "d5_pct": safe_pct_change(first5, last5),
        "d10": float(last10 - first10) if np.isfinite(first10) and np.isfinite(last10) else np.nan,
        "d10_pct": safe_pct_change(first10, last10),
        "dhalf": float(second_half - first_half) if np.isfinite(first_half) and np.isfinite(second_half) else np.nan,
        "dhalf_pct": safe_pct_change(first_half, second_half),
    }


# ---------------------------
# Plotting (display + save)
# ---------------------------

def plot_emg_rms_sets(
    df_sets: List[pd.DataFrame],
    *,
    time_col: str = "time_s",
    bipolar_col: str = "Bipolar EMG_RMS",
    proximal_col: str = "Proximal EMG_RMS",
    distal_col: str = "Distal EMG_RMS",
    fig_title: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    bipolar_ylim: Tuple[float, float] = (0, 650),  # slightly higher so bipolar is easier to see
    prox_dist_ylim: Tuple[float, float] = (0, 700),
    results_dir: Optional[str] = None,
    filename: str = "plot.png",
    show: bool = True,
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """Plot EMG RMS traces per set (extension+flexion) with the notebook colour scheme."""

    if color_map is None:
        color_map = COLOR_MAP

    set_labels = [f"Set {i}" for i in range(1, len(df_sets) + 1)]

    fig = plt.figure(figsize=(15, 10))
    if fig_title:
        fig.suptitle(fig_title, fontsize=14)

    for idx, df_set in enumerate(df_sets):
        ax1 = plt.subplot(2, 3, idx + 1)

        # Bipolar on primary axis (green)
        ax1.plot(
            df_set[time_col],
            df_set[bipolar_col],
            label="Bipolar",
            color=color_map.get("Bipolar", "green"),
            linewidth=2.5,
            alpha=1.0,
            zorder=3,
        )
        ax1.set_xlabel("Time (seconds)")
        ax1.set_ylabel("Bipolar EMG RMS (mV)", color=color_map.get("Bipolar", "green"))
        ax1.tick_params(axis="y", labelcolor=color_map.get("Bipolar", "green"))
        ax1.set_ylim(*bipolar_ylim)
        ax1.grid(True)

        # Proximal + Distal on secondary axis
        ax2 = ax1.twinx()
        ax2.plot(
            df_set[time_col],
            df_set[proximal_col],
            label="Proximal",
            color=color_map.get("Proximal", "blue"),
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )
        ax2.plot(
            df_set[time_col],
            df_set[distal_col],
            label="Distal",
            color=color_map.get("Distal", "orange"),
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )
        ax2.set_ylabel("Proximal/Distal EMG RMS (mV)", color=color_map.get("Proximal", "blue"))
        ax2.tick_params(axis="y", labelcolor=color_map.get("Proximal", "blue"))
        ax2.set_ylim(*prox_dist_ylim)

        # Combined legend
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

        ax1.set_title(set_labels[idx])

    plt.tight_layout(rect=[0, 0, 1, 0.95] if fig_title else None)

    if save_path is None and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        save_path = os.path.join(results_dir, filename)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi)

    if show:
        plt.show()
    else:
        plt.close()

        
def isolate_extension_sets(
    df_sets: List[pd.DataFrame],
    *,
    torque_col: str = "Torque direction",
    threshold: float = 4.96,
) -> List[pd.DataFrame]:
    """Returns extension-only slices for each set (torque_col < threshold)."""
    out: List[pd.DataFrame] = []
    for df_set in df_sets:
        if torque_col not in df_set.columns:
            raise KeyError(f"'{torque_col}' not present in df_set columns; cannot isolate extensions.")
        out.append(df_set[df_set[torque_col] < threshold].copy())
    return out


def plot_emg_extension_sets(
    extension_sets: List[pd.DataFrame],
    *,
    time_col: str = "time_s",
    emg_plot_columns: Optional[Dict[str, str]] = None,
    fig_title: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    ylabels: Optional[Dict[str, str]] = None,
    ylims: Optional[Dict[str, Tuple[float, float]]] = None,
    results_dir: Optional[str] = None,
    filename: str = "plot.png",
    show: bool = True,
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """Plot extension-only EMG RMS signals per set (twin axis), with notebook colours."""

    if color_map is None:
        color_map = COLOR_MAP

    if emg_plot_columns is None:
        emg_plot_columns = {
            "bipolar": "Bipolar EMG_RMS",
            "proximal": "Proximal EMG_RMS",
            "distal": "Distal EMG_RMS",
        }
    if ylabels is None:
        ylabels = {
            "bipolar": "Bipolar EMG RMS (mV)",
            "proximal_distal": "Proximal/Distal EMG RMS (mV)",
        }
    if ylims is None:
        ylims = {
            "bipolar": (0, 650),          # slightly higher so bipolar is easier to see
            "proximal_distal": (0, 800),
        }

    set_labels = [f"Set {i}" for i in range(1, len(extension_sets) + 1)]

    fig = plt.figure(figsize=(15, 10))
    if fig_title:
        fig.suptitle(fig_title, fontsize=14)

    for idx, df_set in enumerate(extension_sets):
        ax1 = plt.subplot(2, 3, idx + 1)

        ax1.plot(
            df_set[time_col],
            df_set[emg_plot_columns["bipolar"]],
            label="Bipolar",
            color=color_map.get("Bipolar", "green"),
            linewidth=2.5,
            alpha=1.0,
            zorder=3,
        )
        ax1.set_xlabel("Time (seconds)")
        ax1.set_ylabel(ylabels["bipolar"], color=color_map.get("Bipolar", "green"))
        ax1.tick_params(axis="y", labelcolor=color_map.get("Bipolar", "green"))
        ax1.set_ylim(*ylims["bipolar"])
        ax1.grid(True)

        ax2 = ax1.twinx()
        ax2.plot(
            df_set[time_col],
            df_set[emg_plot_columns["proximal"]],
            label="Proximal",
            color=color_map.get("Proximal", "blue"),
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )
        ax2.plot(
            df_set[time_col],
            df_set[emg_plot_columns["distal"]],
            label="Distal",
            color=color_map.get("Distal", "orange"),
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )
        ax2.set_ylabel(ylabels["proximal_distal"], color=color_map.get("Proximal", "blue"))
        ax2.tick_params(axis="y", labelcolor=color_map.get("Proximal", "blue"))
        ax2.set_ylim(*ylims["proximal_distal"])

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

        ax1.set_title(set_labels[idx])

    plt.tight_layout(rect=[0, 0, 1, 0.95] if fig_title else None)

    if save_path is None and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        save_path = os.path.join(results_dir, filename)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi)

    if show:
        plt.show()
    else:
        plt.close()

def save_regression_plots_and_stats(
    df_sets_results: pd.DataFrame,
    *,
    results_dir: str,
    subdir: str,
    stats_csv_name: str,
    line_color: Optional[str] = None,
    show: bool = True,
) -> pd.DataFrame:
    """
    Replicates your per-metric regression plots vs Set + a stats CSV.

    - Saves plots into results_dir/subdir
    - Saves stats CSV into results_dir/subdir/stats_csv_name
    - Displays plots if show=True
    """
    if df_sets_results is None or df_sets_results.empty:
        return pd.DataFrame()

    plot_dir = os.path.join(results_dir, subdir)
    os.makedirs(plot_dir, exist_ok=True)

    reg_stats: List[dict] = []

    for col in df_sets_results.select_dtypes(include=[np.number]).columns:
        if col == "Set":
            continue

        x = df_sets_results["Set"].to_numpy(dtype=float)
        y = pd.to_numeric(df_sets_results[col], errors="coerce").to_numpy(dtype=float)

        mask = np.isfinite(y)
        x_clean = x[mask]
        y_clean = y[mask]

        if y_clean.size < 2 or float(np.nanstd(y_clean)) == 0.0:
            continue

        slope, intercept, r_value, p_value, std_err = linregress(x_clean, y_clean)
        y_pred = slope * x_clean + intercept
        r2 = float(r_value) ** 2

        reg_stats.append(
            {
                "Metric": col,
                "Slope": float(slope),
                "Intercept": float(intercept),
                "r": float(r_value),
                "r2": float(r2),
                "p-value": float(p_value),
                "std_err": float(std_err),
            }
        )

        # Plot
        fig = plt.figure(figsize=(7, 5))
        plt.scatter(x_clean, y_clean, label="Data", color="black")
        plt.plot(x_clean, y_pred, color=(line_color or "magenta"), label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
        plt.xlabel("Set")
        plt.ylabel(col)
        plt.title(f"{col} vs Set\nSlope={slope:.2f}, r={r_value:.2f}, r²={r2:.2f}")
        plt.legend()
        plt.grid(True, which="major", axis="both")
        ax = plt.gca()
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        plt.tight_layout()

        plot_path = os.path.join(plot_dir, f"{_sanitize_filename(col)}_vs_Set.png")
        plt.savefig(plot_path, dpi=300)

        if show:
            plt.show()
        else:
            plt.close(fig)

    stats_df = pd.DataFrame(reg_stats)
    stats_csv_path = os.path.join(plot_dir, stats_csv_name)
    stats_df.to_csv(stats_csv_path, index=False)

    return stats_df


# ---------------------------
# Main runner: set-level table builder (your core engine)
# ---------------------------

def run_emg_rms_extension_sets_drift(
    df_emg: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    *,
    completed_sets: int,
    fs: float = DEFAULT_FS,
    # segmentation
    comment_col: str = "comments",
    comment_time_col: str = "time_s",
    time_col: str = "time_s",
    torque_dir_col: str = "Torque direction",
    threshold: float = 4.96,
    min_rep_duration_s: float = 0.5,
    # rep handling rules
    fill_if_reps_between: Tuple[int, int] = (96, 100),  # 96–99 -> fill totals to 100
    failure_below: int = 96,
    # metrics spec: group -> signal_name -> column
    signal_groups: Optional[Dict[str, Dict[str, str]]] = None,
    # outputs
    results_dir: Optional[str] = None,
    csv_name: str = "QIF_EMG_RMS_extension_sets_drift.csv",
) -> pd.DataFrame:
    """
    Reproduces your RMS extension-set metrics + within-set drift logic, but modular.

    signal_groups example for EMG RMS:
    {
      "EMG_RMS": {
        "Proximal": "Proximal EMG_RMS",
        "Distal": "Distal EMG_RMS",
        "Bipolar": "Bipolar EMG_RMS",
      }
    }

    signal_groups example for NORMALISED RMS (your norm_types):
    {
      "MVIC_Max": {...},
      "MVIC_Peak": {...},
      "MVDC_Max": {...},
      "MVDC_Peak": {...},
    }
    """
    if signal_groups is None or not isinstance(signal_groups, dict) or len(signal_groups) == 0:
        raise ValueError("signal_groups must be provided (dict of dicts).")

    window_size = int(0.2 * float(fs))  # 0.2s in samples

    # Build set slices
    set_ranges = get_set_time_ranges(
        df_qif_comments,
        completed_sets=completed_sets,
        comment_col=comment_col,
        time_col=comment_time_col,
        set_prefix="set",
    )
    df_sets = split_df_into_sets(df_emg, set_ranges, time_col=time_col)

    results: List[dict] = []
    drift_stop = False  # match your notebook behaviour

    for set_idx, df_set in enumerate(df_sets, start=1):
        rep_windows = detect_extension_rep_windows(
            df_set,
            time_col=time_col,
            torque_dir_col=torque_dir_col,
            threshold=threshold,
            min_duration_s=min_rep_duration_s,
        )

        ext_reps_raw = len(rep_windows)
        total_time = float(np.sum([w.duration_s for w in rep_windows])) if rep_windows else 0.0
        avg_rep_time = float(total_time / ext_reps_raw) if ext_reps_raw > 0 else 0.0

        # Rep handling
        reps_status = "ok"
        ext_reps_reported = ext_reps_raw

        low, high = fill_if_reps_between
        if low <= ext_reps_raw < high:
            reps_status = "detector_fill"
            ext_reps_reported = high
        elif ext_reps_raw < failure_below:
            reps_status = "failure"
            ext_reps_reported = ext_reps_raw

        row = {
            "Set": set_idx,
            "Total Extension Time (s)": round(total_time, 2),
            "Extension Repetitions (raw)": ext_reps_raw,
            "Extension Repetitions (reported)": ext_reps_reported,
            "Rep Handling": reps_status,
            "Average Extension Time (s)": round(avg_rep_time, 2),
        }

        # Compute metrics for each group & signal
        for group_name, sigmap in signal_groups.items():
            for signal_name, col in sigmap.items():
                prefix = f"{group_name} {signal_name}"
                def _metric_round(value, digits):
                    return float(value) if str(group_name).startswith("M_WAVE_") else round(value, digits)


                if col not in df_set.columns:
                    # Keep schema stable even if missing
                    row[f"{prefix} - Average Peak"] = np.nan
                    row[f"{prefix} - Average Extension"] = np.nan
                    row[f"{prefix} - Max 0.2s"] = np.nan
                    row[f"{prefix} - Total (norm to 100 reps)"] = np.nan

                    row[f"{prefix} - SD of Mean (between reps)"] = np.nan
                    row[f"{prefix} - CV of Mean (between reps)"] = np.nan
                    row[f"{prefix} - SD of Peak (between reps)"] = np.nan
                    row[f"{prefix} - CV of Peak (between reps)"] = np.nan
                    row[f"{prefix} - SD of Max0.2s (between reps)"] = np.nan
                    row[f"{prefix} - CV of Max0.2s (between reps)"] = np.nan

                    for kind in ["Mean", "Peak", "Max0.2s"]:
                        row[f"{prefix} - Drift Slope ({kind})"] = np.nan
                        row[f"{prefix} - Δ5 ({kind})"] = np.nan
                        row[f"{prefix} - Δ5 (%) ({kind})"] = np.nan
                        row[f"{prefix} - Δ10 ({kind})"] = np.nan
                        row[f"{prefix} - Δ10 (%) ({kind})"] = np.nan
                        row[f"{prefix} - ΔHalf ({kind})"] = np.nan
                        row[f"{prefix} - ΔHalf (%) ({kind})"] = np.nan
                    continue

                rep_metrics = compute_rep_metrics_for_col(
                    df_set,
                    rep_windows,
                    col=col,
                    window_size=window_size,
                )

                mean_arr = rep_metrics["mean"]
                peak_arr = rep_metrics["peak"]
                max02_arr = rep_metrics["max0.2s"]

                n_reps = int(mean_arr.size)

                # Between-rep variability
                def _sd(arr: np.ndarray) -> float:
                    return float(np.std(arr)) if arr.size > 1 else 0.0

                def _cv(arr: np.ndarray) -> float:
                    m = float(np.mean(arr)) if arr.size > 0 else 0.0
                    return float((_sd(arr) / m * 100.0)) if m != 0 else 0.0

                row[f"{prefix} - SD of Mean (between reps)"] = _metric_round(_sd(mean_arr), 2)
                row[f"{prefix} - CV of Mean (between reps)"] = _metric_round(_cv(mean_arr), 2)
                row[f"{prefix} - SD of Peak (between reps)"] = _metric_round(_sd(peak_arr), 2)
                row[f"{prefix} - CV of Peak (between reps)"] = _metric_round(_cv(peak_arr), 2)
                row[f"{prefix} - SD of Max0.2s (between reps)"] = _metric_round(_sd(max02_arr), 2)
                row[f"{prefix} - CV of Max0.2s (between reps)"] = _metric_round(_cv(max02_arr), 2)

                # Set-level averages
                row[f"{prefix} - Average Peak"] = _metric_round(float(np.mean(peak_arr)) if peak_arr.size else 0.0, 2)
                row[f"{prefix} - Average Extension"] = _metric_round(float(np.mean(mean_arr)) if mean_arr.size else 0.0, 2)
                row[f"{prefix} - Max 0.2s"] = _metric_round(float(np.mean(max02_arr)) if max02_arr.size else 0.0, 2)

                # Totals: RAW total and optional fill-to-100 totals
                total_raw = float(np.sum(rep_metrics["total"])) if rep_metrics["total"].size else 0.0
                total_norm = total_raw

                if reps_status == "detector_fill":
                    avg_rep_val = float(np.mean(mean_arr)) if mean_arr.size else 0.0
                    missing = 100 - ext_reps_raw
                    total_norm = total_raw + missing * avg_rep_val

                row[f"{prefix} - Total (norm to 100 reps)"] = _metric_round(total_norm, 2)

                # Drift across reps (within set)
                if (not drift_stop) and (n_reps >= 20):
                    for kind, arr in [("Mean", mean_arr), ("Peak", peak_arr), ("Max0.2s", max02_arr)]:
                        d = compute_within_set_drift_metrics(arr)
                        row[f"{prefix} - Drift Slope ({kind})"] = _metric_round(d["slope"], 4) if np.isfinite(d["slope"]) else np.nan
                        row[f"{prefix} - Δ5 ({kind})"] = _metric_round(d["d5"], 2) if np.isfinite(d["d5"]) else np.nan
                        row[f"{prefix} - Δ5 (%) ({kind})"] = _metric_round(d["d5_pct"], 2) if np.isfinite(d["d5_pct"]) else np.nan
                        row[f"{prefix} - Δ10 ({kind})"] = _metric_round(d["d10"], 2) if np.isfinite(d["d10"]) else np.nan
                        row[f"{prefix} - Δ10 (%) ({kind})"] = _metric_round(d["d10_pct"], 2) if np.isfinite(d["d10_pct"]) else np.nan
                        row[f"{prefix} - ΔHalf ({kind})"] = _metric_round(d["dhalf"], 2) if np.isfinite(d["dhalf"]) else np.nan
                        row[f"{prefix} - ΔHalf (%) ({kind})"] = _metric_round(d["dhalf_pct"], 2) if np.isfinite(d["dhalf_pct"]) else np.nan
                else:
                    for kind in ["Mean", "Peak", "Max0.2s"]:
                        row[f"{prefix} - Drift Slope ({kind})"] = np.nan
                        row[f"{prefix} - Δ5 ({kind})"] = np.nan
                        row[f"{prefix} - Δ5 (%) ({kind})"] = np.nan
                        row[f"{prefix} - Δ10 ({kind})"] = np.nan
                        row[f"{prefix} - Δ10 (%) ({kind})"] = np.nan
                        row[f"{prefix} - ΔHalf ({kind})"] = np.nan
                        row[f"{prefix} - ΔHalf (%) ({kind})"] = np.nan

        # Match your behaviour: once we hit a short set (<20 reps), stop drift for all remaining sets
        if ext_reps_raw < 20:
            drift_stop = True

        results.append(row)

    df_out = pd.DataFrame(results)
    if any(str(group).startswith("M_WAVE_") for group in signal_groups):
        df_out["RMS Export Precision"] = "full_precision_v1"

    if results_dir:
        _ensure_dir(results_dir)
        csv_path = os.path.join(results_dir, csv_name)
        df_out.to_csv(csv_path, index=False)
        print(f"✅ Saved: {csv_path}")

    return df_out


# ---------------------------
# One-call convenience: run + figures + regressions
# ---------------------------

def run_emg_rms_drift_with_figures(
    df_emg: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    *,
    completed_sets: int,
    signal_groups_raw: Dict[str, Dict[str, str]],
    signal_groups_normalised: Optional[Dict[str, Dict[str, str]]] = None,
    fs: float = DEFAULT_FS,
    results_dir: Optional[str] = None,
    # plotting behavior
    show_plots: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Convenience wrapper that reproduces your notebook flow:
    1) Set time ranges -> df_sets
    2) RMS sets plot (whole set)
    3) Extension-only plots (raw + optional normalised columns)
    4) Build set table(s) (raw + optional normalised)
    5) Regression plots + stats CSVs for each table

    Returns dict of outputs:
      {
        "df_raw": ...,
        "stats_raw": ...,
        "df_norm": ... (optional),
        "stats_norm": ... (optional),
      }
    """
    # Build sets once
    set_ranges = get_set_time_ranges(df_qif_comments, completed_sets=completed_sets)
    df_sets = split_df_into_sets(df_emg, set_ranges)

    # 1) Whole-set RMS figure
    plot_emg_rms_sets(df_sets, results_dir=results_dir, filename="QIF_EMG_RMS_Sets.png", show=show_plots)

    # 2) Extension-only (raw)
    extension_sets = isolate_extension_sets(df_sets)
    plot_emg_extension_sets(extension_sets, results_dir=results_dir, filename="QIF_EMG_RMS_Extension_Sets.png", show=show_plots)

    # 3) Raw table + regressions
    df_raw = run_emg_rms_extension_sets_drift(
        df_emg=df_emg,
        df_qif_comments=df_qif_comments,
        completed_sets=completed_sets,
        fs=fs,
        signal_groups=signal_groups_raw,
        results_dir=results_dir,
        csv_name="QIF_EMG_RMS_extension_sets_results.csv",
    )

    stats_raw = pd.DataFrame()
    if results_dir:
        stats_raw = save_regression_plots_and_stats(
            df_raw,
            results_dir=results_dir,
            subdir="qif_emg_rms_extension_sets_regression_plots",
            stats_csv_name="qif_emg_rms_extension_sets_regression_statistics.csv",
            line_color="magenta",
            show=show_plots,
        )

    out = {"df_raw": df_raw, "stats_raw": stats_raw}

    # 4) Normalised plots + table + regressions (optional)
    if signal_groups_normalised:
        # plot the four standard normalisation overlays, if columns exist
        plot_specs = [
            ("MVIC_Max", "QIF_EMG_RMS_Extension_Sets_Normal_Max_MVIC.png",
             {"bipolar": "Bipolar EMG_RMS_Normal_Max", "proximal": "Proximal EMG_RMS_Normal_Max", "distal": "Distal EMG_RMS_Normal_Max"},
             {"bipolar": "Bipolar EMG RMS (% Max MVIC)", "proximal_distal": "Proximal/Distal EMG RMS (% Max MVIC)"},
             {"bipolar": (0, 100), "proximal_distal": (0, 120)}),
            ("MVIC_Peak", "QIF_EMG_RMS_Extension_Sets_Normal_Peak_MVIC.png",
             {"bipolar": "Bipolar EMG_RMS_Normal_Peak", "proximal": "Proximal EMG_RMS_Normal_Peak", "distal": "Distal EMG_RMS_Normal_Peak"},
             {"bipolar": "Bipolar EMG RMS (% Peak MVIC)", "proximal_distal": "Proximal/Distal EMG RMS (% Peak MVIC)"},
             {"bipolar": (0, 100), "proximal_distal": (0, 120)}),
            ("MVDC_Max", "QIF_EMG_RMS_Extension_Sets_Normal_Max_MVDC.png",
             {"bipolar": "MVDC Bipolar EMG_RMS_Normal_Max", "proximal": "MVDC Proximal EMG_RMS_Normal_Max", "distal": "MVDC Distal EMG_RMS_Normal_Max"},
             {"bipolar": "Bipolar EMG RMS (% Max MVDC)", "proximal_distal": "Proximal/Distal EMG RMS (% Max MVDC)"},
             {"bipolar": (0, 100), "proximal_distal": (0, 120)}),
            ("MVDC_Peak", "QIF_EMG_RMS_Extension_Sets_Normal_Peak_MVDC.png",
             {"bipolar": "MVDC Bipolar EMG_RMS_Normal_Peak", "proximal": "MVDC Proximal EMG_RMS_Normal_Peak", "distal": "MVDC Distal EMG_RMS_Normal_Peak"},
             {"bipolar": "Bipolar EMG RMS (% Peak MVDC)", "proximal_distal": "Proximal/Distal EMG RMS (% Peak MVDC)"},
             {"bipolar": (0, 100), "proximal_distal": (0, 120)}),
        ]

        for _, fname, cols, ylabs, ylims in plot_specs:
            # only attempt if all requested columns exist
            if all(c in extension_sets[0].columns for c in cols.values()):
                plot_emg_extension_sets(
                    extension_sets,
                    results_dir=results_dir,
                    filename=fname,
                    emg_plot_columns=cols,
                    ylabels=ylabs,
                    ylims=ylims,
                    show=show_plots,
                )

        df_norm = run_emg_rms_extension_sets_drift(
            df_emg=df_emg,
            df_qif_comments=df_qif_comments,
            completed_sets=completed_sets,
            fs=fs,
            signal_groups=signal_groups_normalised,
            results_dir=results_dir,
            csv_name="QIF_EMG_RMS_extension_sets_normalised_results.csv",
        )

        stats_norm = pd.DataFrame()
        if results_dir:
            stats_norm = save_regression_plots_and_stats(
                df_norm,
                results_dir=results_dir,
                subdir="qif_emg_rms_extension_sets_normalised_regression_plots",
                stats_csv_name="qif_emg_rms_extension_sets_normalised_regression_statistics.csv",
                line_color="forestgreen",
                show=show_plots,
            )

        out["df_norm"] = df_norm
        out["stats_norm"] = stats_norm

    return out
