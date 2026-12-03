
"""
MOSTLY_QIF_EMG_PSD_DRIFT

Power Spectral Density (PSD) + FFT “harmonics” visualisation and within-set PSD drift
for QIF EMG (band-passed amplitude stream).

This module is intended to mirror the call signature of the EMG RMS/AUC drift modules:
you pass the continuous EMG dataframe plus QIF comments, and the module determines set
time ranges internally. PSD feature extraction is performed on EXTENSION-ONLY data
(isolated using Torque direction within each set), matching the original notebook workflow.

Typical use
-----------
out = run_emg_psd_drift_with_figures(
    df_emg=df_emg_amp_filt_with_torque,   # must include time_s, Torque direction, and EMG channels
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    fs=2000,
    results_dir=results_paths["results_fatigue"],
    show_plots=True,
    n_windows=10,
)

Outputs
-------
out["df_psd"]        : set-level PSD features (bands B1–B5, Lower, Higher, MPF) for each channel
out["df_psd_stats"]  : regression stats of PSD features vs set number
out["df_psd_drift"]  : within-set drift (slope/ΔHalf/Δ10) computed across rep-windows (extensions)
out["df_sets"]       : list of continuous per-set DataFrames (time-based slicing)
out["extension_sets"]: list of extension-only per-set DataFrames (concatenated extension reps)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from scipy.signal import welch
from scipy.stats import linregress


# -----------------------------
# Defaults / column names
# -----------------------------
DEFAULT_TIME_COL = "time_s"
DEFAULT_TORQUE_DIR_COL = "Torque direction"
DEFAULT_COMMENT_COL = "comments"
DEFAULT_COMMENT_TIME_COL = "time_s"

DEFAULT_CHANNELS = ["Proximal EMG", "Distal EMG", "Bipolar EMG"]

# Extension threshold used in your notebook
EXTENSION_TORQUE_DIR_THRESHOLD = 4.96
MIN_EXTENSION_DURATION_S = 0.5


# -----------------------------
# Small helpers
# -----------------------------
def safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if arr is not None and len(arr) > 0 else float("nan")


def safe_pct_change(a: float, b: float) -> float:
    return float(((b - a) / a) * 100.0) if a not in (0, 0.0) and not np.isnan(a) else float("nan")


# -----------------------------
# Sets from comments (same pattern as RMS/AUC modules)
# -----------------------------
def get_set_time_ranges(
    df_qif_comments: pd.DataFrame,
    *,
    completed_sets: int,
    comment_col: str = DEFAULT_COMMENT_COL,
    time_col: str = DEFAULT_COMMENT_TIME_COL,
) -> List[Tuple[float, float]]:
    """
    Extract (start_s, end_s) set ranges from df_qif_comments using tags:
    set_1_start/set_1_end ... set_N_start/set_N_end
    """
    if df_qif_comments is None or df_qif_comments.empty:
        raise ValueError("df_qif_comments is empty; cannot determine set time ranges.")
    if comment_col not in df_qif_comments.columns:
        raise KeyError(f"comment_col '{comment_col}' not found in df_qif_comments columns.")
    if time_col not in df_qif_comments.columns:
        raise KeyError(f"time_col '{time_col}' not found in df_qif_comments columns.")

    ranges: List[Tuple[float, float]] = []
    comments = df_qif_comments[comment_col].astype(str).values

    for i in range(1, int(completed_sets) + 1):
        s_tag = f"set_{i}_start"
        e_tag = f"set_{i}_end"
        if s_tag not in comments or e_tag not in comments:
            continue

        s_vals = df_qif_comments.loc[df_qif_comments[comment_col] == s_tag, time_col].values
        e_vals = df_qif_comments.loc[df_qif_comments[comment_col] == e_tag, time_col].values
        if s_vals.size == 0 or e_vals.size == 0:
            continue

        s = float(s_vals[0])
        e = float(e_vals[0])
        if e > s:
            ranges.append((s, e))

    if not ranges:
        raise ValueError("No valid (start,end) ranges found in df_qif_comments for requested sets.")
    return ranges


def split_df_into_sets(
    df: pd.DataFrame,
    set_ranges: List[Tuple[float, float]],
    *,
    time_col: str = DEFAULT_TIME_COL,
) -> List[pd.DataFrame]:
    """Slices df into per-set DataFrames using time_col and set_ranges."""
    if df is None or df.empty:
        raise ValueError("Input df is empty or None.")
    if time_col not in df.columns:
        raise KeyError(f"time_col '{time_col}' not found in df columns.")

    df_sets: List[pd.DataFrame] = []
    for (start_s, end_s) in set_ranges:
        df_set = df[(df[time_col] >= start_s) & (df[time_col] < end_s)].copy().reset_index(drop=True)
        df_sets.append(df_set)
    return df_sets


# -----------------------------
# Extension extraction
# -----------------------------
def find_extension_reps(
    df_set: pd.DataFrame,
    *,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
    threshold: float = EXTENSION_TORQUE_DIR_THRESHOLD,
    min_duration_s: float = MIN_EXTENSION_DURATION_S,
) -> List[Tuple[int, int]]:
    """
    Identify extension reps within a set using torque direction thresholding.
    Returns list of (start_idx, end_idx) index pairs (end exclusive).
    """
    if torque_dir_col not in df_set.columns:
        raise KeyError(f"'{torque_dir_col}' missing from df_set; cannot isolate extensions.")
    if time_col not in df_set.columns:
        raise KeyError(f"'{time_col}' missing from df_set; cannot compute durations.")

    ext_mask = df_set[torque_dir_col] < threshold

    starts = df_set.index[(ext_mask) & (df_set[torque_dir_col].shift(1) >= threshold)].tolist()
    ends = df_set.index[(~ext_mask) & (df_set[torque_dir_col].shift(1) < threshold)].tolist()

    if len(df_set) > 0 and bool(ext_mask.iloc[0]):
        starts.insert(0, int(df_set.index[0]))

    reps: List[Tuple[int, int]] = []
    for s in starts:
        for e in ends:
            if e > s:
                dur = float(df_set[time_col].iloc[e] - df_set[time_col].iloc[s])
                if dur >= min_duration_s:
                    reps.append((int(s), int(e)))
                break
    return reps


def build_extension_sets(
    df_sets: List[pd.DataFrame],
    *,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
) -> List[pd.DataFrame]:
    """
    For each set, concatenate all detected extension reps into a single extension-only DataFrame.
    """
    extension_sets: List[pd.DataFrame] = []
    for df_set in df_sets:
        reps = find_extension_reps(df_set, time_col=time_col, torque_dir_col=torque_dir_col)
        if not reps:
            extension_sets.append(df_set.iloc[0:0].copy().reset_index(drop=True))  # empty, same columns
            continue
        parts = [df_set.iloc[s:e].copy() for (s, e) in reps]
        ext_df = pd.concat(parts, axis=0, ignore_index=True)
        extension_sets.append(ext_df)
    return extension_sets


# -----------------------------
# FFT “harmonics” plotting
# -----------------------------
def analyze_emg_harmonics_hann(
    df_sets: List[pd.DataFrame],
    *,
    channels: List[str] = DEFAULT_CHANNELS,
    fs: float = 2000.0,
    freq_max: float = 500.0,
    extension_sets: Optional[List[pd.DataFrame]] = None,
    save_prefix: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Visualize EMG FFT magnitude (Hanning window) for:
      1) All sets combined (mean over sets, N_fft=4096 per set)
      2) Individual sets
      3) All extension sets combined (if provided)
      4) Individual extension sets (if provided)
    """
    color_map = {"Bipolar EMG": "green", "Proximal EMG": "blue", "Distal EMG": "orange"}

    def mean_fft_mag(dfs: List[pd.DataFrame], channel: str, N_fft: int = 4096):
        fft_mags = []
        for df in dfs:
            if channel not in df.columns:
                continue
            x = df[channel].values.astype(float)
            x = x - np.mean(x)
            if len(x) < N_fft:
                continue
            x = x[:N_fft]
            xw = x * np.hanning(N_fft)
            fft_vals = np.abs(np.fft.rfft(xw))
            fft_mags.append(fft_vals)
        if not fft_mags:
            return None, None
        mean_mag = np.mean(fft_mags, axis=0)
        freqs = np.fft.rfftfreq(N_fft, 1 / fs)
        return freqs, mean_mag

    # 1) All sets combined
    plt.figure(figsize=(10, 6))
    for ch in channels:
        freqs, mean_mag = mean_fft_mag(df_sets, ch, N_fft=4096)
        if freqs is None:
            continue
        plt.plot(freqs, mean_mag, label=ch.replace(" EMG", ""), color=color_map.get(ch, None))
    plt.xlim(0, freq_max)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean FFT Magnitude")
    plt.title("EMG Harmonics (All Sets Combined, Hanning Window)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_all_sets_combined.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    # 2) Individual sets
    n_sets = len(df_sets)
    plt.figure(figsize=(15, max(4 * n_sets, 4)))
    for idx, df in enumerate(df_sets):
        plt.subplot(n_sets, 1, idx + 1)
        for ch in channels:
            freqs, mag = mean_fft_mag([df], ch, N_fft=4096)
            if freqs is None:
                continue
            plt.plot(freqs, mag, label=ch.replace(" EMG", ""), color=color_map.get(ch, None))
        plt.xlim(0, freq_max)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("FFT Magnitude")
        plt.title(f"EMG Harmonics (Set {idx+1}, Hanning Window)")
        plt.legend()
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_individual_sets.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    # 3/4) Extension sets
    if extension_sets is not None:
        plt.figure(figsize=(10, 6))
        for ch in channels:
            freqs, mean_mag = mean_fft_mag(extension_sets, ch, N_fft=4096)
            if freqs is None:
                continue
            plt.plot(freqs, mean_mag, label=ch.replace(" EMG", ""), color=color_map.get(ch, None))
        plt.xlim(0, freq_max)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Mean FFT Magnitude")
        plt.title("EMG Harmonics (All Extension Sets Combined, Hanning Window)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_prefix:
            plt.savefig(f"{save_prefix}_all_extension_sets_combined.png", dpi=300)
        if show:
            plt.show()
        plt.close()

        n_ext = len(extension_sets)
        plt.figure(figsize=(15, max(4 * n_ext, 4)))
        for idx, df in enumerate(extension_sets):
            plt.subplot(n_ext, 1, idx + 1)
            for ch in channels:
                freqs, mag = mean_fft_mag([df], ch, N_fft=4096)
                if freqs is None:
                    continue
                plt.plot(freqs, mag, label=ch.replace(" EMG", ""), color=color_map.get(ch, None))
            plt.xlim(0, freq_max)
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("FFT Magnitude")
            plt.title(f"EMG Harmonics (Extension Set {idx+1}, Hanning Window)")
            plt.legend()
            plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_prefix:
            plt.savefig(f"{save_prefix}_individual_extension_sets.png", dpi=300)
        if show:
            plt.show()
        plt.close()


def fft_on_concatenated_separate_figures(
    df_sets: List[pd.DataFrame],
    channels: List[str],
    *,
    fs: float = 2000.0,
    freq_max: float = 500.0,
    save_prefix: Optional[str] = None,
    show: bool = True,
) -> None:
    """Concatenate all sets and plot one FFT per channel (one figure each)."""
    color_map = {"Bipolar EMG": "green", "Proximal EMG": "blue", "Distal EMG": "orange"}

    fft_results = {}
    for ch in channels:
        series = [df[ch].values for df in df_sets if ch in df.columns and len(df) > 0]
        if not series:
            continue
        x = np.concatenate(series).astype(float)
        x = x - np.mean(x)
        N = len(x)
        xw = x * np.hanning(N)
        fft_vals = np.abs(np.fft.rfft(xw))
        freqs = np.fft.rfftfreq(N, 1 / fs)
        fft_results[ch] = (freqs, fft_vals)

    for focus_ch in channels:
        if focus_ch not in fft_results:
            continue
        freqs, fft_vals = fft_results[focus_ch]
        plt.figure(figsize=(10, 6))
        plt.plot(freqs, fft_vals, label=focus_ch.replace(" EMG", ""), color=color_map.get(focus_ch, None), alpha=0.9, linewidth=2.5)
        plt.xlim(0, freq_max)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("FFT Magnitude")
        plt.title(f"EMG Harmonics (All Sets Combined) - {focus_ch.replace(' EMG', '')}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_prefix:
            plt.savefig(f"{save_prefix}_{focus_ch.replace(' EMG','')}_harmonics.png", dpi=300)
        if show:
            plt.show()
        plt.close()


def overlay_fft_by_set_channels(
    df_sets: List[pd.DataFrame],
    *,
    channels: List[str] = DEFAULT_CHANNELS,
    fs: float = 2000.0,
    freq_max: float = 500.0,
    save_prefix: Optional[str] = None,
    show: bool = True,
) -> None:
    """Overlay FFT curves across sets for each channel (legend if <=6 sets else colorbar)."""

    def compute_fft(df: pd.DataFrame, channel: str, N_fft: int = 4096):
        if channel not in df.columns:
            return None, None
        x = df[channel].values.astype(float)
        x = x - np.mean(x)
        if len(x) < N_fft:
            return None, None
        x = x[:N_fft]
        xw = x * np.hanning(N_fft)
        fft_vals = np.abs(np.fft.rfft(xw))
        freqs = np.fft.rfftfreq(N_fft, 1 / fs)
        return freqs, fft_vals

    n_sets = len(df_sets)
    cmap = plt.colormaps["viridis"].resampled(max(n_sets, 2))

    for channel in channels:
        plt.figure(figsize=(10, 6))
        for idx, df in enumerate(df_sets):
            freqs, fft_mag = compute_fft(df, channel)
            if freqs is None:
                continue
            plt.plot(freqs, fft_mag, color=cmap(idx), alpha=0.6, lw=1.2, label=f"Set {idx+1}" if n_sets <= 6 else None)

        plt.xlim(0, freq_max)
        plt.xlabel("Frequency (Hz)", fontsize=12)
        plt.ylabel("FFT Magnitude", fontsize=12)
        plt.title(f"FFT Overlay – {channel} ({'Extension Sets' if False else 'Sets'})", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)

        if n_sets > 6:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=1, vmax=n_sets))
            cbar = plt.colorbar(sm, ax=plt.gca())
            cbar.set_label("Set #", fontsize=11)
        else:
            plt.legend(fontsize=9)

        plt.tight_layout()
        if save_prefix:
            plt.savefig(f"{save_prefix}_{channel.replace(' ','_')}_overlay.png", dpi=300)
        if show:
            plt.show()
        plt.close()


# -----------------------------
# PSD feature extraction
# -----------------------------
def compute_band_powers(
    data: np.ndarray,
    fs: float,
    bands: List[Tuple[float, float]] = [(20, 60), (60, 100), (100, 200), (200, 350), (350, 500)],
) -> Dict[str, float]:
    """
    Welch PSD -> integrate power in bands B1..B5 between 20–500 Hz,
    plus Lower (B1+B2), Higher (B4+B5), and MPF.
    Uses nperseg=4096, fallback to 2048.
    """
    data = np.asarray(data, dtype=float)
    if len(data) >= 4096:
        nperseg = 4096
    elif len(data) >= 2048:
        nperseg = 2048
    else:
        raise ValueError(f"Not enough samples ({len(data)}) for Welch PSD (min 2048 required).")

    f, Pxx = welch(data, fs=fs, nperseg=nperseg)

    valid = (f >= 20) & (f <= 500)
    f = f[valid]
    Pxx = Pxx[valid]

    band_labels = ["B1", "B2", "B3", "B4", "B5"]
    band_powers: Dict[str, float] = {}
    for label, (low, high) in zip(band_labels, bands):
        idx = (f >= low) & (f < high if label != "B5" else f <= high)
        band_powers[label] = float(np.trapezoid(Pxx[idx], f[idx])) if np.any(idx) else float("nan")

    lower = band_powers["B1"] + band_powers["B2"]
    higher = band_powers["B4"] + band_powers["B5"]

    mpf = float(np.sum(f * Pxx) / np.sum(Pxx)) if np.sum(Pxx) != 0 else float("nan")

    return {**band_powers, "Lower": float(lower), "Higher": float(higher), "MPF": mpf}


def analyze_emg_bands(
    df_sets: List[pd.DataFrame],
    *,
    fs: float = 2000.0,
    channels: List[str] = DEFAULT_CHANNELS,
) -> pd.DataFrame:
    """Compute set-level PSD features for each channel using Welch integration."""
    results = []
    for idx, df in enumerate(df_sets, start=1):
        row: Dict[str, float] = {"Set": idx}
        for ch in channels:
            if ch not in df.columns or len(df) == 0:
                for k in ["B1", "B2", "B3", "B4", "B5", "Lower", "Higher", "MPF"]:
                    row[f"{ch}_{k}"] = float("nan")
                continue
            metrics = compute_band_powers(df[ch].values, fs)
            for k, v in metrics.items():
                row[f"{ch}_{k}"] = v
        results.append(row)
    return pd.DataFrame(results)


# -----------------------------
# PSD plotting (band bars, lower/higher, MPF)
# -----------------------------
def plot_band_powers(results_df: pd.DataFrame, channel: str, *, save_path: Optional[str] = None, show: bool = True) -> None:
    bands = ["B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(results_df["Set"]))
    width = 0.15

    plt.figure(figsize=(12, 6))
    for i, band in enumerate(bands):
        plt.bar(x + i * width, results_df[f"{channel}_{band}"], width, label=band)
    plt.xlabel("Set")
    plt.ylabel("Power (a.u.)")
    plt.title(f"{channel} Band Powers Across Sets")
    plt.xticks(x + 2 * width, results_df["Set"])
    plt.legend(title="Bands")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_lower_higher(results_df: pd.DataFrame, channel: str, *, save_path: Optional[str] = None, show: bool = True) -> None:
    x = np.arange(len(results_df["Set"]))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, results_df[f"{channel}_Lower"], width, label="Lower (B1+B2)")
    plt.bar(x + width / 2, results_df[f"{channel}_Higher"], width, label="Higher (B4+B5)")
    plt.xlabel("Set")
    plt.ylabel("Power (a.u.)")
    plt.title(f"{channel} Lower vs Higher Band Power Across Sets")
    plt.xticks(x, results_df["Set"])
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_mpf(results_df: pd.DataFrame, channel: str, *, save_path: Optional[str] = None, show: bool = True) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(results_df["Set"], results_df[f"{channel}_MPF"], marker="o", color='midnightblue', alpha=0.85, linewidth=3)
    plt.xlabel("Set")
    plt.ylabel("Mean Power Frequency (Hz)")
    plt.title(f"{channel} MPF Across Sets")
    plt.grid(True, which="major", axis="both")
    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# -----------------------------
# Regression stats of PSD vs set
# -----------------------------
def compute_regression_stats(results_df: pd.DataFrame, channel: str) -> pd.DataFrame:
    metrics = ["B1", "B2", "B3", "B4", "B5", "Lower", "Higher", "MPF"]
    x = results_df["Set"].values.astype(float)

    rows = []
    for m in metrics:
        y = pd.to_numeric(results_df[f"{channel}_{m}"], errors="coerce").values.astype(float)
        mask = ~np.isnan(y)
        if mask.sum() < 2 or np.nanstd(y[mask]) == 0:
            rows.append({"Channel": channel, "Metric": m, "Slope": np.nan, "r": np.nan, "r2": np.nan, "p-value": np.nan})
            continue

        slope, intercept, r, p, stderr = linregress(x[mask], y[mask])
        rows.append({"Channel": channel, "Metric": m, "Slope": float(slope), "r": float(r), "r2": float(r**2), "p-value": float(p)})
    return pd.DataFrame(rows)


def emg_psd_stats(results_psd_df: pd.DataFrame, *, save_dir: str, channels: List[str] = DEFAULT_CHANNELS) -> pd.DataFrame:
    os.makedirs(save_dir, exist_ok=True)

    all_stats = [compute_regression_stats(results_psd_df, ch) for ch in channels]
    full_stats = pd.concat(all_stats, ignore_index=True)

    stats_path = os.path.join(save_dir, "emg_psd_regression_stats.csv")
    full_stats.to_csv(stats_path, index=False)
    print(f"Regression stats saved to: {stats_path}")

    return full_stats


# -----------------------------
# PSD drift across extension reps within each set
# -----------------------------
def analyze_psd_drift(
    df_sets: List[pd.DataFrame],
    *,
    fs: float = 2000.0,
    channels: List[str] = DEFAULT_CHANNELS,
    n_windows: int = 10,
    min_reps: int = 20,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
) -> pd.DataFrame:
    """
    Drift across a set computed by:
      1) detect extension reps using torque_dir_col
      2) group reps into n_windows consecutive windows
      3) compute PSD features on concatenated samples per window
      4) compute slope across windows + ΔHalf and Δ10 endpoints
    """
    results = []
    psd_metrics = ["B1", "B2", "B3", "B4", "B5", "Lower", "Higher", "MPF"]

    for set_idx, df_set in enumerate(df_sets, start=1):
        print(f"Processing Set {set_idx}...")

        reps = find_extension_reps(df_set, time_col=time_col, torque_dir_col=torque_dir_col)
        n_reps = len(reps)
        row: Dict[str, float] = {"Set": set_idx, "Total_Reps": n_reps}

        if n_reps < min_reps:
            print(f"  ⚠️ Set {set_idx}: Only {n_reps} reps (< {min_reps}). Skipping drift analysis.")
            for ch in channels:
                for metric in psd_metrics:
                    for stat in ["Slope", "ΔHalf", "ΔHalf_%", "Δ10", "Δ10_%"]:
                        row[f"{ch}_{metric}_{stat}"] = np.nan
            results.append(row)
            continue

        reps_per_window = n_reps // n_windows
        if reps_per_window < 1:
            n_windows_eff = max(3, n_reps // 5)
            reps_per_window = max(1, n_reps // n_windows_eff)
            n_windows = n_windows_eff
            print(f"  ⚠️ Set {set_idx}: Reduced to {n_windows} windows for analysis.")
        else:
            n_windows_eff = n_windows

        for ch in channels:
            window_psd: Dict[str, List[float]] = {m: [] for m in psd_metrics}

            for win_idx in range(n_windows_eff):
                start_rep = win_idx * reps_per_window
                end_rep = start_rep + reps_per_window if win_idx < n_windows_eff - 1 else n_reps

                window_data = []
                for rep_idx in range(start_rep, end_rep):
                    s, e = reps[rep_idx]
                    if ch in df_set.columns:
                        window_data.extend(df_set[ch].iloc[s:e].values)

                window_data = np.asarray(window_data, dtype=float)

                if len(window_data) >= 2048:
                    psd_result = compute_band_powers(window_data, fs)
                    for m in psd_metrics:
                        window_psd[m].append(psd_result[m])
                else:
                    print(f"  ⚠️ Set {set_idx}, {ch}, Window {win_idx+1}: Too few samples ({len(window_data)})")
                    for m in psd_metrics:
                        window_psd[m].append(np.nan)

            for m in psd_metrics:
                values = np.asarray(window_psd[m], dtype=float)

                if np.isnan(values).sum() > n_windows_eff // 2:
                    for stat in ["Slope", "ΔHalf", "ΔHalf_%", "Δ10", "Δ10_%"]:
                        row[f"{ch}_{m}_{stat}"] = np.nan
                    continue

                valid_idx = ~np.isnan(values)
                if valid_idx.sum() >= 2:
                    x = np.arange(1, n_windows_eff + 1)[valid_idx].astype(float)
                    y = values[valid_idx]
                    slope, _, _, _, _ = linregress(x, y)
                    row[f"{ch}_{m}_Slope"] = float(np.round(slope, 6))
                else:
                    row[f"{ch}_{m}_Slope"] = np.nan

                half = n_windows_eff // 2
                first_half = safe_mean(values[:half])
                second_half = safe_mean(values[half:])
                row[f"{ch}_{m}_ΔHalf"] = (second_half - first_half) if (not np.isnan(first_half) and not np.isnan(second_half)) else np.nan
                row[f"{ch}_{m}_ΔHalf_%"] = safe_pct_change(first_half, second_half) if (not np.isnan(first_half) and not np.isnan(second_half)) else np.nan

                first10 = values[0]
                last10 = values[-1]
                row[f"{ch}_{m}_Δ10"] = (last10 - first10) if (not np.isnan(first10) and not np.isnan(last10)) else np.nan
                row[f"{ch}_{m}_Δ10_%"] = safe_pct_change(first10, last10) if (not np.isnan(first10) and not np.isnan(last10)) else np.nan

        results.append(row)
        print(f"  ✓ Set {set_idx} complete ({n_reps} reps, {n_windows_eff} windows)")

    return pd.DataFrame(results)


# -----------------------------
# Orchestrator (public API)
# -----------------------------
def run_emg_psd_drift_with_figures(
    *,
    df_emg: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    fs: float,
    results_dir: str,
    show_plots: bool = True,
    channels: List[str] = DEFAULT_CHANNELS,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
    n_windows: int = 10,
    min_reps: int = 20,
    freq_max: float = 500.0,
) -> Dict[str, object]:
    """
    Full PSD pipeline on EXTENSION-ONLY data:
      1) infer set_ranges from df_qif_comments and completed_sets
      2) slice df_emg into continuous df_sets
      3) build per-set extension-only DataFrames (extension_sets)
      4) compute PSD features across extension_sets -> df_psd (mandatory)
      5) compute regression stats -> df_psd_stats (mandatory)
      6) compute within-set PSD drift using extension reps -> df_psd_drift (mandatory)
      7) generate FFT/PSD figures + save CSVs into results_dir
    """
    os.makedirs(results_dir, exist_ok=True)

    # Sanity checks
    for req in [time_col, torque_dir_col]:
        if req not in df_emg.columns:
            raise KeyError(f"df_emg is missing required column '{req}'.")
    for ch in channels:
        if ch not in df_emg.columns:
            raise KeyError(f"df_emg is missing EMG channel column '{ch}'.")

    set_ranges = get_set_time_ranges(df_qif_comments, completed_sets=completed_sets)
    df_sets = split_df_into_sets(df_emg, set_ranges, time_col=time_col)
    extension_sets = build_extension_sets(df_sets, time_col=time_col, torque_dir_col=torque_dir_col)

    # --- FFT harmonics (both continuous sets and extension-only sets) ---
    harmonics_prefix = os.path.join(results_dir, "QIF_EMG_Harmonics")
    analyze_emg_harmonics_hann(
        df_sets,
        channels=channels,
        fs=fs,
        freq_max=freq_max,
        extension_sets=extension_sets,
        save_prefix=harmonics_prefix,
        show=show_plots,
    )

    # Concatenated FFT on extension-only data (often what you look at)
    fft_on_concatenated_separate_figures(
        extension_sets,
        channels=channels,
        fs=fs,
        freq_max=freq_max,
        save_prefix=os.path.join(results_dir, "QIF_EMG_Harmonics_ExtConcat"),
        show=show_plots,
    )

    # Overlay FFT by set on extension-only data
    overlay_fft_by_set_channels(
        extension_sets,
        channels=channels,
        fs=fs,
        freq_max=freq_max,
        save_prefix=os.path.join(results_dir, "QIF_EMG_FFT_Overlay_Ext"),
        show=show_plots,
    )

    # --- PSD features across extension sets ---
    df_psd = analyze_emg_bands(extension_sets, fs=fs, channels=channels)
    psd_csv_path = os.path.join(results_dir, "QIF_EMG_PSD_results.csv")
    df_psd.to_csv(psd_csv_path, index=False)
    print(f"PSD results saved to: {psd_csv_path}")

    # --- Figures: band powers / lower-higher / mpf ---
    for ch in channels:
        plot_band_powers(df_psd, ch, save_path=os.path.join(results_dir, f"band_powers_{ch.replace(' ','_')}.png"), show=show_plots)
        plot_lower_higher(df_psd, ch, save_path=os.path.join(results_dir, f"lower_higher_{ch.replace(' ','_')}.png"), show=show_plots)
        plot_mpf(df_psd, ch, save_path=os.path.join(results_dir, f"mpf_{ch.replace(' ','_')}.png"), show=show_plots)

    # --- PSD stats vs set ---
    df_psd_stats = emg_psd_stats(df_psd, save_dir=results_dir, channels=channels)

    # --- PSD drift within each set (uses torque dir on df_sets) ---
    df_psd_drift = analyze_psd_drift(
        df_sets,
        fs=fs,
        channels=channels,
        n_windows=n_windows,
        min_reps=min_reps,
        time_col=time_col,
        torque_dir_col=torque_dir_col,
    )
    drift_csv_path = os.path.join(results_dir, "QIF_psd_drift_analysis.csv")
    df_psd_drift.to_csv(drift_csv_path, index=False)
    print(f"PSD drift results saved to: {drift_csv_path}")

    return {
        "df_psd": df_psd,
        "df_psd_stats": df_psd_stats,
        "df_psd_drift": df_psd_drift,
        "df_sets": df_sets,
        "extension_sets": extension_sets,
        "set_ranges": set_ranges,
    }
