"""
MOSTLY_QIF_EMG_RMS_NORMAL.py

Segment-free RMS normalisation workflow (manual pipeline style):
- Work on df_emg_amp_rms (contains *_RMS columns)
- Grab time ranges from df_qif_comments label pairs (NMA_{i}_MVIC_start/end, NMA_{i}_MVDC_start/end)
- MVIC: least-variable torque window pre-stim + complexity + max-mean RMS (0.2s) + peak RMS
- MVDC: max-mean RMS (0.2s) + peak RMS
- Normalise all RMS to "best" MVIC (by Peak Bipolar RMS) and best MVDC (by MVDC Peak Bipolar RMS)

Maintains original terminology and plot colour scheme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Union, Iterable, Optional

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# Config
# =============================================================================

BASELINE_WINDOW_SIZE = 10  # Number of points to average for baseline torque (conservative)

@dataclass
class EMGRMSNormalConfig:
    fs_hz: float = 2000.0
    rms_window_s: float = 0.2
    BASELINE_WINDOW_SIZE = 10  # Number of points to average for baseline torque (conservative)

    # MVIC least-variable window (original: 8000 samples @ 2kHz = 4s)
    least_variable_window_samples: int = 8000

    # Stim onset threshold (original)
    stim_threshold: float = 7.99

    # Complexity params (original intent)
    m: int = 2
    r_frac: float = 0.1
    dfa_scales: Optional[np.ndarray] = None  # defaults to np.linspace(4,1250,57,int)
    
    # ✅ NEW: safety margin before stim artefact (seconds)
    pre_stim_guard_s: float = 0.03  # 30 ms default

    # NaN policy (kept simple; prep should already bfill)
    nan_fill_method: Optional[str] = None  # None / "bfill" / "ffill" / "zero"

    # Plotting
    make_plots: bool = True
    show_plots: bool = True
    save_plots: bool = True


# =============================================================================
# Complexity functions (kept in same style)
# =============================================================================

def approximate_entropy(time_series, m, r):
    N = len(time_series)

    def _phi(mm):
        x = np.array([time_series[i:i + mm] for i in range(N - mm + 1)])
        C = np.array([np.sum(np.max(np.abs(x - x[i]), axis=1) <= r) for i in range(len(x))])
        return np.log(np.sum(C) / len(x))

    return _phi(m) - _phi(m + 1)


def sample_entropy(time_series, m, r):
    N = len(time_series)

    def _phi(mm):
        x = np.array([time_series[i:i + mm] for i in range(N - mm + 1)])
        C = []
        for i in range(len(x)):
            count = np.sum(np.max(np.abs(x - x[i]), axis=1) <= r) - 1
            C.append(count)
        return np.sum(C) / (len(x) * (len(x) - 1))

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    if phi_m == 0:
        return float("inf")

    return -np.log(phi_m1 / phi_m)


def detrended_fluctuation_analysis(time_series, scales):
    n = len(time_series)
    y = np.cumsum(time_series - np.mean(time_series))

    fluctuations = []
    for s in scales:
        s = int(s)
        if s < 2:
            continue

        n_segments = n // s
        rms_vals = []

        for i in range(n_segments):
            segment = y[i * s:(i + 1) * s]
            x = np.arange(s)
            coeffs = np.polyfit(x, segment, 1)
            trend = np.polyval(coeffs, x)
            detrended = segment - trend
            rms_vals.append(np.sqrt(np.mean(detrended ** 2)))

        fluctuations.append(np.mean(rms_vals))

    if len(fluctuations) < 2:
        return np.nan

    log_scales = np.log(scales)
    log_fluctuations = np.log(fluctuations)
    alpha, _ = np.polyfit(log_scales, log_fluctuations, 1)
    return alpha


def hk_exponent(data):
    data = np.array(data)
    n = len(data)
    mean = np.mean(data)
    std_dev = np.std(data)
    if std_dev == 0:
        return np.nan

    rescaled_data = (data - mean) / std_dev
    cumulative_sum = np.cumsum(rescaled_data)

    scales = np.arange(2, n // 2)
    ranges = []

    for scale in scales:
        segments = [
            cumulative_sum[i:i + scale]
            for i in range(0, len(cumulative_sum), scale)
            if i + scale <= len(cumulative_sum)
        ]
        segment_ranges = [np.max(seg) - np.min(seg) for seg in segments]
        ranges.append(np.mean(segment_ranges))

    if len(ranges) < 2:
        return np.nan

    log_scales = np.log(scales)
    log_ranges = np.log(ranges)
    coeffs = np.polyfit(log_scales, log_ranges, 1)
    return coeffs[0]


# =============================================================================
# Helpers
# =============================================================================

def _resolve_out_dir(results_paths: Optional[Dict[str, str]]) -> Optional[str]:
    """
    Try common keys; otherwise returns None.
    """
    if not results_paths:
        return None
    for k in ("results_emg", "emg", "EMG", "emg_rms", "results_fatigue", "results"):
        if k in results_paths and results_paths[k]:
            return results_paths[k]
    return None

CommentSource = Union[
    pd.DataFrame,
    Dict[str, pd.DataFrame],
    Iterable[pd.DataFrame],
]

def _iter_comment_frames(src: Optional[CommentSource]) -> Iterable[pd.DataFrame]:
    """Normalize comment sources to an iterator of DataFrames."""
    if src is None:
        return []
    if isinstance(src, pd.DataFrame):
        return [src]
    if isinstance(src, dict):
        # nma_comments: {"NMA_1": df, "NMA_2": df, ...}
        return [v for v in src.values() if isinstance(v, pd.DataFrame)]
    # list/tuple/etc of DataFrames
    return [df for df in src if isinstance(df, pd.DataFrame)]


def _scan_time_ranges_from_comments(
    df_qif_comments: CommentSource,  # <-- name kept, but now accepts dict/list too
    prefix: str,
    time_col: str = "time_s",
    comment_col: str = "comments",
) -> Dict[int, Tuple[float, float]]:
    """
    Manual pipeline style:
    Finds NMA_{i}_{prefix}_start/end until it can't.
    Returns {i: (t0, t1)} with i starting at 1.

    Now supports:
      - DataFrame (old behaviour)
      - dict[str, DataFrame] (e.g., nma_comments)
      - iterable[DataFrame]
    """
    frames = list(_iter_comment_frames(df_qif_comments))

    def _find_time(label: str) -> Optional[float]:
        for df in frames:
            if df is None or df.empty:
                continue
            if comment_col not in df.columns or time_col not in df.columns:
                continue
            hit = df.loc[df[comment_col] == label, time_col]
            if not hit.empty:
                val = pd.to_numeric(hit.iloc[0], errors="coerce")
                if np.isfinite(val):
                    return float(val)
        return None

    out: Dict[int, Tuple[float, float]] = {}
    i = 1
    while True:
        start_label = f"NMA_{i}_{prefix}_start"
        end_label   = f"NMA_{i}_{prefix}_end"

        t0 = _find_time(start_label)
        t1 = _find_time(end_label)

        if t0 is None or t1 is None:
            break

        if np.isfinite(t0) and np.isfinite(t1) and t1 > t0:
            out[i] = (t0, t1)

        i += 1

    return out



def _apply_nan_policy(df: pd.DataFrame, method: Optional[str]) -> pd.DataFrame:
    if method is None:
        return df
    if method == "bfill":
        return df.bfill()
    if method == "ffill":
        return df.ffill()
    if method == "zero":
        return df.fillna(0)
    raise ValueError(f"Unknown nan_fill_method='{method}'")


# =============================================================================
# Main
# =============================================================================

def run_emg_rms_normalisation(
    df_emg_amp_rms: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    nma_comments: Optional[Dict[str, pd.DataFrame]] = None,   # ✅ ADD THIS
    results_paths: Optional[Dict[str, str]] = None,
    cfg: Optional[EMGRMSNormalConfig] = None,
    participant_code: str = "",
    visit: str = "",
) -> Dict[str, Any]:
    """
    Returns package:
      - df_emg_rms_normalised
      - df_mvic_rms (df_MVIC_RMS_stim_results)
      - df_mvdc_rms (df_MVDC_RMS_results)
      - top_mvic_row, top_mvdc_row
      - saved_files
    """
    if cfg is None:
        cfg = EMGRMSNormalConfig(fs_hz=2000)

    if cfg.dfa_scales is None:
        cfg.dfa_scales = np.linspace(4, 1250, 57, dtype=int)

    # validate columns (match your pipeline names)
    required = [
        "time_s", "Torque (Nm)", "Stimulator",
        "Proximal EMG_RMS", "Distal EMG_RMS", "Bipolar EMG_RMS"
    ]
    for c in required:
        if c not in df_emg_amp_rms.columns:
            raise KeyError(f"df_emg_amp_rms missing required column: '{c}'")

    df_emg_amp_rms = _apply_nan_policy(df_emg_amp_rms.copy(), cfg.nan_fill_method)

    results_fatigue = _resolve_out_dir(results_paths)
    os.makedirs(results_fatigue, exist_ok=True)

    tag = "_".join([x for x in [participant_code, visit] if x]).strip()
    if tag:
        tag = tag + "_"

    saved_files: List[str] = []

    # -------------------------------------------------------------------------
    # MVIC time ranges (from comments)
    # -------------------------------------------------------------------------
    mvic_ranges = _scan_time_ranges_from_comments(nma_comments, prefix="MVIC")
    print("QIF MVIC Dictionary:", mvic_ranges)
    print()

    # -------------------------------------------------------------------------
    # MVIC analysis (template-faithful) — UPDATED + GUARDED:
    #   - Peak RMS computed over FULL pre-stim segment (not LV window)
    #   - Max_Mean RMS (0.2 s) computed over FULL pre-stim segment (not LV window)
    #   - LV window still used for LV mean/sd/cv + complexity (unchanged)
    #   - Safe stim detection + safe baseline window handling
    #   - Timing diagnostics included (optional but useful)
    # -------------------------------------------------------------------------

    results_list: List[Dict[str, Any]] = []
    window_size_samples = int(cfg.rms_window_s * cfg.fs_hz)

    for set_index, (start_time, end_time) in mvic_ranges.items():
        

        fig, ax1 = plt.subplots(figsize=(10, 6)) if cfg.make_plots else (None, None)

        # ------------------------------------------------------------------
        # Slice
        # ------------------------------------------------------------------
        filtered_df = df_emg_amp_rms[
            (df_emg_amp_rms["time_s"] >= start_time) &
            (df_emg_amp_rms["time_s"] <= end_time)
        ].copy()

        if filtered_df.empty:
            print(f"Warning: No data found for MVIC {set_index} within {start_time}–{end_time}. Skipping.")
            continue

        filtered_df.reset_index(drop=True, inplace=True)

        # ------------------------------------------------------------------
        # Baseline torque (FIRST N points)
        # ------------------------------------------------------------------
        n_base = min(BASELINE_WINDOW_SIZE, len(filtered_df))
        if n_base < 2:
            print(f"Warning: Too few samples in MVIC {set_index} for baseline torque. Skipping.")
            continue

        baseline_torque = float(filtered_df["Torque (Nm)"].iloc[:n_base].mean())
        filtered_df.loc[:, "Torque (Nm)"] = filtered_df["Torque (Nm)"] - baseline_torque
        
        print(
        f"QIF Set {set_index}: torque range = "
        f"{filtered_df['Torque (Nm)'].min():.2f} to "
        f"{filtered_df['Torque (Nm)'].max():.2f} Nm"
        )

        # ------------------------------------------------------------------
        # Torque peak-to-peak
        # ------------------------------------------------------------------
        max_value = float(filtered_df["Torque (Nm)"].max())
        min_value = float(filtered_df["Torque (Nm)"].min())
        delta_peak = float(max_value - min_value)

        # ------------------------------------------------------------------
        # Stim onset detection
        # ------------------------------------------------------------------
        stim_mask = filtered_df["Stimulator"] > cfg.stim_threshold
        if not stim_mask.any():
            print(f"Warning: No stim onset found in MVIC {set_index}. Skipping.")
            continue

        onset_index = int(filtered_df.index[stim_mask][0])  # robust, first True
        onset_time_s = float(filtered_df["time_s"].iloc[onset_index])

        # ------------------------------------------------------------------
        # Least-variable window search (original intent) + constrain pre-stim
        # ------------------------------------------------------------------
        window_size = int(cfg.least_variable_window_samples)
        if window_size <= 1 or window_size > len(filtered_df):
            print(f"Warning: Invalid LV window_size ({window_size}) for MVIC {set_index} with {len(filtered_df)} rows. Skipping.")
            continue

        least_variable_cv = float("inf")
        least_variable_start_index = None

        for start_idx in range(len(filtered_df) - window_size + 1):
            window_data = filtered_df["Torque (Nm)"].iloc[start_idx:start_idx + window_size]
            window_mean = window_data.mean()
            if window_mean == 0:
                continue
            window_cv = window_data.std() / window_mean
            if window_cv < least_variable_cv:
                least_variable_cv = float(window_cv)
                least_variable_start_index = int(start_idx)

        if least_variable_start_index is None:
            print(f"Warning: Could not determine LV window for MVIC {set_index}. Skipping.")
            continue

        # LV end = min(stim onset, lv_start + window_size)
        end_index = min(onset_index, least_variable_start_index + window_size)
        if end_index <= least_variable_start_index:
            print(f"Warning: LV window ends before it starts (pre-stim) in MVIC {set_index}. Skipping.")
            continue

        # LV series
        lv_torque = pd.to_numeric(filtered_df["Torque (Nm)"].iloc[least_variable_start_index:end_index], errors="coerce").dropna()
        lv_prox   = pd.to_numeric(filtered_df["Proximal EMG_RMS"].iloc[least_variable_start_index:end_index], errors="coerce").dropna()
        lv_dist   = pd.to_numeric(filtered_df["Distal EMG_RMS"].iloc[least_variable_start_index:end_index], errors="coerce").dropna()
        lv_bip    = pd.to_numeric(filtered_df["Bipolar EMG_RMS"].iloc[least_variable_start_index:end_index], errors="coerce").dropna()

        lv_mean_torque = float(lv_torque.mean()) if len(lv_torque) else np.nan
        least_variable_cv_stim = float(lv_torque.std() / lv_mean_torque) if (np.isfinite(lv_mean_torque) and lv_mean_torque != 0) else np.nan

        # ------------------------------------------------------------------
        # Mean + SD + CV RMS (LV window) — ORIGINAL
        # ------------------------------------------------------------------
        mean_proximal_rms = float(lv_prox.mean()) if len(lv_prox) else np.nan
        mean_distal_rms   = float(lv_dist.mean()) if len(lv_dist) else np.nan
        mean_bipolar_rms  = float(lv_bip.mean())  if len(lv_bip)  else np.nan

        sd_proximal_rms = float(lv_prox.std()) if len(lv_prox) > 1 else np.nan
        sd_distal_rms   = float(lv_dist.std()) if len(lv_dist) > 1 else np.nan
        sd_bipolar_rms  = float(lv_bip.std())  if len(lv_bip)  > 1 else np.nan

        cv_proximal_rms = float(sd_proximal_rms / mean_proximal_rms) if (np.isfinite(sd_proximal_rms) and np.isfinite(mean_proximal_rms) and mean_proximal_rms != 0) else np.nan
        cv_distal_rms   = float(sd_distal_rms   / mean_distal_rms)   if (np.isfinite(sd_distal_rms)   and np.isfinite(mean_distal_rms)   and mean_distal_rms   != 0) else np.nan
        cv_bipolar_rms  = float(sd_bipolar_rms  / mean_bipolar_rms)  if (np.isfinite(sd_bipolar_rms)  and np.isfinite(mean_bipolar_rms)  and mean_bipolar_rms  != 0) else np.nan

        # ------------------------------------------------------------------
        # Complexity calculations (LV window) — ORIGINAL
        # ------------------------------------------------------------------
        m = int(cfg.m)

        def _safe_complex(x: np.ndarray) -> Tuple[float, float, float, float]:
            # matches earlier safety behavior
            if x is None or len(x) < max(m + 2, 20):
                return (np.nan, np.nan, np.nan, np.nan)

            r = float(cfg.r_frac) * float(np.std(x))
            if not np.isfinite(r) or r == 0:
                return (np.nan, np.nan, np.nan, np.nan)

            apen = approximate_entropy(x, m, r)
            samp = sample_entropy(x, m, r)
            dfa  = detrended_fluctuation_analysis(x, cfg.dfa_scales)
            hurst = hk_exponent(x)
            return float(apen), float(samp), float(dfa), float(hurst)

        p_apen, p_samp, p_dfa, p_hurst = _safe_complex(lv_prox.to_numpy())
        d_apen, d_samp, d_dfa, d_hurst = _safe_complex(lv_dist.to_numpy())
        b_apen, b_samp, b_dfa, b_hurst = _safe_complex(lv_bip.to_numpy())

        # ------------------------------------------------------------------
        # FULL pre-stim segment (with configurable guard)
        # ------------------------------------------------------------------
        guard_samples = int(getattr(cfg, "pre_stim_guard_s", 0.0) * cfg.fs_hz)
        raw_pre_stim_end_index = int(onset_index)  # anchor = stim onset
        pre_stim_end_index = int(raw_pre_stim_end_index - guard_samples)

        # clip bounds
        pre_stim_end_index = int(np.clip(pre_stim_end_index, 0, len(filtered_df)))

        # if guard makes it too short, relax guard (fallback to raw onset)
        min_needed = max(window_size_samples, 10)
        if pre_stim_end_index < min_needed:
            pre_stim_end_index = int(np.clip(raw_pre_stim_end_index, 0, len(filtered_df)))

        if pre_stim_end_index <= 0:
            print(f"Warning: Pre-stim window invalid in MVIC {set_index} (onset={raw_pre_stim_end_index}, guard={guard_samples}). Skipping.")
            continue

        pre_prox_s = pd.to_numeric(filtered_df["Proximal EMG_RMS"].iloc[:pre_stim_end_index], errors="coerce")
        pre_dist_s = pd.to_numeric(filtered_df["Distal EMG_RMS"].iloc[:pre_stim_end_index], errors="coerce")
        pre_bip_s  = pd.to_numeric(filtered_df["Bipolar EMG_RMS"].iloc[:pre_stim_end_index], errors="coerce")

        # Peak RMS (FULL pre-stim)
        peak_proximal_rms = float(pre_prox_s.max()) if pre_prox_s.notna().any() else np.nan
        peak_distal_rms   = float(pre_dist_s.max()) if pre_dist_s.notna().any() else np.nan
        peak_bipolar_rms  = float(pre_bip_s.max())  if pre_bip_s.notna().any()  else np.nan

        peak_prox_idx = int(pre_prox_s.idxmax()) if pre_prox_s.notna().any() else -1
        peak_dist_idx = int(pre_dist_s.idxmax()) if pre_dist_s.notna().any() else -1
        peak_bip_idx  = int(pre_bip_s.idxmax())  if pre_bip_s.notna().any()  else -1

        peak_prox_time_s = float(filtered_df["time_s"].iloc[peak_prox_idx]) if 0 <= peak_prox_idx < len(filtered_df) else np.nan
        peak_dist_time_s = float(filtered_df["time_s"].iloc[peak_dist_idx]) if 0 <= peak_dist_idx < len(filtered_df) else np.nan
        peak_bip_time_s  = float(filtered_df["time_s"].iloc[peak_bip_idx])  if 0 <= peak_bip_idx  < len(filtered_df) else np.nan

        # Max-mean RMS (0.2 s) over FULL pre-stim
        max_mean_rms_prox = np.nan
        max_mean_rms_dist = np.nan
        max_mean_rms_bip  = np.nan

        max_mean_prox_time_s = np.nan
        max_mean_dist_time_s = np.nan
        max_mean_bip_time_s  = np.nan

        if window_size_samples > 0 and pre_stim_end_index >= window_size_samples:
            roll_prox = pre_prox_s.rolling(window=window_size_samples, min_periods=window_size_samples).mean()
            roll_dist = pre_dist_s.rolling(window=window_size_samples, min_periods=window_size_samples).mean()
            roll_bip  = pre_bip_s.rolling(window=window_size_samples, min_periods=window_size_samples).mean()

            max_mean_rms_prox = float(roll_prox.max()) if roll_prox.notna().any() else np.nan
            max_mean_rms_dist = float(roll_dist.max()) if roll_dist.notna().any() else np.nan
            max_mean_rms_bip  = float(roll_bip.max())  if roll_bip.notna().any()  else np.nan

            try:
                prox_end_idx = int(roll_prox.idxmax())
                dist_end_idx = int(roll_dist.idxmax())
                bip_end_idx  = int(roll_bip.idxmax())
                max_mean_prox_time_s = float(filtered_df["time_s"].iloc[prox_end_idx]) if 0 <= prox_end_idx < len(filtered_df) else np.nan
                max_mean_dist_time_s = float(filtered_df["time_s"].iloc[dist_end_idx]) if 0 <= dist_end_idx < len(filtered_df) else np.nan
                max_mean_bip_time_s  = float(filtered_df["time_s"].iloc[bip_end_idx])  if 0 <= bip_end_idx  < len(filtered_df) else np.nan
            except Exception:
                pass

        # ------------------------------------------------------------------
        # Plotting (single ax2, merged legend)
        # ------------------------------------------------------------------
        if cfg.make_plots:
            ax1.plot(filtered_df["time_s"], filtered_df["Torque (Nm)"], color="cornflowerblue", label="Torque (Nm)")

            # LV shading
            ax1.axvspan(
                float(filtered_df["time_s"].iloc[least_variable_start_index]),
                float(filtered_df["time_s"].iloc[end_index - 1]),
                color="yellow", alpha=0.45, label="Least Variable Window (pre stim)", zorder=0
            )

            # Full pre-stim (raw onset) shading
            ax1.axvspan(
                float(filtered_df["time_s"].iloc[0]),
                float(filtered_df["time_s"].iloc[raw_pre_stim_end_index]),
                color="lightgrey", alpha=0.15, label="Full pre-stim segment", zorder=0
            )

            # Stim onset + guarded end
            ax1.axvline(float(filtered_df["time_s"].iloc[raw_pre_stim_end_index]), color="firebrick", linestyle="--", linewidth=1.2, label="Stim onset")
            ax1.axvline(float(filtered_df["time_s"].iloc[pre_stim_end_index]), color="black", linestyle=":", linewidth=1.2, label="Pre-stim end (guarded)")

            ax2 = ax1.twinx()
            ax2.plot(filtered_df["time_s"], filtered_df["Bipolar EMG_RMS"], color="blue", linewidth=0.6, alpha=0.5, label="Bipolar EMG RMS")
            ax2.plot(filtered_df["time_s"], filtered_df["Stimulator"] * 100, color="firebrick", linewidth=1.0, alpha=1.0, label="Stimulator (*100)")

            # Peak bipolar RMS dot
            if np.isfinite(peak_bipolar_rms) and 0 <= peak_bip_idx < len(filtered_df):
                ax2.scatter(filtered_df["time_s"].iloc[peak_bip_idx], peak_bipolar_rms, s=30, color="navy", zorder=6, label="Peak Bipolar RMS")

            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("Torque (Nm)")
            ax2.set_ylabel("Bipolar EMG RMS (mV)")

            # textbox (keep original intent)
            ax1.text(
                1.1, 0.98,
                f"ΔPeak: {delta_peak:.2f} Nm\nTorque CV: {least_variable_cv_stim:.4f}",
                transform=ax1.transAxes,
                va="top",
                bbox=dict(facecolor="white", edgecolor="black"),
            )

            # merged legend
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            by_label = dict(zip(l1 + l2, h1 + h2))
            
            # after plotting, before tight_layout
            fig.subplots_adjust(right=0.72)

            ax1.legend(
                by_label.values(),
                by_label.keys(),
                loc="upper left",
                bbox_to_anchor=(1.1, 0.85),
                edgecolor="black"
            )

            ax1.grid(alpha=0.3)
            plt.title(f"MVIC EMG RMS (pre stim) - NMA Set {set_index}")
            plt.tight_layout()

            if cfg.save_plots:
                fn = os.path.join(results_fatigue, f"{tag}MVIC_RMS_stim_NMA_{set_index}.png")
                plt.savefig(fn)
                saved_files.append(fn)

            if cfg.show_plots:
                plt.show()
            else:
                plt.close(fig)

        # ------------------------------------------------------------------
        # Results row — KEEP ORIGINAL METRICS + ORIGINAL COLUMN NAMES
        # ------------------------------------------------------------------
        results_list.append({
            "MVIC Set": set_index,
            "Baseline Torque (Nm)": float(baseline_torque),
            "Max Torque (Nm)": float(max_value),
            "Min Torque (Nm)": float(min_value),
            "Delta Peak (Nm)": float(delta_peak),
            "Least Variable Time": float(filtered_df["time_s"].iloc[least_variable_start_index]),
            "Least Variable CV": float(least_variable_cv_stim),

            "Mean Proximal RMS (mV)": float(mean_proximal_rms) if np.isfinite(mean_proximal_rms) else np.nan,
            "Mean Distal RMS (mV)": float(mean_distal_rms) if np.isfinite(mean_distal_rms) else np.nan,
            "Mean Bipolar RMS (mV)": float(mean_bipolar_rms) if np.isfinite(mean_bipolar_rms) else np.nan,

            # ✅ Max mean RMS (needed downstream for normalization)
            "Max_Mean Proximal RMS (mV)": float(max_mean_rms_prox) if np.isfinite(max_mean_rms_prox) else np.nan,
            "Max_Mean Distal RMS (mV)": float(max_mean_rms_dist) if np.isfinite(max_mean_rms_dist) else np.nan,
            "Max_Mean Bipolar RMS (mV)": float(max_mean_rms_bip) if np.isfinite(max_mean_rms_bip) else np.nan,

            # ✅ Peak RMS (full pre-stim)
            "Peak Proximal RMS (mV)": float(peak_proximal_rms) if np.isfinite(peak_proximal_rms) else np.nan,
            "Peak Distal RMS (mV)": float(peak_distal_rms) if np.isfinite(peak_distal_rms) else np.nan,
            "Peak Bipolar RMS (mV)": float(peak_bipolar_rms) if np.isfinite(peak_bipolar_rms) else np.nan,

            # ✅ Timing diagnostics (optional but you said you want them)
            "Peak Prox RMS Time (s)": float(peak_prox_time_s) if np.isfinite(peak_prox_time_s) else np.nan,
            "Peak Dist RMS Time (s)": float(peak_dist_time_s) if np.isfinite(peak_dist_time_s) else np.nan,
            "Peak Bip RMS Time (s)": float(peak_bip_time_s) if np.isfinite(peak_bip_time_s) else np.nan,

            "MaxMean Prox RMS Time (s)": float(max_mean_prox_time_s) if np.isfinite(max_mean_prox_time_s) else np.nan,
            "MaxMean Dist RMS Time (s)": float(max_mean_dist_time_s) if np.isfinite(max_mean_dist_time_s) else np.nan,
            "MaxMean Bip RMS Time (s)": float(max_mean_bip_time_s) if np.isfinite(max_mean_bip_time_s) else np.nan,

            # ✅ Complexity (LV window)
            "Proximal CV": float(cv_proximal_rms) if np.isfinite(cv_proximal_rms) else np.nan,
            "Proximal ApEn": float(p_apen) if np.isfinite(p_apen) else np.nan,
            "Proximal SampEn": float(p_samp) if np.isfinite(p_samp) else np.nan,
            "Proximal DFA Alpha": float(p_dfa) if np.isfinite(p_dfa) else np.nan,
            "Proximal Hurst Exponent": float(p_hurst) if np.isfinite(p_hurst) else np.nan,

            "Distal CV": float(cv_distal_rms) if np.isfinite(cv_distal_rms) else np.nan,
            "Distal ApEn": float(d_apen) if np.isfinite(d_apen) else np.nan,
            "Distal SampEn": float(d_samp) if np.isfinite(d_samp) else np.nan,
            "Distal DFA Alpha": float(d_dfa) if np.isfinite(d_dfa) else np.nan,
            "Distal Hurst Exponent": float(d_hurst) if np.isfinite(d_hurst) else np.nan,

            "Bipolar CV": float(cv_bipolar_rms) if np.isfinite(cv_bipolar_rms) else np.nan,
            "Bipolar ApEn": float(b_apen) if np.isfinite(b_apen) else np.nan,
            "Bipolar SampEn": float(b_samp) if np.isfinite(b_samp) else np.nan,
            "Bipolar DFA Alpha": float(b_dfa) if np.isfinite(b_dfa) else np.nan,
            "Bipolar Hurst Exponent": float(b_hurst) if np.isfinite(b_hurst) else np.nan,
        })

    # -------------------------------------------------------------------------
    # Save table
    # -------------------------------------------------------------------------
    df_MVIC_RMS_stim_results = pd.DataFrame(results_list)
    mvic_csv = os.path.join(results_fatigue, f"{tag}MVIC_RMS_stim_results.csv")
    df_MVIC_RMS_stim_results.to_csv(mvic_csv, index=False)
    saved_files.append(mvic_csv)



    # RMS columns list (original)
    rms_columns = [
        "Max_Mean Proximal RMS (mV)",
        "Max_Mean Distal RMS (mV)",
        "Max_Mean Bipolar RMS (mV)",
        "Peak Proximal RMS (mV)",
        "Peak Distal RMS (mV)",
        "Peak Bipolar RMS (mV)",
    ]

    # -------------------------------------------------------------------------
    # Normalise to best MVIC by Peak Bipolar RMS (original)
    # -------------------------------------------------------------------------
    df_out = df_emg_amp_rms.copy()

    top_mvic_row = None
    if not df_MVIC_RMS_stim_results.empty and "Peak Bipolar RMS (mV)" in df_MVIC_RMS_stim_results.columns:
        top_mvic_index = df_MVIC_RMS_stim_results["Peak Bipolar RMS (mV)"].idxmax()
        top_mvic_row = df_MVIC_RMS_stim_results.loc[top_mvic_index]

        df_out["Proximal EMG_RMS_Normal_Max"] = df_out["Proximal EMG_RMS"] / top_mvic_row["Max_Mean Proximal RMS (mV)"] * 100
        df_out["Distal EMG_RMS_Normal_Max"]   = df_out["Distal EMG_RMS"]   / top_mvic_row["Max_Mean Distal RMS (mV)"]   * 100
        df_out["Bipolar EMG_RMS_Normal_Max"]  = df_out["Bipolar EMG_RMS"]  / top_mvic_row["Max_Mean Bipolar RMS (mV)"]  * 100

        df_out["Proximal EMG_RMS_Normal_Peak"] = df_out["Proximal EMG_RMS"] / top_mvic_row["Peak Proximal RMS (mV)"] * 100
        df_out["Distal EMG_RMS_Normal_Peak"]   = df_out["Distal EMG_RMS"]   / top_mvic_row["Peak Distal RMS (mV)"]   * 100
        df_out["Bipolar EMG_RMS_Normal_Peak"]  = df_out["Bipolar EMG_RMS"]  / top_mvic_row["Peak Bipolar RMS (mV)"]  * 100

    # -------------------------------------------------------------------------
    # MVDC time ranges (from comments)
    # -------------------------------------------------------------------------
    mvdc_ranges = _scan_time_ranges_from_comments(nma_comments, prefix="MVDC")
    print("QIF MVDC Dictionary:", mvdc_ranges)
    print()

    # -------------------------------------------------------------------------
    # MVDC analysis (template-faithful)
    # -------------------------------------------------------------------------
    results_list = []

    for set_index, (start_time, end_time) in mvdc_ranges.items():
        filtered_df = df_emg_amp_rms[
            (df_emg_amp_rms["time_s"] >= start_time) &
            (df_emg_amp_rms["time_s"] <= end_time)
        ].reset_index(drop=True).copy()

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} in MVDC. Skipping.")
            continue
        
        # Get the baseline torque (average of LAST N points for robustness)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[-BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (avg of LAST {BASELINE_WINDOW_SIZE} points)")
        
        # Normalize the torque values by subtracting the baseline
        filtered_df.loc[:, 'Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        max_mean_rms_prox = 0.0
        max_mean_rms_dist = 0.0
        max_mean_rms_bip  = 0.0

        for start in range(0, len(filtered_df) - window_size_samples + 1):
            end = start + window_size_samples

            mean_rms_prox = filtered_df["Proximal EMG_RMS"].iloc[start:end].mean()
            mean_rms_dist = filtered_df["Distal EMG_RMS"].iloc[start:end].mean()
            mean_rms_bip  = filtered_df["Bipolar EMG_RMS"].iloc[start:end].mean()

            max_mean_rms_prox = max(max_mean_rms_prox, mean_rms_prox)
            max_mean_rms_dist = max(max_mean_rms_dist, mean_rms_dist)
            max_mean_rms_bip  = max(max_mean_rms_bip,  mean_rms_bip)

        peak_prox = float(filtered_df["Proximal EMG_RMS"].max())
        peak_dist = float(filtered_df["Distal EMG_RMS"].max())
        peak_bip  = float(filtered_df["Bipolar EMG_RMS"].max())

        results_list.append({
            "MVDC Set": set_index,
            "MVDC Max_Mean Proximal RMS (mV)": round(float(max_mean_rms_prox), 3),
            "MVDC Max_Mean Distal RMS (mV)": round(float(max_mean_rms_dist), 3),
            "MVDC Max_Mean Bipolar RMS (mV)": round(float(max_mean_rms_bip), 3),
            "MVDC Peak Proximal RMS (mV)": round(peak_prox, 3),
            "MVDC Peak Distal RMS (mV)": round(peak_dist, 3),
            "MVDC Peak Bipolar RMS (mV)": round(peak_bip, 3),
        })

        if cfg.make_plots:
            fig, ax1 = plt.subplots(figsize=(10, 6))
            ax1.plot(filtered_df["time_s"], filtered_df["Torque (Nm)"],
                     label="Torque (Nm)", color="cornflowerblue")
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("Torque (Nm)", color="cornflowerblue")
            ax1.tick_params(axis="y", labelcolor="cornflowerblue")
            ax1.grid()

            ax2 = ax1.twinx()
            ax2.plot(filtered_df["time_s"], filtered_df["Bipolar EMG_RMS"],
                     label="Bipolar EMG RMS", color="blue", alpha=0.8)
            ax2.set_ylabel("Bipolar EMG RMS (mV)", color="blue")
            ax2.tick_params(axis="y", labelcolor="blue")

            plt.title(f"MVDC EMG and Torque - NMA Set {set_index}")
            fig.tight_layout()

            if cfg.save_plots:
                fn = os.path.join(results_fatigue, f"{tag}MVDC_RMS_NMA_{set_index}.png")
                plt.savefig(fn)
                saved_files.append(fn)

            if cfg.show_plots:
                plt.show()
            else:
                plt.close(fig)

    df_MVDC_RMS_results = pd.DataFrame(results_list)
    mvdc_csv = os.path.join(results_fatigue, f"{tag}MVDC_RMS_results.csv")
    df_MVDC_RMS_results.to_csv(mvdc_csv, index=False)
    saved_files.append(mvdc_csv)

    # -------------------------------------------------------------------------
    # Normalise to best MVDC by Peak Bipolar RMS (original)
    # -------------------------------------------------------------------------
    top_mvdc_row = None
    if not df_MVDC_RMS_results.empty and "MVDC Peak Bipolar RMS (mV)" in df_MVDC_RMS_results.columns:
        top_mvdc_index = df_MVDC_RMS_results["MVDC Peak Bipolar RMS (mV)"].idxmax()
        top_mvdc_row = df_MVDC_RMS_results.loc[top_mvdc_index]

        df_out["MVDC Proximal EMG_RMS_Normal_Max"] = df_out["Proximal EMG_RMS"] / top_mvdc_row["MVDC Max_Mean Proximal RMS (mV)"] * 100
        df_out["MVDC Distal EMG_RMS_Normal_Max"]   = df_out["Distal EMG_RMS"]   / top_mvdc_row["MVDC Max_Mean Distal RMS (mV)"]   * 100
        df_out["MVDC Bipolar EMG_RMS_Normal_Max"]  = df_out["Bipolar EMG_RMS"]  / top_mvdc_row["MVDC Max_Mean Bipolar RMS (mV)"]  * 100

        df_out["MVDC Proximal EMG_RMS_Normal_Peak"] = df_out["Proximal EMG_RMS"] / top_mvdc_row["MVDC Peak Proximal RMS (mV)"] * 100
        df_out["MVDC Distal EMG_RMS_Normal_Peak"]   = df_out["Distal EMG_RMS"]   / top_mvdc_row["MVDC Peak Distal RMS (mV)"]   * 100
        df_out["MVDC Bipolar EMG_RMS_Normal_Peak"]  = df_out["Bipolar EMG_RMS"]  / top_mvdc_row["MVDC Peak Bipolar RMS (mV)"]  * 100

    # save normalised dataframe
    #norm_csv = os.path.join(results_fatigue, f"{tag}EMG_RMS_normalised.csv")
    #df_out.to_csv(norm_csv, index=False)
    #saved_files.append(norm_csv)

    return {
        "df_emg_rms_normalised": df_out,
        "df_mvic_rms": df_MVIC_RMS_stim_results,
        "df_mvdc_rms": df_MVDC_RMS_results,
        "top_mvic_row": top_mvic_row,
        "top_mvdc_row": top_mvdc_row,
        "rms_columns": rms_columns,
        "results_dir": results_fatigue,
        "saved_files": saved_files,
    }

