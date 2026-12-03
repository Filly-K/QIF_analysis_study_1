"""
MOSTLY_QIF_EMG_RMS_MVIC_MVDC

Quantify EMG RMS amplitude + complexity for post-QIF MVICs,
and EMG RMS amplitude for post-QIF MVDCs.

Manual pipeline rules:
- Use df_emg_amp_rms (already filtered + RMS enveloped)
- Parse time ranges from df_qif_comments:
    MVIC_{i}_start/end
    MVDC_{i}_start/end
- MVIC: complexity computed within least-variable torque window (pre-stim)
- MVDC: no complexity (short), amplitude only
- Concatenate with df_top_rms_mvic / df_top_rms_mvdc (Series or 1-row DF)
- Save CSV + plots to results_paths["results_fatigue"]
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple, Any, Optional, List, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# Config
# =============================================================================

#BASELINE_WINDOW_SIZE = 10  # Number of points to average for baseline torque (conservative)

@dataclass
class EMGRMSMVICMVDCConfig:
    fs_hz: float = 2000.0

    time_col: str = "time_s"
    comment_col: str = "comments"

    # Columns in df_emg_amp_rms
    torque_col: str = "Torque (Nm)"
    stim_col: str = "Stimulator"

    prox_rms_col: str = "Proximal EMG_RMS"
    dist_rms_col: str = "Distal EMG_RMS"
    bip_rms_col: str = "Bipolar EMG_RMS"

    # Windowing
    baseline_window_size = 10  # Number of points to average for baseline torque (conservative)
    max_mean_window_s: float = 0.2          # 0.2 s RMS window
    least_var_window_samples: int = 8000    # manual pipeline: 8000 samples (4 s at 2 kHz)

    stim_threshold: float = 4.5            # onset detection
    
    # ✅ NEW: safety margin before stim artefact (seconds)
    pre_stim_guard_s: float = 0.03  # 30 ms default

    # Complexity params
    apen_m: int = 2
    r_factor: float = 0.1
    dfa_scales: Tuple[int, int, int] = (4, 1250, 57)  # start, stop, n

    # NaN handling
    nan_fill_method: Optional[str] = "bfill"  # "bfill", "ffill", None

    # Plotting / saving
    make_plots: bool = True
    show_plots: bool = True
    save_plots: bool = True
    dpi: int = 200


# =============================================================================
# Utilities
# =============================================================================

def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _get_results_dir(results_paths: Dict[str, str]) -> str:
    if results_paths is None or "results_fatigue" not in results_paths:
        raise KeyError("results_paths must contain key: 'results_fatigue'")
    return results_paths["results_fatigue"]


def _strict_1row_df(x, *, name: str) -> pd.DataFrame:
    """
    Convert Series/DataFrame to a 1-row DataFrame.
    CRITICAL: if DataFrame has != 1 row, RAISE (do NOT silently .head(1)).
    This prevents "flexing out" real QIF rows.
    """
    import pandas as pd

    if isinstance(x, pd.Series):
        return x.to_frame().T.reset_index(drop=True)

    if isinstance(x, pd.DataFrame):
        if len(x) != 1:
            raise ValueError(
                f"{name} must be exactly 1 row (baseline/top row). "
                f"Got {len(x)} rows. Make sure you filtered it first (e.g., df.loc[df['MVIC Set']==top_mvic])."
            )
        return x.reset_index(drop=True)

    raise TypeError(f"{name} must be a pandas Series or DataFrame, got {type(x)}")



def _scan_time_ranges_from_comments(
    df_comments: pd.DataFrame,
    *,
    prefix: str,
    time_col: str,
    comment_col: str,
) -> Dict[int, Tuple[float, float]]:
    """
    Finds {prefix}_{i}_start/end until it can't.
    Example: prefix="MVIC" -> MVIC_1_start / MVIC_1_end
    Returns {i: (t0, t1)} with i starting at 1.
    """
    out: Dict[int, Tuple[float, float]] = {}
    i = 1
    while True:
        start_label = f"{prefix}_{i}_start"
        end_label = f"{prefix}_{i}_end"

        st = df_comments.loc[df_comments[comment_col] == start_label, time_col]
        en = df_comments.loc[df_comments[comment_col] == end_label, time_col]
        if st.empty or en.empty:
            break

        t0 = float(st.values[0])
        t1 = float(en.values[0])
        if np.isfinite(t0) and np.isfinite(t1) and t1 > t0:
            out[i] = (t0, t1)
        i += 1

    return out


def _slice(df: pd.DataFrame, *, t0: float, t1: float, time_col: str) -> pd.DataFrame:
    sub = df.loc[(df[time_col] >= t0) & (df[time_col] <= t1)].copy()
    sub.reset_index(drop=True, inplace=True)
    return sub


def _nan_policy(df: pd.DataFrame, method: Optional[str]) -> pd.DataFrame:
    if method is None:
        return df
    if method == "bfill":
        return df.bfill()
    if method == "ffill":
        return df.ffill()
    if method == "zero":
        return df.fillna(0)


# =============================================================================
# Complexity functions (your original logic)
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
        n_segments = n // s
        rms = []
        for i in range(n_segments):
            segment = y[i * s:(i + 1) * s]
            x = np.arange(s)
            coeffs = np.polyfit(x, segment, 1)
            trend = np.polyval(coeffs, x)
            detrended = segment - trend
            rms.append(np.sqrt(np.mean(detrended**2)))
        fluctuations.append(np.mean(rms))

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

    scales = np.arange(2, max(3, n // 2))
    ranges = []
    for scale in scales:
        segments = [cumulative_sum[i:i + scale]
                    for i in range(0, len(cumulative_sum), scale)
                    if i + scale <= len(cumulative_sum)]
        segment_ranges = [np.max(seg) - np.min(seg) for seg in segments]
        ranges.append(np.mean(segment_ranges))

    log_scales = np.log(scales)
    log_ranges = np.log(ranges)
    coeffs = np.polyfit(log_scales, log_ranges, 1)
    return coeffs[0]


# =============================================================================
# MVIC / MVDC computation
# =============================================================================

def _find_least_variable_window_pre_stim(
    df: pd.DataFrame,
    *,
    torque_col: str,
    stim_col: str,
    stim_threshold: float,
    window_size: int,
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[float]]:
    """
    Returns:
      least_variable_start_index,
      end_index (min(onset_index, start+window)),
      onset_index,
      least_variable_cv_stim (CV of torque in that pre-stim window)
    """
    if df.empty:
        return None, None, None, None

    onset_index = df.loc[df[stim_col] > stim_threshold].index.min()
    if pd.isna(onset_index):
        return None, None, None, None

    onset_index = int(onset_index)

    # scan least-variable window by CV
    least_cv = float("inf")
    least_i = None

    n = len(df)
    if n < window_size + 1:
        # too short → just use 0..onset
        least_i = 0
        end_i = onset_index
        w = df[torque_col].iloc[least_i:end_i]
        if len(w) < 5:
            return least_i, end_i, onset_index, None
        cv = (w.std() / w.mean()) if w.mean() != 0 else np.nan
        return least_i, end_i, onset_index, cv

    for start_i in range(0, n - window_size + 1):
        w = df[torque_col].iloc[start_i:start_i + window_size]
        w_mean = w.mean()
        if w_mean == 0:
            continue
        cv = w.std() / w_mean
        if cv < least_cv:
            least_cv = cv
            least_i = start_i

    if least_i is None:
        return None, None, onset_index, None

    end_i = min(onset_index, least_i + window_size)
    w = df[torque_col].iloc[least_i:end_i]
    w_mean = w.mean()
    cv_stim = (w.std() / w_mean) if w_mean != 0 else np.nan
    return int(least_i), int(end_i), onset_index, float(cv_stim)


def _max_mean_rms_in_window(
    df: pd.DataFrame,
    *,
    start_i: int,
    end_i: int,
    window_samples: int,
    prox: str,
    dist: str,
    bip: str,
) -> Tuple[float, float, float]:
    max_mean_prox = 0.0
    max_mean_dist = 0.0
    max_mean_bip = 0.0

    # clamp
    start_i = max(0, start_i)
    end_i = min(len(df), end_i)
    if end_i - start_i < window_samples:
        # too short, fall back to mean of available
        seg = df.iloc[start_i:end_i]
        return float(seg[prox].mean()), float(seg[dist].mean()), float(seg[bip].mean())

    for s in range(start_i, end_i - window_samples + 1):
        e = s + window_samples
        max_mean_prox = max(max_mean_prox, float(df[prox].iloc[s:e].mean()))
        max_mean_dist = max(max_mean_dist, float(df[dist].iloc[s:e].mean()))
        max_mean_bip = max(max_mean_bip, float(df[bip].iloc[s:e].mean()))

    return max_mean_prox, max_mean_dist, max_mean_bip


# =============================================================================
# Plotting
# =============================================================================

def _plot_qif_mvic_set(
    df: pd.DataFrame,
    *,
    set_index: int,
    least_i: Optional[int],
    end_i: Optional[int],
    cfg: EMGRMSMVICMVDCConfig,
    out_dir: str,
    tag: str,
    show: bool,
    save: bool,
    # ✅ NEW (all optional)
    stim_onset_i: Optional[int] = None,
    pre_end_i: Optional[int] = None,
    peak_bip_i: Optional[int] = None,
    peak_bip_val: Optional[float] = None,
) -> Optional[str]:
    if df.empty:
        return None

    # df torque is already baseline-subtracted; print a quick sanity metric instead
    print(f"QIF Set {set_index}: torque range = {df[cfg.torque_col].min():.2f} to {df[cfg.torque_col].max():.2f} Nm")

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # torque (baseline-subtracted already)
    ax1.plot(df[cfg.time_col], df[cfg.torque_col], marker=",", linestyle="-", color="cornflowerblue")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Torque (Nm)")
    ax1.grid(True, alpha=0.25)

    if least_i is not None and end_i is not None and end_i > least_i:
        ax1.axvspan(
            df[cfg.time_col].iloc[least_i],
            df[cfg.time_col].iloc[end_i - 1],
            color="yellow",
            alpha=0.45,
            label="Least Variable Window (pre stim)",
        )

    ax2 = ax1.twinx()
    ax2.plot(df[cfg.time_col], df[cfg.bip_rms_col], color="blue", linewidth=0.6, alpha=0.6, label="Bipolar EMG RMS")
    if cfg.stim_col in df.columns:
        ax2.plot(df[cfg.time_col], df[cfg.stim_col] * 100, color="firebrick", linewidth=1.0, alpha=1.0, label="Stimulator (*100)")
    ax2.set_ylabel("Bipolar EMG RMS (mV)")
    
    
    # -----------------------------------------------------------------
    # ✅ NEW: stim onset + guarded pre-stim end lines + peak RMS marker
    # -----------------------------------------------------------------
    # Stim onset (raw) line
    if stim_onset_i is not None and 0 <= stim_onset_i < len(df):
        t_onset = float(df[cfg.time_col].iloc[int(stim_onset_i)])
        ax1.axvline(t_onset, color="firebrick", linestyle="--", linewidth=1.2, label="Stim onset")

    # Guarded pre-stim end line
    if pre_end_i is not None and 0 <= pre_end_i < len(df):
        t_guard = float(df[cfg.time_col].iloc[int(pre_end_i)])
        ax1.axvline(t_guard, color="black", linestyle=":", linewidth=1.2, label="Pre-stim end (guarded)")

    # Peak Bipolar RMS dot (navy)
    if peak_bip_i is not None and 0 <= peak_bip_i < len(df):
        y_peak = float(peak_bip_val) if peak_bip_val is not None and np.isfinite(peak_bip_val) else float(df[cfg.bip_rms_col].iloc[int(peak_bip_i)])
        ax2.scatter(
            df[cfg.time_col].iloc[int(peak_bip_i)],
            y_peak,
            s=28,
            color="navy",
            zorder=6,
            label="Peak Bipolar RMS",
        )

    # combined legend (deduplicated)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    by_label = dict(zip(l1 + l2, h1 + h2))
    ax1.legend(
        by_label.values(),
        by_label.keys(),
        edgecolor="black",
        loc="upper left",
        bbox_to_anchor=(1.07, 1),
    )


    plt.title(f"MVIC EMG RMS (pre stim) - QIF Set {set_index}")
    plt.tight_layout()

    saved = None
    if save:
        _ensure_dir(out_dir)
        saved = os.path.join(out_dir, f"{tag}QIF_MVIC_RMS_stim_set_{set_index}.png")
        plt.savefig(saved, dpi=cfg.dpi)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved


def _plot_qif_mvdc_set(
    df: pd.DataFrame,
    *,
    set_index: int,
    cfg: EMGRMSMVICMVDCConfig,
    out_dir: str,
    tag: str,
    show: bool,
    save: bool,
) -> Optional[str]:
    if df.empty:
        return None
    
    print(f"Baseline torque for {set_index}: {df[cfg.torque_col]} Nm")
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(df[cfg.time_col], df[cfg.torque_col], label="Torque (Nm)", color="cornflowerblue")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Torque (Nm)", color="cornflowerblue")
    ax1.tick_params(axis="y", labelcolor="cornflowerblue")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(df[cfg.time_col], df[cfg.bip_rms_col], label="Bipolar EMG RMS", color="blue", alpha=0.85, linewidth=0.8)
    ax2.set_ylabel("Bipolar EMG RMS (mV)", color="blue")
    ax2.tick_params(axis="y", labelcolor="blue")

    plt.title(f"MVDC EMG and Torque - QIF Set {set_index}")
    fig.tight_layout()

    saved = None
    if save:
        _ensure_dir(out_dir)
        saved = os.path.join(out_dir, f"{tag}QIF_MVDC_EMG_RMS_set_{set_index}.png")
        plt.savefig(saved, dpi=cfg.dpi)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved


# =============================================================================
# Runner
# =============================================================================

def run_emg_rms_mvic_mvdc(
    *,
    df_emg_amp_rms: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    df_top_rms_mvic: Union[pd.Series, pd.DataFrame],
    df_top_rms_mvdc: Union[pd.Series, pd.DataFrame],
    results_paths: Dict[str, str],
    cfg: Optional[EMGRMSMVICMVDCConfig] = None,
    participant_code: str = "",
    visit: str = "",
) -> Dict[str, Any]:
    """
    Returns dict with:
      - df_qif_mvic_rms: per-set MVIC results (QIF sets only)
      - df_qif_mvdc_rms: per-set MVDC results (QIF sets only)
      - df_mvic_full: [top row] + QIF MVIC results (MVIC Set renumbered starting at 0)
      - df_mvdc_full: [top row] + QIF MVDC results (MVDC Set renumbered starting at 0)
      - mvic_ranges, mvdc_ranges
      - saved_files, results_dir
    """
    if cfg is None:
        cfg = EMGRMSMVICMVDCConfig()

    # sanity
    for c in (cfg.time_col, cfg.torque_col, cfg.prox_rms_col, cfg.dist_rms_col, cfg.bip_rms_col):
        if c not in df_emg_amp_rms.columns:
            raise KeyError(f"df_emg_amp_rms missing required column: '{c}'")
    for c in (cfg.time_col, cfg.comment_col):
        if c not in df_qif_comments.columns:
            raise KeyError(f"df_qif_comments missing required column: '{c}'")

    out_dir = _get_results_dir(results_paths)
    tag = f"{participant_code}_{visit}_" if (participant_code or visit) else ""

    # NaN safety (RMS columns often have leading NaNs from rolling window)
    df_emg_amp_rms = df_emg_amp_rms.copy()
    df_emg_amp_rms = _nan_policy(df_emg_amp_rms, cfg.nan_fill_method)

    # scan ranges
    mvic_ranges = _scan_time_ranges_from_comments(
        df_qif_comments, prefix="MVIC", time_col=cfg.time_col, comment_col=cfg.comment_col
    )
    mvdc_ranges = _scan_time_ranges_from_comments(
        df_qif_comments, prefix="MVDC", time_col=cfg.time_col, comment_col=cfg.comment_col
    )

    # parameters
    win_samples = int(cfg.max_mean_window_s * cfg.fs_hz)
    dfa_start, dfa_stop, dfa_n = cfg.dfa_scales
    dfa_scales = np.linspace(dfa_start, dfa_stop, dfa_n, dtype=int)

    saved_files: List[str] = []

    # ============================
    # MVIC results (QIF sets) — UPDATED:
    #   - Peak RMS over FULL pre-stim segment (not LV window)
    #   - Max_Mean RMS over FULL pre-stim segment (not LV window)
    #   - Complexity + mean/sd/cv remain LV window (template-faithful)
    # ============================
    mvic_rows: List[Dict[str, Any]] = []

    for set_i, (t0, t1) in mvic_ranges.items():
        sub = _slice(df_emg_amp_rms, t0=t0, t1=t1, time_col=cfg.time_col)
        if sub.empty:
            continue

        # MVIC: avg FIRST N points baseline (robust)
        BASELINE_WINDOW_SIZE = int(cfg.baseline_window_size)
        n0 = min(BASELINE_WINDOW_SIZE, len(sub))
        if n0 < 2:
            continue

        baseline_torque = float(sub[cfg.torque_col].iloc[:n0].mean())
        sub = sub.copy()
        sub.loc[:, cfg.torque_col] = sub[cfg.torque_col] - baseline_torque

        max_torque = float(sub[cfg.torque_col].max())
        min_torque = float(sub[cfg.torque_col].min())
        delta_peak = float(max_torque - min_torque)

        # Least variable window pre-stim (+ onset)
        least_i, end_i, onset_i, torque_cv = _find_least_variable_window_pre_stim(
            sub,
            torque_col=cfg.torque_col,
            stim_col=cfg.stim_col,
            stim_threshold=cfg.stim_threshold,
            window_size=cfg.least_var_window_samples,
        )

        # If no onset / no least window, fall back to whole segment
        if least_i is None or end_i is None or end_i <= least_i:
            least_i = 0
            end_i = len(sub)

        # -------------------------
        # LV window arrays (for complexity + mean/sd/cv) — unchanged
        # -------------------------
        w_prox = pd.to_numeric(sub[cfg.prox_rms_col].iloc[least_i:end_i], errors="coerce").dropna().to_numpy()
        w_dist = pd.to_numeric(sub[cfg.dist_rms_col].iloc[least_i:end_i], errors="coerce").dropna().to_numpy()
        w_bip  = pd.to_numeric(sub[cfg.bip_rms_col].iloc[least_i:end_i],  errors="coerce").dropna().to_numpy()

        mean_prox = float(np.mean(w_prox)) if len(w_prox) else np.nan
        mean_dist = float(np.mean(w_dist)) if len(w_dist) else np.nan
        mean_bip  = float(np.mean(w_bip))  if len(w_bip)  else np.nan

        sd_prox = float(np.std(w_prox, ddof=1)) if len(w_prox) > 1 else np.nan
        sd_dist = float(np.std(w_dist, ddof=1)) if len(w_dist) > 1 else np.nan
        sd_bip  = float(np.std(w_bip,  ddof=1)) if len(w_bip)  > 1 else np.nan

        cv_prox = float(sd_prox / mean_prox) if (np.isfinite(sd_prox) and np.isfinite(mean_prox) and mean_prox != 0) else np.nan
        cv_dist = float(sd_dist / mean_dist) if (np.isfinite(sd_dist) and np.isfinite(mean_dist) and mean_dist != 0) else np.nan
        cv_bip  = float(sd_bip  / mean_bip)  if (np.isfinite(sd_bip)  and np.isfinite(mean_bip)  and mean_bip  != 0) else np.nan

        # -------------------------
        # FULL pre-stim segment for Peak + MaxMean
        # -------------------------
        # Prefer onset_i from helper; if missing, use end_i; if still missing, use full segment
        if onset_i is None or (isinstance(onset_i, float) and np.isnan(onset_i)):
            raw_pre_end_i = end_i
        else:
            raw_pre_end_i = int(onset_i)

        raw_pre_end_i = int(np.clip(raw_pre_end_i, 0, len(sub)))
        pre_start_i = 0

        # ✅ Safety margin to avoid stim artefact contamination
        guard_samples = int(getattr(cfg, "pre_stim_guard_s", 0.0) * cfg.fs_hz)
        pre_end_i = raw_pre_end_i - guard_samples
        pre_end_i = int(np.clip(pre_end_i, 0, len(sub)))

        # If stim onset (minus guard) is too early/invalid, relax guard (fallback to raw onset)
        min_needed = max(win_samples, 10)  # must support rolling window
        if pre_end_i - pre_start_i < min_needed:
            pre_end_i = raw_pre_end_i

        # Final fallback: if still bad, fall back to LV end (still pre-stim-ish)
        if pre_end_i <= pre_start_i:
            pre_end_i = int(np.clip(end_i, 0, len(sub)))

        # Pre-stim numeric arrays (full pre-stim)
        pre_prox_s = pd.to_numeric(sub[cfg.prox_rms_col].iloc[pre_start_i:pre_end_i], errors="coerce")
        pre_dist_s = pd.to_numeric(sub[cfg.dist_rms_col].iloc[pre_start_i:pre_end_i], errors="coerce")
        pre_bip_s  = pd.to_numeric(sub[cfg.bip_rms_col].iloc[pre_start_i:pre_end_i],  errors="coerce")

        # Peak RMS over FULL pre-stim
        peak_prox = float(pre_prox_s.max()) if pre_prox_s.notna().any() else np.nan
        peak_dist = float(pre_dist_s.max()) if pre_dist_s.notna().any() else np.nan
        peak_bip  = float(pre_bip_s.max())  if pre_bip_s.notna().any()  else np.nan

        # Optional: peak times (diagnostic)
        peak_prox_time = np.nan
        peak_dist_time = np.nan
        peak_bip_time  = np.nan
        try:
            if pre_prox_s.notna().any():
                peak_prox_time = float(sub[cfg.time_col].iloc[int(pre_prox_s.idxmax())])
            if pre_dist_s.notna().any():
                peak_dist_time = float(sub[cfg.time_col].iloc[int(pre_dist_s.idxmax())])
            if pre_bip_s.notna().any():
                peak_bip_time  = float(sub[cfg.time_col].iloc[int(pre_bip_s.idxmax())])
        except Exception:
            pass
            
        # indices (for plotting)
        peak_prox_idx = int(pre_prox_s.idxmax()) if pre_prox_s.notna().any() else None
        peak_dist_idx = int(pre_dist_s.idxmax()) if pre_dist_s.notna().any() else None
        peak_bip_idx  = int(pre_bip_s.idxmax())  if pre_bip_s.notna().any()  else None
    
       
        # Max-mean RMS (0.2 s) over FULL pre-stim
        # win_samples should be defined outside as int(cfg.rms_window_s * cfg.fs_hz) or similar.
        max_mean_prox = np.nan
        max_mean_dist = np.nan
        max_mean_bip  = np.nan

        max_mean_prox_time = np.nan
        max_mean_dist_time = np.nan
        max_mean_bip_time  = np.nan

        if win_samples > 0 and pre_end_i - pre_start_i >= win_samples:
            # Use a rolling mean for speed (aligns to right edge)
            roll_prox = pre_prox_s.rolling(window=win_samples, min_periods=win_samples).mean()
            roll_dist = pre_dist_s.rolling(window=win_samples, min_periods=win_samples).mean()
            roll_bip  = pre_bip_s.rolling(window=win_samples, min_periods=win_samples).mean()

            max_mean_prox = float(roll_prox.max()) if roll_prox.notna().any() else np.nan
            max_mean_dist = float(roll_dist.max()) if roll_dist.notna().any() else np.nan
            max_mean_bip  = float(roll_bip.max())  if roll_bip.notna().any()  else np.nan

            # Optional: max-mean times (window end times)
            try:
                if roll_prox.notna().any():
                    max_mean_prox_time = float(sub[cfg.time_col].iloc[int(roll_prox.idxmax())])
                if roll_dist.notna().any():
                    max_mean_dist_time = float(sub[cfg.time_col].iloc[int(roll_dist.idxmax())])
                if roll_bip.notna().any():
                    max_mean_bip_time  = float(sub[cfg.time_col].iloc[int(roll_bip.idxmax())])
            except Exception:
                pass
        else:
            # If too short, keep NaNs (or you could fall back to LV window method)
            pass

        # -------------------------
        # Complexity (still LV window) — unchanged
        # -------------------------
        def _complex(x: np.ndarray) -> Tuple[float, float, float, float]:
            if len(x) < max(cfg.apen_m + 2, 20):
                return (np.nan, np.nan, np.nan, np.nan)

            r = cfg.r_factor * float(np.std(x))
            if not np.isfinite(r) or r == 0:
                return (np.nan, np.nan, np.nan, np.nan)

            apen = approximate_entropy(x, cfg.apen_m, r)
            samp = sample_entropy(x, cfg.apen_m, r)
            dfa  = detrended_fluctuation_analysis(x, dfa_scales)
            hurst = hk_exponent(x)
            return float(apen), float(samp), float(dfa), float(hurst)

        p_apen, p_samp, p_dfa, p_hurst = _complex(w_prox)
        d_apen, d_samp, d_dfa, d_hurst = _complex(w_dist)
        b_apen, b_samp, b_dfa, b_hurst = _complex(w_bip)

        # Record row (same column names, but Peak/MaxMean now full pre-stim)
        mvic_rows.append({
            "MVIC Set": int(set_i),
            "Baseline Torque (Nm)": baseline_torque,
            "Max Torque (Nm)": max_torque,
            "Min Torque (Nm)": min_torque,
            "Delta Peak (Nm)": delta_peak,
            "Least Variable Time": float(sub[cfg.time_col].iloc[least_i]) if least_i is not None else np.nan,
            "Least Variable CV": torque_cv,

            "Mean Proximal RMS (mV)": mean_prox,
            "Mean Distal RMS (mV)": mean_dist,
            "Mean Bipolar RMS (mV)": mean_bip,

            "Max_Mean Proximal RMS (mV)": float(max_mean_prox) if np.isfinite(max_mean_prox) else np.nan,
            "Max_Mean Distal RMS (mV)": float(max_mean_dist) if np.isfinite(max_mean_dist) else np.nan,
            "Max_Mean Bipolar RMS (mV)": float(max_mean_bip)  if np.isfinite(max_mean_bip)  else np.nan,

            "Peak Proximal RMS (mV)": float(peak_prox) if np.isfinite(peak_prox) else np.nan,
            "Peak Distal RMS (mV)": float(peak_dist) if np.isfinite(peak_dist) else np.nan,
            "Peak Bipolar RMS (mV)": float(peak_bip)  if np.isfinite(peak_bip)  else np.nan,

            # Optional diagnostics (delete if you want no new columns)
            "Peak Prox RMS Time (s)": float(peak_prox_time) if np.isfinite(peak_prox_time) else np.nan,
            "Peak Dist RMS Time (s)": float(peak_dist_time) if np.isfinite(peak_dist_time) else np.nan,
            "Peak Bip RMS Time (s)": float(peak_bip_time)  if np.isfinite(peak_bip_time)  else np.nan,

            "MaxMean Prox RMS Time (s)": float(max_mean_prox_time) if np.isfinite(max_mean_prox_time) else np.nan,
            "MaxMean Dist RMS Time (s)": float(max_mean_dist_time) if np.isfinite(max_mean_dist_time) else np.nan,
            "MaxMean Bip RMS Time (s)": float(max_mean_bip_time)  if np.isfinite(max_mean_bip_time)  else np.nan,

            "Proximal CV": cv_prox,
            "Proximal ApEn": p_apen,
            "Proximal SampEn": p_samp,
            "Proximal DFA Alpha": p_dfa,
            "Proximal Hurst Exponent": p_hurst,

            "Distal CV": cv_dist,
            "Distal ApEn": d_apen,
            "Distal SampEn": d_samp,
            "Distal DFA Alpha": d_dfa,
            "Distal Hurst Exponent": d_hurst,

            "Bipolar CV": cv_bip,
            "Bipolar ApEn": b_apen,
            "Bipolar SampEn": b_samp,
            "Bipolar DFA Alpha": b_dfa,
            "Bipolar Hurst Exponent": b_hurst,
        })

        # plots unchanged
        if cfg.make_plots:
            pth = _plot_qif_mvic_set(
                sub,
                set_index=int(set_i),
                least_i=least_i,
                end_i=end_i,
                cfg=cfg,
                out_dir=out_dir,
                tag=tag,
                show=cfg.show_plots,
                save=cfg.save_plots,
                stim_onset_i=raw_pre_end_i,
                pre_end_i=pre_end_i,
                peak_bip_i=peak_bip_idx,
                peak_bip_val=peak_bip,
            )
            if pth:
                saved_files.append(pth)

    df_qif_mvic = pd.DataFrame(mvic_rows)

    # save CSV
    mvic_csv = os.path.join(_ensure_dir(out_dir), f"{tag}QIF_MVIC_EMG_RMS_complexity_results.csv")
    df_qif_mvic.to_csv(mvic_csv, index=False)
    saved_files.append(mvic_csv)


    # ============================
    # MVDC results (QIF sets)
    # ============================
    mvdc_rows: List[Dict[str, Any]] = []

    for set_i, (t0, t1) in mvdc_ranges.items():
        sub = _slice(df_emg_amp_rms, t0=t0, t1=t1, time_col=cfg.time_col)
        if sub.empty:
            continue

        BASELINE_WINDOW_SIZE = int(cfg.baseline_window_size)

        # MVDC: avg LAST N points
        n0 = min(BASELINE_WINDOW_SIZE, len(sub))
        baseline_torque = float(sub["Torque (Nm)"].iloc[-n0:].mean())

        # keep your NMA-style “Corrected Torque” if you want to avoid touching raw torque
        sub.loc[:, "Corrected Torque (Nm)"] = sub["Torque (Nm)"] - baseline_torque


        # max-mean RMS (0.2s window across whole segment)
        max_mean_prox, max_mean_dist, max_mean_bip = _max_mean_rms_in_window(
            sub,
            start_i=0,
            end_i=len(sub),
            window_samples=win_samples,
            prox=cfg.prox_rms_col,
            dist=cfg.dist_rms_col,
            bip=cfg.bip_rms_col,
        )

        peak_prox = float(pd.to_numeric(sub[cfg.prox_rms_col], errors="coerce").max())
        peak_dist = float(pd.to_numeric(sub[cfg.dist_rms_col], errors="coerce").max())
        peak_bip  = float(pd.to_numeric(sub[cfg.bip_rms_col],  errors="coerce").max())

        mvdc_rows.append({
            "MVDC Set": int(set_i),
            "MVDC Max_Mean Proximal RMS (mV)": round(float(max_mean_prox), 6),
            "MVDC Max_Mean Distal RMS (mV)": round(float(max_mean_dist), 6),
            "MVDC Max_Mean Bipolar RMS (mV)": round(float(max_mean_bip), 6),
            "MVDC Peak Proximal RMS (mV)": round(float(peak_prox), 6),
            "MVDC Peak Distal RMS (mV)": round(float(peak_dist), 6),
            "MVDC Peak Bipolar RMS (mV)": round(float(peak_bip), 6),
        })

        if cfg.make_plots:
            pth = _plot_qif_mvdc_set(
                sub,
                set_index=int(set_i),
                cfg=cfg,
                out_dir=out_dir,
                tag=tag,
                show=cfg.show_plots,
                save=cfg.save_plots,
            )
            if pth:
                saved_files.append(pth)

    df_qif_mvdc = pd.DataFrame(mvdc_rows)

    mvdc_csv = os.path.join(_ensure_dir(out_dir), f"{tag}QIF_MVDC_EMG_RMS_results.csv")
    df_qif_mvdc.to_csv(mvdc_csv, index=False)
    saved_files.append(mvdc_csv)

    # ============================
    # Concatenate TOP rows + QIF rows (match your manual style)
    # ============================
    top_mvic_df = _strict_1row_df(df_top_rms_mvic, name="df_top_rms_mvic")
    top_mvdc_df = _strict_1row_df(df_top_rms_mvdc, name="df_top_rms_mvdc")

    # MVIC full
    df_mvic_full = pd.concat([top_mvic_df, df_qif_mvic], ignore_index=True)

    # Your manual pipeline: MVIC Set becomes range(len(full)), so top row = 0
    df_mvic_full["MVIC Set"] = range(len(df_mvic_full))

    mvic_full_csv = os.path.join(_ensure_dir(out_dir), f"{tag}QIF_MVIC_EMG_RMS_results_full.csv")
    df_mvic_full.to_csv(mvic_full_csv, index=False)
    saved_files.append(mvic_full_csv)

    # MVDC full
    df_mvdc_full = pd.concat([top_mvdc_df, df_qif_mvdc], ignore_index=True)
    df_mvdc_full["MVDC Set"] = range(len(df_mvdc_full))

    mvdc_full_csv = os.path.join(_ensure_dir(out_dir), f"{tag}QIF_MVDC_EMG_RMS_results_full.csv")
    df_mvdc_full.to_csv(mvdc_full_csv, index=False)
    saved_files.append(mvdc_full_csv)
    
    
    # Expect baseline + all QIF sets
    if len(df_qif_mvic) > 0 and len(df_mvic_full) != (1 + len(df_qif_mvic)):
        raise RuntimeError("MVIC full table row count mismatch (baseline + QIF rows).")

    if len(df_qif_mvdc) > 0 and len(df_mvdc_full) != (1 + len(df_qif_mvdc)):
        raise RuntimeError("MVDC full table row count mismatch (baseline + QIF rows).")



    return {
        "mvic_ranges": mvic_ranges,
        "mvdc_ranges": mvdc_ranges,
        "df_qif_mvic_rms": df_qif_mvic,
        "df_qif_mvdc_rms": df_qif_mvdc,
        "df_mvic_full": df_mvic_full,
        "df_mvdc_full": df_mvdc_full,
        "results_dir": out_dir,
        "saved_files": saved_files,
    }
