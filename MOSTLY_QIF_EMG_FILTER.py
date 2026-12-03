
"""
MOSTLY_QIF_EMG_FILTER.py

Filtering + harmonics QA utilities for Study 1 EMG analyses.

Designed to consume output of MOSTLY_QIF_EMG_PREP:
- df_emg: includes time_s, EMG channels (mV), and optionally Stimulator/Torque.

Core capabilities
-----------------
1) Harmonics/FFT inspection on a chosen segment (by comment labels)
2) Zero-phase notch filtering at mains (50 Hz) + optional harmonics
3) Zero-phase Butterworth bandpass filtering (default 20–500 Hz)
4) Phase sanity check around the first stim event (overlays raw vs filtered)

This module deliberately does NOT compute RMS/AUC/PSD drift — those belong in
MOSTLY_QIF_EMG_RMS, MOSTLY_QIF_EMG_PSD, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union, Iterable

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, iirnotch, find_peaks


DEFAULT_TIME_COL = "time_s"
DEFAULT_EMG_CHANNELS = ("Proximal EMG", "Distal EMG", "Bipolar EMG")
DEFAULT_STIM_COL = "Stimulator"

EMG_COLOR_MAP = {
    "Proximal EMG": "tab:blue",
    "Distal EMG": "tab:orange",
    "Bipolar EMG": "tab:green",
}


@dataclass
class EMGFilterConfig:
    fs_hz: float = 2000.0
    time_col: str = DEFAULT_TIME_COL
    emg_channels: Tuple[str, ...] = DEFAULT_EMG_CHANNELS
    stim_col: str = DEFAULT_STIM_COL

    # --- Notch ---
    apply_notch: bool = True
    notch_freqs: Tuple[float, ...] = (50.0,)    # fundamentals
    notch_q: float = 30.0
    notch_harmonics: Tuple[int, ...] = ()       # e.g. (2,3) -> 100,150

    # --- Bandpass ---
    apply_bandpass: bool = True
    bp_low_hz: float = 20.0
    bp_high_hz: float = 500.0
    bp_order: int = 5

    # --- M-wave stream (separate to protect waveform fidelity) ---
    # Recommended default: bandpass without notch.
    make_mwave_stream: bool = True
    mwave_apply_notch: bool = False
    mwave_notch_freqs: Tuple[float, ...] = (50.0,)
    mwave_notch_q: float = 30.0
    mwave_notch_harmonics: Tuple[int, ...] = ()

    mwave_apply_bandpass: bool = True
    mwave_bp_low_hz: float = 20.0
    mwave_bp_high_hz: float = 1000.0
    mwave_bp_order: int = 4

    # --- QA / plots ---
    make_fft_plots: bool = True
    fft_xlim_hz: float = 200.0
    fft_n_peaks: int = 5
    fft_peak_rel_height: float = 0.05  # relative to max
    plot_max_points: int = 250_000

    make_phase_sanity_plot: bool = True
    stim_threshold: float = 4.9
    phase_pre_s: float = 0.1
    phase_post_s: float = 0.1

    save_figs: bool = True
    show_figs: bool = True
    fig_prefix: str = "EMG_FILTER"


# ------------------------------------------------------------------------------
# Small helpers (kept local so FILTER doesn't depend on PREP module)
# ------------------------------------------------------------------------------

def _safe_out_dir(results_paths: Optional[Dict[str, str]] = None,
                  fallback_dir: Optional[str] = None) -> str:
    if isinstance(results_paths, dict):
        for k in ("results_emg", "results_fatigue", "results_main"):
            if k in results_paths and isinstance(results_paths[k], str) and results_paths[k]:
                os.makedirs(results_paths[k], exist_ok=True)
                return results_paths[k]
    if fallback_dir:
        os.makedirs(fallback_dir, exist_ok=True)
        return fallback_dir
    return os.getcwd()


def _downsample_idx(n: int, max_points: Optional[int]) -> np.ndarray:
    if max_points is None or n <= max_points:
        return np.arange(n)
    step = int(np.ceil(n / max_points))
    return np.arange(0, n, step, dtype=int)


def _detect_comments_col(df_comments: pd.DataFrame) -> Optional[str]:
    if df_comments is None or df_comments.empty:
        return None
    candidates = ["comments", "comment", "Comment", "Comments", "text", "Text", "label", "Label"]
    for c in candidates:
        if c in df_comments.columns:
            return c
    obj_cols = [c for c in df_comments.columns if df_comments[c].dtype == object]
    return obj_cols[0] if obj_cols else None


def _iter_comment_frames(df_qif_comments: Optional[pd.DataFrame],
                         nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    if isinstance(df_qif_comments, pd.DataFrame) and not df_qif_comments.empty:
        frames.append(df_qif_comments)
    if nma_comments is None:
        return frames
    if isinstance(nma_comments, dict):
        for _, df in nma_comments.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                frames.append(df)
    else:
        for df in nma_comments:
            if isinstance(df, pd.DataFrame) and not df.empty:
                frames.append(df)
    return frames


def find_label_time(label: str,
                    time_col: str,
                    df_qif_comments: Optional[pd.DataFrame] = None,
                    nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
                    pick: str = "first") -> Optional[float]:
    """
    Search label time across qif + nma comment frames.
    """
    for dfc in _iter_comment_frames(df_qif_comments, nma_comments):
        if dfc is None or dfc.empty or time_col not in dfc.columns:
            continue
        ccol = _detect_comments_col(dfc)
        if ccol is None:
            continue
        mask = dfc[ccol].astype(str) == str(label)
        if not mask.any():
            continue
        times = pd.to_numeric(dfc.loc[mask, time_col], errors="coerce").dropna()
        if times.empty:
            continue
        return float(times.max()) if pick == "last" else float(times.min())
    return None


def slice_by_labels(df: pd.DataFrame,
                    start_label: str,
                    end_label: str,
                    df_qif_comments: Optional[pd.DataFrame] = None,
                    nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
                    time_col: str = DEFAULT_TIME_COL) -> Optional[pd.DataFrame]:
    """
    Extract df segment using two label markers in comments frames.
    """
    t0 = find_label_time(start_label, time_col, df_qif_comments, nma_comments, pick="first")
    t1 = find_label_time(end_label, time_col, df_qif_comments, nma_comments, pick="first")
    if t0 is None or t1 is None or t0 >= t1:
        return None
    seg = df[(df[time_col] >= t0) & (df[time_col] <= t1)].copy()
    return seg


# ------------------------------------------------------------------------------
# Filtering primitives
# ------------------------------------------------------------------------------

def apply_notch_filters(df_emg: pd.DataFrame, cfg: EMGFilterConfig) -> pd.DataFrame:
    """
    Apply zero-phase notch filter(s) to EMG channels (amplitude stream).
    """
    df_out = df_emg.copy()
    chans = [c for c in cfg.emg_channels if c in df_out.columns]
    if not chans:
        return df_out

    all_freqs: List[float] = list(cfg.notch_freqs)
    for h in cfg.notch_harmonics:
        for f0 in cfg.notch_freqs:
            all_freqs.append(float(h) * float(f0))

    for ch in chans:
        x = pd.to_numeric(df_out[ch], errors="coerce").to_numpy(dtype=float)
        if np.isnan(x).any():
            x = pd.Series(x).interpolate(limit_direction="both").to_numpy(dtype=float)

        for f0 in all_freqs:
            b, a = iirnotch(w0=float(f0), Q=float(cfg.notch_q), fs=float(cfg.fs_hz))
            x = filtfilt(b, a, x)

        df_out[ch] = x

    return df_out


def apply_notch_filters_custom(df_emg: pd.DataFrame,
                               fs_hz: float,
                               notch_freqs: List[float],
                               notch_q: float,
                               notch_harmonics: List[int],
                               channels: List[str]) -> pd.DataFrame:
    df_out = df_emg.copy()
    if not channels:
        return df_out

    all_freqs: List[float] = list(notch_freqs)
    for h in notch_harmonics:
        for f0 in notch_freqs:
            all_freqs.append(float(h) * float(f0))

    for ch in channels:
        x = pd.to_numeric(df_out[ch], errors="coerce").to_numpy(dtype=float)
        if np.isnan(x).any():
            s = pd.Series(x).interpolate(limit_direction="both")
            x = s.to_numpy(dtype=float)
        for f0 in all_freqs:
            b, a = iirnotch(w0=float(f0), Q=float(notch_q), fs=float(fs_hz))
            x = filtfilt(b, a, x)
        df_out[ch] = x
    return df_out

    all_freqs: List[float] = list(cfg.notch_freqs)
    for h in cfg.notch_harmonics:
        for f0 in cfg.notch_freqs:
            all_freqs.append(float(h) * float(f0))

    for ch in chans:
        x = pd.to_numeric(df_out[ch], errors="coerce").to_numpy(dtype=float)
        # Keep NaNs as-is: filtfilt can't handle NaNs -> we interpolate locally if needed
        if np.isnan(x).any():
            s = pd.Series(x).interpolate(limit_direction="both")
            x = s.to_numpy(dtype=float)

        for f0 in all_freqs:
            b, a = iirnotch(w0=float(f0), Q=float(cfg.notch_q), fs=float(cfg.fs_hz))
            x = filtfilt(b, a, x)

        df_out[ch] = x

    return df_out


def butter_bandpass_coeffs(cfg: EMGFilterConfig) -> Tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * float(cfg.fs_hz)
    low = float(cfg.bp_low_hz) / nyq
    high = float(cfg.bp_high_hz) / nyq
    if low <= 0 or high >= 1 or low >= high:
        raise ValueError(f"Invalid bandpass cutoffs: low={cfg.bp_low_hz}, high={cfg.bp_high_hz}, fs={cfg.fs_hz}.")
    b, a = butter(int(cfg.bp_order), [low, high], btype="band")
    return b, a


def butter_bandpass_coeffs_custom(fs_hz: float, low_hz: float, high_hz: float, order: int) -> Tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * float(fs_hz)
    low = float(low_hz) / nyq
    high = float(high_hz) / nyq
    if low <= 0 or high >= 1 or low >= high:
        raise ValueError(f"Invalid bandpass cutoffs: low={low_hz}, high={high_hz}, fs={fs_hz}.")
    b, a = butter(int(order), [low, high], btype="band")
    return b, a


def apply_bandpass_filters_custom(df_emg: pd.DataFrame,
                                  fs_hz: float,
                                  low_hz: float,
                                  high_hz: float,
                                  order: int,
                                  channels: List[str]) -> pd.DataFrame:
    df_out = df_emg.copy()
    if not channels:
        return df_out
    b, a = butter_bandpass_coeffs_custom(fs_hz, low_hz, high_hz, order)
    for ch in channels:
        x = pd.to_numeric(df_out[ch], errors="coerce").to_numpy(dtype=float)
        if np.isnan(x).any():
            s = pd.Series(x).interpolate(limit_direction="both")
            x = s.to_numpy(dtype=float)
        df_out[ch] = filtfilt(b, a, x)
    return df_out


def apply_bandpass_filters(df_emg: pd.DataFrame,
                           cfg: EMGFilterConfig) -> pd.DataFrame:
    """
    Apply zero-phase Butterworth bandpass to EMG channels.
    """
    df_out = df_emg.copy()
    chans = [c for c in cfg.emg_channels if c in df_out.columns]
    if not chans:
        return df_out

    b, a = butter_bandpass_coeffs(cfg)

    for ch in chans:
        x = pd.to_numeric(df_out[ch], errors="coerce").to_numpy(dtype=float)
        if np.isnan(x).any():
            s = pd.Series(x).interpolate(limit_direction="both")
            x = s.to_numpy(dtype=float)
        df_out[ch] = filtfilt(b, a, x)

    return df_out


# ------------------------------------------------------------------------------
# QA: Harmonics / FFT
# ------------------------------------------------------------------------------

def compute_fft_peaks(x: np.ndarray,
                      fs_hz: float,
                      n_peaks: int = 5,
                      rel_height: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (freqs, fft_mag, peak_table[shape (k,2)] -> freq, amp).
    """
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)

    N = len(x)
    freqs = np.fft.rfftfreq(N, d=1.0 / float(fs_hz))
    mag = np.abs(np.fft.rfft(x))

    if N < 4:
        return freqs, mag, np.empty((0, 2))

    peaks, props = find_peaks(mag, height=np.nanmax(mag) * float(rel_height))
    if len(peaks) == 0:
        return freqs, mag, np.empty((0, 2))

    peak_freqs = freqs[peaks]
    peak_amps = mag[peaks]
    order = np.argsort(peak_amps)[::-1][: int(n_peaks)]
    table = np.column_stack([peak_freqs[order], peak_amps[order]])
    return freqs, mag, table


def analyze_emg_harmonics_segment(df_emg: pd.DataFrame,
                                  start_label: str,
                                  end_label: str,
                                  cfg: EMGFilterConfig,
                                  df_qif_comments: Optional[pd.DataFrame] = None,
                                  nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
                                  out_dir: Optional[str] = None,
                                  tag: str = "SEG") -> Dict[str, Any]:
    """
    Time + FFT plots on a chosen segment and print top peaks per channel.
    Returns a dict with peak tables + optional figure paths.
    """
    time_col = cfg.time_col
    seg = slice_by_labels(df_emg, start_label, end_label, df_qif_comments, nma_comments, time_col=time_col)
    if seg is None or seg.empty:
        return {"ok": False, "reason": "segment_not_found"}

    chans = [c for c in cfg.emg_channels if c in seg.columns]
    if not chans:
        return {"ok": False, "reason": "no_channels"}

    t = seg[time_col].to_numpy(dtype=float)
    idx = _downsample_idx(len(seg), cfg.plot_max_points)

    fig_paths: List[str] = []

    # Time-domain plot (overlay is OK for noise inspection)
    if cfg.make_fft_plots:
        plt.figure(figsize=(12, 5))
        for ch in chans:
            plt.plot(t[idx], seg[ch].to_numpy(dtype=float)[idx], linewidth=0.7,
                     color=EMG_COLOR_MAP.get(ch, None), label=ch)
        plt.xlabel("Time (s)")
        plt.ylabel("EMG (mV)")
        plt.title(f"EMG segment ({start_label} → {end_label})")
        plt.grid(True, alpha=0.25)
        plt.legend(loc="upper right")
        plt.tight_layout()

        if cfg.save_figs:
            if out_dir is None:
                out_dir = os.getcwd()
            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, f"{cfg.fig_prefix}_TIME_{tag}.png")
            plt.savefig(p, dpi=200)
            fig_paths.append(p)

        if cfg.show_figs:
            plt.show()
        else:
            plt.close()

    peak_rows = []
    for ch in chans:
        x = seg[ch].to_numpy(dtype=float)
        freqs, mag, table = compute_fft_peaks(x, cfg.fs_hz, cfg.fft_n_peaks, cfg.fft_peak_rel_height)

        # Collect table
        for (f, a) in table:
            peak_rows.append({"channel": ch, "freq_hz": float(f), "amplitude": float(a),
                              "start_label": start_label, "end_label": end_label})

        if cfg.make_fft_plots:
            plt.figure(figsize=(10, 4))
            plt.plot(freqs, mag, color=EMG_COLOR_MAP.get(ch, None), linewidth=0.8, label="FFT magnitude")
            if table.size > 0:
                plt.scatter(table[:, 0], table[:, 1], color="red", zorder=5, label=f"Top {min(cfg.fft_n_peaks, len(table))} peaks")
            plt.xlim(0, float(cfg.fft_xlim_hz))
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Magnitude")
            plt.title(f"FFT — {ch} ({start_label} → {end_label})")
            plt.grid(True, alpha=0.25)
            plt.legend(loc="upper right")
            plt.tight_layout()

            if cfg.save_figs:
                if out_dir is None:
                    out_dir = os.getcwd()
                os.makedirs(out_dir, exist_ok=True)
                p = os.path.join(out_dir, f"{cfg.fig_prefix}_FFT_{tag}_{ch.replace(' ', '_')}.png")
                plt.savefig(p, dpi=200)
                fig_paths.append(p)

            if cfg.show_figs:
                plt.show()
            else:
                plt.close()

    peaks_df = pd.DataFrame(peak_rows).sort_values(["channel", "amplitude"], ascending=[True, False]) if peak_rows else pd.DataFrame()

    return {"ok": True, "segment": (start_label, end_label), "peaks_df": peaks_df, "fig_paths": fig_paths}


# ------------------------------------------------------------------------------
# QA: Phase sanity check around stim
# ------------------------------------------------------------------------------

def phase_sanity_check_stimulator(df_raw: pd.DataFrame,
                                  df_filt: pd.DataFrame,
                                  cfg: EMGFilterConfig,
                                  channel: str = "Bipolar EMG",
                                  out_dir: Optional[str] = None) -> Optional[str]:
    """
    Overlay raw and filtered EMG around the first stim event (stim_col > threshold).
    """
    time_col = cfg.time_col
    stim_col = cfg.stim_col

    if stim_col not in df_raw.columns or time_col not in df_raw.columns:
        return None
    if channel not in df_raw.columns or channel not in df_filt.columns:
        return None

    stim = pd.to_numeric(df_raw[stim_col], errors="coerce").fillna(0.0)
    mask = stim > float(cfg.stim_threshold)
    if not mask.any():
        return None

    event_time = float(df_raw.loc[mask, time_col].min())
    t0 = max(float(df_raw[time_col].min()), event_time - float(cfg.phase_pre_s))
    t1 = min(float(df_raw[time_col].max()), event_time + float(cfg.phase_post_s))

    raw_seg = df_raw[(df_raw[time_col] >= t0) & (df_raw[time_col] <= t1)]
    fil_seg = df_filt[(df_filt[time_col] >= t0) & (df_filt[time_col] <= t1)]
    if len(raw_seg) != len(fil_seg):
        # mismatched index can happen if user trimmed differently; bail safely
        return None

    t = raw_seg[time_col].to_numpy(dtype=float)
    y0 = raw_seg[channel].to_numpy(dtype=float)
    y1 = fil_seg[channel].to_numpy(dtype=float)

    plt.figure(figsize=(12, 4))
    plt.plot(t, y0, label="Raw", alpha=0.25, linewidth=5, color="navy")
    plt.plot(t, y1, label="Filtered", alpha=1.0, linewidth=1.2, color="dodgerblue")
    plt.title(f"Phase sanity check — {channel} (stim at {event_time:.4f}s)")
    plt.xlabel("Time (s)")
    plt.ylabel("EMG (mV)")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()

    fig_path = None
    if cfg.save_figs:
        if out_dir is None:
            out_dir = os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        fig_path = os.path.join(out_dir, f"{cfg.fig_prefix}_PHASE_{channel.replace(' ', '_')}.png")
        plt.savefig(fig_path, dpi=200)

    if cfg.show_figs:
        plt.show()
    else:
        plt.close()

    return fig_path


# ------------------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------------------

def run_emg_filter(df_emg: pd.DataFrame,
                   cfg: Optional[EMGFilterConfig] = None,
                   results_paths: Optional[Dict[str, str]] = None,
                   fallback_output_dir: Optional[str] = None,
                   df_qif_comments: Optional[pd.DataFrame] = None,
                   nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
                   fft_segments: Optional[List[Tuple[str, str, str]]] = None,
                   #start_label: Optional[str] = None,
                   #end_label: Optional[str] = None,
                   ) -> Dict[str, Any]:
    """
    Orchestrate filtering + optional QA.

    Parameters
    ----------
    df_emg:
        Prepared EMG dataframe (from PREP).
    cfg:
        Filter configuration.
    results_paths:
        Output directories from loader.
    df_qif_comments / nma_comments:
        Optional, only needed if you want FFT QA by label-defined segments.
    fft_segments:
        Optional list of (start_label, end_label, tag) to run harmonics QA.
        Example:
          [
            ("NMA_1_MVDC_end", "NMA_2_start", "REC12"),
            ("NMA_2_MVDC_end", "NMA_3_start", "REC23"),
          ]

    Returns
    -------
    dict:
      - df_emg_filt: filtered dataframe
      - filter_meta: dict
      - fft_results: list of dicts (peaks + fig paths)
      - fig_paths: list of saved figs (phase + fft)
    """
    if cfg is None:
        cfg = EMGFilterConfig()

    out_dir = _safe_out_dir(results_paths, fallback_output_dir)

    meta: Dict[str, Any] = {
        "fs_hz": cfg.fs_hz,
        "filter_order": ["notch", "bandpass"],
        "notch": {
            "enabled": cfg.apply_notch,
            "freqs": list(cfg.notch_freqs),
            "harmonics": list(cfg.notch_harmonics),
            "q": cfg.notch_q,
        },
        "bandpass": {
            "enabled": cfg.apply_bandpass,
            "low_hz": cfg.bp_low_hz,
            "high_hz": cfg.bp_high_hz,
            "order": cfg.bp_order,
        },
        "mwave_stream": {
            "enabled": cfg.make_mwave_stream,
            "notch_enabled": cfg.mwave_apply_notch,
            "notch_freqs": list(cfg.mwave_notch_freqs),
            "notch_harmonics": list(cfg.mwave_notch_harmonics),
            "notch_q": cfg.mwave_notch_q,
            "bandpass_enabled": cfg.mwave_apply_bandpass,
            "bp_low_hz": cfg.mwave_bp_low_hz,
            "bp_high_hz": cfg.mwave_bp_high_hz,
            "bp_order": cfg.mwave_bp_order,
        },
        "warnings": [],
    }

    # ---- Stream A: amplitude stream (notch -> bandpass) ----
    df_amp = df_emg.copy()

    if cfg.apply_notch:
        df_amp = apply_notch_filters(df_amp, cfg)

    if cfg.apply_bandpass:
        df_amp = apply_bandpass_filters(df_amp, cfg)

    # ---- Stream B: M-wave stream (defaults: NO notch, wider bandpass) ----
    df_mwave = None
    if cfg.make_mwave_stream:
        df_mwave = df_emg.copy()

        if cfg.mwave_apply_notch:
            df_mwave = apply_notch_filters_custom(
                df_mwave,
                fs_hz=cfg.fs_hz,
                notch_freqs=list(cfg.mwave_notch_freqs),
                notch_q=cfg.mwave_notch_q,
                notch_harmonics=list(cfg.mwave_notch_harmonics),
                channels=[c for c in cfg.emg_channels if c in df_mwave.columns],
            )

        if cfg.mwave_apply_bandpass:
            df_mwave = apply_bandpass_filters_custom(
                df_mwave,
                fs_hz=cfg.fs_hz,
                low_hz=cfg.mwave_bp_low_hz,
                high_hz=cfg.mwave_bp_high_hz,
                order=cfg.mwave_bp_order,
                channels=[c for c in cfg.emg_channels if c in df_mwave.columns],
            )

    fig_paths: List[str] = []

    # Optional phase sanity plot
    if cfg.make_phase_sanity_plot:
        p = phase_sanity_check_stimulator(df_emg, df_amp, cfg, channel="Bipolar EMG", out_dir=out_dir)
        if p:
            fig_paths.append(p)

    # Optional FFT QA
    fft_results: List[Dict[str, Any]] = []
    if fft_segments:
        for (start_label, end_label, tag) in fft_segments:
            res = analyze_emg_harmonics_segment(
                df_emg=df_amp,  # run FFT on amplitude-stream filtered signal by default
                start_label=start_label,
                end_label=end_label,
                cfg=cfg,
                df_qif_comments=df_qif_comments,
                nma_comments=nma_comments,
                out_dir=out_dir,
                tag=tag,
            )
            fft_results.append(res)
            if res.get("fig_paths"):
                fig_paths.extend(res["fig_paths"])

    return {
        "df_emg_amp_filt": df_amp,
        "df_emg_mwave_filt": df_mwave,
        "df_emg_filt": df_amp,  # alias for backward compatibility
        "filter_meta": meta,
        "fft_results": fft_results,
        "fig_paths": fig_paths,
    }


def quick_emg_filter_summary(filt_pkg: Dict[str, Any]) -> None:
    """
    Simple print summary (matches your module style).
    """
    df_amp = filt_pkg.get("df_emg_amp_filt")
    df_mwave = filt_pkg.get("df_emg_mwave_filt")
    df_f = filt_pkg.get("df_emg_filt")
    meta = filt_pkg.get("filter_meta", {})
    fig_paths = filt_pkg.get("fig_paths", [])

    print("\n" + "=" * 80)
    print("🧼 MOSTLY_QIF_EMG_FILTER — SUMMARY")
    print("=" * 80)

    if isinstance(df_amp, pd.DataFrame):
        print(f"df_emg_amp_filt shape: {df_amp.shape}")
        print(f"Columns: {list(df_amp.columns)}")
        if DEFAULT_TIME_COL in df_amp.columns:
            print(f"Time range: {df_amp[DEFAULT_TIME_COL].min():.2f} – {df_amp[DEFAULT_TIME_COL].max():.2f} s")

    if isinstance(df_mwave, pd.DataFrame):
        print(f"df_emg_mwave_filt shape: {df_mwave.shape}")
    else:
        print("df_emg_mwave_filt: None")

    if isinstance(df_f, pd.DataFrame):
        print(f"(alias) df_emg_filt shape: {df_f.shape}")

    notch = meta.get("notch", {})
    bp = meta.get("bandpass", {})
    print("\nNotch:", notch)
    print("Bandpass:", bp)

    if meta.get("warnings"):
        print("\nWarnings:")
        for w in meta["warnings"]:
            print("  ⚠️", w)

    if fig_paths:
        print("\nSaved figures:")
        for p in fig_paths:
            print("  -", p)

    print("=" * 80 + "\n")
