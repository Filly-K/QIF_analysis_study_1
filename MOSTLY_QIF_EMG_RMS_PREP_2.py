"""
MOSTLY_QIF_EMG_RMS_PREP.py

Compute rolling RMS envelopes for already-filtered EMG amplitude streams and provide
visual QA plots for:
  1) Full QIF window (optionally trimmed by labels)
  2) NMA_i windows (NMA_i_start -> NMA_i_end)
  3) NMA_i MVDC windows (NMA_i_MVDC_start -> NMA_i_MVDC_end)

Designed to mirror the interface style of MOSTLY_QIF_EMG_PREP (prepare_emg_dataframe).

Notes
-----
- This module does NOT filter EMG. It assumes df_qif already contains filtered EMG channels
  (e.g., from MOSTLY_QIF_EMG_FILTER amplitude stream).
- RMS columns appended exactly as in original manual pipeline:
    "{channel}_RMS"
  e.g., "Bipolar EMG_RMS"
- Rolling RMS produces NaNs for the first (window_samples-1) rows. We handle this via nan_policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

@dataclass
class EMGRMSPrepConfig:
    # core
    fs_hz: float = 2000.0
    time_col: str = "time_s"
    emg_channels: Tuple[str, ...] = ("Proximal EMG", "Distal EMG", "Bipolar EMG")

    # RMS
    rms_window_samples: int = 100

    # NaN handling for RMS columns (NaNs occur at start due to rolling window)
    # Options: "bfill" (default), "keep", "zero", "ffill", "interp"
    nan_policy: str = "bfill"

    # trimming (like EMG_PREP)
    trim_start_label: Optional[str] = None
    trim_end_label: Optional[str] = None

    # plotting
    fig_prefix: str = "EMG_RMS"
    make_overview_plot: bool = True
    show_overview_plot: bool = True

    make_nma_overview: bool = True
    show_nma_overview: bool = True
    max_nma_index: int = 12

    make_nma_mvdc_overview: bool = True
    show_nma_mvdc_overview: bool = True

    save_figs: bool = False
    dpi: int = 200

    # optional stim overlay (OFF by default)
    plot_stimulator: bool = False
    stim_col: str = "Stimulator"


# -----------------------------------------------------------------------------
# UTILS
# -----------------------------------------------------------------------------

def _safe_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def compute_rms_series(x: pd.Series, window_samples: int) -> pd.Series:
    """
    Rolling RMS (in samples). Returns same-length Series with NaNs for initial window.
    """
    x = _safe_numeric_series(x)
    return x.rolling(window=window_samples).apply(lambda w: float(np.sqrt(np.mean(np.square(w)))), raw=True)


def _nan_handle_rms(df: pd.DataFrame, rms_cols: List[str], nan_policy: str, warnings: List[str]) -> None:
    if not rms_cols:
        return

    policy = (nan_policy or "keep").strip().lower()

    if policy == "keep":
        return
    if policy == "zero":
        df[rms_cols] = df[rms_cols].fillna(0)
        return
    if policy == "bfill":
        df[rms_cols] = df[rms_cols].bfill()
        return
    if policy == "ffill":
        df[rms_cols] = df[rms_cols].ffill()
        return
    if policy == "interp":
        df[rms_cols] = df[rms_cols].interpolate(method="linear", limit_direction="both")
        return

    warnings.append(f"⚠️ Unknown nan_policy='{nan_policy}'. Keeping NaNs in RMS columns.")


def _find_label_time(label: str, df_comments: Optional[pd.DataFrame], time_col: str) -> Optional[float]:
    if df_comments is None or df_comments.empty:
        return None
    if "comments" not in df_comments.columns or time_col not in df_comments.columns:
        return None
    hit = df_comments.loc[df_comments["comments"] == label, time_col]
    if hit.empty:
        return None
    v = pd.to_numeric(hit.iloc[0], errors="coerce")
    if pd.isna(v):
        return None
    return float(v)


def _find_any_label_time(
    label: str,
    df_qif_comments: Optional[pd.DataFrame],
    nma_frames: List[pd.DataFrame],
    time_col: str,
) -> Optional[float]:
    t = _find_label_time(label, df_qif_comments, time_col)
    if t is not None:
        return t
    for d in nma_frames:
        t = _find_label_time(label, d, time_col)
        if t is not None:
            return t
    return None


def _slice_time_window(df: pd.DataFrame, t0: float, t1: float, time_col: str) -> pd.DataFrame:
    if df is None or df.empty or time_col not in df.columns:
        return df.copy() if df is not None else pd.DataFrame()
    tt = _safe_numeric_series(df[time_col])
    m = (tt >= t0) & (tt <= t1)
    return df.loc[m].copy()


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


# -----------------------------------------------------------------------------
# PLOTTING
# -----------------------------------------------------------------------------

def _plot_emg_and_rms(
    df: pd.DataFrame,
    time_col: str,
    emg_channels: Tuple[str, ...],
    title: str,
    show: bool,
    save: bool,
    out_path: Optional[str],
    plot_stimulator: bool,
    stim_col: str,
    dpi: int,
) -> Optional[str]:
    if df is None or df.empty or time_col not in df.columns:
        return None

    t = _safe_numeric_series(df[time_col]).to_numpy(dtype=float)

    colors = {
        "Proximal EMG": "tab:blue",
        "Distal EMG": "tab:orange",
        "Bipolar EMG": "tab:green",
    }

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # amplitude
    for ch in emg_channels:
        if ch in df.columns:
            axes[0].plot(t, _safe_numeric_series(df[ch]).to_numpy(dtype=float), color=colors.get(ch, None), alpha=0.6, linewidth=0.8, label=ch)

    if plot_stimulator and stim_col in df.columns:
        stim = _safe_numeric_series(df[stim_col]).to_numpy(dtype=float)
        # light overlay (scaled by max amplitude if possible)
        amp_max = 0.0
        for ch in emg_channels:
            if ch in df.columns:
                v = np.nanmax(np.abs(_safe_numeric_series(df[ch]).to_numpy(dtype=float)))
                amp_max = max(amp_max, float(v) if np.isfinite(v) else 0.0)
        if amp_max > 0:
            axes[0].plot(t, stim * (0.9 * amp_max / max(np.nanmax(stim), 1e-9)), color="firebrick", alpha=0.4, linewidth=0.8, label="Stimulator (scaled)")

    axes[0].set_ylabel("Filtered EMG")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # RMS
    for ch in emg_channels:
        rms_col = f"{ch}_RMS"
        if rms_col in df.columns:
            axes[1].plot(t, _safe_numeric_series(df[rms_col]).to_numpy(dtype=float), color=colors.get(ch, None), alpha=0.9, linewidth=0.9, label=rms_col)

    axes[1].set_ylabel("EMG RMS")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    saved_path = None
    if save and out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=int(dpi))
        saved_path = out_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


# -----------------------------------------------------------------------------
# MAIN EXECUTOR
# -----------------------------------------------------------------------------

def prepare_emg_rms_dataframe(
    df_qif: pd.DataFrame,
    df_qif_comments: Optional[pd.DataFrame],
    nma_comments: Optional[Dict[str, pd.DataFrame]],
    results_paths: Optional[Dict[str, str]],
    cfg: EMGRMSPrepConfig,
    participant_code: Optional[str] = None,
    visit: Optional[str] = None,
) -> Dict:
    """
    Compute RMS envelopes and optionally generate overview plots.

    Parameters
    ----------
    df_qif : DataFrame
        Full QIF dataframe containing filtered EMG channels (amplitude stream).
    df_qif_comments : DataFrame or None
        QIF comments dataframe (time_s, comments).
    nma_comments : dict[str, DataFrame] or None
        Dict of separate NMA comment dfs (Study 1), e.g. {"NMA_1": df, "NMA_2": df, ...}
        Used to locate labels like NMA_1_start, NMA_1_end, NMA_1_MVDC_start, ...
    results_paths : dict or None
        Output paths dict from loader; used for saving figures if cfg.save_figs True.
    cfg : EMGRMSPrepConfig
        RMS prep configuration.
    participant_code, visit : optional strings
        Used only for file naming in saved plots.

    Returns
    -------
    dict with keys:
      - df_emg_amp_rms: DataFrame (trimmed window if trim labels provided) with RMS columns appended
      - fig_paths: list[str] saved figure paths (if any)
      - warnings: list[str]
      - rms_cols: list[str] RMS columns that were created
    """
    warnings: List[str] = []
    fig_paths: List[str] = []

    if df_qif is None or df_qif.empty:
        return {"df_emg_amp_rms": pd.DataFrame(), "fig_paths": [], "warnings": ["⚠️ df_qif is empty"], "rms_cols": []}

    if cfg.time_col not in df_qif.columns:
        return {"df_emg_amp_rms": pd.DataFrame(), "fig_paths": [], "warnings": [f"⚠️ df_qif missing time column '{cfg.time_col}'"], "rms_cols": []}

    # Collect NMA comment frames
    nma_frames: List[pd.DataFrame] = []
    if isinstance(nma_comments, dict):
        for _, d in nma_comments.items():
            if isinstance(d, pd.DataFrame) and not d.empty:
                nma_frames.append(d)

    # Trim window if requested
    df = df_qif.copy()

    if cfg.trim_start_label:
        t0 = _find_any_label_time(cfg.trim_start_label, df_qif_comments, nma_frames, cfg.time_col)
        if t0 is None:
            warnings.append(f"⚠️ trim_start_label '{cfg.trim_start_label}' not found; using full window start.")
        else:
            df = _slice_time_window(df, float(t0), float(_safe_numeric_series(df[cfg.time_col]).max()), cfg.time_col)

    if cfg.trim_end_label:
        t1 = _find_any_label_time(cfg.trim_end_label, df_qif_comments, nma_frames, cfg.time_col)
        if t1 is None:
            warnings.append(f"⚠️ trim_end_label '{cfg.trim_end_label}' not found; using full window end.")
        else:
            df = _slice_time_window(df, float(_safe_numeric_series(df[cfg.time_col]).min()), float(t1), cfg.time_col)

    # Compute RMS cols
    rms_cols: List[str] = []
    for ch in cfg.emg_channels:
        if ch not in df.columns:
            warnings.append(f"⚠️ EMG channel '{ch}' not in df_qif; skipping RMS for this channel.")
            continue
        out_col = f"{ch}_RMS"
        df[out_col] = compute_rms_series(df[ch], int(cfg.rms_window_samples))
        rms_cols.append(out_col)

    # Handle NaNs in RMS columns
    _nan_handle_rms(df, rms_cols, cfg.nan_policy, warnings)

    # Output dir for figs
    out_dir = _resolve_out_dir(results_paths) if cfg.save_figs else None

    # Tag for filenames
    id_tag = "_".join([p for p in (participant_code, visit) if p])

    # Full overview plot
    if cfg.make_overview_plot:
        fname = f"{cfg.fig_prefix}_QIF"
        if id_tag:
            fname += f"_{id_tag}"
        out_path = os.path.join(out_dir, f"{fname}.png") if (cfg.save_figs and out_dir) else None
        saved = _plot_emg_and_rms(
            df,
            time_col=cfg.time_col,
            emg_channels=cfg.emg_channels,
            title=f"EMG amplitude + RMS — QIF window", # ({id_tag})".strip(),
            show=cfg.show_overview_plot,
            save=cfg.save_figs,
            out_path=out_path,
            plot_stimulator=cfg.plot_stimulator,
            stim_col=cfg.stim_col,
            dpi=cfg.dpi,
        )
        if saved:
            fig_paths.append(saved)

    # Per-NMA plots (full NMA windows)
    if cfg.make_nma_overview:
        for i in range(1, int(cfg.max_nma_index) + 1):
            start_lab = f"NMA_{i}_start"
            end_lab = f"NMA_{i}_end"
            start_s = _find_any_label_time(start_lab, df_qif_comments, nma_frames, cfg.time_col)
            end_s = _find_any_label_time(end_lab, df_qif_comments, nma_frames, cfg.time_col)
            if start_s is None or end_s is None or not np.isfinite(start_s) or not np.isfinite(end_s) or start_s >= end_s:
                continue

            df_nma = _slice_time_window(df, float(start_s), float(end_s), cfg.time_col)

            fname = f"{cfg.fig_prefix}_NMA_{i}"
            if id_tag:
                fname += f"_{id_tag}"
            out_path = os.path.join(out_dir, f"{fname}.png") if (cfg.save_figs and out_dir) else None
            saved = _plot_emg_and_rms(
                df_nma,
                time_col=cfg.time_col,
                emg_channels=cfg.emg_channels,
                title=f"EMG amplitude + RMS — NMA_{i}",  # ({id_tag})".strip(),
                show=cfg.show_nma_overview,
                save=cfg.save_figs,
                out_path=out_path,
                plot_stimulator=cfg.plot_stimulator,
                stim_col=cfg.stim_col,
                dpi=cfg.dpi,
            )
            if saved:
                fig_paths.append(saved)

    # Per-NMA MVDC plots
    if cfg.make_nma_mvdc_overview:
        for i in range(1, int(cfg.max_nma_index) + 1):
            start_lab = f"NMA_{i}_MVDC_start"
            end_lab = f"NMA_{i}_MVDC_end"
            start_s = _find_any_label_time(start_lab, df_qif_comments, nma_frames, cfg.time_col)
            end_s = _find_any_label_time(end_lab, df_qif_comments, nma_frames, cfg.time_col)
            if start_s is None or end_s is None or not np.isfinite(start_s) or not np.isfinite(end_s) or start_s >= end_s:
                continue

            df_mvdc = _slice_time_window(df, float(start_s), float(end_s), cfg.time_col)

            fname = f"{cfg.fig_prefix}_NMA_{i}_MVDC"
            if id_tag:
                fname += f"_{id_tag}"
            out_path = os.path.join(out_dir, f"{fname}.png") if (cfg.save_figs and out_dir) else None
            saved = _plot_emg_and_rms(
                df_mvdc,
                time_col=cfg.time_col,
                emg_channels=cfg.emg_channels,
                title=f"EMG amplitude + RMS — NMA_{i} MVDC", # ({id_tag})".strip(),
                show=cfg.show_nma_mvdc_overview,
                save=cfg.save_figs,
                out_path=out_path,
                plot_stimulator=cfg.plot_stimulator,
                stim_col=cfg.stim_col,
                dpi=cfg.dpi,
            )
            if saved:
                fig_paths.append(saved)

    return {
        "df_emg_amp_rms": df,
        "fig_paths": fig_paths,
        "warnings": warnings,
        "rms_cols": rms_cols,
    }


def quick_emg_rms_prep_summary(pkg: Dict) -> None:
    print("\n" + "=" * 80)
    print("EMG RMS PREP SUMMARY")
    print("=" * 80)
    df = pkg.get("df_emg_amp_rms", None)
    if isinstance(df, pd.DataFrame) and not df.empty:
        print(f"Shape: {df.shape}")
        rms_cols = pkg.get("rms_cols", [])
        print(f"RMS cols ({len(rms_cols)}): {rms_cols}")
        # NaNs
        if rms_cols:
            nan_counts = df[rms_cols].isna().sum()
            print("NaN counts (RMS columns; NaNs are expected at start unless nan_policy fills them):")
            print(nan_counts.to_string())
    else:
        print("⚠️ df_emg_amp_rms missing or empty.")

    warnings = pkg.get("warnings", [])
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  {w}")

    fig_paths = pkg.get("fig_paths", [])
    if fig_paths:
        print("\nSaved figures:")
        for p in fig_paths:
            print(f"  {p}")
