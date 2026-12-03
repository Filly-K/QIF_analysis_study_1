
"""
MOSTLY_QIF_EMG_PREP.py

Prep utilities for Study 1 EMG analyses.

Designed to sit on top of MOSTLY_QIF_LOADER outputs:
- df_qif: main trace (time_s, Torque, Stimulator, EMG channels, etc.)
- df_qif_comments: QIF_sets_*_comments.csv (set markers etc.)
- nma_comments: dict of NMA_*_comments dataframes (optional; NMA_1_start/end, MVIC/MVDC markers etc.)
- results_paths: dict of output folders

Core outputs:
- df_emg: working dataframe containing time_s, time_minutes, and chosen EMG channels (+ optional torque/stim)
- prep_meta: dict describing fs, scaling, chosen window, and any warnings
- raw EMG overview plot saved + optionally displayed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union, Iterable

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------------------

DEFAULT_EMG_CHANNELS = ("Proximal EMG", "Distal EMG", "Bipolar EMG")
DEFAULT_STIM_COL = "Stimulator"
DEFAULT_TORQUE_COL = "Torque (Nm)"
DEFAULT_TIME_COL = "time_s"
DEFAULT_COMMENTS_COL = "comments"

# Fixed color scheme for consistency across plots
EMG_COLOR_MAP = {
    "Proximal EMG": "tab:blue",
    "Distal EMG": "tab:orange",
    "Bipolar EMG": "tab:green",
}


@dataclass
class EMGPrepConfig:
    fs_hz: float = 2000.0

    # Which columns to include (if present)
    emg_channels: Tuple[str, ...] = DEFAULT_EMG_CHANNELS
    stim_col: str = DEFAULT_STIM_COL
    torque_col: str = DEFAULT_TORQUE_COL
    time_col: str = DEFAULT_TIME_COL

    # Convert EMG to mV
    # - "auto": apply heuristic
    # - "V": multiply by 1000
    # - "mV": leave as-is
    emg_units: str = "V"

    # Optional trimming based on label markers found in comments
    # NOTE: for Study 1, NMA markers like "NMA_1_start" are usually in NMA_*_comments,
    # not in df_qif_comments.
    trim_start_label: Optional[str] = None
    trim_end_label: Optional[str] = None

    # If multiple occurrences of a label exist, choose:
    # - "first": minimum time_s
    # - "last": maximum time_s
    label_pick: str = "first"

    # Visualisation
    make_overview_plot: bool = True
    show_overview_plot: bool = True
    overview_plot_title: Optional[str] = None

    # Plot downsampling for speed (set None to disable)
    plot_max_points: int = 250_000

    # Save
    save_overview_plot: bool = True
    overview_plot_filename: str = "EMG_raw_overview.png"

    # Multi-panel plot (recommended). If False, overlays channels on one axis.
    overview_multipanel: bool = True

    # Optional NMA segment visualisation (quick sanity checks)
    make_nma_overview: bool = False
    nma_overview_filename: str = "EMG_NMA_segments_overview.png"
    show_nma_overview: bool = True


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

def _safe_get_output_dir(results_paths: Optional[Dict[str, str]] = None,
                         fallback_dir: Optional[str] = None) -> str:
    """
    Decide where to save EMG outputs.
    Priority:
      1) results_paths['results_emg'] if present
      2) results_paths['results_fatigue'] if present (common in Study 1)
      3) results_paths['results_main'] if present
      4) fallback_dir if provided
      5) current working directory
    """
    if isinstance(results_paths, dict):
        for k in ("results_emg", "results_fatigue", "results_main"):
            if k in results_paths and isinstance(results_paths[k], str) and results_paths[k]:
                os.makedirs(results_paths[k], exist_ok=True)
                return results_paths[k]
    if fallback_dir:
        os.makedirs(fallback_dir, exist_ok=True)
        return fallback_dir
    return os.getcwd()


def _iter_comment_frames(df_qif_comments: Optional[pd.DataFrame],
                         nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]]) -> List[Tuple[str, pd.DataFrame]]:
    """
    Build a list of (name, dataframe) comment frames to search for labels.
    """
    frames: List[Tuple[str, pd.DataFrame]] = []
    if isinstance(df_qif_comments, pd.DataFrame) and not df_qif_comments.empty:
        frames.append(("qif_comments", df_qif_comments))

    if nma_comments is None:
        return frames

    if isinstance(nma_comments, dict):
        for k, df in nma_comments.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                frames.append((str(k), df))
    else:
        # Iterable of dfs
        for i, df in enumerate(nma_comments):
            if isinstance(df, pd.DataFrame) and not df.empty:
                frames.append((f"comments_{i}", df))

    return frames


def _detect_comments_col(df_comments: pd.DataFrame) -> Optional[str]:
    """
    Try common variants for the comment text column.
    """
    if df_comments is None or df_comments.empty:
        return None
    candidates = ["comments", "comment", "Comment", "Comments", "text", "Text", "label", "Label"]
    for c in candidates:
        if c in df_comments.columns:
            return c
    # fallback: first object dtype column
    obj_cols = [c for c in df_comments.columns if df_comments[c].dtype == object]
    return obj_cols[0] if obj_cols else None


def _pick_label_time(df_comments: pd.DataFrame,
                     label: str,
                     time_col: str,
                     pick: str = "first") -> Optional[float]:
    """
    Find a label time within a single comments dataframe.
    """
    if df_comments is None or df_comments.empty:
        return None
    if time_col not in df_comments.columns:
        return None

    ccol = _detect_comments_col(df_comments)
    if ccol is None:
        return None

    mask = df_comments[ccol].astype(str) == str(label)
    if not mask.any():
        return None

    times = pd.to_numeric(df_comments.loc[mask, time_col], errors="coerce").dropna()
    if times.empty:
        return None

    return float(times.max()) if pick == "last" else float(times.min())


def find_label_time_across_comments(
    label: str,
    time_col: str,
    df_qif_comments: Optional[pd.DataFrame] = None,
    nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
    pick: str = "first",
) -> Tuple[Optional[float], Optional[str]]:
    """
    Search label across qif comments and NMA comments. Returns (time_s, source_name).
    """
    for name, dfc in _iter_comment_frames(df_qif_comments, nma_comments):
        t = _pick_label_time(dfc, label, time_col=time_col, pick=pick)
        if t is not None:
            return t, name
    return None, None


def _infer_emg_units_scale(series: pd.Series) -> str:
    """
    Heuristic inference:
      If typical magnitude is < ~0.05, assume Volts.
      Else assume already mV (or other larger unit).

    Returns: "V" or "mV"
    """
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return "mV"
    mag = float(np.nanpercentile(np.abs(x.values), 95))
    return "V" if mag < 0.05 else "mV"


def _downsample_indices(n: int, max_points: Optional[int]) -> np.ndarray:
    if max_points is None or n <= max_points:
        return np.arange(n)
    step = int(np.ceil(n / max_points))
    return np.arange(0, n, step, dtype=int)


# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------

def prepare_emg_dataframe(
    df_qif: pd.DataFrame,
    df_qif_comments: Optional[pd.DataFrame] = None,
    nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
    results_paths: Optional[Dict[str, str]] = None,
    cfg: Optional[EMGPrepConfig] = None,
    participant_code: Optional[str] = None,
    visit: Optional[str] = None,
    fallback_output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Prepare an EMG analysis dataframe from the Study 1 main trace.

    Parameters
    ----------
    df_qif : pd.DataFrame
        Main QIF trace from loader (must contain time_s or be index-based).
    df_qif_comments : pd.DataFrame, optional
        QIF set comments (usually set markers etc.).
    nma_comments : dict or list of pd.DataFrame, optional
        NMA comments (typically contains labels like NMA_1_start, MVIC/MVDC markers).
        You can pass pkg['nma_comments'].
    results_paths : dict, optional
        Output directory mapping from loader.
    cfg : EMGPrepConfig, optional
        Configuration.
    participant_code, visit : str, optional
        Used for plot titles / metadata.
    fallback_output_dir : str, optional
        Used if results_paths doesn't contain a suitable folder.

    Returns
    -------
    dict with keys:
      - df_emg: prepared dataframe
      - prep_meta: metadata dict
      - fig_path: saved overview plot path (or None)
      - nma_fig_path: saved NMA overview figure (or None)
    """
    if cfg is None:
        cfg = EMGPrepConfig()

    prep_meta: Dict[str, Any] = {
        "fs_hz": cfg.fs_hz,
        "participant_code": participant_code,
        "visit": visit,
        "warnings": [],
    }

    if df_qif is None or df_qif.empty:
        raise ValueError("df_qif is empty or None.")

    df = df_qif.copy()

    # Ensure time_s exists
    if cfg.time_col not in df.columns:
        prep_meta["warnings"].append(
            f"Missing '{cfg.time_col}' column; constructing time_s from index and fs={cfg.fs_hz}."
        )
        df[cfg.time_col] = np.arange(len(df), dtype=float) / float(cfg.fs_hz)

    # Coerce time to numeric
    df[cfg.time_col] = pd.to_numeric(df[cfg.time_col], errors="coerce")
    if df[cfg.time_col].isna().all():
        raise ValueError(f"'{cfg.time_col}' could not be parsed to numeric values.")

    # Optional trimming using labels across both qif_comments and nma_comments
    t0 = float(df[cfg.time_col].min())
    t1 = float(df[cfg.time_col].max())
    used_trim = {"start_label": cfg.trim_start_label, "end_label": cfg.trim_end_label, "t_start": t0, "t_end": t1}

    if cfg.trim_start_label:
        t_start, src = find_label_time_across_comments(
            label=cfg.trim_start_label,
            time_col=cfg.time_col,
            df_qif_comments=df_qif_comments,
            nma_comments=nma_comments,
            pick=cfg.label_pick,
        )
        if t_start is not None:
            t0 = t_start
            used_trim["start_source"] = src
        else:
            prep_meta["warnings"].append(
                f"trim_start_label '{cfg.trim_start_label}' not found in qif_comments or nma_comments; using full window start."
            )
    if cfg.trim_end_label:
        t_end, src = find_label_time_across_comments(
            label=cfg.trim_end_label,
            time_col=cfg.time_col,
            df_qif_comments=df_qif_comments,
            nma_comments=nma_comments,
            pick=cfg.label_pick,
        )
        if t_end is not None:
            t1 = t_end
            used_trim["end_source"] = src
        else:
            prep_meta["warnings"].append(
                f"trim_end_label '{cfg.trim_end_label}' not found in qif_comments or nma_comments; using full window end."
            )

    if t0 >= t1:
        prep_meta["warnings"].append("Computed trim window invalid (t_start >= t_end); using full window.")
        t0 = float(df[cfg.time_col].min())
        t1 = float(df[cfg.time_col].max())

    used_trim["t_start"] = t0
    used_trim["t_end"] = t1
    prep_meta["trim_window"] = used_trim

    df = df[(df[cfg.time_col] >= t0) & (df[cfg.time_col] <= t1)].reset_index(drop=True)

    # Add time_minutes (zero-based within trimmed window)
    df["time_minutes"] = (df[cfg.time_col] - float(df[cfg.time_col].iloc[0])) / 60.0

    # Decide which columns to keep
    keep_cols: List[str] = [cfg.time_col, "time_minutes"]
    present_emg = [c for c in cfg.emg_channels if c in df.columns]
    if not present_emg:
        raise ValueError(f"None of requested EMG channels are present. Requested: {cfg.emg_channels}.")
    keep_cols += present_emg

    if cfg.stim_col in df.columns:
        keep_cols.append(cfg.stim_col)
    if cfg.torque_col in df.columns:
        keep_cols.append(cfg.torque_col)

    df_emg = df[keep_cols].copy()

    # Convert EMG channels to numeric
    for ch in present_emg:
        df_emg[ch] = pd.to_numeric(df_emg[ch], errors="coerce")

    # Units scaling
    applied_units = {}
    for ch in present_emg:
        scale_mode = cfg.emg_units.lower().strip()
        inferred = _infer_emg_units_scale(df_emg[ch]) if scale_mode == "auto" else None

        if scale_mode == "v" or inferred == "V":
            df_emg[ch] = df_emg[ch] * 1000.0
            applied_units[ch] = "mV (scaled from V)"
        else:
            applied_units[ch] = "mV (assumed)" if scale_mode in ("mv", "auto") else "unknown"

    prep_meta["emg_units"] = cfg.emg_units
    prep_meta["emg_units_applied"] = applied_units
    prep_meta["emg_channels_used"] = present_emg
    prep_meta["time_col"] = cfg.time_col

    # Output dir
    out_dir = _safe_get_output_dir(results_paths, fallback_output_dir)

    # Overview plot
    fig_path = None
    if cfg.make_overview_plot:
        fig_path = visualize_emg_overview(
            df_emg=df_emg,
            cfg=cfg,
            participant_code=participant_code,
            visit=visit,
            output_dir=out_dir,
        )

    # Optional NMA segments overview plot
    nma_fig_path = None
    if cfg.make_nma_overview and nma_comments is not None:
        nma_fig_path = visualize_nma_emg_segments_overview(
            df_qif=df_qif,
            nma_comments=nma_comments,
            cfg=cfg,
            participant_code=participant_code,
            visit=visit,
            output_dir=out_dir,
        )

    return {"df_emg": df_emg, "prep_meta": prep_meta, "fig_path": fig_path, "nma_fig_path": nma_fig_path}


def visualize_emg_overview(
    df_emg: pd.DataFrame,
    cfg: EMGPrepConfig,
    participant_code: Optional[str] = None,
    visit: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Plot unfiltered (raw) EMG channels across the full prepared window.

    Default is a multi-panel plot (one axis per channel) to keep traces readable.
    Uses fixed channel colors for consistency.
    """
    if df_emg is None or df_emg.empty:
        return None

    time_col = cfg.time_col
    chans = [c for c in cfg.emg_channels if c in df_emg.columns]
    if not chans:
        return None

    t = df_emg[time_col].to_numpy(dtype=float)
    idx = _downsample_indices(len(df_emg), cfg.plot_max_points)

    title = cfg.overview_plot_title
    if title is None:
        who = f"{visit} {participant_code}".strip() if (visit or participant_code) else "EMG"
        title = f"{who} — Raw EMG overview"

    fig_path = None

    if cfg.overview_multipanel:
        fig, axes = plt.subplots(len(chans), 1, figsize=(14, 2.6 * len(chans)), sharex=True)
        if len(chans) == 1:
            axes = [axes]

        for ax, ch in zip(axes, chans):
            color = EMG_COLOR_MAP.get(ch, None)
            ax.plot(t[idx], df_emg[ch].to_numpy(dtype=float)[idx], linewidth=0.7, color=color, label=ch)
            ax.set_ylabel("mV")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right", frameon=True)

        axes[0].set_title(title)
        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()

        if cfg.save_overview_plot:
            if output_dir is None:
                output_dir = os.getcwd()
            os.makedirs(output_dir, exist_ok=True)
            fig_path = os.path.join(output_dir, cfg.overview_plot_filename)
            plt.savefig(fig_path, dpi=200)

        if cfg.show_overview_plot:
            plt.show()
        else:
            plt.close(fig)

    else:
        plt.figure(figsize=(14, 6))
        for ch in chans:
            color = EMG_COLOR_MAP.get(ch, None)
            plt.plot(t[idx], df_emg[ch].to_numpy(dtype=float)[idx], linewidth=0.6, color=color, label=ch)
        plt.xlabel("Time (s)")
        plt.ylabel("EMG (mV)")
        plt.title(title)
        plt.grid(True, alpha=0.25)
        plt.legend(loc="upper right", frameon=True)
        plt.tight_layout()

        if cfg.save_overview_plot:
            if output_dir is None:
                output_dir = os.getcwd()
            os.makedirs(output_dir, exist_ok=True)
            fig_path = os.path.join(output_dir, cfg.overview_plot_filename)
            plt.savefig(fig_path, dpi=200)

        if cfg.show_overview_plot:
            plt.show()
        else:
            plt.close()

    return fig_path


def visualize_nma_emg_segments_overview(
    df_qif: pd.DataFrame,
    nma_comments: Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]],
    cfg: EMGPrepConfig,
    participant_code: Optional[str] = None,
    visit: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Quick visual overview for NMA segments (Study 1), similar in spirit to torque visualisation.

    Creates one figure with up to 3 rows (NMA_1/2/3), plotting:
      - Bipolar EMG (raw) (and optionally torque/stim if present)
    This is meant as a sanity check that:
      - NMA segment markers align with signal
      - EMG units/scaling look plausible
      - stim pulses are present where expected

    Notes
    -----
    This function assumes df_qif contains the EMG channels and uses NMA_i_start / NMA_i_end labels
    from the corresponding NMA comments frames.

    If an NMA frame is missing labels, that row is skipped.
    """
    if df_qif is None or df_qif.empty:
        return None

    time_col = cfg.time_col
    if time_col not in df_qif.columns:
        return None

    # Determine NMA comment frames in consistent order
    frames = []
    if isinstance(nma_comments, dict):
        # prefer keys like "NMA_1", "NMA_2", "NMA_3" if present
        for key in ("NMA_1", "NMA_2", "NMA_3"):
            if key in nma_comments and isinstance(nma_comments[key], pd.DataFrame):
                frames.append((key, nma_comments[key]))
        # add remaining
        for k, dfc in nma_comments.items():
            if k in ("NMA_1", "NMA_2", "NMA_3"):
                continue
            if isinstance(dfc, pd.DataFrame) and not dfc.empty:
                frames.append((str(k), dfc))
    else:
        for i, dfc in enumerate(nma_comments):
            if isinstance(dfc, pd.DataFrame) and not dfc.empty:
                frames.append((f"NMA_{i+1}", dfc))

    # Only keep first 3 for overview
    frames = frames[:3]
    if not frames:
        return None

    # Select which EMG channels to plot (bolstered view)
    chans = [c for c in cfg.emg_channels if c in df_qif.columns]
    if not chans:
        return None

    who = f"{visit} {participant_code}".strip() if (visit or participant_code) else "EMG"
    title = f"{who} — NMA segments overview (Proximal/Distal/Bipolar)"

    # Create a grid: rows = NMA segments, cols = EMG channels (no overlay)
    n_rows = len(frames)
    n_cols = len(chans)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols + 4, 2.8 * n_rows + 2), sharex=False, sharey=False)

    # Normalise axes indexing for edge cases
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = np.array([axes])
    elif n_cols == 1:
        axes = np.array([[ax] for ax in axes])

    plotted_any = False

    for r, (name, dfc) in enumerate(frames):
        # Find start/end labels in that NMA comments frame
        t_start = _pick_label_time(dfc, f"{name}_start", time_col=time_col, pick="first")
        t_end = _pick_label_time(dfc, f"{name}_end", time_col=time_col, pick="last")

        # Some datasets may label just "NMA_1_start" etc even if dict key is different
        if t_start is None and name == "NMA_1":
            t_start = _pick_label_time(dfc, "NMA_1_start", time_col=time_col, pick="first")
        if t_end is None and name == "NMA_1":
            t_end = _pick_label_time(dfc, "NMA_1_end", time_col=time_col, pick="last")

        # Handle missing segment markers: annotate row and continue
        if t_start is None or t_end is None or t_start >= t_end:
            for c in range(n_cols):
                ax = axes[r, c]
                ax.text(0.5, 0.5, f"{name}: start/end labels not found", ha="center", va="center")
                ax.axis("off")
            continue

        seg = df_qif[(df_qif[time_col] >= t_start) & (df_qif[time_col] <= t_end)].copy()
        if seg.empty:
            for c in range(n_cols):
                ax = axes[r, c]
                ax.text(0.5, 0.5, f"{name}: no data in window", ha="center", va="center")
                ax.axis("off")
            continue

        seg[time_col] = pd.to_numeric(seg[time_col], errors="coerce")
        seg = seg.dropna(subset=[time_col])

        t = seg[time_col].to_numpy(dtype=float)
        idx = _downsample_indices(len(seg), cfg.plot_max_points)

        # Precompute stim times for this segment (optional)
        stim_t = None
        if cfg.stim_col in seg.columns:
            stim = pd.to_numeric(seg[cfg.stim_col], errors="coerce").fillna(0.0).to_numpy()
            stim_idx = np.where(stim > 0)[0]
            if stim_idx.size > 0:
                stim_t = t[stim_idx]
                # cap for performance
                stim_t = stim_t[: min(len(stim_t), 200)]

        for c, ch in enumerate(chans):
            ax = axes[r, c]
            y = pd.to_numeric(seg[ch], errors="coerce")

            # scale EMG if needed (same rule as prep)
            if cfg.emg_units.lower().strip() == "v":
                y = y * 1000.0
            elif cfg.emg_units.lower().strip() == "auto":
                inferred = _infer_emg_units_scale(y)
                if inferred == "V":
                    y = y * 1000.0

            ax.plot(
                t[idx],
                y.to_numpy(dtype=float)[idx],
                linewidth=0.7,
                color=EMG_COLOR_MAP.get(ch, None),
            )

            # Add stim markers (lightweight)
            if stim_t is not None and len(stim_t) > 0:
                ymin = float(np.nanpercentile(y.values, 5)) if np.isfinite(np.nanpercentile(y.values, 5)) else np.nanmin(y.values)
                ymax = float(np.nanpercentile(y.values, 95)) if np.isfinite(np.nanpercentile(y.values, 95)) else np.nanmax(y.values)
                ax.vlines(stim_t, ymin=ymin, ymax=ymax, linewidth=0.4, alpha=0.15)

            if r == 0:
                ax.set_title(ch)
            if c == 0:
                ax.set_ylabel(f"{name}\n(mV)")

            else:
                ax.set_ylabel("mV")

            ax.grid(True, alpha=0.25)

            # Only bottom row gets x-label
            if r == n_rows - 1:
                ax.set_xlabel("Time (s)")

        plotted_any = True

    fig.suptitle(title, y=1.02)
    plt.tight_layout()

    fig_path = None
    if output_dir is None:
        output_dir = os.getcwd()
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, cfg.nma_overview_filename)
    plt.savefig(fig_path, dpi=200)

    if cfg.show_nma_overview:
        plt.show()
    else:
        plt.close(fig)

    return fig_path if plotted_any else None


def quick_emg_prep_summary(prep_pkg: Dict[str, Any]) -> None:
    """
    Convenience printout similar vibe to your other modules.
    """
    df_emg = prep_pkg.get("df_emg")
    meta = prep_pkg.get("prep_meta", {})
    fig_path = prep_pkg.get("fig_path")
    nma_fig_path = prep_pkg.get("nma_fig_path")

    print("\n" + "=" * 80)
    print("📦 MOSTLY_QIF_EMG_PREP — SUMMARY")
    print("=" * 80)
    if isinstance(df_emg, pd.DataFrame):
        print(f"df_emg shape: {df_emg.shape}")
        print(f"Columns: {list(df_emg.columns)}")
        if DEFAULT_TIME_COL in df_emg.columns:
            print(f"Time range: {df_emg[DEFAULT_TIME_COL].min():.2f} – {df_emg[DEFAULT_TIME_COL].max():.2f} s")
        print("EMG channels used:", meta.get("emg_channels_used"))
    else:
        print("df_emg: None")

    tw = meta.get("trim_window", None)
    if tw:
        start_src = tw.get("start_source", None)
        end_src = tw.get("end_source", None)
        src_txt = []
        if start_src:
            src_txt.append(f"start from {start_src}")
        if end_src:
            src_txt.append(f"end from {end_src}")
        src_txt = ("; " + ", ".join(src_txt)) if src_txt else ""
        print(f"Trim window: {tw.get('t_start'):.3f}s → {tw.get('t_end'):.3f}s  "
              f"(labels: {tw.get('start_label')} → {tw.get('end_label')}){src_txt}")

    print("Units:", meta.get("emg_units_applied"))
    if meta.get("warnings"):
        print("\nWarnings:")
        for w in meta["warnings"]:
            print("  ⚠️", w)

    if fig_path:
        print(f"\nSaved EMG overview plot: {fig_path}")
    if nma_fig_path:
        print(f"Saved NMA segments overview plot: {nma_fig_path}")
    print("=" * 80 + "\n")
