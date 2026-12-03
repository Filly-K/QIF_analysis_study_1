"""
MOSTLY_QIF_NIRS_CALIBRATION.py
==============================

Ischaemic calibration utilities for NIRS/FYER data.

Supports:
- Study 1: calibration performed at START of recording
- Study 2: calibration performed at END of recording
- Works on either time_s or time_I (auto-detect)
- Returns calibrated DF + min/max summary used for normalization
- Includes plotting helper for stacked traces

Author: Filip & AI
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Core calibration
# ---------------------------------------------------------------------
def ischaemic_calibration(
    df: pd.DataFrame,
    calibration_time: float = 600,
    calibration_position: str = "start",
    columns: list[str] | None = None,
    time_column: str | None = None,
    clip: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ischaemic calibration (0–100%) using min/max observed within a calibration window.

    Parameters
    ----------
    df : pd.DataFrame
        NIRS dataframe containing time + signals.
    calibration_time : float, default 600
        Window duration (seconds). If position='start', uses [t0, t0+calibration_time].
        If position='end', uses [t_end-calibration_time, t_end].
    calibration_position : {"start","end"}, default "start"
        Whether the ischaemic calibration was performed at the start (Study 1)
        or at the end (Study 2).
    columns : list[str], optional
        Signals to calibrate. Default: ['SmO2','O2Hb','HHb','THb'] (if present).
    time_column : str, optional
        Force time column. If None, auto-detects (prefers time_I then time_s).
    clip : bool, default False
        If True, clips calibrated values to [0, 100].
        If False, allows excursions outside 0–100 (your usual preference).

    Returns
    -------
    df_calibrated : pd.DataFrame
        Copy of df with selected columns scaled to 0–100.
    df_minmax : pd.DataFrame
        Summary table with min/max used for each calibrated column.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("ischaemic_calibration: df must be a non-empty pandas DataFrame.")

    df_in = df.copy()

    # Default signals (only keep those present)
    if columns is None:
        columns = ["SmO2", "O2Hb", "HHb", "THb"]

    columns = [c for c in columns if c in df_in.columns]
    if not columns:
        raise ValueError(
            "ischaemic_calibration: none of the requested calibration columns exist in df.\n"
            f"Requested: {columns}\n"
            f"Available: {df_in.columns.tolist()}"
        )

    # Time column selection
    if time_column is None:
        if "time_I" in df_in.columns:
            time_column = "time_I"
        elif "time_s" in df_in.columns:
            time_column = "time_s"
        else:
            # fallback: first column starting with 'time'
            candidates = [c for c in df_in.columns if str(c).lower().startswith("time")]
            if not candidates:
                raise ValueError("ischaemic_calibration: no time column found (expected time_I or time_s).")
            time_column = candidates[0]

    if time_column not in df_in.columns:
        raise ValueError(f"ischaemic_calibration: time_column='{time_column}' not found in df.")

    # Ensure numeric time
    df_in[time_column] = pd.to_numeric(df_in[time_column], errors="coerce")
    df_in = df_in.dropna(subset=[time_column]).sort_values(time_column).reset_index(drop=True)

    t0 = float(df_in[time_column].min())
    t1 = float(df_in[time_column].max())

    calibration_position = str(calibration_position).lower().strip()
    if calibration_position not in {"start", "end"}:
        raise ValueError("calibration_position must be 'start' or 'end'.")

    if calibration_position == "start":
        w0, w1 = t0, t0 + float(calibration_time)
    else:
        w0, w1 = t1 - float(calibration_time), t1

    calib = df_in[(df_in[time_column] >= w0) & (df_in[time_column] <= w1)].copy()

    # If your recording starts at 0 and you ask for "start" it's fine.
    # If it doesn't have enough data in window, warn via NaNs in summary.
    rows = []
    df_out = df_in.copy()

    for c in columns:
        col_series = pd.to_numeric(calib[c], errors="coerce")
        mn = float(np.nanmin(col_series.values)) if np.isfinite(np.nanmin(col_series.values)) else np.nan
        mx = float(np.nanmax(col_series.values)) if np.isfinite(np.nanmax(col_series.values)) else np.nan

        rows.append(
            {
                "signal": c,
                "time_col": time_column,
                "position": calibration_position,
                "window_start_s": w0,
                "window_end_s": w1,
                "min_used": mn,
                "max_used": mx,
            }
        )

        if not np.isfinite(mn) or not np.isfinite(mx) or mx == mn:
            # cannot calibrate this signal; fill NaNs to avoid silent wrong output
            df_out[c] = np.nan
            continue

        df_out[c] = ((pd.to_numeric(df_out[c], errors="coerce") - mn) / (mx - mn)) * 100.0
        if clip:
            df_out[c] = df_out[c].clip(0, 100)

    df_minmax = pd.DataFrame(rows)

    return df_out, df_minmax


def combine_and_save_minmax(
    minmax_prepared: pd.DataFrame | None = None,
    minmax_hampel: pd.DataFrame | None = None,
    minmax_smoothed: pd.DataFrame | None = None,
    results_nirs: str | None = None,
    filename: str = "QIF_NIRS_ischaemic_minmax_summary.csv",
) -> tuple[pd.DataFrame, str | None]:
    """
    Combine per-signal min/max tables from RAW, HAMPEL, UNIFORM and
    (optionally) save to disk.

    Adds:
      - 'source'   : {'raw','hampel','uniform'}
      - 'amplitude': max_used - min_used

    Returns
    -------
    df_all : pd.DataFrame
        Combined summary across all sources.
    save_path : str or None
        Path to saved CSV (if results_nirs provided), else None.
    """
    frames = []

    for src_name, df_mm in (
        ("raw", minmax_prepared),
        ("hampel", minmax_hampel),
        ("uniform", minmax_smoothed),
    ):
        if df_mm is None or df_mm.empty:
            continue

        tmp = df_mm.copy()

        # sanity check
        for col in ["min_used", "max_used"]:
            if col not in tmp.columns:
                raise ValueError(
                    f"combine_and_save_minmax: expected column '{col}' "
                    f"not found in minmax table for source='{src_name}'. "
                    f"Columns: {tmp.columns.tolist()}"
                )

        tmp["source"] = src_name
        tmp["amplitude"] = tmp["max_used"] - tmp["min_used"]
        frames.append(tmp)

    if not frames:
        return pd.DataFrame(), None

    df_all = pd.concat(frames, ignore_index=True)

    save_path = None
    if results_nirs:
        os.makedirs(results_nirs, exist_ok=True)
        save_path = os.path.join(results_nirs, filename)
        df_all.to_csv(save_path, index=False)
        print(f"  ✓ Saved NIRS ischaemic min/max summary: {save_path}")

    return df_all, save_path


# ---------------------------------------------------------------------
# Plotting helper (stacked)
# ---------------------------------------------------------------------
def plot_ischaemic_calibration(
    df_calibrated: pd.DataFrame,
    df_minmax: pd.DataFrame | None = None,
    columns: list[str] | None = None,
    time_column: str | None = None,
    title: str = "Ischaemic calibration (0–100%)",
    results_path: str | None = None,
    filename: str | None = None,
    show_plot: bool = True,
    series_key: str | None = None,   # NEW: raw | hampel | uniform
) -> str | None:
    """
    Make stacked plots for calibrated signals. Optionally saves to disk.

    Color convention:
    - raw     → sienna
    - hampel  → blue
    - uniform → green

    Returns saved path if saved, else None.
    """
    if df_calibrated is None or df_calibrated.empty:
        raise ValueError("plot_ischaemic_calibration: df_calibrated is empty.")

    dfp = df_calibrated.copy()

    if columns is None:
        columns = ["SmO2", "O2Hb", "HHb", "THb"]
    columns = [c for c in columns if c in dfp.columns]
    if not columns:
        raise ValueError("plot_ischaemic_calibration: no requested columns exist in df_calibrated.")

    # resolve time column
    if time_column is None:
        if "time_I" in dfp.columns:
            time_column = "time_I"
        elif "time_s" in dfp.columns:
            time_column = "time_s"
        else:
            candidates = [c for c in dfp.columns if str(c).lower().startswith("time")]
            if not candidates:
                raise ValueError("plot_ischaemic_calibration: no time column found.")
            time_column = candidates[0]

    # ------------------------------------------------------------------
    # Color scheme (shared across NIRS modules)
    # ------------------------------------------------------------------
    NIRS_SIGNAL_COLORS = {
        "raw": "sienna",
        "hampel": "blue",
        "uniform": "green",
    }

    # infer if not provided (safe fallback)
    if series_key is None:
        title_l = title.lower()
        if "hampel" in title_l:
            series_key = "hampel"
        elif "uniform" in title_l or "smoothed" in title_l:
            series_key = "uniform"
        else:
            series_key = "raw"

    trace_color = NIRS_SIGNAL_COLORS.get(series_key, "black")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig, axs = plt.subplots(
        nrows=len(columns),
        ncols=1,
        figsize=(12, 3.2 * len(columns)),
        sharex=True,
    )

    if len(columns) == 1:
        axs = [axs]

    for ax, c in zip(axs, columns):
        ax.plot(
            dfp[time_column],
            dfp[c],
            marker=",",
            linestyle="-",
            lw=1.4,
            color=trace_color,
            alpha=0.9,
            label=f"{c} ({series_key})",
        )

        ax.set_ylabel("0–100%")
        ax.set_title(f"{c} vs time", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend()

        # Optional: annotate calibration window
        if df_minmax is not None and not df_minmax.empty:
            row = df_minmax[df_minmax["signal"] == c]
            if not row.empty:
                w0 = float(row["window_start_s"].iloc[0])
                w1 = float(row["window_end_s"].iloc[0])
                ax.axvspan(w0, w1, alpha=0.08, color="gray")

    axs[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    saved = None
    if results_path and filename:
        os.makedirs(results_path, exist_ok=True)
        saved = os.path.join(results_path, filename)
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return saved



# ---------------------------------------------------------------------
# Convenience runner for your pipeline (built for nirs_prep dict)
# ---------------------------------------------------------------------
def run_ischaemic_calibration_suite(
    df_fyer_prepared: pd.DataFrame,
    df_fyer_hampel_interpolated: pd.DataFrame | None = None,
    df_fyer_smoothed_interpolated: pd.DataFrame | None = None,
    calibration_time: float = 600,
    calibration_position: str = "start",
    results_nirs: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
    clip: bool = False,
) -> dict:
    """
    Run ischaemic calibration on:
    - raw prepared df (time_s)
    - hampel interpolated df (time_I)
    - smoothed interpolated df (time_I)

    Returns dict of calibrated dfs + minmax tables + saved plot paths.
    """
    out = {"params": {
        "calibration_time": calibration_time,
        "calibration_position": calibration_position,
        "clip": clip
    }}

    # -------------------------------------------------------------
    # 1) Raw prepared
    # -------------------------------------------------------------
    raw_cal, raw_minmax = ischaemic_calibration(
        df_fyer_prepared,
        calibration_time=calibration_time,
        calibration_position=calibration_position,
        time_column="time_s" if "time_s" in df_fyer_prepared.columns else None,
        clip=clip,
    )
    out["df_fyer_prepared_calibrated"] = raw_cal
    out["minmax_prepared"] = raw_minmax

    if save_plots or show_plots:
        p = plot_ischaemic_calibration(
            raw_cal,
            df_minmax=raw_minmax,
            time_column="time_s" if "time_s" in raw_cal.columns else None,
            title=f"Ischaemic calibration (Raw) — {calibration_position.upper()}",
            results_path=results_nirs if save_plots else None,
            filename="NIRS_ischaemic_calibration_RAW.png" if save_plots else None,
            show_plot=show_plots,
        )
        out.setdefault("saved_plots", {})["raw"] = p

    # initialise in case branches don't run
    ham_minmax = None
    sm_minmax = None

    # -------------------------------------------------------------
    # 2) Hampel interpolated
    # -------------------------------------------------------------
    if df_fyer_hampel_interpolated is not None:
        ham_cal, ham_minmax = ischaemic_calibration(
            df_fyer_hampel_interpolated,
            calibration_time=calibration_time,
            calibration_position=calibration_position,
            time_column="time_I" if "time_I" in df_fyer_hampel_interpolated.columns else None,
            clip=clip,
        )
        out["df_fyer_hampel_calibrated"] = ham_cal
        out["minmax_hampel"] = ham_minmax

        if save_plots or show_plots:
            p = plot_ischaemic_calibration(
                ham_cal,
                df_minmax=ham_minmax,
                time_column="time_I" if "time_I" in ham_cal.columns else None,
                title=f"Ischaemic calibration (Hampel filtered) — {calibration_position.upper()}",
                results_path=results_nirs if save_plots else None,
                filename="NIRS_ischaemic_calibration_HAMPEL_interp.png" if save_plots else None,
                show_plot=show_plots,
            )
            out.setdefault("saved_plots", {})["hampel_interp"] = p

    # -------------------------------------------------------------
    # 3) Smoothed interpolated
    # -------------------------------------------------------------
    if df_fyer_smoothed_interpolated is not None:
        sm_cal, sm_minmax = ischaemic_calibration(
            df_fyer_smoothed_interpolated,
            calibration_time=calibration_time,
            calibration_position=calibration_position,
            time_column="time_I" if "time_I" in df_fyer_smoothed_interpolated.columns else None,
            clip=clip,
        )
        out["df_fyer_smoothed_calibrated"] = sm_cal
        out["minmax_smoothed"] = sm_minmax

        if save_plots or show_plots:
            p = plot_ischaemic_calibration(
                sm_cal,
                df_minmax=sm_minmax,
                time_column="time_I" if "time_I" in sm_cal.columns else None,
                title=f"Ischaemic calibration (Uniform filtered) — {calibration_position.upper()}",
                results_path=results_nirs if save_plots else None,
                filename="NIRS_ischaemic_calibration_UNIFORM_interp.png" if save_plots else None,
                show_plot=show_plots,
            )
            out.setdefault("saved_plots", {})["uniform_interp"] = p

    # -------------------------------------------------------------
    # 4) NEW: combined min/max summary with amplitude
    # -------------------------------------------------------------
    df_minmax_all, minmax_csv = combine_and_save_minmax(
        minmax_prepared=raw_minmax,
        minmax_hampel=ham_minmax,
        minmax_smoothed=sm_minmax,
        results_nirs=results_nirs,
        filename="QIF_NIRS_ischaemic_minmax_summary.csv",
    )

    out["minmax_all"] = df_minmax_all
    out["minmax_all_csv"] = minmax_csv

    return out


# ---------------------------------------------------------------------
# Main guard (optional quick test)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("This module is intended to be imported and run from your master notebook.")

