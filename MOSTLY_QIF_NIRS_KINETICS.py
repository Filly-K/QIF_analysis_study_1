"""
MOSTLY_QIF_NIRS_KINETICS.py
===========================

Mono-exponential kinetics for NIRS signals across QIF sets.

This version:

- Works on any SINGLE NIRS dataframe (e.g. RAW, Hampel, Smoothed, THb-normalised).
- Fits mono-exponential curves to chosen columns (default: HHb, HHb_over_THb).
- Uses QIF comments (set_1_start/end, etc.) to define set windows.
- Optional trimming of first/last seconds of each set (defaults = 0 → full set).
- Returns df_kinetics + per-set fit plots + parameter trend plots + CSV.

Public entry points:
    run_nirs_kinetics_single(...)
    run_nirs_kinetics_suite(...)
    
Author: Filip & AI
"""

from __future__ import annotations

import os
import re
from typing import Sequence, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------
# Mono-exponential model
# ---------------------------------------------------------------------
def monoexponential_model(t, A, tau, C):
    """Classic rising mono-exponential: y = A * (1 - exp(-t / tau)) + C"""
    return A * (1.0 - np.exp(-t / tau)) + C


# ---------------------------------------------------------------------
# Build set timing table from QIF comments
# ---------------------------------------------------------------------
def build_qif_set_timing_from_comments(
    df_qif_comments: pd.DataFrame,
    max_sets: int = 12,
    comment_col: str = "comments",
    time_col: str = "time_s",
) -> pd.DataFrame:
    """
    From raw QIF comments, infer set_1_start/end ... set_N_start/end
    and return a tidy timing table.

    Returns columns:
        ['set_idx', 'start_time_s', 'end_time_s', 'duration_s']
    """
    if df_qif_comments is None or df_qif_comments.empty:
        return pd.DataFrame(columns=["set_idx", "start_time_s", "end_time_s", "duration_s"])

    df = df_qif_comments.copy()
    if comment_col not in df.columns:
        # try to auto-detect
        for c in ["Text", "Comment", "Comments", "text", "comment"]:
            if c in df.columns:
                df = df.rename(columns={c: comment_col})
                break

    if time_col not in df.columns:
        # try alternative time col names
        for c in ["time_I", "time_s", "Time (s)", "time"]:
            if c in df.columns:
                df = df.rename(columns={c: time_col})
                break

    if time_col not in df.columns or comment_col not in df.columns:
        raise ValueError("build_qif_set_timing_from_comments: missing time or comment column.")

    df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    # allow 'set_1_start', 'Set_1_Start', etc.
    start_re = re.compile(r"set_(\d+)_start", re.IGNORECASE)
    end_re   = re.compile(r"set_(\d+)_end",   re.IGNORECASE)

    starts = {}
    ends   = {}

    for _, row in df.iterrows():
        txt = str(row[comment_col]).strip()
        t   = float(row[time_col])

        m_start = start_re.match(txt)
        m_end   = end_re.match(txt)

        if m_start:
            idx = int(m_start.group(1))
            if idx <= max_sets:
                starts[idx] = t
        elif m_end:
            idx = int(m_end.group(1))
            if idx <= max_sets:
                ends[idx] = t

    records = []
    for idx in sorted(starts.keys()):
        if idx not in ends:
            continue
        t0 = float(starts[idx])
        t1 = float(ends[idx])
        if t1 <= t0:
            continue
        records.append(
            {
                "set_idx": idx,
                "start_time_s": t0,
                "end_time_s": t1,
                "duration_s": t1 - t0,
            }
        )

    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------
# Time mask for each set
# ---------------------------------------------------------------------
def create_time_mask(
    df: pd.DataFrame,
    time_column: str,
    start_seconds: float = 0.0,
    end_seconds: float = 0.0,
    short_set_fraction: float = 0.5,
) -> np.ndarray:
    """
    Create boolean mask excluding:
    - standard: first `start_seconds` and last `end_seconds`
    - short sets: first `short_set_fraction` of duration and last `end_seconds`

    If start_seconds == 0 and end_seconds == 0 → full window (no trimming).
    """
    if start_seconds <= 0 and end_seconds <= 0:
        # No trimming at all
        return np.ones(len(df), dtype=bool)

    tmin = df[time_column].min()
    tmax = df[time_column].max()
    duration = tmax - tmin

    if duration < start_seconds * 2:
        # "short" set
        short_start_time = tmin + (short_set_fraction * duration)
        end_time = tmax - end_seconds
        mask = (df[time_column] >= short_start_time) & (df[time_column] <= end_time)
    else:
        # "normal" set
        start_time = tmin + start_seconds
        end_time = tmax - end_seconds
        mask = (df[time_column] >= start_time) & (df[time_column] <= end_time)

    return mask


# ---------------------------------------------------------------------
# Slice NIRS dataframe into sets using timing info
# ---------------------------------------------------------------------
def slice_nirs_into_sets(
    df_nirs: pd.DataFrame,
    df_set_times: pd.DataFrame,
    time_column: str,
    sets_completed: int | None = None,
) -> Dict[int, pd.DataFrame]:
    """
    Given NIRS df and a timing table (from build_qif_set_timing_from_comments),
    return dict: set_idx -> df for that set.
    """
    if df_nirs is None or df_nirs.empty:
        return {}

    df = df_nirs.copy()
    df[time_column] = pd.to_numeric(df[time_column], errors="coerce")
    df = df.dropna(subset=[time_column]).sort_values(time_column).reset_index(drop=True)

    sets_dict = {}
    for _, row in df_set_times.iterrows():
        idx = int(row["set_idx"])
        if sets_completed is not None and idx > int(sets_completed):
            continue

        t0 = float(row["start_time_s"])
        t1 = float(row["end_time_s"])

        subset = df[(df[time_column] >= t0) & (df[time_column] <= t1)].copy()
        if subset.empty:
            continue

        sets_dict[idx] = subset

    return sets_dict


# ---------------------------------------------------------------------
# Core per-set kinetics fit for one signal
# ---------------------------------------------------------------------
def _fit_monoexp_per_set(
    df_set: pd.DataFrame,
    time_column: str,
    signal_column: str,
    start_exclude_seconds: float,
    end_exclude_seconds: float,
    min_points: int = 15,
) -> Dict[str, Any]:
    """
    Fit mono-exponential to one set and one signal.
    Returns dict with fit parameters and meta.
    """
    # Apply the time mask (can be full window if excludes == 0)
    mask = create_time_mask(
        df_set,
        time_column=time_column,
        start_seconds=start_exclude_seconds,
        end_seconds=end_exclude_seconds,
    )
    df_filt = df_set[mask].copy()
    df_filt = df_filt.dropna(subset=[time_column, signal_column])

    original_duration = df_set[time_column].max() - df_set[time_column].min()
    if df_filt.empty or len(df_filt) < min_points:
        return {
            "success": False,
            "reason": "not_enough_points",
            "original_duration_s": float(original_duration),
            "slope_duration_s": float(
                df_filt[time_column].max() - df_filt[time_column].min()
            ) if not df_filt.empty else 0.0,
        }

    # Reindex time from zero within the filtered window
    t0 = float(df_filt[time_column].min())
    df_filt["time_reindexed"] = df_filt[time_column] - t0

    # Baseline = min within the filtered window
    baseline = float(df_filt[signal_column].min())
    adj = df_filt[signal_column] - baseline

    # Initial guess
    A0 = float(adj.max())
    if A0 <= 0:
        A0 = 1.0
    initial_guess = [A0, 30.0, 0.0]
    bounds = (0, [np.inf, np.inf, np.inf])

    try:
        params, _ = curve_fit(
            monoexponential_model,
            df_filt["time_reindexed"].values,
            adj.values,
            p0=initial_guess,
            bounds=bounds,
            maxfev=10000,
        )
        A_fit, tau_fit, C_fit = [float(p) for p in params]

        return {
            "success": True,
            "reason": "",
            "original_duration_s": float(original_duration),
            "slope_duration_s": float(
                df_filt[time_column].max() - df_filt[time_column].min()
            ),
            "baseline": baseline,
            "A": A_fit,
            "tau_s": tau_fit,
            "C": C_fit,
            "df_fit": df_filt,
        }
    except Exception as e:
        return {
            "success": False,
            "reason": f"curve_fit_error: {e}",
            "original_duration_s": float(original_duration),
            "slope_duration_s": float(
                df_filt[time_column].max() - df_filt[time_column].min()
            ),
        }


# ---------------------------------------------------------------------
# Plotting helper for a single set × signal
# ---------------------------------------------------------------------
def _plot_kinetics_fit(
    df_fit: pd.DataFrame,
    signal_column: str,
    A: float,
    tau: float,
    C: float,
    set_idx: int,
    original_duration_s: float,
    slope_duration_s: float,
    dataset_label: str,
    results_path: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
    color_data: str = "sienna",
    color_fit: str = "blue",
) -> str | None:
    """
    Plot the mono-exponential fit for a single set and signal.
    Returns saved path if saved.
    """
    t = df_fit["time_reindexed"].values
    y_adj = (df_fit[signal_column] - df_fit[signal_column].min()).values
    y_fit = monoexponential_model(t, A, tau, C)

    plt.figure(figsize=(8, 4))
    plt.plot(
        t, y_adj,
        label=f"{signal_column} (baseline-shifted)",
        color=color_data,
        alpha=0.7,
    )
    plt.plot(
        t, y_fit,
        label=f"Monoexp fit (τ = {tau:.1f} s)",
        color=color_fit,
        lw=3,
    )

    plt.title(
        f"{signal_column} kinetics — {dataset_label} — Set {set_idx}\n"
        f"Original: {original_duration_s:.1f}s, Fitted window: {slope_duration_s:.1f}s"
    )
    plt.xlabel("Time within set (s)")
    plt.ylabel(signal_column)
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()

    saved = None
    if save_plots and results_path:
        os.makedirs(results_path, exist_ok=True)
        safe_label = str(dataset_label).replace(" ", "_")
        safe_signal = signal_column.replace("/", "_over_").replace(" ", "_")
        fname = f"NIRS_kinetics_{safe_label}_set{set_idx}_{safe_signal}.png"
        saved = os.path.join(results_path, fname)
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close()

    return saved


# ---------------------------------------------------------------------
# Parameter-trend plots over sets
# ---------------------------------------------------------------------
def plot_kinetics_params_by_set(
    df_kinetics: pd.DataFrame,
    signal: str,
    dataset_label: str,
    results_path: str | None = None,
    save_plots: bool = True,
    show_plots: bool = True,
) -> str | None:
    """
    Plot A, tau_s, C, baseline vs set_idx for a single signal.
    Returns path if saved, else None.
    """
    df_sig = df_kinetics[
        (df_kinetics["signal"] == signal) &
        (df_kinetics["success"])
    ].copy()

    if df_sig.empty:
        return None

    df_sig = df_sig.sort_values("set_idx")

    params = ["baseline", "A", "tau_s", "C"]
    n = len(params)

    fig, axs = plt.subplots(nrows=n, ncols=1, figsize=(9, 2.8 * n), sharex=True)

    if n == 1:
        axs = [axs]

    for ax, p in zip(axs, params):
        if p not in df_sig.columns:
            continue
        ax.plot(df_sig["set_idx"], df_sig[p], marker="o", linestyle="-")
        ax.set_ylabel(p)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True)) # integer ticks

    axs[-1].set_xlabel("QIF set")
    fig.suptitle(f"Kinetics parameters — {signal} — {dataset_label}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    saved = None
    if save_plots and results_path:
        os.makedirs(results_path, exist_ok=True)
        safe_label = str(dataset_label).replace(" ", "_")
        safe_signal = signal.replace("/", "_over_").replace(" ", "_")
        fname = f"NIRS_kinetics_params_{safe_label}_{safe_signal}.png"
        saved = os.path.join(results_path, fname)
        plt.savefig(saved, dpi=150, bbox_inches="tight")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return saved


# ---------------------------------------------------------------------
# PUBLIC: run_nirs_kinetics_single (one dataset)
# ---------------------------------------------------------------------
def run_nirs_kinetics_single(
    df_nirs: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    sets_completed: int | None = None,
    signal_cols: Sequence[str] = ("HHb", "HHb_over_THb"),
    time_column: str | None = None,
    start_exclude_seconds: float = 0.0,
    end_exclude_seconds: float = 0.0,
    results_path: str | None = None,
    dataset_label: str = "NIRS",
    save_plots: bool = True,
    show_plots: bool = True,
    save_csv: bool = True,
    make_param_plots: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    High-level runner for mono-exponential kinetics on a SINGLE NIRS dataset.
    """
    if df_nirs is None or df_nirs.empty:
        raise ValueError("run_nirs_kinetics_single: df_nirs is empty.")

    df = df_nirs.copy()

    # Time column detection
    if time_column is None:
        if "time_I" in df.columns:
            time_column = "time_I"
        elif "time_s" in df.columns:
            time_column = "time_s"
        else:
            candidates = [c for c in df.columns if str(c).lower().startswith("time")]
            if not candidates:
                raise ValueError("run_nirs_kinetics_single: no time column found.")
            time_column = candidates[0]

    # Filter signals to those present
    signal_cols = [c for c in signal_cols if c in df.columns]
    if not signal_cols:
        raise ValueError(
            "run_nirs_kinetics_single: none of the requested signal_cols exist in df_nirs.\n"
            f"Available: {df.columns.tolist()}"
        )

    # 1) Build set timing from comments
    df_set_times = build_qif_set_timing_from_comments(df_qif_comments)
    if df_set_times.empty:
        raise ValueError("run_nirs_kinetics_single: no valid set timing info from comments.")

    # 2) Slice df into sets
    sets_dict = slice_nirs_into_sets(
        df,
        df_set_times,
        time_column=time_column,
        sets_completed=sets_completed,
    )
    if verbose:
        print(f"✓ Kinetics ({dataset_label}): found {len(sets_dict)} sets with data in df_nirs")

    # Fixed colour scheme by SIGNAL (not by dataset)
    color_map_data = {
        "HHb": "cyan",
        "HHb_over_THb": "skyblue",
    }

    color_map_fit = {
        "HHb": "darkblue",
        "HHb_over_THb": "darkblue",
    }

    # 3) Fit per set × signal
    rows = []
    saved_plots = {}

    for set_idx in sorted(sets_dict.keys()):
        df_set = sets_dict[set_idx]

        for sig in signal_cols:
            res = _fit_monoexp_per_set(
                df_set=df_set,
                time_column=time_column,
                signal_column=sig,
                start_exclude_seconds=start_exclude_seconds,
                end_exclude_seconds=end_exclude_seconds,
            )

            row = {
                "dataset_label": dataset_label,
                "set_idx": set_idx,
                "signal": sig,
                "success": res.get("success", False),
                "reason": res.get("reason", ""),
                "original_duration_s": res.get("original_duration_s", np.nan),
                "slope_duration_s": res.get("slope_duration_s", np.nan),
            }

            if res.get("success", False):
                row.update(
                    {
                        "baseline": res.get("baseline", np.nan),
                        "A": res.get("A", np.nan),
                        "tau_s": res.get("tau_s", np.nan),
                        "C": res.get("C", np.nan),
                    }
                )

                # Plot per-set kinetics
                df_fit = res["df_fit"]
                saved = _plot_kinetics_fit(
                    df_fit=df_fit,
                    signal_column=sig,
                    A=res["A"],
                    tau=res["tau_s"],
                    C=res["C"],
                    set_idx=set_idx,
                    original_duration_s=res["original_duration_s"],
                    slope_duration_s=res["slope_duration_s"],
                    dataset_label=dataset_label,
                    results_path=results_path,
                    save_plots=save_plots,
                    show_plots=show_plots,
                    color_data=color_map_data.get(sig, "sienna"),
                    color_fit=color_map_fit.get(sig, "blue"),
                )
                saved_plots[(set_idx, sig)] = saved
            else:
                row.update(
                    {
                        "baseline": np.nan,
                        "A": np.nan,
                        "tau_s": np.nan,
                        "C": np.nan,
                    }
                )
                saved_plots[(set_idx, sig)] = None

            rows.append(row)

    df_kinetics = pd.DataFrame(rows).sort_values(["signal", "set_idx"]).reset_index(drop=True)

    if verbose:
        print("\nKinetics summary:")
        print(df_kinetics)

    # CSV export
    csv_path = None
    safe_label = str(dataset_label).replace(" ", "_")
    if results_path and save_csv:
        os.makedirs(results_path, exist_ok=True)
        csv_path = os.path.join(results_path, f"NIRS_kinetics_{safe_label}_params.csv")
        df_kinetics.to_csv(csv_path, index=False)

    # Parameter trend plots
    param_plots = {}
    if make_param_plots:
        for sig in signal_cols:
            p = plot_kinetics_params_by_set(
                df_kinetics=df_kinetics,
                signal=sig,
                dataset_label=dataset_label,
                results_path=results_path,
                save_plots=save_plots,
                show_plots=show_plots,
            )
            param_plots[sig] = p

    return {
        "params": {
            "time_column": time_column,
            "signal_cols": list(signal_cols),
            "start_exclude_seconds": start_exclude_seconds,
            "end_exclude_seconds": end_exclude_seconds,
            "dataset_label": dataset_label,
            "results_path": results_path,
        },
        "set_times": df_set_times,
        "kinetics": df_kinetics,
        "plots_per_set": saved_plots,
        "param_plots": param_plots,
        "csv_path": csv_path,
    }


# ---------------------------------------------------------------------
# PUBLIC: convenience suite for your three standard NIRS variants
# ---------------------------------------------------------------------
def run_nirs_kinetics_suite(
    df_fyer_prepared_calibrated_thb: pd.DataFrame | None,
    df_fyer_hampel_calibrated_thb: pd.DataFrame | None,
    df_fyer_smoothed_calibrated_thb: pd.DataFrame | None,
    df_qif_comments: pd.DataFrame,
    sets_completed: int | None = None,
    time_column: str | None = None,
    results_nirs: str | None = None,
    start_exclude_seconds: float = 0.0,
    end_exclude_seconds: float = 0.0,
    save_plots: bool = True,
    show_plots: bool = True,
    save_csv: bool = True,
    make_param_plots: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Convenience wrapper that runs kinetics on up to three standard NIRS datasets:

        - prepared  (df_fyer_prepared_calibrated_thb)
        - hampel    (df_fyer_hampel_calibrated_thb)
        - smoothed  (df_fyer_smoothed_calibrated_thb)

    Returns dict[label] -> output of run_nirs_kinetics_single(...)
    """
    outputs: Dict[str, Any] = {}

    variants = [
        ("prepared", df_fyer_prepared_calibrated_thb),
        ("hampel",   df_fyer_hampel_calibrated_thb),
        ("smoothed", df_fyer_smoothed_calibrated_thb),
    ]

    for label, df_src in variants:
        if df_src is None:
            continue

        if verbose:
            print(f"\n=== NIRS kinetics suite: {label} ===")

        out = run_nirs_kinetics_single(
            df_nirs=df_src,
            df_qif_comments=df_qif_comments,
            sets_completed=sets_completed,
            signal_cols=("HHb", "HHb_over_THb"),
            time_column=time_column,  # auto-detect if None
            start_exclude_seconds=start_exclude_seconds,
            end_exclude_seconds=end_exclude_seconds,
            results_path=results_nirs,
            dataset_label=label,
            save_plots=save_plots,
            show_plots=show_plots,
            save_csv=save_csv,
            make_param_plots=make_param_plots,
            verbose=verbose,
        )

        outputs[label] = out

    return outputs
