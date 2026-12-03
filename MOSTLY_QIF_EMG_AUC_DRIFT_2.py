
"""
MOSTLY_QIF_EMG_AUC_DRIFT.py

Extension-only EMG AUC (integral) drift analysis across QIF sets.

- Splits EMG dataframe into sets using df_qif_comments markers: set_1_start/end ... set_N_start/end
- Detects extension reps using 'Torque direction' < threshold (default 4.96)
- For each rep window, computes AUC on filtered+rectified EMG (20–500 Hz bandpass; trapezoid integration)
- Summarises per set: duration, reps, mean AUC, totals (raw + optional norm-to-100 for 96–99 reps),
  between-rep variability (SD/CV), and drift metrics (slope, Δ5/Δ10/ΔHalf avg & total, plus %)
- Stops drift calculations after the first set with <20 detected reps (matching your notebook)

Also includes optional across-set regression plots for every numeric metric.

Author: Filip & AI
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import butter, filtfilt
    from scipy.stats import linregress
except Exception as e:  # pragma: no cover
    raise ImportError(
        "This module requires scipy (scipy.signal, scipy.stats). Install with: pip install scipy"
    ) from e

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except Exception:  # pragma: no cover
    plt = None
    ticker = None


# ---------------------------
# Defaults
# ---------------------------

DEFAULT_FS: float = 2000.0
DEFAULT_LOWCUT: float = 20.0
DEFAULT_HIGHCUT: float = 500.0
DEFAULT_ORDER: int = 5

DEFAULT_TIME_COL: str = "time_s"
DEFAULT_TORQUE_DIR_COL: str = "Torque direction"
DEFAULT_THRESHOLD: float = 4.96
DEFAULT_MIN_REP_DUR_S: float = 0.5

DEFAULT_COMMENT_COL: str = "comments"
DEFAULT_COMMENT_TIME_COL: str = "time_s"

DEFAULT_RAW_COLS: Dict[str, str] = {
    "Proximal": "Proximal EMG",
    "Distal": "Distal EMG",
    "Bipolar": "Bipolar EMG",
}


# ---------------------------
# Small helpers
# ---------------------------

def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def _sanitize_filename(s: str) -> str:
    s = s.replace("/", "_").replace("\\", "_")
    s = re.sub(r"\s+", "_", s.strip())
    s = s.replace("(", "").replace(")", "")
    return s

def safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if arr.size > 0 else float("nan")

def safe_pct_change(a: float, b: float) -> float:
    return float(((b - a) / a * 100.0)) if (a not in (0.0, -0.0) and not np.isnan(a)) else float("nan")


# ---------------------------
# Filtering + AUC
# ---------------------------

def bandpass_filter(
    x: np.ndarray,
    *,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    fs: float = DEFAULT_FS,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    nyq = 0.5 * float(fs)
    low = float(lowcut) / nyq
    high = float(highcut) / nyq
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"Invalid bandpass: lowcut={lowcut}, highcut={highcut}, fs={fs}")
    b, a = butter(order, [low, high], btype="band")
    x2 = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return filtfilt(b, a, x2)

def emg_integral_segment(
    signal: np.ndarray,
    fs: float = DEFAULT_FS,
    *,
    already_filtered: bool = True,
    lowcut: float = 20.0,
    highcut: float = 500.0,
    filter_order: int = 4,
    order: Optional[int] = None,
) -> float:
    """
    Compute EMG integral (AUC) for a segment.

    Your pipeline already produces a notch + 20–500 Hz bandpass stream (df_emg_amp_filt)
    for drift analyses. In that common case, set `already_filtered=True` (default) and we
    will simply rectify and integrate.

    If you *do* pass unfiltered raw EMG, set `already_filtered=False` and the function will
    apply a bandpass filter (20–500 Hz by default) before rectification and integration.

    Returns
    -------
    float
        AUC of rectified EMG (signal-units × seconds).
    """
    sig = np.asarray(signal, dtype=float)
    if sig.size == 0 or np.all(np.isnan(sig)):
        return float("nan")

    if order is not None:
        filter_order = int(order)

    if not already_filtered:
        sig = bandpass_filter(sig, lowcut=lowcut, highcut=highcut, fs=fs, order=filter_order)

    rectified = np.abs(sig)
    return float(np.trapezoid(rectified, dx=1.0 / float(fs)))

def get_set_time_ranges(
    df_qif_comments: pd.DataFrame,
    *,
    completed_sets: int,
    comment_col: str = DEFAULT_COMMENT_COL,
    time_col: str = DEFAULT_COMMENT_TIME_COL,
) -> List[Tuple[float, float]]:
    if df_qif_comments is None or df_qif_comments.empty:
        raise ValueError("df_qif_comments is empty; cannot determine set time ranges.")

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
        s = float(s_vals[0]); e = float(e_vals[0])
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
    out: List[pd.DataFrame] = []
    for t0, t1 in set_ranges:
        out.append(df[(df[time_col] >= t0) & (df[time_col] < t1)].copy().reset_index(drop=True))
    return out


# ---------------------------
# Rep window detection
# ---------------------------

@dataclass(frozen=True)
class RepWindow:
    start_idx: int
    end_idx: int
    duration_s: float

def detect_extension_rep_windows(
    df_set: pd.DataFrame,
    *,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
    threshold: float = DEFAULT_THRESHOLD,
    min_duration_s: float = DEFAULT_MIN_REP_DUR_S,
) -> List[RepWindow]:
    if df_set is None or df_set.empty:
        return []
    if torque_dir_col not in df_set.columns:
        raise KeyError(f"Missing '{torque_dir_col}' column in df_set.")
    if time_col not in df_set.columns:
        raise KeyError(f"Missing '{time_col}' column in df_set.")

    td = pd.to_numeric(df_set[torque_dir_col], errors="coerce").fillna(np.inf).values
    t = pd.to_numeric(df_set[time_col], errors="coerce").values
    ext = td < float(threshold)

    # transitions
    starts = np.where(ext & (np.r_[False, ext[:-1]] == False))[0].tolist()
    ends = np.where((~ext) & (np.r_[False, ext[:-1]] == True))[0].tolist()

    if ext[0] and (0 not in starts):
        starts.insert(0, 0)
    if ext[-1]:
        # close last rep at final index
        ends.append(len(df_set) - 1)

    windows: List[RepWindow] = []
    for s in starts:
        e_candidates = [e for e in ends if e > s]
        if not e_candidates:
            continue
        e = e_candidates[0]
        if np.isnan(t[s]) or np.isnan(t[e]):
            continue
        dur = float(t[e] - t[s])
        if dur >= float(min_duration_s):
            windows.append(RepWindow(int(s), int(e), dur))
    return windows


# ---------------------------
# Drift metrics (AUC)
# ---------------------------

def compute_auc_drift_metrics(auc: np.ndarray) -> Dict[str, float]:
    auc = np.asarray(auc, dtype=float)
    n = int(auc.size)
    if n < 2:
        return {k: float("nan") for k in [
            "slope",
            "d5_avg", "d5_avg_pct", "d5_total", "d5_total_pct",
            "d10_avg", "d10_avg_pct", "d10_total", "d10_total_pct",
            "dhalf_avg", "dhalf_avg_pct", "dhalf_total", "dhalf_total_pct",
        ]}

    reps = np.arange(1, n + 1, dtype=float)
    slope, intercept, r, p, se = linregress(reps, auc)

    # Δ5
    first5_mean = safe_mean(auc[:5])
    last5_mean = safe_mean(auc[-5:])
    first5_sum = float(np.sum(auc[:5])) if n >= 5 else float("nan")
    last5_sum = float(np.sum(auc[-5:])) if n >= 5 else float("nan")

    # Δ10
    first10_mean = safe_mean(auc[:10])
    last10_mean = safe_mean(auc[-10:])
    first10_sum = float(np.sum(auc[:10])) if n >= 10 else float("nan")
    last10_sum = float(np.sum(auc[-10:])) if n >= 10 else float("nan")

    # Half
    half = n // 2
    first_half_mean = safe_mean(auc[:half])
    second_half_mean = safe_mean(auc[half:])
    first_half_sum = float(np.sum(auc[:half])) if half > 0 else float("nan")
    second_half_sum = float(np.sum(auc[half:])) if (n - half) > 0 else float("nan")

    return {
        "slope": float(slope),

        "d5_avg": float(last5_mean - first5_mean),
        "d5_avg_pct": safe_pct_change(first5_mean, last5_mean),
        "d5_total": float(last5_sum - first5_sum) if (not np.isnan(first5_sum) and not np.isnan(last5_sum)) else float("nan"),
        "d5_total_pct": safe_pct_change(first5_sum, last5_sum) if (not np.isnan(first5_sum) and not np.isnan(last5_sum)) else float("nan"),

        "d10_avg": float(last10_mean - first10_mean),
        "d10_avg_pct": safe_pct_change(first10_mean, last10_mean),
        "d10_total": float(last10_sum - first10_sum) if (not np.isnan(first10_sum) and not np.isnan(last10_sum)) else float("nan"),
        "d10_total_pct": safe_pct_change(first10_sum, last10_sum) if (not np.isnan(first10_sum) and not np.isnan(last10_sum)) else float("nan"),

        "dhalf_avg": float(second_half_mean - first_half_mean),
        "dhalf_avg_pct": safe_pct_change(first_half_mean, second_half_mean),
        "dhalf_total": float(second_half_sum - first_half_sum) if (not np.isnan(first_half_sum) and not np.isnan(second_half_sum)) else float("nan"),
        "dhalf_total_pct": safe_pct_change(first_half_sum, second_half_sum) if (not np.isnan(first_half_sum) and not np.isnan(second_half_sum)) else float("nan"),
    }


# ---------------------------
# Main builder
# ---------------------------

def run_emg_auc_extension_sets_drift(
    *,
    df_emg: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    results_dir: Optional[str] = None,
    csv_name: str = "QIF_EMG_Integral_extension_sets_results.csv",
    fs: float = DEFAULT_FS,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    filter_order: int = DEFAULT_ORDER,
    time_col: str = DEFAULT_TIME_COL,
    torque_dir_col: str = DEFAULT_TORQUE_DIR_COL,
    threshold: float = DEFAULT_THRESHOLD,
    min_rep_duration_s: float = DEFAULT_MIN_REP_DUR_S,
    raw_cols: Optional[Dict[str, str]] = None,
    fill_if_reps_between: Tuple[int, int] = (96, 100),
    failure_below: int = 96,
    verbose: bool = True,
) -> pd.DataFrame:
    if raw_cols is None:
        raw_cols = dict(DEFAULT_RAW_COLS)

    set_ranges = get_set_time_ranges(df_qif_comments, completed_sets=completed_sets)
    df_sets = split_df_into_sets(df_emg, set_ranges, time_col=time_col)

    rows: List[Dict[str, Any]] = []
    drift_stop = False

    low, high = fill_if_reps_between

    for set_idx, df_set in enumerate(df_sets, start=1):
        rep_windows = detect_extension_rep_windows(
            df_set,
            time_col=time_col,
            torque_dir_col=torque_dir_col,
            threshold=threshold,
            min_duration_s=min_rep_duration_s,
        )

        reps_raw = len(rep_windows)
        total_time = float(np.sum([w.duration_s for w in rep_windows])) if rep_windows else 0.0
        avg_time = float(total_time / reps_raw) if reps_raw > 0 else 0.0

        reps_status = "ok"
        reps_reported = reps_raw
        if low <= reps_raw < high:
            reps_status = "detector_fill"
            reps_reported = high
        elif reps_raw < failure_below:
            reps_status = "failure"
            reps_reported = reps_raw

        row: Dict[str, Any] = {
            "Set": set_idx,
            "Total Extension Time (s)": round(total_time, 2),
            "Extension Repetitions (raw)": reps_raw,
            "Average Extension Time (s)": round(avg_time, 2),
            "Reps Reported": reps_reported,
            "Rep Handling": reps_status,
        }

        for label, col in raw_cols.items():
            if col not in df_set.columns:
                auc_arr = np.array([], dtype=float)
            else:
                sig = pd.to_numeric(df_set[col], errors="coerce").fillna(0.0).values
                aucs = []
                for w in rep_windows:
                    seg = sig[w.start_idx:w.end_idx]
                    aucs.append(emg_integral_segment(seg, fs=fs, lowcut=lowcut, highcut=highcut, order=filter_order))
                auc_arr = np.asarray(aucs, dtype=float)

            n = int(auc_arr.size)
            mean_auc = float(np.mean(auc_arr)) if n > 0 else 0.0
            total_auc_raw = float(np.sum(auc_arr)) if n > 0 else 0.0

            total_auc_norm100 = total_auc_raw
            if reps_status == "detector_fill" and n > 0:
                total_auc_norm100 = mean_auc * 100.0

            row[f"{label} - SD of AUC (between reps)"] = round(float(np.std(auc_arr)), 2) if n > 1 else 0
            row[f"{label} - CV of AUC (between reps)"] = round(float(np.std(auc_arr) / mean_auc * 100.0), 2) if mean_auc != 0 else 0

            row[f"{label} - Average Extension Integral (AUC)"] = round(mean_auc, 2) if n > 0 else 0
            row[f"{label} - Total AUC (raw)"] = round(total_auc_raw, 2)
            row[f"{label} - Total AUC (norm to 100 reps)"] = round(total_auc_norm100, 2)

            row[f"{label} - Reps Detected (raw)"] = n
            row[f"{label} - Reps Reported"] = reps_reported
            row[f"{label} - Rep Handling"] = reps_status

            if (not drift_stop) and n >= 20:
                d = compute_auc_drift_metrics(auc_arr)
                row[f"{label} - Drift Slope (AUC)"] = round(d["slope"], 4)
                row[f"{label} - Δ5 avg (AUC)"] = round(d["d5_avg"], 2)
                row[f"{label} - Δ5 avg (%) (AUC)"] = round(d["d5_avg_pct"], 2)
                row[f"{label} - Δ5 total (AUC)"] = round(d["d5_total"], 2) if not np.isnan(d["d5_total"]) else np.nan
                row[f"{label} - Δ5 total (%) (AUC)"] = round(d["d5_total_pct"], 2) if not np.isnan(d["d5_total_pct"]) else np.nan

                row[f"{label} - Δ10 avg (AUC)"] = round(d["d10_avg"], 2)
                row[f"{label} - Δ10 avg (%) (AUC)"] = round(d["d10_avg_pct"], 2)
                row[f"{label} - Δ10 total (AUC)"] = round(d["d10_total"], 2) if not np.isnan(d["d10_total"]) else np.nan
                row[f"{label} - Δ10 total (%) (AUC)"] = round(d["d10_total_pct"], 2) if not np.isnan(d["d10_total_pct"]) else np.nan

                row[f"{label} - ΔHalf avg (AUC)"] = round(d["dhalf_avg"], 2)
                row[f"{label} - ΔHalf avg (%) (AUC)"] = round(d["dhalf_avg_pct"], 2)
                row[f"{label} - ΔHalf total (AUC)"] = round(d["dhalf_total"], 2) if not np.isnan(d["dhalf_total"]) else np.nan
                row[f"{label} - ΔHalf total (%) (AUC)"] = round(d["dhalf_total_pct"], 2) if not np.isnan(d["dhalf_total_pct"]) else np.nan
            else:
                for metric in [
                    "Drift Slope (AUC)",
                    "Δ5 avg (AUC)", "Δ5 avg (%) (AUC)", "Δ5 total (AUC)", "Δ5 total (%) (AUC)",
                    "Δ10 avg (AUC)", "Δ10 avg (%) (AUC)", "Δ10 total (AUC)", "Δ10 total (%) (AUC)",
                    "ΔHalf avg (AUC)", "ΔHalf avg (%) (AUC)", "ΔHalf total (AUC)", "ΔHalf total (%) (AUC)",
                ]:
                    row[f"{label} - {metric}"] = np.nan

        if reps_raw < 20:
            drift_stop = True

        rows.append(row)

    df_out = pd.DataFrame(rows)

    if results_dir:
        _ensure_dir(results_dir)
        out_path = os.path.join(results_dir, csv_name)
        df_out.to_csv(out_path, index=False)
        if verbose:
            print(f"✅ Saved: {out_path}")

    return df_out


# ---------------------------
# Regression plots across sets
# ---------------------------

def make_set_regression_plots(
    df_results: pd.DataFrame,
    *,
    results_dir: str,
    subdir: str = "qif_emg_integral_extension_sets_regression_plots",
    show_plots: bool = True,
    dpi: int = 300,
) -> pd.DataFrame:
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")
    if ticker is None:
        raise ImportError("matplotlib.ticker is required for plotting.")

    plot_dir = os.path.join(results_dir, subdir)
    _ensure_dir(plot_dir)

    reg_stats: List[Dict[str, Any]] = []

    for col in df_results.select_dtypes(include=[np.number]).columns:
        if col == "Set":
            continue

        x = df_results["Set"].values.astype(float)
        y = pd.to_numeric(df_results[col], errors="coerce").values.astype(float)

        mask = ~np.isnan(y)
        x_clean = x[mask]
        y_clean = y[mask]

        if len(y_clean) < 2 or float(np.nanstd(y_clean)) == 0.0:
            continue

        slope, intercept, r_value, p_value, std_err = linregress(x_clean, y_clean)
        y_pred = slope * x_clean + intercept
        r2 = float(r_value ** 2)

        reg_stats.append({
            "Metric": col,
            "Slope": float(slope),
            "Intercept": float(intercept),
            "r": float(r_value),
            "r2": r2,
            "p-value": float(p_value),
            "std_err": float(std_err),
        })

        plt.figure(figsize=(7, 5))
        plt.scatter(x_clean, y_clean, label="Data", color="black")
        plt.plot(x_clean, y_pred, color="mediumorchid",
                 label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
        plt.xlabel("Set")
        plt.ylabel(col)
        plt.title(f"{col} vs Set\nSlope={slope:.2f}, r={r_value:.2f}, r²={r2:.2f}")
        plt.legend()
        plt.grid(True, which="major", axis="both")
        ax = plt.gca()
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        plt.tight_layout()

        plot_path = os.path.join(plot_dir, f"{_sanitize_filename(col)}_vs_Set.png")
        plt.savefig(plot_path, dpi=dpi)
        if show_plots:
            plt.show()
        plt.close()

    stats_df = pd.DataFrame(reg_stats)
    stats_csv = os.path.join(plot_dir, "qif_emg_integral_extension_sets_regression_statistics.csv")
    stats_df.to_csv(stats_csv, index=False)

    print(f"✅ Regression plots saved in: {plot_dir}")
    print(f"✅ Regression statistics saved to: {stats_csv}")

    return stats_df


# ---------------------------
# One-call runner
# ---------------------------

def run_emg_auc_drift_with_figures(
    *,
    df_emg: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    results_dir: str,
    show_plots: bool = True,
    make_regression_plots: bool = True,
    fs: float = DEFAULT_FS,
    lowcut: float = DEFAULT_LOWCUT,
    highcut: float = DEFAULT_HIGHCUT,
    filter_order: int = DEFAULT_ORDER,
    raw_cols: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Convenience wrapper:
      - computes df_auc and saves CSV
      - optionally makes regression plots + stats CSV
    """
    df_auc = run_emg_auc_extension_sets_drift(
        df_emg=df_emg,
        df_qif_comments=df_qif_comments,
        completed_sets=completed_sets,
        results_dir=results_dir,
        csv_name="QIF_EMG_Integral_extension_sets_results.csv",
        fs=fs,
        lowcut=lowcut,
        highcut=highcut,
        filter_order=filter_order,
        raw_cols=raw_cols,
        verbose=True,
    )

    out: Dict[str, Any] = {
        "df_auc": df_auc,
        "paths": {
            "results_dir": results_dir,
            "auc_csv": os.path.join(results_dir, "QIF_EMG_Integral_extension_sets_results.csv"),
        },
    }

    if make_regression_plots:
        stats_df = make_set_regression_plots(
            df_auc,
            results_dir=results_dir,
            show_plots=show_plots,
        )
        out["df_reg_stats"] = stats_df
        out["paths"]["regression_dir"] = os.path.join(results_dir, "qif_emg_integral_extension_sets_regression_plots")
        out["paths"]["regression_stats_csv"] = os.path.join(
            results_dir,
            "qif_emg_integral_extension_sets_regression_plots",
            "qif_emg_integral_extension_sets_regression_statistics.csv",
        )

    return out
