"""
MOSTLY_QIF_NIRS_SLOPES.py
========================

QIF set-by-set NIRS slope analysis using df_qif_comments tags:
  set_1_start, set_1_end, set_2_start, set_2_end, ...

Works with:
- df_fyer_prepared_calibrated (time_s)
- df_fyer_hampel_calibrated (time_I)
- df_fyer_smoothed_calibrated (time_I)

Outputs:
- per-set regression + summary CSV
- slope vs set regression plot
- mean vs set regression plot

Color scheme convention:
- raw:     sienna
- hampel:  blue
- uniform: green

Author: Filip & AI
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------
# 1) Extract QIF set time ranges from raw comments (your original logic)
# ---------------------------------------------------------------------
def get_qif_set_time_ranges(
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    comment_col: str = "comments",
    time_col: str = "time_s",
) -> list[tuple[float, float]]:
    """
    Returns list of (start_time, end_time) for each detected set.

    Requires df_qif_comments columns: time_col, comment_col
    with comment strings like: set_1_start, set_1_end, ...
    """
    if df_qif_comments is None or df_qif_comments.empty:
        raise ValueError("df_qif_comments is empty.")
    if comment_col not in df_qif_comments.columns or time_col not in df_qif_comments.columns:
        raise ValueError(
            f"df_qif_comments must have columns: {time_col}, {comment_col}. "
            f"Found: {df_qif_comments.columns.tolist()}"
        )

    vals = df_qif_comments[comment_col].astype(str).values

    time_ranges: list[tuple[float, float]] = []

    existing_sets = [
        f"set_{i}_start"
        for i in range(1, int(completed_sets) + 1)
        if f"set_{i}_start" in vals
    ]

    for start_tag in existing_sets:
        end_tag = start_tag.replace("start", "end")

        start_time_row = df_qif_comments.loc[df_qif_comments[comment_col] == start_tag, time_col]
        end_time_row   = df_qif_comments.loc[df_qif_comments[comment_col] == end_tag, time_col]

        if not start_time_row.empty and not end_time_row.empty:
            start_time = float(start_time_row.values[0])
            end_time   = float(end_time_row.values[0])
            time_ranges.append((start_time, end_time))
        else:
            print(f"⚠️ Warning: Missing time data for {start_tag} or {end_tag}.")

    return time_ranges


# ---------------------------------------------------------------------
# 2) Split a df into per-set dataframes based on time ranges
# ---------------------------------------------------------------------
def split_df_by_time_ranges(
    df: pd.DataFrame,
    time_col: str,
    time_ranges: list[tuple[float, float]],
) -> list[pd.DataFrame]:
    """
    Returns list of dfs (one per set), cut from start_time..end_time.
    Uses searchsorted if time_col is sorted numeric.
    """
    if df is None or df.empty:
        raise ValueError("split_df_by_time_ranges: df is empty.")
    if time_col not in df.columns:
        raise ValueError(f"split_df_by_time_ranges: missing time_col='{time_col}' in df.")

    # Ensure numeric + sorted
    d = df.copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d = d.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    t = d[time_col].values

    out: list[pd.DataFrame] = []

    for (start_time, end_time) in time_ranges:
        start_idx = np.searchsorted(t, start_time, side="right") - 1
        end_idx   = np.searchsorted(t, end_time, side="right") - 1

        if start_idx < 0 or end_idx >= len(d) or end_idx <= start_idx:
            print(f"⚠️ Warning: time indices out of bounds for {start_time:.2f}–{end_time:.2f}.")
            continue

        out.append(d.iloc[start_idx:end_idx + 1].reset_index(drop=True))

    return out


# ---------------------------------------------------------------------
# 3) Your smart mask: long sets cut start/end, short sets keep last 50% minus end
# ---------------------------------------------------------------------
def create_time_mask(
    df: pd.DataFrame,
    time_column: str,
    start_seconds: float = 60,
    end_seconds: float = 5,
    short_set_fraction: float = 0.5,
) -> pd.Series:
    """
    Long sets: exclude first start_seconds and last end_seconds
    Short sets (< 2*start_seconds): exclude first short_set_fraction of duration and last end_seconds
    """
    if df is None or df.empty:
        return pd.Series([], dtype=bool)

    tmin = float(df[time_column].min())
    tmax = float(df[time_column].max())
    duration = tmax - tmin

    if duration < start_seconds * 2:
        short_start_time = tmin + (short_set_fraction * duration)
        end_time = tmax - end_seconds
        mask = (df[time_column] >= short_start_time) & (df[time_column] <= end_time)
    else:
        start_time = tmin + start_seconds
        end_time = tmax - end_seconds
        mask = (df[time_column] >= start_time) & (df[time_column] <= end_time)

    return mask


# ---------------------------------------------------------------------
# 4) Per-set regression stats
# ---------------------------------------------------------------------
def fit_linear_slope_per_set(
    df_set: pd.DataFrame,
    time_col: str,
    y_col: str,
    slope_units: str = "per_min",  # "per_s" or "per_min"
) -> dict:
    """
    Fits linear regression y ~ time for a set.
    Returns mean/sd/cv and slope (per_s or per_min) + intercept + r.
    """
    if df_set is None or df_set.empty:
        return {}

    X = df_set[time_col].values.reshape(-1, 1)
    y = df_set[y_col].values

    # basic stats
    mean_y = float(np.nanmean(y))
    sd_y   = float(np.nanstd(y, ddof=1))
    cv_y   = float((sd_y / mean_y) * 100) if mean_y != 0 else 0.0

    # regression
    model = LinearRegression()
    model.fit(X, y)
    slope_per_s = float(model.coef_[0])
    intercept   = float(model.intercept_)

    if slope_units == "per_min":
        slope = slope_per_s * 60.0
    else:
        slope = slope_per_s

    y_pred = model.predict(X)

    # r
    if len(y) > 2:
        r = float(np.corrcoef(X.flatten(), y)[0, 1])
    else:
        r = np.nan

    return {
        "mean": mean_y,
        "sd": sd_y,
        "cv": cv_y,
        "slope": slope,
        "intercept": intercept,
        "r": r,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------
# 5) Main runner for one dataset (raw OR hampel OR uniform)
# ---------------------------------------------------------------------
def run_nirs_slopes_analysis(
    df_fyer: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    results_path: str,
    dataset_label: str = "raw",
    color: str = "sienna",
    signal_col: str = "SmO2",
    time_col: str | None = None,
    start_seconds: float = 60,
    end_seconds: float = 5,
    short_set_fraction: float = 0.5,
    save_plots: bool = True,
    show_plots: bool = False,
) -> dict:
    """
    Full per-set slope pipeline for ONE df_fyer dataset.
    """

    if df_fyer is None or df_fyer.empty:
        raise ValueError("run_nirs_slopes_analysis: df_fyer is empty.")
    if signal_col not in df_fyer.columns:
        raise ValueError(
            f"run_nirs_slopes_analysis: df_fyer missing signal_col='{signal_col}'. "
            f"Found: {df_fyer.columns.tolist()}"
        )

    # auto time col
    if time_col is None:
        if "time_I" in df_fyer.columns:
            time_col = "time_I"
        elif "time_s" in df_fyer.columns:
            time_col = "time_s"
        else:
            raise ValueError("run_nirs_slopes_analysis: df_fyer has no time_I or time_s.")

    # get set time ranges from comments
    time_ranges = get_qif_set_time_ranges(df_qif_comments, completed_sets)

    if not time_ranges:
        raise ValueError(
            "No valid set start/end pairs found in df_qif_comments.\n"
            "Expected tags like: set_1_start, set_1_end, set_2_start, set_2_end ..."
        )

    # split df into sets
    df_sets = split_df_by_time_ranges(df_fyer, time_col=time_col, time_ranges=time_ranges)

    os.makedirs(results_path, exist_ok=True)

    results_rows = []
    filtered_sets_debug = []

    # plot each set (full + regression window)
    for i, df_set in enumerate(df_sets, start=1):
        if df_set.empty:
            continue

        original_duration = float(df_set[time_col].max() - df_set[time_col].min())

        mask = create_time_mask(
            df_set,
            time_column=time_col,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            short_set_fraction=short_set_fraction,
        )

        filtered_set = df_set.loc[mask].reset_index(drop=True)

        if filtered_set.empty or len(filtered_set) < 10:
            print(f"⚠️ Set {i}: filtered window too small, skipping.")
            continue

        new_duration = float(filtered_set[time_col].max() - filtered_set[time_col].min())
        amount_removed = original_duration - new_duration

        stats = fit_linear_slope_per_set(
            filtered_set, time_col=time_col, y_col=signal_col, slope_units="per_min"
        )

        results_rows.append({
            "Set": i,
            "Original Duration": original_duration,
            "Slope Duration": new_duration,
            "Amount Removed": amount_removed,
            f"Mean {signal_col}": stats["mean"],
            f"SD {signal_col}": stats["sd"],
            f"CV {signal_col} (%)": stats["cv"],
            f"Slope {signal_col} (%/min)": stats["slope"],
            f"Intercept {signal_col}": stats["intercept"],
            "r": stats["r"],
        })

        filtered_sets_debug.append((i, filtered_set))

        # per-set plot
        plt.figure(figsize=(9, 4.5))
        plt.plot(filtered_set[time_col], filtered_set[signal_col], color=color, label=f"{dataset_label} {signal_col}")

        plt.plot(
            filtered_set[time_col],
            stats["y_pred"],
            color="darkorange",
            linewidth=3,
            label=(f"Slope={stats['slope']:.2f} %/min\n"
                   f"Mean={stats['mean']:.1f} ± {stats['sd']:.1f}\n"
                   f"CV={stats['cv']:.1f}%"),
        )

        plt.title(
            f"{signal_col} — Set {i} ({dataset_label})\n"
            f"Original {original_duration:.1f}s | Used {new_duration:.1f}s"
        )
        plt.xlabel("Time (s)")
        plt.ylabel(f"{signal_col} (%)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        if save_plots:
            plt.savefig(
                os.path.join(results_path, f"{dataset_label}_{signal_col}_slope_set_{i}.png"),
                dpi=150,
                bbox_inches="tight",
            )
        if show_plots:
            plt.show()
        else:
            plt.close()

    # save results df
    results_df = pd.DataFrame(results_rows)
    csv_path = os.path.join(results_path, f"{dataset_label}_{signal_col}_slopes_results.csv")
    results_df.to_csv(csv_path, index=False)

    # -----------------------------------------------------------------
    # Across-set regression plots (Slope vs set, Mean vs set)
    # -----------------------------------------------------------------
    def _plot_trend(y_col_name: str, fig_name: str, line_color: str):
        if results_df.empty or y_col_name not in results_df.columns:
            return None

        X = np.array(results_df["Set"].values).reshape(-1, 1)
        y = results_df[y_col_name].values

        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        slope = float(model.coef_[0])
        r = float(np.corrcoef(X.flatten(), y)[0, 1]) if len(y) > 2 else np.nan

        plt.figure(figsize=(9, 5))
        plt.scatter(X.flatten(), y, color="black", s=90, label=y_col_name)
        plt.plot(
            X.flatten(), y_pred,
            color=line_color, linewidth=3,
            label=f"Slope={slope:.3f} per set\nr={r:.2f}"
        )
        plt.title(f"{y_col_name} — {dataset_label}")
        plt.xlabel("Set")
        plt.ylabel(y_col_name)
        plt.xticks(np.arange(1, int(results_df["Set"].max()) + 1))
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out_path = os.path.join(results_path, fig_name)
        if save_plots:
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close()

        return out_path

    slope_trend_path = _plot_trend(
        y_col_name=f"Slope {signal_col} (%/min)",
        fig_name=f"{dataset_label}_{signal_col}_slope_vs_set.png",
        line_color="darkorange",
    )

    mean_trend_path = _plot_trend(
        y_col_name=f"Mean {signal_col}",
        fig_name=f"{dataset_label}_{signal_col}_mean_vs_set.png",
        line_color="peru",
    )

    return {
        "dataset_label": dataset_label,
        "time_col": time_col,
        "signal_col": signal_col,
        "time_ranges": time_ranges,
        "results_df": results_df,
        "results_csv": csv_path,
        "slope_trend_plot": slope_trend_path,
        "mean_trend_plot": mean_trend_path,
    }


# ---------------------------------------------------------------------
# Convenience: run RAW + HAMPEL + UNIFORM in one call (optional)
# ---------------------------------------------------------------------
def run_nirs_slopes_suite(
    df_fyer_prepared_calibrated: pd.DataFrame,
    df_fyer_hampel_calibrated: pd.DataFrame | None,
    df_fyer_smoothed_calibrated: pd.DataFrame | None,
    df_qif_comments: pd.DataFrame,
    completed_sets: int,
    results_nirs: str,
    signal_col: str = "SmO2",
    start_seconds: float = 60,
    end_seconds: float = 5,
    short_set_fraction: float = 0.5,
    save_plots: bool = True,
    show_plots: bool = False,
) -> dict:
    out = {}

    out["raw"] = run_nirs_slopes_analysis(
        df_fyer=df_fyer_prepared_calibrated,
        df_qif_comments=df_qif_comments,
        completed_sets=completed_sets,
        results_path=results_nirs,
        dataset_label="raw",
        color="sienna",
        signal_col=signal_col,
        time_col="time_s",
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        short_set_fraction=short_set_fraction,
        save_plots=save_plots,
        show_plots=show_plots,
    )

    if df_fyer_hampel_calibrated is not None:
        out["hampel"] = run_nirs_slopes_analysis(
            df_fyer=df_fyer_hampel_calibrated,
            df_qif_comments=df_qif_comments,
            completed_sets=completed_sets,
            results_path=results_nirs,
            dataset_label="hampel",
            color="blue",
            signal_col=signal_col,
            time_col="time_I",
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            short_set_fraction=short_set_fraction,
            save_plots=save_plots,
            show_plots=show_plots,
        )

    if df_fyer_smoothed_calibrated is not None:
        out["uniform"] = run_nirs_slopes_analysis(
            df_fyer=df_fyer_smoothed_calibrated,
            df_qif_comments=df_qif_comments,
            completed_sets=completed_sets,
            results_path=results_nirs,
            dataset_label="uniform",
            color="green",
            signal_col=signal_col,
            time_col="time_I",
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            short_set_fraction=short_set_fraction,
            save_plots=save_plots,
            show_plots=show_plots,
        )

    return out
