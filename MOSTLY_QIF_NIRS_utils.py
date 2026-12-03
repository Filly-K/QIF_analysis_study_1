import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d


# ---------------------------------------------------------------------
# 1) Renaming (your exact mapping)
# ---------------------------------------------------------------------
def rename_fyer_columns(df_fyer: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the exact FYER renaming mapping you use in your pipeline.
    Returns a NEW df (does not modify in-place).
    """
    df = df_fyer.copy()

    df.rename(columns={'Timestamp (seconds passed)': 'time_s'}, inplace=True)
    df.rename(columns={'SmO2': 'SmO2_filtered'}, inplace=True)
    df.rename(columns={'HBDiff': 'HbDiff_filtered'}, inplace=True)
    df.rename(columns={'SmO2 unfiltered': 'SmO2'}, inplace=True)
    df.rename(columns={'O2HB unfiltered': 'O2Hb'}, inplace=True)
    df.rename(columns={'HHb unfiltered': 'HHb'}, inplace=True)
    df.rename(columns={'THb unfiltered': 'THb'}, inplace=True)
    df.rename(columns={'HBDiff unfiltered': 'HbDiff'}, inplace=True)

    return df


def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Coerce specified columns to numeric (errors->NaN). Returns a new df.
    """
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ---------------------------------------------------------------------
# 2) Uniform filter (keep function name; change param names as requested)
# ---------------------------------------------------------------------
def apply_uniform_filter(df: pd.DataFrame, columns: list[str], uniform_size: int = 50) -> pd.DataFrame:
    """
    Apply a uniform filter to specified columns in a DataFrame.

    Parameters:
    - df: DataFrame containing the data
    - columns: list of column names to apply the filter on
    - uniform_size: window size (samples)

    Returns:
    - smoothed_df: DataFrame with smoothed values for specified columns
    """
    smoothed_df = df.copy()
    for column in columns:
        if column in smoothed_df.columns:
            smoothed_df[column] = uniform_filter1d(smoothed_df[column].astype(float), size=int(uniform_size))
    return smoothed_df


# ---------------------------------------------------------------------
# 3) Hampel filter (keep function name; change param names as requested)
# ---------------------------------------------------------------------
def hampel_filter(df: pd.DataFrame, column: str, hampel_size: int = 50, n_sigmas: float = 3) -> pd.Series:
    """
    Hampel filter: 3SD-ish outlier rule using MAD, replace outlier with window median.

    Parameters:
    - df: DataFrame containing the data
    - column: column to filter
    - hampel_size: half-window size (samples) (±hampel_size)
    - n_sigmas: threshold multiplier

    Returns:
    - filtered_series: pd.Series with outliers replaced
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame")

    x = pd.to_numeric(df[column], errors="coerce")
    filtered = x.copy()

    w = int(hampel_size)
    for i in range(w, len(x) - w):
        window = x.iloc[i - w : i + w + 1]
        median = np.nanmedian(window)
        mad = np.nanmedian(np.abs(window - median))

        if mad == 0 or np.isnan(mad):
            continue

        threshold = n_sigmas * mad
        if np.abs(x.iloc[i] - median) > threshold:
            filtered.iloc[i] = median

    return filtered


def apply_hampel_filter(df: pd.DataFrame, columns: list[str], hampel_size: int = 50, n_sigmas: float = 3) -> pd.DataFrame:
    """
    Convenience wrapper to apply hampel_filter to many columns.
    """
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = hampel_filter(out, c, hampel_size=hampel_size, n_sigmas=n_sigmas)
    return out


# ---------------------------------------------------------------------
# 4) Second-by-second interpolation (keep function name)
#    Adds time_I column, keeps time_s intact.
# ---------------------------------------------------------------------
def interpolate_data(df: pd.DataFrame, columns: list[str], time_column: str, new_time_array: np.ndarray) -> pd.DataFrame:
    """
    Interpolate specified columns in a DataFrame based on a new time array.
    Adds 'time_I' as the interpolated time axis.
    """
    interpolated_df = pd.DataFrame({'time_I': new_time_array})

    for column in columns:
        if column in df.columns:
            x = pd.to_numeric(df[time_column], errors="coerce").values
            y = pd.to_numeric(df[column], errors="coerce").values

            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 2:
                interpolated_df[column] = np.nan
            else:
                interpolated_df[column] = np.interp(interpolated_df['time_I'], x[mask], y[mask])

    return interpolated_df


# ---------------------------------------------------------------------
# 5) Visualization helper
# ---------------------------------------------------------------------
def plot_fyer_preprocessing_overlay(
    df_raw: pd.DataFrame,
    df_hampel_I: pd.DataFrame,
    df_uniform_I: pd.DataFrame,
    results_path: str,
    y_col: str = "SmO2",
    title: str | None = None,
    filename: str | None = None,
    show_plot: bool = True,
):
    """
    Plot raw (time_s) vs hampel-interpolated (time_I) vs uniform-interpolated (time_I).
    Saves to results_path.
    """
    os.makedirs(results_path, exist_ok=True)

    if title is None:
        title = f"{y_col} vs Time (raw vs Hampel vs Uniform)"
    if filename is None:
        filename = f"{y_col}_raw_hampel_uniform_full.png"

    fig = plt.figure(figsize=(12, 8))

    # raw
    if ("time_s" in df_raw.columns) and (y_col in df_raw.columns):
        plt.plot(df_raw["time_s"], df_raw[y_col], marker=",", linestyle="-", alpha=0.7, label=f"Raw {y_col}", color='sienna')

    # hampel interpolated
    if ("time_I" in df_hampel_I.columns) and (y_col in df_hampel_I.columns):
        plt.plot(df_hampel_I["time_I"], df_hampel_I[y_col], linestyle="-", label=f"Hampel+Interp {y_col}", color='blue')

    # uniform interpolated
    if ("time_I" in df_uniform_I.columns) and (y_col in df_uniform_I.columns):
        plt.plot(df_uniform_I["time_I"], df_uniform_I[y_col], linestyle="-", label=f"Uniform+Interp {y_col}", color='green')

    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel(y_col)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = os.path.join(results_path, filename)
    plt.savefig(out_path, dpi=150)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return out_path


# ---------------------------------------------------------------------
# 6) The wrapper you call from the notebook
# ---------------------------------------------------------------------
def run_fyer_preanalysis_pipeline(
    df_fyer: pd.DataFrame,
    results_path: str,
    uniform_size: int = 50,
    hampel_size: int = 50,
    n_sigmas: float = 3,
    do_interpolate: bool = True,
    do_plot: bool = True,
    show_plot: bool = True,
):
    """
    One-call FYER preprocessing:
    - rename columns (your mapping)
    - numeric coercion + sort
    - uniform filter (selected columns)
    - hampel filter (selected columns)
    - second-by-second interpolation adds time_I
    - optional overlay plot(s)

    Returns dict of dataframes.
    """

    # 1) rename + numeric
    df_prepared = rename_fyer_columns(df_fyer)
    numeric_cols = ["time_s", "SmO2", "O2Hb", "HHb", "THb", "HbDiff"]
    df_prepared = coerce_numeric(df_prepared, numeric_cols)
    df_prepared = df_prepared.dropna(subset=["time_s"]).sort_values("time_s").reset_index(drop=True)

    # core channels for filtering/interp
    core_cols = [c for c in ["SmO2", "O2Hb", "HHb", "THb", "HbDiff"] if c in df_prepared.columns]

    # 2) uniform + hampel
    df_smoothed = apply_uniform_filter(df_prepared, core_cols, uniform_size=uniform_size)
    df_hampel = apply_hampel_filter(df_prepared, core_cols, hampel_size=hampel_size, n_sigmas=n_sigmas)

    # 3) interpolation (second-by-second)
    df_smoothed_I = None
    df_hampel_I = None

    if do_interpolate:
        tmin = int(np.floor(df_prepared["time_s"].min()))
        tmax = int(np.ceil(df_prepared["time_s"].max()))
        new_time_array = np.arange(tmin, tmax + 1)

        df_smoothed_I = interpolate_data(df_smoothed, ["SmO2", "O2Hb", "HHb", "THb", "HbDiff"], "time_s", new_time_array)
        df_hampel_I = interpolate_data(df_hampel, ["SmO2", "O2Hb", "HHb", "THb", "HbDiff"], "time_s", new_time_array)

    # 4) plots (SmO2 by default; you can call again for THb etc.)
    saved = {}
    if do_plot and do_interpolate and (df_smoothed_I is not None) and (df_hampel_I is not None):
        saved["SmO2"] = plot_fyer_preprocessing_overlay(
            df_raw=df_prepared,
            df_hampel_I=df_hampel_I,
            df_uniform_I=df_smoothed_I,
            results_path=results_path,
            y_col="SmO2",
            filename="SmO2_raw_hampel_uniform_full.png",
            show_plot=show_plot,
        )
        if "THb" in df_prepared.columns:
            saved["THb"] = plot_fyer_preprocessing_overlay(
                df_raw=df_prepared,
                df_hampel_I=df_hampel_I,
                df_uniform_I=df_smoothed_I,
                results_path=results_path,
                y_col="THb",
                filename="THb_raw_hampel_uniform_full.png",
                show_plot=show_plot,
            )

    return {
        "df_fyer_prepared": df_prepared,
        "df_fyer_smoothed": df_smoothed,
        "df_fyer_hampel": df_hampel,
        "df_fyer_smoothed_interpolated": df_smoothed_I,
        "df_fyer_hampel_interpolated": df_hampel_I,
        "saved_plots": saved,
        "params": {
            "uniform_size": uniform_size,
            "hampel_size": hampel_size,
            "n_sigmas": n_sigmas,
            "do_interpolate": do_interpolate,
        },
    }


# ---------------------------------------------------------------------
# MAIN GUARD (optional)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("MOSTLY_QIF_NIRS_utils.py loaded. This module is meant to be imported.")
