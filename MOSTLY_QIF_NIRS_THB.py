"""
MOSTLY_QIF_NIRS_THB.py
======================

Simple THb-normalisation of NIRS signals for QIF studies.

Goal:
- For any NIRS dataframe that already contains calibrated:
    - HHb
    - O2Hb
    - THb
  compute:
    - HHb_over_THb = HHb / THb
    - O2Hb_over_THb = O2Hb / THb

Designed to work with the outputs from MOSTLY_QIF_NIRS_CALIBRATION:
    - df_fyer_prepared_calibrated
    - df_fyer_hampel_calibrated
    - df_fyer_smoothed_calibrated
    
Author: Filip & AI
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Core helper: add HHb/THb & O2Hb/THb columns
# ---------------------------------------------------------------------
def add_thb_normalised_columns(
    df: pd.DataFrame,
    hh_col: str = "HHb",
    o2_col: str = "O2Hb",
    thb_col: str = "THb",
    hh_new: str = "HHb_over_THb",
    o2_new: str = "O2Hb_over_THb",
) -> pd.DataFrame:
    """
    Return a copy of df with two extra columns:
        - HHb_over_THb = HHb / THb
        - O2Hb_over_THb = O2Hb / THb

    Simple algebra, no extra scaling. Handles division by zero as NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Calibrated NIRS dataframe (e.g. from NIRS_CALIBRATION).
    hh_col, o2_col, thb_col : str
        Column names for HHb, O2Hb, THb.
    hh_new, o2_new : str
        Names for the new ratio columns.

    Returns
    -------
    df_out : pd.DataFrame
        Copy of df with ratio columns appended (if possible).
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("add_thb_normalised_columns: df must be a non-empty DataFrame.")

    df_out = df.copy()

    # Check required columns
    missing = [c for c in [hh_col, o2_col, thb_col] if c not in df_out.columns]
    if missing:
        raise ValueError(
            "add_thb_normalised_columns: required columns missing.\n"
            f"Missing: {missing}\nAvailable: {df_out.columns.tolist()}"
        )

    # Ensure numeric
    for c in [hh_col, o2_col, thb_col]:
        df_out[c] = pd.to_numeric(df_out[c], errors="coerce")

    # Avoid division by 0: treat THb==0 as NaN in denominator
    denom = df_out[thb_col].replace(0, np.nan)

    df_out[hh_new] = df_out[hh_col] / denom
    df_out[o2_new] = df_out[o2_col] / denom

    return df_out


# ---------------------------------------------------------------------
# Convenience runner for your calibrated suite
# ---------------------------------------------------------------------
def run_thb_normalisation_suite(
    df_fyer_prepared_calibrated: pd.DataFrame | None = None,
    df_fyer_hampel_calibrated: pd.DataFrame | None = None,
    df_fyer_smoothed_calibrated: pd.DataFrame | None = None,
    hh_col: str = "HHb",
    o2_col: str = "O2Hb",
    thb_col: str = "THb",
) -> dict:
    """
    Apply THb normalisation (HHb/THb and O2Hb/THb) to up to three calibrated dfs:

        - df_fyer_prepared_calibrated
        - df_fyer_hampel_calibrated
        - df_fyer_smoothed_calibrated

    Returns
    -------
    out : dict
        {
          "params": {...},
          "df_fyer_prepared_calibrated_thb": <DataFrame or None>,
          "df_fyer_hampel_calibrated_thb":  <DataFrame or None>,
          "df_fyer_smoothed_calibrated_thb": <DataFrame or None>,
        }
    """
    out: dict[str, object] = {
        "params": {
            "hh_col": hh_col,
            "o2_col": o2_col,
            "thb_col": thb_col,
            "hh_new": "HHb_over_THb",
            "o2_new": "O2Hb_over_THb",
        }
    }

    # RAW prepared (time_s)
    if df_fyer_prepared_calibrated is not None:
        out["df_fyer_prepared_calibrated_thb"] = add_thb_normalised_columns(
            df_fyer_prepared_calibrated,
            hh_col=hh_col,
            o2_col=o2_col,
            thb_col=thb_col,
        )
    else:
        out["df_fyer_prepared_calibrated_thb"] = None

    # HAMPEL interpolated (time_I)
    if df_fyer_hampel_calibrated is not None:
        out["df_fyer_hampel_calibrated_thb"] = add_thb_normalised_columns(
            df_fyer_hampel_calibrated,
            hh_col=hh_col,
            o2_col=o2_col,
            thb_col=thb_col,
        )
    else:
        out["df_fyer_hampel_calibrated_thb"] = None

    # UNIFORM interpolated (time_I)
    if df_fyer_smoothed_calibrated is not None:
        out["df_fyer_smoothed_calibrated_thb"] = add_thb_normalised_columns(
            df_fyer_smoothed_calibrated,
            hh_col=hh_col,
            o2_col=o2_col,
            thb_col=thb_col,
        )
    else:
        out["df_fyer_smoothed_calibrated_thb"] = None

    return out


# ---------------------------------------------------------------------
# Optional: tiny self-test when run as script
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # Minimal smoke test (won't run in your notebook unless you execute the file)
    t = np.arange(0, 10, 1)
    demo = pd.DataFrame({
        "time_s": t,
        "HHb": np.linspace(0, 20, len(t)),
        "O2Hb": np.linspace(10, 30, len(t)),
        "THb": np.linspace(50, 60, len(t)),
    })
    demo_out = add_thb_normalised_columns(demo)
    print(demo_out.head())
