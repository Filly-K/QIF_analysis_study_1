"""MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS.py

Small utility module to:
1) Compute "Full" M-wave amplitude and AUC metrics in df_M_wave_complete_results.
2) Create a QIF-only copy with the baseline row removed (Set == baseline_set_value)
   OR simply by dropping the first row (drop_first_row=True).

Adds (if source columns exist):
- Proximal_Amplitude_Full (mV) = Proximal_Amplitude_First (mV) + Proximal_Amplitude_Second (mV)
- Proximal_AUC_Full            = Proximal_AUC_First + Proximal_AUC_Second
- Distal_Amplitude_Full (mV)   = Distal_Amplitude_First (mV) + Distal_Amplitude_Second (mV)
- Distal_AUC_Full              = Distal_AUC_First + Distal_AUC_Second

Typical notebook usage:

import MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS as m_wave_full

out = m_wave_full.run_emg_m_wave_full_metrics(
    df_M_wave_complete_results=df_M_wave_complete_results,
    set_col="Set",
    baseline_set_value=0,
    drop_first_row=True,   # literally drop first row
    results_ut=results_ut,
    save_csv=True,
    verbose=True,
)

df_M_wave_complete_results_full = out["df_full"]
df_M_wave_complete_results_qif  = out["df_qif_only"]
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass
class EMGMWaveFullMetricsConfig:
    """Config for full-metric computation."""
    set_col: str = "Set"
    baseline_set_value: int = 0
    drop_first_row: bool = True
    save_csv: bool = False
    filename_full: str = "M_wave_complete_results_with_full_metrics.csv"
    filename_qif_only: str = "M_wave_complete_results_QIF_only_with_full_metrics.csv"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_row_sum(a: pd.Series, b: pd.Series) -> pd.Series:
    """Row-wise sum that yields NaN only if both inputs are NaN."""
    # add(..., fill_value=0) would convert single-NaN rows to numeric; we want that.
    out = a.add(b, fill_value=0)
    both_nan = a.isna() & b.isna()
    out[both_nan] = np.nan
    return out


def add_full_metrics(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Compute Full amplitude/AUC columns (if required columns exist)."""
    df_out = df if inplace else df.copy()
    missing: List[str] = []

    req = {
        "Proximal_Amplitude_Full (mV)": ("Proximal_Amplitude_First (mV)", "Proximal_Amplitude_Second (mV)"),
        "Proximal_AUC_Full": ("Proximal_AUC_First", "Proximal_AUC_Second"),
        "Distal_Amplitude_Full (mV)": ("Distal_Amplitude_First (mV)", "Distal_Amplitude_Second (mV)"),
        "Distal_AUC_Full": ("Distal_AUC_First", "Distal_AUC_Second"),
        "Bipolar_Amplitude_Full (mV)": ("Bipolar_Amplitude_First (mV)", "Bipolar_Amplitude_Second (mV)"),
        "Bipolar_AUC_Full": ("Bipolar_AUC_First", "Bipolar_AUC_Second"),
    }

    added = []
    for new_col, (c1, c2) in req.items():
        if c1 not in df_out.columns or c2 not in df_out.columns:
            missing.append(f"{new_col} requires: {c1}, {c2}")
            continue

        s1 = pd.to_numeric(df_out[c1], errors="coerce")
        s2 = pd.to_numeric(df_out[c2], errors="coerce")
        df_out[new_col] = _safe_row_sum(s1, s2)
        added.append(new_col)

    if verbose:
        if added:
            print("✓ Added Full M-wave metrics:")
            for c in added:
                print(f"  - {c}")
        else:
            print("⚠ No Full M-wave metrics added (missing required columns).")

        if missing:
            print("⚠ Missing requirements:")
            for m in missing:
                print(f"  - {m}")

    return df_out, missing


def make_qif_only_copy(
    df: pd.DataFrame,
    *,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    drop_first_row: bool = True,
) -> pd.DataFrame:
    """Return a QIF-only copy (baseline removed)."""
    if len(df) == 0:
        return df.copy()

    if drop_first_row:
        return df.iloc[1:].reset_index(drop=True)

    if set_col in df.columns:
        return df[df[set_col] != baseline_set_value].reset_index(drop=True)

    # fallback
    return df.iloc[1:].reset_index(drop=True)


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run_emg_m_wave_full_metrics(
    df_M_wave_complete_results: pd.DataFrame,
    *,
    results_ut: Optional[str] = None,
    cfg: Optional[EMGMWaveFullMetricsConfig] = None,
    metrics: Optional[List[str]] = None,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    drop_first_row: bool = True,
    show: bool = True,   # kept for signature consistency (no figures in this module)
    save: bool = True,   # kept for signature consistency (controls save_csv if save_csv not specified)
    save_csv: Optional[bool] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """    Compute Full M-wave metrics + create QIF-only copy.

    Returns:
        {
          "df_full": pd.DataFrame,
          "df_qif_only": pd.DataFrame,
          "missing_requirements": list[str],
          "csv_full": str|None,
          "csv_qif_only": str|None
        }
    """
    if not isinstance(df_M_wave_complete_results, pd.DataFrame):
        raise TypeError("df_M_wave_complete_results must be a pandas DataFrame")

    cfg = cfg or EMGMWaveFullMetricsConfig()

    # allow explicit args to override cfg
    cfg.set_col = set_col
    cfg.baseline_set_value = baseline_set_value
    cfg.drop_first_row = drop_first_row

    if save_csv is None:
        cfg.save_csv = bool(save) and bool(results_ut)  # default behaviour
    else:
        cfg.save_csv = bool(save_csv)

    # metrics arg is accepted for forward compatibility; currently unused
    _ = metrics
    _ = show  # no plots here, but keep signature stable

    df_full, missing = add_full_metrics(df_M_wave_complete_results, inplace=False, verbose=verbose)

    df_qif_only = make_qif_only_copy(
        df_full,
        set_col=cfg.set_col,
        baseline_set_value=cfg.baseline_set_value,
        drop_first_row=cfg.drop_first_row,
    )

    csv_full = None
    csv_qif = None
    if cfg.save_csv:
        if not results_ut:
            raise ValueError("results_ut must be provided when save_csv=True")
        _ensure_dir(results_ut)

        csv_full = os.path.join(results_ut, cfg.filename_full)
        csv_qif = os.path.join(results_ut, cfg.filename_qif_only)

        df_full.to_csv(csv_full, index=False)
        df_qif_only.to_csv(csv_qif, index=False)

        if verbose:
            print(f"✓ Saved: {csv_full}")
            print(f"✓ Saved: {csv_qif}")

    if verbose:
        print("\n" + "=" * 70)
        print("M-WAVE FULL METRICS COMPLETE")
        print(f"Rows (full): {len(df_full)}")
        print(f"Rows (QIF-only): {len(df_qif_only)}")
        print("=" * 70)

    return {
        "df_full": df_full,
        "df_qif_only": df_qif_only,
        "missing_requirements": missing,
        "csv_full": csv_full,
        "csv_qif_only": csv_qif,
    }
