"""
MOSTLY_EMG_M_WAVE_FULL_METRICS_SAFE.py

Utility module to:
1) Compute "Full" M-wave amplitude and AUC metrics in an input results DataFrame.
2) Create an "analysis-only" copy (e.g., remove baseline row, or drop first row).

Adds (if source columns exist):
- Proximal_Amplitude_Full (mV) = Proximal_Amplitude_First (mV) + Proximal_Amplitude_Second (mV)
- Proximal_AUC_Full            = Proximal_AUC_First + Proximal_AUC_Second
- Distal_Amplitude_Full (mV)   = Distal_Amplitude_First (mV) + Distal_Amplitude_Second (mV)
- Distal_AUC_Full              = Distal_AUC_First + Distal_AUC_Second
- Bipolar_Amplitude_Full (mV)  = Bipolar_Amplitude_First (mV) + Bipolar_Amplitude_Second (mV)
- Bipolar_AUC_Full             = Bipolar_AUC_First + Bipolar_AUC_Second

Key safety improvements vs older versions:
- DOES NOT mutate cfg objects passed by caller.
- Prevents accidental overwriting of CSV outputs (save_mode default = "error").
- Allows filename prefix/tagging to separate UT outputs from QIF outputs.
- Flexible creation of "analysis-only" copy.

Typical usage:

import MOSTLY_EMG_M_WAVE_FULL_METRICS_SAFE as mw_full

out = mw_full.run_emg_m_wave_full_metrics(
    df_results=df_M_wave_complete_results,
    results_dir=results_ut,
    set_col="Set",                   # or "MVIC Set" / "UT Trial"
    analysis_only_mode="drop_first", # or "drop_value" / "none"
    baseline_set_value=0,
    filename_prefix="UT_",
    output_tag="Study2",
    save_csv=True,
    save_mode="error",
)

df_full = out["df_full"]
df_analysis_only = out["df_analysis_only"]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


__all__ = [
    "EMGMWaveFullMetricsConfig",
    "add_full_metrics",
    "make_analysis_only_copy",
    "run_emg_m_wave_full_metrics",
]


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass(frozen=False)
class EMGMWaveFullMetricsConfig:
    """Config for full-metric computation + saving."""
    set_col: str = "Set"
    baseline_set_value: int = 0

    # How to build analysis-only copy:
    # - "drop_first": drop first row (simple)
    # - "drop_value": drop rows where set_col == baseline_set_value
    # - "none": do not drop anything
    analysis_only_mode: str = "drop_first"

    # Saving controls
    save_csv: bool = False
    filename_full: str = "M_wave_complete_results_with_full_metrics.csv"
    filename_analysis_only: str = "M_wave_complete_results_ANALYSIS_ONLY_with_full_metrics.csv"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_row_sum(a: pd.Series, b: pd.Series) -> pd.Series:
    """
    Row-wise sum that yields NaN only if BOTH inputs are NaN.
    - If one is NaN and the other numeric => returns the numeric.
    """
    out = a.add(b, fill_value=0)
    both_nan = a.isna() & b.isna()
    out[both_nan] = np.nan
    return out


def _resolve_filename(base: str, *, filename_prefix: Optional[str], output_tag: Optional[str]) -> str:
    """
    Apply optional prefix/tag:
      base="file.csv", prefix="UT_", tag="Study2" -> "UT_file_Study2.csv"
    """
    prefix = filename_prefix or ""
    tag = f"_{output_tag}" if output_tag else ""

    stem, ext = os.path.splitext(base)
    return f"{prefix}{stem}{tag}{ext}"


def _handle_existing(path: str, *, save_mode: str, verbose: bool) -> bool:
    """
    Returns True if we should write file, False if we should skip.
    save_mode:
      - "overwrite": always write
      - "skip": don't write if exists
      - "error": raise if exists
    """
    if not os.path.exists(path):
        return True

    if save_mode == "overwrite":
        return True
    if save_mode == "skip":
        if verbose:
            print(f"⚠ File exists, skipping save: {path}")
        return False
    if save_mode == "error":
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    raise ValueError("save_mode must be one of: 'overwrite', 'skip', 'error'")


def _coerce_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series([np.nan] * len(df))


# -----------------------------------------------------------------------------
# Core: add full metrics
# -----------------------------------------------------------------------------

def add_full_metrics(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute Full amplitude/AUC columns (if required columns exist).

    Returns:
      (df_out, missing_requirements)
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    df_out = df if inplace else df.copy()
    missing: List[str] = []

    requirements = {
        "Proximal_Amplitude_Full (mV)": ("Proximal_Amplitude_First (mV)", "Proximal_Amplitude_Second (mV)"),
        "Proximal_AUC_Full": ("Proximal_AUC_First", "Proximal_AUC_Second"),
        "Distal_Amplitude_Full (mV)": ("Distal_Amplitude_First (mV)", "Distal_Amplitude_Second (mV)"),
        "Distal_AUC_Full": ("Distal_AUC_First", "Distal_AUC_Second"),
        "Bipolar_Amplitude_Full (mV)": ("Bipolar_Amplitude_First (mV)", "Bipolar_Amplitude_Second (mV)"),
        "Bipolar_AUC_Full": ("Bipolar_AUC_First", "Bipolar_AUC_Second"),
    }

    added: List[str] = []

    for new_col, (c1, c2) in requirements.items():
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


# -----------------------------------------------------------------------------
# Analysis-only copy
# -----------------------------------------------------------------------------

def make_analysis_only_copy(
    df: pd.DataFrame,
    *,
    set_col: str = "Set",
    baseline_set_value: int = 0,
    mode: str = "drop_first",
) -> pd.DataFrame:
    """
    Create an "analysis-only" copy.

    mode:
      - "drop_first": drop first row
      - "drop_value": drop rows where df[set_col] == baseline_set_value (numeric coercion)
      - "none": no filtering
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if df.empty:
        return df.copy()

    mode = str(mode).lower().strip()

    if mode == "none":
        return df.copy()

    if mode == "drop_first":
        if len(df) <= 1:
            return df.iloc[0:0].copy()  # empty but same columns
        return df.iloc[1:].reset_index(drop=True)

    if mode == "drop_value":
        if set_col not in df.columns:
            # fallback: behave like drop_first
            if len(df) <= 1:
                return df.iloc[0:0].copy()
            return df.iloc[1:].reset_index(drop=True)

        s = pd.to_numeric(df[set_col], errors="coerce")
        return df.loc[s != float(baseline_set_value)].reset_index(drop=True)

    raise ValueError("mode must be one of: 'drop_first', 'drop_value', 'none'")


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run_emg_m_wave_full_metrics(
    df_results: pd.DataFrame,
    *,
    results_dir: Optional[str] = None,
    cfg: Optional[EMGMWaveFullMetricsConfig] = None,

    # Allow direct overrides (do NOT mutate cfg passed in)
    set_col: Optional[str] = None,
    baseline_set_value: Optional[int] = None,
    analysis_only_mode: Optional[str] = None,

    # Saving controls
    save_csv: Optional[bool] = None,
    save_mode: str = "error",  # "error" | "skip" | "overwrite"

    # Naming controls to prevent collisions
    filename_prefix: Optional[str] = None,  # e.g. "UT_" or "QIF_"
    output_tag: Optional[str] = None,        # e.g. "Study2", "UT", "V1"

    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Compute Full M-wave metrics and create analysis-only copy.

    Returns dict:
      {
        "df_full": DataFrame,
        "df_analysis_only": DataFrame,
        "missing_requirements": list[str],
        "csv_full": str|None,
        "csv_analysis_only": str|None,
        "effective_cfg": EMGMWaveFullMetricsConfig
      }
    """
    if not isinstance(df_results, pd.DataFrame):
        raise TypeError("df_results must be a pandas DataFrame")

    base_cfg = cfg or EMGMWaveFullMetricsConfig()

    eff_cfg = replace(
        base_cfg,
        set_col=(set_col if set_col is not None else base_cfg.set_col),
        baseline_set_value=(baseline_set_value if baseline_set_value is not None else base_cfg.baseline_set_value),
        analysis_only_mode=(analysis_only_mode if analysis_only_mode is not None else base_cfg.analysis_only_mode),
    )

    # decide saving
    if save_csv is None:
        eff_cfg.save_csv = bool(results_dir) and bool(base_cfg.save_csv)  # only if cfg wanted it
        # If cfg.save_csv default False, user must opt-in via save_csv=True
    else:
        eff_cfg.save_csv = bool(save_csv)

    # 1) full metrics
    df_full, missing = add_full_metrics(df_results, inplace=False, verbose=verbose)

    # 2) analysis-only copy
    df_analysis_only = make_analysis_only_copy(
        df_full,
        set_col=eff_cfg.set_col,
        baseline_set_value=eff_cfg.baseline_set_value,
        mode=eff_cfg.analysis_only_mode,
    )

    # 3) save
    csv_full = None
    csv_analysis_only = None

    if eff_cfg.save_csv:
        if not results_dir:
            raise ValueError("results_dir must be provided when save_csv=True")
        _ensure_dir(results_dir)

        fname_full = _resolve_filename(eff_cfg.filename_full, filename_prefix=filename_prefix, output_tag=output_tag)
        fname_only = _resolve_filename(eff_cfg.filename_analysis_only, filename_prefix=filename_prefix, output_tag=output_tag)

        csv_full = os.path.join(results_dir, fname_full)
        csv_analysis_only = os.path.join(results_dir, fname_only)

        if _handle_existing(csv_full, save_mode=save_mode, verbose=verbose):
            df_full.to_csv(csv_full, index=False)
            if verbose:
                print(f"✓ Saved: {csv_full}")

        if _handle_existing(csv_analysis_only, save_mode=save_mode, verbose=verbose):
            df_analysis_only.to_csv(csv_analysis_only, index=False)
            if verbose:
                print(f"✓ Saved: {csv_analysis_only}")

    if verbose:
        print("\n" + "=" * 70)
        print("M-WAVE FULL METRICS COMPLETE (SAFE MODULE)")
        print(f"Rows (full): {len(df_full)}")
        print(f"Rows (analysis-only): {len(df_analysis_only)}")
        print(f"analysis_only_mode: {eff_cfg.analysis_only_mode}")
        print("=" * 70)

    return {
        "df_full": df_full,
        "df_analysis_only": df_analysis_only,
        "missing_requirements": missing,
        "csv_full": csv_full,
        "csv_analysis_only": csv_analysis_only,
        "effective_cfg": eff_cfg,
    }
