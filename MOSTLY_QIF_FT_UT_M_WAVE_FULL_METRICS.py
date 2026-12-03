"""
MOSTLY_QIF_FT_UT_M_WAVE_FULL_METRICS
------------------------------------------------------------
Study 2 helper module: compute "Full" M-wave metrics for FT/UT outputs.

Purpose:
- Operates on df_ft_ut_m_wave_cv_amp (your df_m_wave_cv_amp output)
- Adds Full amplitude/AUC columns:
    Amplitude_Full = Amplitude_First + Amplitude_Second
    AUC_Full       = AUC_First + AUC_Second
- Saves results to results_paths['results_ut'] (or other keys)

Expected columns (if present):
- Proximal_Amplitude_First (mV), Proximal_Amplitude_Second (mV)
- Proximal_AUC_First, Proximal_AUC_Second
- Distal_Amplitude_First (mV), Distal_Amplitude_Second (mV)
- Distal_AUC_First, Distal_AUC_Second
- Optional bipolar equivalents

This module does NOT merge baseline/QIF sets — it only enriches an existing df.
"""

from __future__ import annotations

import os
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Core: add Full metrics
# =============================================================================

def add_full_metrics(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    verbose: bool = True,
    include_bipolar: Optional[bool] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Adds *_Full columns where possible.

    Full definition:
      Amplitude_Full = Amplitude_First + Amplitude_Second
      AUC_Full       = AUC_First + AUC_Second

    include_bipolar:
      - None: infer from presence of Bipolar columns
      - True: attempt bipolar, report missing if not present
      - False: skip bipolar even if present
    """
    df_out = df if inplace else df.copy()
    missing: List[str] = []

    # infer bipolar availability
    if include_bipolar is None:
        include_bipolar = any(c.startswith("Bipolar_") for c in df_out.columns)

    specs = [
        # Proximal
        ("Proximal_Amplitude_Full (mV)", "Proximal_Amplitude_First (mV)", "Proximal_Amplitude_Second (mV)"),
        ("Proximal_AUC_Full",            "Proximal_AUC_First",            "Proximal_AUC_Second"),
        # Distal
        ("Distal_Amplitude_Full (mV)",   "Distal_Amplitude_First (mV)",   "Distal_Amplitude_Second (mV)"),
        ("Distal_AUC_Full",             "Distal_AUC_First",              "Distal_AUC_Second"),
    ]

    if include_bipolar:
        specs.extend([
            ("Bipolar_Amplitude_Full (mV)", "Bipolar_Amplitude_First (mV)", "Bipolar_Amplitude_Second (mV)"),
            ("Bipolar_AUC_Full",            "Bipolar_AUC_First",            "Bipolar_AUC_Second"),
        ])

    for out_col, c1, c2 in specs:
        if c1 in df_out.columns and c2 in df_out.columns:
            df_out[out_col] = pd.to_numeric(df_out[c1], errors="coerce") + pd.to_numeric(df_out[c2], errors="coerce")
        else:
            missing_bits = []
            if c1 not in df_out.columns:
                missing_bits.append(c1)
            if c2 not in df_out.columns:
                missing_bits.append(c2)
            missing.append(f"{out_col}: missing {', '.join(missing_bits)}")

    if verbose:
        if missing:
            print("⚠ FT/UT Full-metrics: some outputs skipped due to missing inputs:")
            for m in missing:
                print("  -", m)
        else:
            print("✓ FT/UT Full-metrics: added Full amplitude/AUC columns.")

    return df_out, missing


# =============================================================================
# Runner: module-style entry point
# =============================================================================

def run_ft_ut_full_metrics(
    *,
    df_ft_ut_m_wave_cv_amp: pd.DataFrame,
    results_paths: Dict[str, str],
    results_key: str = "results_ut",
    dataset_name: str = "FT_UT_MWAVE",
    save: bool = True,
    save_csv: bool = True,
    include_bipolar: Optional[bool] = None,
    inplace: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Module-style runner.

    Saves:
      {results_dir}/{dataset_name}_ALL_latency_cv_amp_auc_FULL.csv

    Returns dict:
      {
        "df_ft_ut_m_wave_cv_amp_full": <DataFrame>,
        "missing": <list>,
        "results_dir": <str>,
        "out_csv": <str or None>
      }
    """
    results_dir = results_paths.get(results_key, results_paths.get("results_main", ""))
    if not results_dir:
        raise ValueError(f"Could not resolve results directory from results_paths using key '{results_key}'.")

    os.makedirs(results_dir, exist_ok=True)

    df_full, missing = add_full_metrics(
        df_ft_ut_m_wave_cv_amp,
        inplace=inplace,
        verbose=verbose,
        include_bipolar=include_bipolar,
    )

    out_csv = None
    if save and save_csv:
        out_csv = os.path.join(results_dir, f"{dataset_name}_ALL_latency_cv_amp_auc_FULL.csv")
        df_full.to_csv(out_csv, index=False)
        if verbose:
            print(f"✓ Saved: {out_csv}")

    return {
        "df_ft_ut_m_wave_cv_amp_full": df_full,
        "missing": missing,
        "results_dir": results_dir,
        "out_csv": out_csv,
    }
