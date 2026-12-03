# MOSTLY_QIF_EMG_M_WAVE_CONCAT.py
"""
Concatenate a representative baseline (NMA) M-wave row with QIF set-by-set M-wave results.

Typical use-case (Study 1 QIF):
- You compute baseline activation quality from MVIC RMS (e.g., df_MVIC_RMS['Peak Bipolar RMS (mV)']).
- You compute baseline M-wave (NMA) results using MOSTLY_QIF_EMG_M_WAVE_NMA_2, producing df_m_wave_cv_amp
  (often keyed by "MVIC Set" and/or aligned indices).
- You compute QIF-set UT M-wave results using MOSTLY_QIF_M_WAVE_SETS, producing df_qif_m_wave_cv_amp
  (often keyed by "Set" or "UT Set").

This module:
1) Selects the representative baseline M-wave row from df_m_wave_cv_amp using the index of the best MVIC RMS.
2) Assigns baseline Set=0 and tags rows with a Source column.
3) Concatenates baseline + QIF results.
4) Optionally re-numbers Set to 0..N-1 for tidy downstream plotting.

EMG values are assumed to be in mV in both baseline and QIF results (labels already embedded in column names).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, Dict, Any

import pandas as pd


def select_top_mvic_index(
    df_MVIC_RMS: pd.DataFrame,
    rms_col: str = "Peak Bipolar RMS (mV)",
):
    """
    Return the index label (idxmax) for the highest MVIC RMS value.

    Parameters
    ----------
    df_MVIC_RMS : pd.DataFrame
        DataFrame containing MVIC RMS metrics.
    rms_col : str
        Column to use for selection. Default: 'Peak Bipolar RMS (mV)'.

    Returns
    -------
    top_idx
        Index label returned by Series.idxmax().
    """
    if rms_col not in df_MVIC_RMS.columns:
        raise KeyError(f"'{rms_col}' not found in df_MVIC_RMS columns: {list(df_MVIC_RMS.columns)}")
    s = df_MVIC_RMS[rms_col]
    if s.dropna().empty:
        raise ValueError(f"No finite values found in '{rms_col}'.")
    return s.idxmax()


def concat_representative_mwave(
    df_MVIC_RMS: pd.DataFrame,
    df_m_wave_cv_amp: pd.DataFrame,
    df_qif_m_wave_cv_amp: pd.DataFrame,
    rms_col: str = "Peak Bipolar RMS (mV)",
    baseline_set_value: int = 0,
    set_col: str = "Set",
    source_col: str = "Source",
    baseline_source_value: str = "NMA_baseline",
    qif_source_value: str = "QIF_UT",
    qif_set_col_candidates: Tuple[str, ...] = ("Set", "UT Set", "QIF Set", "MVIC Set"),
    baseline_set_col_candidates: Tuple[str, ...] = ("MVIC Set", "Set"),
    renumber_set_sequential: bool = True,
    save_csv: bool = False,
    results_dir: Optional[str] = None,
    filename: str = "M_wave_complete_results.csv",
) -> Dict[str, Any]:
    """
    Build the combined M-wave dataframe: baseline (Set=0) + QIF UT sets.

    Parameters
    ----------
    df_MVIC_RMS : pd.DataFrame
        MVIC RMS table used to choose the 'best activation' index (idxmax).
    df_m_wave_cv_amp : pd.DataFrame
        Baseline (NMA) combined dataframe containing latency/CV/amplitudes/AUCs.
        Must be indexable by the top_mvic_index from df_MVIC_RMS.
    df_qif_m_wave_cv_amp : pd.DataFrame
        QIF UT combined dataframe containing latency/CV/amplitudes/AUCs across sets.
    rms_col : str
        Column in df_MVIC_RMS used to pick representative MVIC.
    baseline_set_value : int
        Value to assign to baseline row in output set_col (default: 0).
    set_col : str
        Name of the set column in output (default: 'Set').
    source_col : str
        Column used to tag baseline vs QIF rows (default: 'Source').
    baseline_source_value : str
        Value for baseline source label.
    qif_source_value : str
        Value for QIF source label.
    qif_set_col_candidates : tuple[str]
        Candidate set column names to look for in df_qif_m_wave_cv_amp.
    baseline_set_col_candidates : tuple[str]
        Candidate set/key columns that may exist in the baseline row (to drop).
    renumber_set_sequential : bool
        If True, overwrite output 'Set' as 0..N-1 after concatenation.
        (Useful when QIF sets are not continuous or start at 1.)
    save_csv : bool
        If True, save the combined dataframe to results_dir/filename.
    results_dir : str | None
        Directory to save CSV. Required if save_csv=True.
    filename : str
        Output CSV filename.

    Returns
    -------
    dict
        - 'top_mvic_index'
        - 'top_M_wave_df'
        - 'df_M_wave_complete_results'
        - 'csv_path' (or None)
    """
    top_mvic_index = select_top_mvic_index(df_MVIC_RMS, rms_col=rms_col)

    # --- pull baseline row ---
    if top_mvic_index not in df_m_wave_cv_amp.index:
        raise KeyError(
            f"top_mvic_index={top_mvic_index} not found in df_m_wave_cv_amp.index. "
            f"If df_m_wave_cv_amp has a 'MVIC Set' column instead, set that as index first, e.g.:\n"
            f"df_m_wave_cv_amp = df_m_wave_cv_amp.set_index('MVIC Set')"
        )

    top_M_wave = df_m_wave_cv_amp.loc[top_mvic_index]
    top_M_wave_df = pd.DataFrame([top_M_wave]).copy()

    # Drop any baseline set-like columns to avoid duplicates, then create canonical set_col
    for c in baseline_set_col_candidates:
        if c in top_M_wave_df.columns and c != set_col:
            top_M_wave_df = top_M_wave_df.drop(columns=[c])

    top_M_wave_df[set_col] = int(baseline_set_value)
    top_M_wave_df[source_col] = baseline_source_value

    # --- prepare QIF df ---
    qif_df = df_qif_m_wave_cv_amp.copy()

    if set_col not in qif_df.columns:
        found = None
        for c in qif_set_col_candidates:
            if c in qif_df.columns:
                found = c
                break
        if found is None:
            raise KeyError(
                f"Could not find a set column in df_qif_m_wave_cv_amp. "
                f"Tried: {qif_set_col_candidates}. Found columns: {list(qif_df.columns)}"
            )
        qif_df = qif_df.rename(columns={found: set_col})

    qif_df[source_col] = qif_source_value

    # --- concat ---
    df_complete = pd.concat([top_M_wave_df, qif_df], ignore_index=True)

    if renumber_set_sequential:
        df_complete[set_col] = range(len(df_complete))

    csv_path = None
    if save_csv:
        if results_dir is None:
            raise ValueError("results_dir must be provided when save_csv=True.")
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, filename)
        df_complete.to_csv(csv_path, index=False)

    return {
        "top_mvic_index": top_mvic_index,
        "top_M_wave_df": top_M_wave_df,
        "df_M_wave_complete_results": df_complete,
        "csv_path": csv_path,
    }


def demo_usage() -> str:
    """Return a copy-pastable snippet showing typical usage in a notebook."""
    return (
        "import MOSTLY_QIF_EMG_M_WAVE_CONCAT as mw_concat\n\n"
        "# Inputs already computed elsewhere:\n"
        "# df_MVIC_RMS            -> MVIC RMS table with 'Peak Bipolar RMS (mV)'\n"
        "# df_m_wave_cv_amp       -> baseline combined (NMA) results\n"
        "# df_qif_m_wave_cv_amp   -> QIF UT combined results\n\n"
        "out = mw_concat.concat_representative_mwave(\n"
        "    df_MVIC_RMS=df_MVIC_RMS,\n"
        "    df_m_wave_cv_amp=df_m_wave_cv_amp,\n"
        "    df_qif_m_wave_cv_amp=df_qif_m_wave_cv_amp,\n"
        "    rms_col='Peak Bipolar RMS (mV)',\n"
        "    baseline_set_value=0,\n"
        "    renumber_set_sequential=True,\n"
        "    save_csv=True,\n"
        "    results_dir=results_ut,\n"
        "    filename='M_wave_complete_results.csv',\n"
        ")\n\n"
        "df_M_wave_complete_results = out['df_M_wave_complete_results']\n"
        "print('Top MVIC index:', out['top_mvic_index'])\n"
        "display(df_M_wave_complete_results.head())\n"
    )
