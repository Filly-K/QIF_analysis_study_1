
# MOSTLY_QIF_QIF_SETS_UT.py
"""
QIF SETS – Unpotentiated Twitch (UT) analysis wrapper.

Purpose
-------
Analyze UTs embedded within QIF sets using df_qif + df_qif_comments.

- Extracts UT windows using comment labels: UT_{i}_start / UT_{i}_end
- Delegates physiology/metric computation to MOSTLY_QIF_UT_CORE.analyze_ut_window_monster()
  (same core used by FT_UT and NMA_UT).
- Optionally evaluates arm-position validity if a checker callable is provided.
- Saves:
    1) QIF_UT_results.csv        (per QIF UT set, MVIC Set = 1..N)
    2) UT_results_full.csv       (baseline NMA representative row + QIF UT rows,
                                 MVIC Set re-indexed 0..N with baseline=0)

IMPORTANT
---------
Downstream analysis relies on the ORIGINAL column names historically used in the monolith.
This module guarantees those columns exist and preserves their names. It may add extra
columns (from UT_CORE) but will not rename or remove the original ones.

Import/reload
-------------
Designed to be importlib.reload()-friendly: no global caches.
"""

from __future__ import annotations

import os
from typing import Dict, Any, Optional, Tuple, List, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from MOSTLY_QIF_UT_CORE_2 import analyze_ut_window_monster


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def _resolve_set_params(
    set_idx: int,
    overrides: Optional[Dict[int, Dict[str, Any]]],
    defaults: Dict[str, Any],
) -> Dict[str, Any]:
    out = dict(defaults)
    if overrides and set_idx in overrides:
        for k, v in overrides[set_idx].items():
            if v is not None:
                out[k] = v
    return out


def extract_qif_ut_time_ranges(
    df_qif_comments: pd.DataFrame,
    *,
    comment_col: str = "comments",
    time_col: str = "time_s",
) -> Dict[int, Tuple[float, float]]:
    """
    Extract sequential UT_{i}_start/UT_{i}_end segments from df_qif_comments.

    Returns dict: {set_idx: (t_start, t_end)} with set_idx starting at 1.
    """
    if df_qif_comments is None or df_qif_comments.empty:
        return {}

    # robust comment col
    if comment_col not in df_qif_comments.columns:
        for c in ["comment", "Comment", "Comments", "Text", "text"]:
            if c in df_qif_comments.columns:
                comment_col = c
                break
        else:
            raise ValueError("No comment text column found in df_qif_comments.")

    if time_col not in df_qif_comments.columns:
        raise ValueError(f"df_qif_comments must contain '{time_col}' column.")

    dfc = df_qif_comments.copy()
    dfc[comment_col] = dfc[comment_col].astype(str).str.strip()
    if dfc[time_col].dtype == "object":
        dfc[time_col] = pd.to_numeric(dfc[time_col], errors="coerce")

    out: Dict[int, Tuple[float, float]] = {}
    i = 1
    while True:
        start_label = f"UT_{i}_start"
        end_label = f"UT_{i}_end"

        s = dfc.loc[dfc[comment_col] == start_label, time_col]
        e = dfc.loc[dfc[comment_col] == end_label, time_col]

        if s.empty or e.empty:
            break

        t1 = float(s.iloc[0])
        t2 = float(e.iloc[0])

        if not (np.isfinite(t1) and np.isfinite(t2)) or t2 <= t1:
            break

        out[i] = (t1, t2)
        i += 1

    return out


def extract_qif_ut_window(
    df_qif: pd.DataFrame,
    *,
    t1: float,
    t2: float,
    time_col: str = "time_s",
) -> Optional[pd.DataFrame]:
    if df_qif is None or df_qif.empty:
        return None
    if time_col not in df_qif.columns:
        raise ValueError(f"df_qif must contain '{time_col}' column.")
    out = df_qif[(df_qif[time_col] >= float(t1)) & (df_qif[time_col] <= float(t2))].copy()
    return out if not out.empty else None


# -----------------------------------------------------------------------------
# Plotting (matches NMA_UT style; plots BOTH primary onset and fallback onset always if present)
# -----------------------------------------------------------------------------

def plot_qif_ut(
    df_rep: pd.DataFrame,
    metrics: Dict[str, Any],
    dbg: Dict[str, Any],
    *,
    results_ut: Optional[str] = None,
    dataset_name: str = "QIF_UT",
    set_idx: int = 1,
    save_plots: bool = True,
    show_plots: bool = True,
):

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(df_rep["time_s"], df_rep["Corrected Torque (Nm)"], lw=1.4, label="Corrected Torque", color="navy")

    # Baseline shading
    n_baseline = int(metrics.get("_n_baseline", 10))
    baseline_start_time = float(df_rep["time_s"].iloc[0])
    baseline_end_time = float(df_rep["time_s"].iloc[min(max(n_baseline - 1, 0), len(df_rep) - 1)])
    ax1.axvspan(
        baseline_start_time,
        baseline_end_time,
        alpha=0.25,
        color="sandybrown",
        label=f"Baseline Window (n={n_baseline})",
    )

    # Primary onset
    onset_t = float(metrics.get("Onset_Time_s", np.nan))
    onset_method = str(metrics.get("Onset_Method", ""))
    if np.isfinite(onset_t):
        ax1.axvline(onset_t, color="limegreen", ls=":", lw=2.5, label=f"Onset ({onset_method})", zorder=6)

    # Fallback onset (always plot if computed)
    fb_t = float(metrics.get("Onset_Time_Fallback_s", np.nan))
    fb_method = str(metrics.get("Onset_Method_Fallback", ""))
    if np.isfinite(fb_t):
        ax1.axvline(fb_t, color="green", ls="--", lw=1.6, alpha=0.85, label=f"Onset (Fallback: {fb_method})", zorder=5)

    # Peak/reset/half
    peak_t = float(metrics.get("Peak_Time_s", np.nan))
    reset_t = float(metrics.get("Reset_Time_s", np.nan))
    half_t = float(metrics.get("HalfRelax_Time_s", np.nan))

    if np.isfinite(peak_t):
        ax1.axvline(peak_t, color="black", ls="--", lw=1.3, label="Peak")

    if np.isfinite(dbg.get("reset_cap_s", np.nan)) and np.isfinite(peak_t):
        ax1.axvline(peak_t + float(dbg["reset_cap_s"]), color="grey", ls=":", lw=1.1, alpha=0.8, label="Reset cap")

    reset_stage = str(metrics.get("Reset_Stage", ""))
    reset_reached = bool(metrics.get("Reset_Reached", False))
    if np.isfinite(reset_t):
        reset_label = f"Reset ({reset_stage})" if reset_reached else "Reset NOT reached"
        ax1.axvline(reset_t, color="darkred", ls="-", lw=1.3, label=reset_label)

    if np.isfinite(half_t):
        half_ms = float(metrics.get("Relaxation 1/2 time (ms)", np.nan))
        ax1.axvline(half_t, color="orange", ls="--", lw=1.2, label=f"½-Relax ({half_ms:.1f} ms)")

    # validity title tag if present
    validity = str(metrics.get("Validity", "")).strip()
    title = f"{dataset_name} – QIF UT Set {set_idx}"
    if validity and validity.lower() not in {"nan", "none", ""} and validity != "VALID":
        title += f" [{validity}]"

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Torque (Nm)")
    ax1.set_title(title, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9, loc="upper right")

    # stim overlay
    if "Stimulator" in df_rep.columns:
        ax2 = ax1.twinx()
        ax2.plot(df_rep["time_s"], df_rep["Stimulator"], color="firebrick", lw=0.7, alpha=0.6)
        ax2.set_ylabel("Stimulator (V)", color="firebrick")
        ax2.set_ylim(0, 9)

    plt.tight_layout()

    if save_plots and results_ut:
        os.makedirs(results_ut, exist_ok=True)
        fig_path = os.path.join(results_ut, f"{dataset_name}_QIFSet_{set_idx}.png")
        plt.savefig(fig_path, dpi=150)

    if show_plots:
        plt.show()

    plt.close()


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def analyze_qif_sets_ut(
    *,
    df_qif: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    df_nma_ut_best: Optional[pd.DataFrame],  # single-row baseline representative (already selected)
    results_ut: str,
    dataset_name: str,
    visit: Optional[str] = None,
    participant_code: Optional[str] = None,

    # optional validity checker (keeps original columns)
    check_arm_position_validity: Optional[
        Callable[[pd.DataFrame], Tuple[bool, float, float, str]]
    ] = None,

    # per-set overrides (keyed by UT set index 1..N)
    onset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    duration_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    reset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,

    # core controls (passed to UT_CORE)
    baseline_window: int = 10,
    onset_2nd_deriv_window: int = 5,
    onset_2nd_deriv_threshold: float = 3.0,
    torque_threshold_nm: float = 2.0,
    stim_threshold_v: float = 4.9,
    max_onset_lag_s: float = 0.2,
    min_pre_peak_gap_s: float = 0.005,
    baseline_tail_frac: float = 0.2,
    baseline_tail_min_n: int = 10,

    # reset controls
    reset_window_mult: float = 5.0,
    min_cap_s: float = 0.20,
    max_cap_s: float = 0.60,
    strict_grace_frac: float = 0.6,
    tol_mult: float = 0.02,
    tol_floor_nm: float = 0.05,
    hold_duration_s: float = 0.03,

    # duration guard
    min_duration_s: float = 0.01,
    max_duration_s: float = 10.0,

    # IO / plotting
    save_csv: bool = True,
    save_plots: bool = True,
    show_plots: bool = True,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Returns:
      df_qif_ut_results: per-QIF UT set results (saved as QIF_UT_results.csv)
      df_ut_results_full: merged baseline NMA representative + QIF UT results (saved as UT_results_full.csv)
    """

    os.makedirs(results_ut, exist_ok=True)

    if df_qif is None or df_qif.empty:
        print("⚠️ df_qif is empty or None – no QIF UT analysis performed.")
        return None, None

    # defensive numeric conversion
    df_qif = df_qif.copy()
    if "time_s" in df_qif.columns and df_qif["time_s"].dtype == "object":
        df_qif["time_s"] = pd.to_numeric(df_qif["time_s"], errors="coerce")
    for col in ["Torque (Nm)", "Stimulator"]:
        if col in df_qif.columns and df_qif[col].dtype == "object":
            df_qif[col] = pd.to_numeric(df_qif[col], errors="coerce")

    # extract UT windows
    qif_ut_ranges = extract_qif_ut_time_ranges(df_qif_comments)
    if not qif_ut_ranges:
        print("⚠️ No UT_{i}_start/end segments found in df_qif_comments.")
        return None, None

    print(f"Detected QIF UT sets: {list(qif_ut_ranges.keys())}")
    for k, (t1, t2) in qif_ut_ranges.items():
        print(f"  UT_{k}: {t1:.3f} → {t2:.3f} s (Δt={t2-t1:.3f}s)")

    # defaults for override dictionaries
    onset_defaults = dict(
        stim_threshold_v=float(stim_threshold_v),
        torque_threshold_nm=float(torque_threshold_nm),
        max_onset_lag_s=float(max_onset_lag_s),
        min_pre_peak_gap_s=float(min_pre_peak_gap_s),
    )
    duration_defaults = dict(
        min_duration_s=float(min_duration_s),
        max_duration_s=float(max_duration_s),
    )
    reset_defaults = dict(
        reset_window_mult=float(reset_window_mult),
        min_cap_s=float(min_cap_s),
        max_cap_s=float(max_cap_s),
        strict_grace_frac=float(strict_grace_frac),
        tol_mult=float(tol_mult),
        tol_floor_nm=float(tol_floor_nm),
        hold_duration_s=float(hold_duration_s),
    )

    results: List[Dict[str, Any]] = []

    for set_idx, (t1, t2) in qif_ut_ranges.items():
        df_win = extract_qif_ut_window(df_qif, t1=t1, t2=t2)
        if df_win is None or df_win.empty:
            print(f"⚠️ QIF UT Set {set_idx}: empty window {t1:.3f}–{t2:.3f}s, skipping.")
            continue

        dur = float(df_win["time_s"].iloc[-1] - df_win["time_s"].iloc[0])
        dparams = _resolve_set_params(set_idx, duration_overrides, duration_defaults)
        if dur < float(dparams["min_duration_s"]) or dur > float(dparams["max_duration_s"]):
            print(
                f"⚠️ QIF UT Set {set_idx}: duration {dur:.4f}s outside "
                f"[{dparams['min_duration_s']}, {dparams['max_duration_s']}] -> skip"
            )
            continue

        # validity (optional)
        validity_status = "not_checked"
        max_position = np.nan
        max_deflection = np.nan
        if callable(check_arm_position_validity):
            try:
                is_valid, max_position, max_deflection, validity_reason = check_arm_position_validity(df_win)
                validity_status = str(validity_reason) if validity_reason is not None else ("VALID" if is_valid else "INVALID")
                if not is_valid:
                    print(f"WARNING: QIF UT Set {set_idx} marked as INVALID - {validity_status}")
            except Exception as e:
                validity_status = f"validity_check_error: {type(e).__name__}"

        # overrides
        oparams = _resolve_set_params(set_idx, onset_overrides, onset_defaults)
        rparams = _resolve_set_params(set_idx, reset_overrides, reset_defaults)

        metrics, df_rep, dbg = analyze_ut_window_monster(
            df_win,
            rep_id=set_idx,
            baseline_window=int(baseline_window),
            stim_threshold_v=float(oparams["stim_threshold_v"]),
            torque_threshold_nm=float(oparams["torque_threshold_nm"]),
            max_onset_lag_s=float(oparams["max_onset_lag_s"]),
            min_pre_peak_gap_s=float(oparams["min_pre_peak_gap_s"]),
            onset_2nd_deriv_window=int(onset_2nd_deriv_window),
            onset_2nd_deriv_threshold=float(onset_2nd_deriv_threshold),
            baseline_tail_frac=float(baseline_tail_frac),
            baseline_tail_min_n=int(baseline_tail_min_n),
            reset_window_mult=float(rparams["reset_window_mult"]),
            min_cap_s=float(rparams["min_cap_s"]),
            max_cap_s=float(rparams["max_cap_s"]),
            strict_grace_frac=float(rparams["strict_grace_frac"]),
            tol_mult=float(rparams["tol_mult"]),
            tol_floor_nm=float(rparams["tol_floor_nm"]),
            hold_duration_s=float(rparams["hold_duration_s"]),
        )

        if not metrics:
            print(f"⚠️ QIF UT Set {set_idx}: UT_CORE returned empty metrics (no onset?)")
            continue

        # Guarantee original columns + keep names
        metrics["MVIC Set"] = int(set_idx)
        metrics["Validity"] = validity_status
        metrics["Arm_Max_Position_deg"] = float(max_position) if np.isfinite(max_position) else np.nan
        metrics["Arm_Deflection_deg"] = float(max_deflection) if np.isfinite(max_deflection) else np.nan
        metrics["Stage"] = "QIF"
        metrics["_n_baseline"] = int(min(int(baseline_window), len(df_rep)))

        plot_qif_ut(
            df_rep,
            metrics,
            dbg,
            results_ut=results_ut,
            dataset_name=dataset_name,
            set_idx=set_idx,
            save_plots=save_plots,
            show_plots=show_plots,
        )

        results.append(metrics)

    if not results:
        print("⚠️ No valid QIF UT results computed.")
        return None, None

    df_qif_ut_results = pd.DataFrame(results)

    # enforce MVIC Set = 1..N sequential in QIF-only table (matches old behaviour)
    df_qif_ut_results = df_qif_ut_results.sort_values("MVIC Set").reset_index(drop=True)
    df_qif_ut_results["MVIC Set"] = range(1, len(df_qif_ut_results) + 1)

    # Save QIF-only results
    if save_csv:
        qif_path = os.path.join(results_ut, "QIF_UT_results.csv")
        df_qif_ut_results.to_csv(qif_path, index=False)
        print(f"\n💾 QIF UT results saved\n   Participant : {participant_code}\n   Visit       : {visit}\n   Path        : {qif_path}")

    # Merge baseline + QIF
    df_ut_results_full: Optional[pd.DataFrame] = None
    if df_nma_ut_best is not None and not df_nma_ut_best.empty:
        df_top_ut = df_nma_ut_best.copy()
        df_top_ut["MVIC Set"] = 0  # baseline representative at index 0
        if "Stage" not in df_top_ut.columns:
            df_top_ut["Stage"] = "NMA"

        df_ut_results_full = pd.concat([df_top_ut, df_qif_ut_results], ignore_index=True)
        df_ut_results_full["MVIC Set"] = range(len(df_ut_results_full))

        if save_csv:
            full_path = os.path.join(results_ut, "UT_results_full.csv")
            df_ut_results_full.to_csv(full_path, index=False)
            print(f"💾 Merged baseline+QIF UT results saved → {full_path}")
    else:
        print("⚠️ No df_nma_ut_best provided; UT_results_full.csv will contain QIF-only UT rows.")
        df_ut_results_full = df_qif_ut_results.copy()
        df_ut_results_full["MVIC Set"] = range(len(df_ut_results_full))
        if save_csv:
            full_path = os.path.join(results_ut, "UT_results_full.csv")
            df_ut_results_full.to_csv(full_path, index=False)
            print(f"💾 QIF-only UT_results_full saved → {full_path}")

    return df_qif_ut_results, df_ut_results_full
