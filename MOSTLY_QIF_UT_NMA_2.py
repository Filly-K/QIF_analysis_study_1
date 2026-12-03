# MOSTLY_QIF_NMA_UT.py
"""
Baseline NMA Unpotentiated Twitch (UT) analysis wrapper.

- Thin execution module that extracts ONE UT window from each baseline NMA set (df_1/2/3)
  using comment labels: NMA_{i}_UT_start / NMA_{i}_UT_end
- Delegates all physiology/metric logic to MOSTLY_QIF_UT_CORE.analyze_ut_window_monster()
- Supports per-set overrides for onset/duration/reset, keyed by set index {1,2,3}
- Saves per-set results + mean row + best set selection
- importlib.reload()-friendly: no global caches.
"""

from __future__ import annotations

import os
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from MOSTLY_QIF_UT_CORE_2 import analyze_ut_window_monster


# -----------------------------------------------------------------------------
# Override resolution (same pattern as FT_UT)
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


# -----------------------------------------------------------------------------
# Window extraction
# -----------------------------------------------------------------------------

def extract_nma_ut_window(
    df: pd.DataFrame,
    df_comments: pd.DataFrame,
    set_idx: int,
    *,
    comment_col: str = "comments",
    time_col: str = "time_s",
) -> Optional[pd.DataFrame]:

    if df is None or df.empty or df_comments is None or df_comments.empty:
        return None

    if comment_col not in df_comments.columns:
        # try common alternatives
        for c in ["comment", "Comment", "Comments", "Text", "text"]:
            if c in df_comments.columns:
                comment_col = c
                break
        else:
            raise ValueError("No comment text column found in df_comments.")

    if time_col not in df_comments.columns:
        raise ValueError(f"df_comments must contain '{time_col}' column.")
    if time_col not in df.columns:
        raise ValueError(f"df must contain '{time_col}' column.")

    start_label = f"NMA_{set_idx}_UT_start"
    end_label = f"NMA_{set_idx}_UT_end"
    
    df_comments = df_comments.copy()
    df_comments[comment_col] = df_comments[comment_col].astype(str).str.strip()
    
    s = df_comments.loc[df_comments[comment_col] == start_label, time_col]
    e = df_comments.loc[df_comments[comment_col] == end_label, time_col]

    if s.empty or e.empty:
        return None

    t1 = float(s.iloc[0])
    t2 = float(e.iloc[0])

    if not (np.isfinite(t1) and np.isfinite(t2)) or t2 <= t1:
        return None

    out = df[(df[time_col] >= t1) & (df[time_col] <= t2)].copy()
    return out if not out.empty else None


# -----------------------------------------------------------------------------
# Plotting (FT_UT style)
# -----------------------------------------------------------------------------

def plot_nma_ut(
    df_rep: pd.DataFrame,
    metrics: Dict[str, Any],
    dbg: Dict[str, Any],
    *,
    results_ut: Optional[str] = None,
    dataset_name: str = "NMA_UT",
    set_idx: int = 1,
    save_plots: bool = True,
    show_plots: bool = True,
):

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(df_rep["time_s"], df_rep["Corrected Torque (Nm)"], lw=1.4, label="Corrected Torque", color="navy")

    # Baseline shading
    n_baseline = int(metrics.get("_n_baseline", 10))
    baseline_start_time = float(df_rep["time_s"].iloc[0])
    baseline_end_time = float(df_rep["time_s"].iloc[min(n_baseline - 1, len(df_rep) - 1)])
    ax1.axvspan(
        baseline_start_time,
        baseline_end_time,
        alpha=0.25,
        color="sandybrown",
        label=f"Baseline Window (n={n_baseline})",
    )

    # Onset / Peak / Reset / Half
    onset_t = float(metrics.get("Onset_Time_s", np.nan))
    peak_t = float(metrics.get("Peak_Time_s", np.nan))
    reset_t = float(metrics.get("Reset_Time_s", np.nan))
    half_t = float(metrics.get("HalfRelax_Time_s", np.nan))

    onset_method = str(metrics.get("Onset_Method", ""))

    # Chosen onset (the one used for the main metrics)
    onset_t = float(metrics.get("Onset_Time_s", np.nan))
    if np.isfinite(onset_t):
        ax1.axvline(onset_t, color="limegreen", ls=":", lw=2.5, label=f"Onset ({onset_method})", zorder=5)

    # Fallback candidate (2nd-derivative) — ALWAYS plot if computed
    fb_t = float(metrics.get("Onset_Time_Fallback_s", np.nan))
    fb_method = str(metrics.get("Onset_Method_Fallback", "2nd Derivative"))
    
    if np.isfinite(fb_t):
        ax1.axvline(fb_t, color="green", ls="--", lw=1.5, alpha=0.85, label=f"Onset (Fallback: {fb_method})", zorder=4)

    ax1.axvline(peak_t, color="black", ls="--", lw=1.3, label="Peak")

    # reset cap line
    if np.isfinite(dbg.get("reset_cap_s", np.nan)):
        ax1.axvline(peak_t + float(dbg["reset_cap_s"]), color="grey", ls=":", lw=1.1, alpha=0.8, label="Reset cap")

    reset_stage = str(metrics.get("Reset_Stage", ""))
    reset_reached = bool(metrics.get("Reset_Reached", False))
    reset_label = f"Reset ({reset_stage})" if reset_reached else "Reset NOT reached"
    ax1.axvline(reset_t, color="darkred", ls="-", lw=1.3, label=reset_label)

    if np.isfinite(half_t):
        half_ms = float(metrics.get("Relaxation 1/2 time (ms)", np.nan))
        ax1.axvline(half_t, color="orange", ls="--", lw=1.2, label=f"½-Relax ({half_ms:.1f} ms)")

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Torque (Nm)")
    ax1.set_title(f"{dataset_name} – Baseline Set {set_idx}", fontweight="bold")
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
        fig_path = os.path.join(results_ut, f"{dataset_name}_BaselineSet_{set_idx}.png")
        plt.savefig(fig_path, dpi=150)

    if show_plots:
        plt.show()

    plt.close()


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def analyze_nma_ut(
    *,
    df_1: pd.DataFrame,
    df_2: pd.DataFrame,
    df_3: pd.DataFrame,
    NMA_1_comments: pd.DataFrame,
    NMA_2_comments: pd.DataFrame,
    NMA_3_comments: pd.DataFrame,
    results_ut: str,
    dataset_name: str,
    visit: Optional[str] = None,
    participant_code: Optional[str] = None,

    # per-set overrides
    onset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    duration_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    reset_overrides: Optional[Dict[int, Dict[str, Any]]] = None,

    # common defaults (match FT_UT_v2 style)
    baseline_window: int = 10,
    onset_2nd_deriv_window: int = 5,
    onset_2nd_deriv_threshold: float = 3.0,
    baseline_tail_frac: float = 0.2,
    baseline_tail_min_n: int = 10,
    
    # Optional: constrain accel-fallback to a pre-peak window
    max_onset_lag_s: float = 0.10,
    min_pre_peak_gap_s: float = 0.005,
    
    # plotting / saving
    save_csv: bool = True,
    save_plots: bool = True,
    show_plots: bool = True,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:

    os.makedirs(results_ut, exist_ok=True)

    dfs = {
        1: (df_1, NMA_1_comments),
        2: (df_2, NMA_2_comments),
        3: (df_3, NMA_3_comments),
    }

    # Defaults structured like FT_UT
    onset_defaults = {
        "stim_threshold_v": 4.9,
        "max_onset_lag_s": 0.1,
        "min_pre_peak_gap_s": 0.005,

        # Acceleration (2nd-derivative) onset params (factor × baseline accel noise SD)
        "onset_2nd_deriv_window": int(onset_2nd_deriv_window),
        "onset_2nd_deriv_threshold": float(onset_2nd_deriv_threshold),
      
    }
    duration_defaults = {
        "min_duration_s": 0.01,
        "max_duration_s": 10.0,
    }
    reset_defaults = {
        "reset_window_mult": 5.0,
        "min_cap_s": 0.20,
        "max_cap_s": 0.60,
        "strict_grace_frac": 0.6,
        "tol_mult": 0.02,
        "tol_floor_nm": 0.05,
        "hold_duration_s": 0.03,
    }

    results: List[Dict[str, Any]] = []

    for set_idx, (df, dfc) in dfs.items():
        

        df_win = extract_nma_ut_window(df, dfc, set_idx)
        if df_win is None or df_win.empty:
            print(f"⚠️ No UT window found for Baseline Set {set_idx} (missing NMA_{set_idx}_UT_start/end?)")
            continue

        # duration guard
        t1 = float(df_win["time_s"].iloc[0])
        t2 = float(df_win["time_s"].iloc[-1])
        dur = float(t2 - t1)

        dur_params = _resolve_set_params(set_idx, duration_overrides, duration_defaults)
        if dur < float(dur_params["min_duration_s"]) or dur > float(dur_params["max_duration_s"]):
            print(
                f"⚠️ Baseline Set {set_idx}: duration {dur:.4f}s outside "
                f"[{dur_params['min_duration_s']}, {dur_params['max_duration_s']}] -> skip"
            )
            continue

        # Merge set-specific params
        oparams = _resolve_set_params(set_idx, onset_overrides, onset_defaults)
        rparams = _resolve_set_params(set_idx, reset_overrides, reset_defaults)

        print(f"[Set {set_idx}] Onset defaults/overrides used: {oparams}")
        print(f"[Set {set_idx}] Reset defaults/overrides used: {rparams}")

        metrics, df_rep, dbg = analyze_ut_window_monster(
            df_win,
            rep_id=set_idx,
            baseline_window=int(baseline_window),
            stim_threshold_v=float(oparams["stim_threshold_v"]),
            max_onset_lag_s=float(oparams["max_onset_lag_s"]),
            min_pre_peak_gap_s=float(oparams["min_pre_peak_gap_s"]),
            onset_2nd_deriv_window=int(oparams["onset_2nd_deriv_window"]),
            onset_2nd_deriv_threshold=float(oparams["onset_2nd_deriv_threshold"]),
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
            print(f"⚠️ Baseline Set {set_idx}: UT analysis returned empty metrics (no onset?)")
            continue

        # add identifiers
        metrics["Stage"] = "NMA"
        metrics["MVIC Set"] = set_idx
        metrics["_n_baseline"] = int(min(int(baseline_window), len(df_rep)))
        results.append(metrics)

        # plot
        plot_nma_ut(
            df_rep,
            metrics,
            dbg,
            results_ut=results_ut,
            dataset_name=dataset_name,
            set_idx=set_idx,
            save_plots=save_plots,
            show_plots=show_plots,
        )

    if not results:
        print("⚠️ No valid baseline NMA UT results computed.")
        return None, None, None

    df_results = pd.DataFrame(results)

    # save
    df_mean = None
    df_best = None

    if save_csv:
        csv_path = os.path.join(results_ut, f"NMA_UT_results.csv")
        df_results.to_csv(csv_path, index=False)

        print(
            f"\n💾 Baseline NMA UT results saved\n"
            f"   Participant : {participant_code}\n"
            f"   Visit       : {visit}\n"
            f"   Path        : {csv_path}"
        )

        # mean row (numeric)
        numeric_cols = df_results.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            avg_values = df_results[numeric_cols].mean(axis=0, numeric_only=True)
            avg_row = {col: np.nan for col in df_results.columns}
            avg_row.update(avg_values.to_dict())
            avg_row["Stage"] = "NMA"
            avg_row["MVIC Set"] = "MEAN"
            avg_row["Onset_Method"] = "mean_of_sets"
            df_mean = pd.DataFrame([avg_row])

            df_with_mean = pd.concat([df_results, df_mean], ignore_index=True)
            mean_csv_path = os.path.join(results_ut, f"NMA_UT_results_with_mean.csv")
            df_with_mean.to_csv(mean_csv_path, index=False)
            print(f"✅ Results with mean saved → {os.path.basename(mean_csv_path)}")

        # best set selection: highest UT torque (min-to-max corrected)
        if "UT Torque (Nm)" in df_results.columns:
            best_idx = int(df_results["UT Torque (Nm)"].astype(float).idxmax())
            df_best = df_results.loc[[best_idx]].copy()
            df_best["Selection_Criterion"] = "Highest_Peak_Torque"
            best_csv_path = os.path.join(results_ut, f"NMA_UT_best_set_results.csv")
            df_best.to_csv(best_csv_path, index=False)

            best_set = df_best["MVIC Set"].values[0]
            best_peak = float(df_best["UT Torque (Nm)"].values[0])
            print(f"✅ Best baseline set saved → {os.path.basename(best_csv_path)} (Set {best_set}, Peak={best_peak:.2f} Nm)")

    return df_results, df_mean, df_best
