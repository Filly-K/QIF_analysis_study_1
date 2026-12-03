# MOSTLY_QIF_EMG_M_WAVE_NMA.py
# ------------------------------------------------------------
# NMA EMG M-wave analysis (Proximal + Distal + Bipolar + Latency/CmV)
# - Uses a single df_emg_mwave_filt (contains Proximal EMG, Distal EMG, Bipolar EMG optional, Stimulator, time_s)
# - UT windows are built from NMA_1_comments / NMA_2_comments / NMA_3_comments
# - Proximal/Distal/Bipolar phase boundaries + AUC use robust 'work backwards from peak' logic
# - Runner exposes artifact window controls
# ------------------------------------------------------------

from __future__ import annotations

import os, re
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import simpson


__all__ = [
    "build_ut_time_ranges",
    "detect_stimulation_onset",
    "analyze_proximal_mwave",
    "analyze_distal_mwave",
    "analyze_bipolar_mwave",
    "compute_latency_and_conduction_velocity",
    "run_emg_mwave_nma",
]


# =============================================================================
# Helpers: UT windows
# =============================================================================

def _find_time_for_label(
    df_comments: pd.DataFrame,
    label: str,
    *,
    time_col: str = "time_s",
    comment_col: str = "comments",
) -> Optional[float]:
    if df_comments is None or df_comments.empty:
        return None
    if comment_col not in df_comments.columns:
        comment_col = _get_comment_col(df_comments)
    if time_col not in df_comments.columns:
        return None

    s = df_comments.loc[df_comments[comment_col].astype(str) == str(label), time_col]
    if s.empty:
        return None
    try:
        return float(s.values[0])
    except Exception:
        return None
        
        
def _format_label_for_title(set_index: str) -> str:
    """Convert key like UT_FT_PRE_1 -> UT FT PRE 1"""
    parts = str(set_index).split("_")
    return " ".join(parts)


def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(s))


def build_ut_time_ranges(
    NMA_1_comments: Optional[pd.DataFrame],
    NMA_2_comments: Optional[pd.DataFrame],
    NMA_3_comments: Optional[pd.DataFrame],
    start_end_labels: Optional[Dict[str, Tuple[str, str]]] = None,
    time_col: str = "time_s",
    comment_col: str = "comments",
    verbose: bool = True,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Builds UT_time_ranges in the same structure as the original script:
        {'df_1': [(start, end)], 'df_2': [(start, end)], 'df_3': [(start, end)]}

    Safe for missing/None/empty comment dataframes.

    Default labels:
        NMA_1_UT_start / NMA_1_UT_end, etc.
    """
    if start_end_labels is None:
        start_end_labels = {
            "df_1": ("NMA_1_UT_start", "NMA_1_UT_end"),
            "df_2": ("NMA_2_UT_start", "NMA_2_UT_end"),
            "df_3": ("NMA_3_UT_start", "NMA_3_UT_end"),
        }

    mapping: Dict[str, Optional[pd.DataFrame]] = {
        "df_1": NMA_1_comments,
        "df_2": NMA_2_comments,
        "df_3": NMA_3_comments,
    }

    # Always return all keys, even if missing
    UT_time_ranges: Dict[str, List[Tuple[float, float]]] = {k: [] for k in mapping.keys()}

    # helper: infer comment col if needed
    def _infer_comment_col(df: pd.DataFrame) -> Optional[str]:
        if df is None or df.empty:
            return None
        if comment_col in df.columns:
            return comment_col
        for c in ["comments", "comment", "Comment", "Comments", "Text", "text"]:
            if c in df.columns:
                return c
        return None

    for df_key, (start_label, end_label) in start_end_labels.items():
        cdf = mapping.get(df_key)

        # ---- guard: None / empty ----
        if cdf is None or getattr(cdf, "empty", True):
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} comments missing/empty — skipping.")
            continue

        # ---- guard: time col ----
        if time_col not in cdf.columns:
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} missing '{time_col}' column — skipping.")
            continue

        # ---- choose comment col ----
        c_col = _infer_comment_col(cdf)
        if c_col is None:
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} missing comment column (expected '{comment_col}') — skipping.")
            continue

        # ---- safe string compare ----
        s_comments = cdf[c_col].astype(str)

        # ---- find times ----
        start_series = cdf.loc[s_comments == str(start_label), time_col]
        end_series   = cdf.loc[s_comments == str(end_label), time_col]

        if start_series.empty or end_series.empty:
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} missing '{start_label}' or '{end_label}' — skipping.")
            continue

        # take first occurrence (deterministic); could also use min/max if you prefer
        start_time = pd.to_numeric(start_series.iloc[0], errors="coerce")
        end_time   = pd.to_numeric(end_series.iloc[0], errors="coerce")

        if not np.isfinite(start_time) or not np.isfinite(end_time):
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} non-numeric start/end times — skipping. "
                      f"start={start_series.iloc[0]!r}, end={end_series.iloc[0]!r}")
            continue

        start_time = float(start_time)
        end_time = float(end_time)

        if end_time <= start_time:
            if verbose:
                print(f"⚠ NMA M-wave: {df_key} end <= start ({end_time:.3f} <= {start_time:.3f}) — skipping.")
            continue

        UT_time_ranges[df_key].append((start_time, end_time))

        if verbose:
            print(f"✓ NMA M-wave: {df_key} window {start_time:.3f}–{end_time:.3f} s")

    if verbose:
        print("UT Time Ranges (seconds):", UT_time_ranges)

    return UT_time_ranges



# =============================================================================
# Detection
# =============================================================================

def detect_stimulation_onset(
    filtered_df: pd.DataFrame,
    emg_column: str = "Proximal EMG",
    stimulator_column: str = "Stimulator",
    stim_threshold: float = 4.9,
    emg_threshold_multiplier: float = 10.0,
    baseline_window: float = 0.01,
    time_col: str = "time_s",
) -> Tuple[Optional[float], str, Dict[str, Any]]:
    """
    Detect stimulation onset with automatic fallback.

    Returns:
        (onset_time, detection_method, diagnostic_info)

    detection_method in:
        'stimulator', 'emg_fallback', 'failed'
    """
    search_df = filtered_df.copy()

    if search_df.empty:
        return None, "failed", {"error": "Empty search window"}

    diagnostic_info: Dict[str, Any] = {}

    # PRIMARY: Stimulator channel detection
    if stimulator_column in search_df.columns:
        stim_onsets = search_df.loc[search_df[stimulator_column] > stim_threshold, time_col]
        if not stim_onsets.empty:
            onset_time = float(stim_onsets.min())
            diagnostic_info["method"] = "stimulator"
            diagnostic_info["threshold"] = stim_threshold
            return onset_time, "stimulator", diagnostic_info

    # FALLBACK: EMG artifact detection
    print("  → Stimulator channel failed, using EMG fallback detection...")

    time_range = float(search_df[time_col].max() - search_df[time_col].min())
    baseline_end_time = float(search_df[time_col].min() + min(baseline_window, time_range * 0.2))
    baseline_df = search_df[search_df[time_col] <= baseline_end_time]

    if len(baseline_df) < 3:
        baseline_df = search_df.head(max(3, len(search_df) // 10))

    if emg_column not in search_df.columns:
        return None, "failed", {"error": f"EMG column not found: {emg_column}"}

    baseline_mean = float(baseline_df[emg_column].mean())
    baseline_std = float(baseline_df[emg_column].std())

    search_df["abs_deviation"] = np.abs(search_df[emg_column] - baseline_mean)
    deviation_threshold = baseline_std * emg_threshold_multiplier

    artifact_candidates = search_df[search_df["abs_deviation"] > deviation_threshold]
    if not artifact_candidates.empty:
        onset_time = float(artifact_candidates[time_col].min())
        diagnostic_info.update({
            "method": "emg_fallback",
            "baseline_mean": baseline_mean,
            "baseline_std": baseline_std,
            "deviation_threshold": deviation_threshold,
            "max_deviation": float(search_df["abs_deviation"].max()),
        })
        return onset_time, "emg_fallback", diagnostic_info

    # Derivative fallback
    search_df["abs_diff"] = np.abs(search_df[emg_column].diff())
    if baseline_std > 0:
        diff_threshold = baseline_std * (emg_threshold_multiplier / 2.0)
        diff_candidates = search_df[search_df["abs_diff"] > diff_threshold]
        if not diff_candidates.empty:
            onset_time = float(diff_candidates[time_col].min())
            diagnostic_info.update({
                "method": "emg_derivative_fallback",
                "baseline_std": baseline_std,
                "diff_threshold": diff_threshold,
            })
            return onset_time, "emg_fallback", diagnostic_info

    diagnostic_info.update({
        "error": "No artifact detected",
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "max_deviation": float(search_df["abs_deviation"].max()) if "abs_deviation" in search_df else None,
    })
    return None, "failed", diagnostic_info


def _savefig(fig: plt.Figure, out_path: Optional[str], dpi: int = 92) -> None:
    if out_path is None:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def _analyze_single_channel_mwave(
    *,
    df_emg_mwave_filt: pd.DataFrame,
    UT_time_ranges: Dict[str, List[Tuple[float, float]]],
    results_ut: str,
    emg_col: str,
    stim_col: str = "Stimulator",
    time_col: str = "time_s",
    stim_threshold: float = 2,
    emg_threshold_multiplier: float = 5.0,
    baseline_window: float = 0.01,
    artifact_mode: str = "fixed",
    fixed_artifact_pre: float = 0.008,
    fixed_artifact_post: float = 0.007,
    artifact_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    derivative_search_window: float = 0.015,
    baseline_eps: float = 0.0,
    second_phase_min_after_max: bool = True,
    show: bool = True,
    save: bool = True,
    dpi: int = 92,
    filename_prefix: str = "UT M-WAVE",
    dataset_name: str = "UT M-WAVE",
) -> pd.DataFrame:
    """
    Generic M-wave analysis for a given EMG column.

    Produces:
    - baseline
    - first/second amplitude
    - first/second AUC
    - phase boundaries
    - per-trial plot with FT/UT stage labelling in the title and filename
    """
    results_list: List[Dict[str, Any]] = []

    for index, (set_index, time_ranges) in enumerate(UT_time_ranges.items(), start=1):
        for start_time, end_time in time_ranges:
            filtered_df = df_emg_mwave_filt[
                (df_emg_mwave_filt[time_col] >= start_time) &
                (df_emg_mwave_filt[time_col] <= end_time)
            ].copy()

            if filtered_df.empty:
                print(f"Warning: No data found for {set_index} ({start_time} to {end_time}). Skipping.")
                continue

            first_onset_time, detection_method, diagnostic_info = detect_stimulation_onset(
                filtered_df,
                emg_column=emg_col,
                stimulator_column=stim_col,
                stim_threshold=stim_threshold,
                emg_threshold_multiplier=emg_threshold_multiplier,
                baseline_window=baseline_window,
                time_col=time_col,
            )

            if first_onset_time is None or pd.isna(first_onset_time):
                print(f"⚠ Warning: No onset found in {set_index}. Skipping.")
                continue

            baseline_end_time = first_onset_time - 0.01
            baseline_values = filtered_df[filtered_df[time_col] <= baseline_end_time][emg_col]
            if baseline_values.empty:
                print(f"⚠ Warning: No baseline data found for {set_index}. Skipping.")
                continue
            baseline_signal = float(baseline_values.mean())
            baseline_std = float(baseline_values.std()) if len(baseline_values) > 1 else 0.0
            eps = float(baseline_eps)

            # --- per-trial and per-channel artifact overrides (by trial label = set_index) ---
            _pre = float(fixed_artifact_pre)
            _post = float(fixed_artifact_post)

            if artifact_overrides and set_index in artifact_overrides:
                ovr = artifact_overrides.get(set_index) or {}

                # channel label from emg_col
                if "bipolar" in emg_col.lower():
                    ch = "Bipolar"
                elif "prox" in emg_col.lower():
                    ch = "Proximal"
                elif "dist" in emg_col.lower():
                    ch = "Distal"
                else:
                    ch = emg_col  # fallback (rare)

                # allow: ovr["all"], ovr["Bipolar"], etc.
                merged: Dict[str, Any] = {}
                if isinstance(ovr, dict):
                    if isinstance(ovr.get("all"), dict):
                        merged.update(ovr["all"])
                    if isinstance(ovr.get(ch), dict):
                        merged.update(ovr[ch])

                    # backwards compatible: ovr has fixed_artifact_post directly
                    if "fixed_artifact_pre" in ovr or "fixed_artifact_post" in ovr:
                        merged.update({k: v for k, v in ovr.items() if k in ["fixed_artifact_pre", "fixed_artifact_post"]})

                _pre = float(merged.get("fixed_artifact_pre", _pre))
                _post = float(merged.get("fixed_artifact_post", _post))


            # Artifact window
            if artifact_mode.lower() == "fixed":
                equilibration_start_time = first_onset_time - _pre
                equilibration_end_time = first_onset_time + _post
                artifact_removal_ms = (_pre + _post) * 1000.0
            else:
                equilibration_start_time = first_onset_time - _pre
                fixed_artifact_pre
                post_onset_df = filtered_df[filtered_df[time_col] > first_onset_time].copy()
                if len(post_onset_df) < 10:
                    print(f"⚠ Warning: Insufficient data after onset for {set_index}. Skipping.")
                    continue

                post_onset_df["emg_derivative"] = post_onset_df[emg_col].diff() / post_onset_df[time_col].diff()
                search_window_end = first_onset_time + derivative_search_window
                search_df = post_onset_df[post_onset_df[time_col] <= search_window_end]
                if search_df.empty or len(search_df) < 5:
                    print(f"⚠ Warning: Insufficient data in derivative search window for {set_index}. Skipping.")
                    continue

                max_derivative_idx = search_df["emg_derivative"].idxmax()
                equilibration_end_time = float(search_df.loc[max_derivative_idx, time_col])
                artifact_removal_ms = (equilibration_end_time - equilibration_start_time) * 1000.0

            # Flatten artifact
            filtered_df.loc[
                (filtered_df[time_col] >= equilibration_start_time) &
                (filtered_df[time_col] <= equilibration_end_time),
                emg_col
            ] = baseline_signal

            # M-wave window
            m_wave_window_df = filtered_df[
                (filtered_df[time_col] >= (first_onset_time - 0.05)) &
                (filtered_df[time_col] <= (first_onset_time + 0.2))
            ].copy()
            if m_wave_window_df.empty:
                print(f"⚠ Warning: No data in M-wave window for {set_index}. Skipping.")
                continue

            # Peak/trough
            max_idx = m_wave_window_df[emg_col].idxmax()
            max_value = float(m_wave_window_df.loc[max_idx, emg_col])
            max_time = float(m_wave_window_df.loc[max_idx, time_col])
            first_amplitude = max_value - baseline_signal

            if second_phase_min_after_max:
                min_search_df = m_wave_window_df[m_wave_window_df[time_col] > max_time]
                if min_search_df.empty:
                    print(f"⚠ Warning: No data after max for second phase ({emg_col}) in {set_index}. Skipping.")
                    continue
                min_idx = min_search_df[emg_col].idxmin()
                min_value = float(min_search_df.loc[min_idx, emg_col])
                min_time = float(min_search_df.loc[min_idx, time_col])
            else:
                min_idx = m_wave_window_df[emg_col].idxmin()
                min_value = float(m_wave_window_df.loc[min_idx, emg_col])
                min_time = float(m_wave_window_df.loc[min_idx, time_col])

            second_amplitude = abs(min_value - baseline_signal)

            # Phase boundaries
            before_max_df = m_wave_window_df[
                (m_wave_window_df[time_col] > equilibration_end_time) &
                (m_wave_window_df[time_col] < max_time)
            ]
            if not before_max_df.empty:
                crosses_baseline = before_max_df[before_max_df[emg_col] <= (baseline_signal + eps)]
                first_phase_start = float(crosses_baseline.iloc[-1][time_col]) if not crosses_baseline.empty else float(equilibration_end_time)
            else:
                first_phase_start = float(equilibration_end_time)

            after_max_df = m_wave_window_df[m_wave_window_df[time_col] > max_time]
            crosses_after = after_max_df[after_max_df[emg_col] <= (baseline_signal + eps)]
            first_phase_end = float(crosses_after.iloc[0][time_col]) if not crosses_after.empty else float(max_time)

            auc_df = m_wave_window_df[
                (m_wave_window_df[time_col] >= first_phase_start) &
                (m_wave_window_df[time_col] <= first_phase_end)
            ]
            first_auc = None
            if not auc_df.empty:
                pos = (auc_df[emg_col] - baseline_signal).clip(lower=0)
                first_auc = float(simpson(pos, auc_df[time_col]))

            second_phase_start = first_phase_end
            after_min_df = m_wave_window_df[m_wave_window_df[time_col] > min_time]
            crosses_up = after_min_df[after_min_df[emg_col] >= (baseline_signal - eps)]
            second_phase_end = float(crosses_up.iloc[0][time_col]) if not crosses_up.empty else None

            abs_second_auc = None
            second_auc_df = None
            if second_phase_end is not None:
                second_auc_df = m_wave_window_df[
                    (m_wave_window_df[time_col] >= second_phase_start) &
                    (m_wave_window_df[time_col] <= second_phase_end)
                ]
                if not second_auc_df.empty:
                    abs_second_auc = float(simpson(np.abs(second_auc_df[emg_col] - baseline_signal),
                                                   second_auc_df[time_col]))

            # Plot
            fig, ax1 = plt.subplots(figsize=(12, 8))
            ax1.plot(
                m_wave_window_df[time_col],
                m_wave_window_df[emg_col],
                marker=",",
                linestyle="-",
                lw=2,
                label=emg_col
            )

            # Onset / artifact / baseline
            ax1.axvline(
                first_onset_time,
                color="darkgreen",
                linestyle=":",
                lw=2.5,
                label=f"Onset ({detection_method})",
                zorder=10,
            )

            ax1.axvspan(
                equilibration_start_time,
                equilibration_end_time,
                alpha=0.15,
                color="red",
                label=f"Artifact Removed {artifact_removal_ms:.1f} ms",
                zorder=1,
            )

            ax1.axhline(
                baseline_signal,
                color="mediumseagreen",
                linestyle="--",
                lw=2,
                label=f"Baseline: {baseline_signal:.3f} mV",
            )

            # Peak / trough markers
            ax1.scatter(max_time, max_value, color="black", s=80, zorder=8)
            ax1.scatter(min_time, min_value, color="gray", s=80, zorder=8)

            # Phase markers
            ax1.axvline(first_phase_start, color="saddlebrown", linestyle="--", lw=2, alpha=0.7, label="First_M START")
            ax1.axvline(first_phase_end, color="brown", linestyle="--", lw=2, alpha=0.7, label="First_M END")
            if second_phase_end is not None:
                ax1.axvline(second_phase_end, color="firebrick", linestyle="--", lw=2, alpha=0.7, label="Second_M END")

            # Shade AUCs
            if first_auc is not None and not auc_df.empty:
                ax1.fill_between(
                    auc_df[time_col],
                    auc_df[emg_col],
                    baseline_signal,
                    where=(auc_df[emg_col] >= baseline_signal),
                    color='lightskyblue',
                    alpha=0.4,
                    label=f"First_M AUC: {first_auc:.4f}",
                )

            if abs_second_auc is not None and second_auc_df is not None and not second_auc_df.empty:
                ax1.fill_between(
                    second_auc_df[time_col],
                    second_auc_df[emg_col],
                    baseline_signal,
                    where=(second_auc_df[emg_col] <= baseline_signal),
                    color='lightgreen',
                    alpha=0.4,
                    label=f"Second_M AUC: {abs_second_auc:.4f}",
                )

            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel(f"{emg_col} (mV)")
            ax1.grid(alpha=0.3)

            if stim_col in m_wave_window_df.columns:
                ax2 = ax1.twinx()
                ax2.plot(m_wave_window_df[time_col], m_wave_window_df[stim_col], linestyle="-", alpha=0.7, lw=1.5, label="Stimulator", color="red")
                ax2.set_ylabel("Stimulator (V)", color="red")
                ax2.tick_params(axis="y", labelcolor="red")
                ax2.set_ylim(-1, 9)
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, framealpha=1.0)
            else:
                ax1.legend(loc="upper right", fontsize=8, framealpha=1.0)

            # ✅ FT/UT-specific title (NOT NMA Set #)
            trial_label = _format_label_for_title(set_index)
            plt.title(
                f"{dataset_name} — {trial_label} | eps: {eps:.4g}\n"
                f"First Amp: {first_amplitude:.4f} mV | Second Amp: {second_amplitude:.4f} mV",
                fontweight="bold",
            )
            plt.tight_layout()

            fig_path = None
            if save:
                safe_key = _sanitize(set_index)
                fig_path = os.path.join(results_ut, f"{filename_prefix}_{safe_key}_M_Wave.png")
                _savefig(fig, fig_path, dpi=dpi)

            if show:
                plt.show()
            else:
                plt.close(fig)

            results_list.append({
                "MVIC Set": index,
                "Set_Index": set_index,
                "Start_Time": float(start_time),
                "End_Time": float(end_time),
                "Onset_Time": float(first_onset_time),
                "Detection_Method": detection_method,
                "Baseline_Signal": float(baseline_signal),
                "Baseline_STD": float(baseline_std),
                "Baseline_EPS": float(eps),
                "First_Amplitude": float(first_amplitude),
                "Second_Amplitude": float(second_amplitude),
                "First_Time": float(max_time),
                "Second_Time": float(min_time),
                "First_AUC": first_auc,
                "Second_AUC": abs_second_auc,
                "Artifact_Start": float(equilibration_start_time),
                "Artifact_End": float(equilibration_end_time),
                "M_Wave_Onset": float(equilibration_end_time),
                "First_Phase_Start": float(first_phase_start),
                "First_Phase_End": float(first_phase_end),
                "Second_Phase_Start": float(second_phase_start),
                "Second_Phase_End": second_phase_end,
                "Figure_Path": fig_path,
                **diagnostic_info
            })

    return pd.DataFrame(results_list)


def analyze_proximal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **kwargs):
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=kwargs.pop("emg_col", "Proximal EMG"),
        filename_prefix=kwargs.pop("filename_prefix", "Proximal_EMG_NMA_Set"),
        **kwargs
    )


def analyze_distal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **kwargs):
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=kwargs.pop("emg_col", "Distal EMG"),
        filename_prefix=kwargs.pop("filename_prefix", "Distal_EMG_NMA_Set"),
        **kwargs
    )


def analyze_bipolar_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, emg_col="Bipolar EMG", **kwargs):
    if emg_col not in df_emg_mwave_filt.columns:
        raise KeyError(f"'{emg_col}' not found in df_emg_mwave_filt. Compute it upstream or pass emg_col.")
    return _analyze_single_channel_mwave(
        df_emg_mwave_filt=df_emg_mwave_filt,
        UT_time_ranges=UT_time_ranges,
        results_ut=results_ut,
        emg_col=emg_col,
        filename_prefix=kwargs.pop("filename_prefix", "Bipolar_EMG_NMA_Set"),
        **kwargs
    )


def compute_latency_and_conduction_velocity(
    df_M_wave_proximal_results: pd.DataFrame,
    df_M_wave_distal_results: pd.DataFrame,
    df_M_wave_bipolar_results: Optional[pd.DataFrame] = None,
    results_ut: str = "",
    inter_distance_m: float = 0.03,
    save: bool = True,
    verbose: bool = True,
    make_plots: bool = True,
    show: bool = True,
    dpi: int = 150,
    return_fig: bool = False,
):
    """
    Merge proximal + distal (on 'MVIC Set') and compute:
      - onset->peak latencies (ms)
      - proximal->distal peak delay (ms)
      - estimated conduction velocity (m/s)
      - QC flags
      - summary statistics (clean trials)
      - 2x2 multi-plot (optional)

    Bipolar metrics are merged descriptively ONLY (never used for CV maths).
    The output table (df_m_wave_cv_amp) ALWAYS includes the bipolar/prox/dist optional
    amplitude + AUC columns (filled with NaN if missing upstream).
    """
    if verbose:
        print("\n" + "=" * 70)
        print("LATENCY AND CONDUCTION VELOCITY ANALYSIS")
        print("=" * 70)

    # ----------------------------
    # STEP 1: Prepare distal data
    # ----------------------------
    distal_required = ["MVIC Set", "Onset_Time", "First_Time", "First_Amplitude", "Detection_Method"]
    distal_optional = ["Second_Amplitude", "First_AUC", "Second_AUC"]
    distal_cols = [c for c in (distal_required + distal_optional) if c in df_M_wave_distal_results.columns]

    if "MVIC Set" not in distal_cols:
        raise KeyError("Distal results must contain 'MVIC Set'.")

    df_dist = df_M_wave_distal_results[distal_cols].copy()

    df_dist.rename(columns={
        "Onset_Time": "Distal_Onset_Time",
        "First_Time": "Distal_Peak_Time",
        "First_Amplitude": "Distal_Amplitude_First (mV)",
        "Second_Amplitude": "Distal_Amplitude_Second (mV)",
        "First_AUC": "Distal_AUC_First",
        "Second_AUC": "Distal_AUC_Second",
        "Detection_Method": "Distal_Detection_Method",
    }, inplace=True)

    # ----------------------------
    # STEP 2: Prepare proximal data
    # ----------------------------
    proximal_required = ["MVIC Set", "Onset_Time", "First_Time", "First_Amplitude", "Detection_Method"]
    proximal_optional = ["Second_Amplitude", "First_AUC", "Second_AUC"]
    prox_cols = [c for c in (proximal_required + proximal_optional) if c in df_M_wave_proximal_results.columns]

    if "MVIC Set" not in prox_cols:
        raise KeyError("Proximal results must contain 'MVIC Set'.")

    df_prox = df_M_wave_proximal_results[prox_cols].copy()

    df_prox.rename(columns={
        "Onset_Time": "Proximal_Onset_Time",
        "First_Time": "Proximal_Peak_Time",
        "First_Amplitude": "Proximal_Amplitude_First (mV)",
        "Second_Amplitude": "Proximal_Amplitude_Second (mV)",
        "First_AUC": "Proximal_AUC_First",
        "Second_AUC": "Proximal_AUC_Second",
        "Detection_Method": "Proximal_Detection_Method",
    }, inplace=True)

    if verbose:
        print(f"\n✓ Distal data prepared ({len(df_dist)} trials)")
        print(f"✓ Proximal data prepared ({len(df_prox)} trials)")

    # ----------------------------
    # STEP 3: Merge prox + dist
    # ----------------------------
    df_combined = pd.merge(df_prox, df_dist, on="MVIC Set", how="inner")
    if df_combined.empty:
        if verbose:
            print("\n⚠ WARNING: No matching trials found between proximal and distal!")
        empty = pd.DataFrame()
        empty_summary = pd.DataFrame()
        if return_fig:
            return empty, empty_summary, plt.figure()
        return empty, empty_summary

    if verbose:
        print(f"✓ Datasets merged ({len(df_combined)} matched trials)")

    # ----------------------------
    # STEP 4: Bipolar (optional, descriptive only)
    # ----------------------------
    if df_M_wave_bipolar_results is not None and not df_M_wave_bipolar_results.empty:
        bipolar_required = ["MVIC Set", "First_Amplitude"]
        bipolar_optional = ["Second_Amplitude", "First_AUC", "Second_AUC"]
        bip_cols = [c for c in (bipolar_required + bipolar_optional) if c in df_M_wave_bipolar_results.columns]

        if "MVIC Set" in bip_cols and "First_Amplitude" in bip_cols:
            df_bip = df_M_wave_bipolar_results[bip_cols].copy()
            df_bip.rename(columns={
                "First_Amplitude": "Bipolar_Amplitude_First (mV)",
                "Second_Amplitude": "Bipolar_Amplitude_Second (mV)",
                "First_AUC": "Bipolar_AUC_First",
                "Second_AUC": "Bipolar_AUC_Second",
            }, inplace=True)
            df_combined = pd.merge(df_combined, df_bip, on="MVIC Set", how="left")

            if verbose:
                print(f"✓ Bipolar data merged ({len(df_bip)} trials)")
        else:
            if verbose:
                print("ℹ Bipolar results provided, but required columns were missing; skipping bipolar merge.")

    # ----------------------------
    # STEP 5: Latency & CV (prox/dist ONLY)
    # ----------------------------
    df_combined["Onset_Time"] = df_combined["Proximal_Onset_Time"]
    df_combined["Proximal_Latency (ms)"] = (df_combined["Proximal_Peak_Time"] - df_combined["Onset_Time"]) * 1000.0
    df_combined["Distal_Latency (ms)"] = (df_combined["Distal_Peak_Time"] - df_combined["Onset_Time"]) * 1000.0
    df_combined["Proximal_to_Distal_Delay (ms)"] = (df_combined["Distal_Peak_Time"] - df_combined["Proximal_Peak_Time"]) * 1000.0
    df_combined["Conduction_Velocity (m_per_s)"] = inter_distance_m / (df_combined["Proximal_to_Distal_Delay (ms)"] / 1000.0)

    if verbose:
        print("\n✓ Latencies + conduction velocity calculated")

    # ----------------------------
    # STEP 6: QC flags
    # ----------------------------
    df_combined["QC_Flag"] = ""
    df_combined.loc[df_combined["Proximal_to_Distal_Delay (ms)"] < 0, "QC_Flag"] += "NEGATIVE_DELAY; "
    df_combined.loc[df_combined["Conduction_Velocity (m_per_s)"] > 8, "QC_Flag"] += "HIGH_CV; "
    df_combined.loc[df_combined["Conduction_Velocity (m_per_s)"] < 2, "QC_Flag"] += "LOW_CV; "
    df_combined.loc[df_combined["Proximal_Detection_Method"] != df_combined["Distal_Detection_Method"], "QC_Flag"] += "DIFF_DETECTION; "

    # ----------------------------
    # STEP 7: Ensure optional columns exist (so output always includes them)
    # ----------------------------
    ensure_cols = [
        "Proximal_Amplitude_Second (mV)",
        "Proximal_AUC_First",
        "Proximal_AUC_Second",
        "Distal_Amplitude_Second (mV)",
        "Distal_AUC_First",
        "Distal_AUC_Second",
        "Bipolar_Amplitude_First (mV)",
        "Bipolar_Amplitude_Second (mV)",
        "Bipolar_AUC_First",
        "Bipolar_AUC_Second",
    ]
    for c in ensure_cols:
        if c not in df_combined.columns:
            df_combined[c] = np.nan

    # ----------------------------
    # STEP 8: Output table (df_m_wave_cv_amp)
    # ----------------------------
    output_columns = [
        "MVIC Set",
        "Onset_Time",
        "Proximal_Peak_Time",
        "Distal_Peak_Time",
        "Proximal_Latency (ms)",
        "Distal_Latency (ms)",
        "Proximal_to_Distal_Delay (ms)",
        "Conduction_Velocity (m_per_s)",

        # Proximal
        "Proximal_Amplitude_First (mV)",
        "Proximal_Amplitude_Second (mV)",
        "Proximal_AUC_First",
        "Proximal_AUC_Second",

        # Distal
        "Distal_Amplitude_First (mV)",
        "Distal_Amplitude_Second (mV)",
        "Distal_AUC_First",
        "Distal_AUC_Second",

        # Bipolar (descriptive)
        "Bipolar_Amplitude_First (mV)",
        "Bipolar_Amplitude_Second (mV)",
        "Bipolar_AUC_First",
        "Bipolar_AUC_Second",

        "Proximal_Detection_Method",
        "Distal_Detection_Method",
        "QC_Flag",
    ]
    # (All should exist now, but keep defensive selection)
    df_m_wave_cv_amp = df_combined[[c for c in output_columns if c in df_combined.columns]].copy()

    # ----------------------------
    # STEP 9: Summary statistics (clean trials)
    # ----------------------------
    df_clean = df_combined[df_combined["QC_Flag"] == ""].copy()
    df_summary = pd.DataFrame({
        "Metric": [
            "Proximal Latency (ms)",
            "Distal Latency (ms)",
            "Proximal-to-Distal Delay (ms)",
            "Conduction Velocity (m/s)",
        ],
        "Mean": [
            df_clean["Proximal_Latency (ms)"].mean(),
            df_clean["Distal_Latency (ms)"].mean(),
            df_clean["Proximal_to_Distal_Delay (ms)"].mean(),
            df_clean["Conduction_Velocity (m_per_s)"].mean(),
        ],
        "SD": [
            df_clean["Proximal_Latency (ms)"].std(),
            df_clean["Distal_Latency (ms)"].std(),
            df_clean["Proximal_to_Distal_Delay (ms)"].std(),
            df_clean["Conduction_Velocity (m_per_s)"].std(),
        ],
    })

    # ----------------------------
    # STEP 10: Multi-plot (DO NOT STRIP)
    # ----------------------------
    fig = None
    if make_plots:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        x = np.arange(len(df_combined))
        width = 0.35
        colors = ["red" if flag else "darkgreen" for flag in (df_combined["QC_Flag"] != "")]

        mvic_sets = df_combined["MVIC Set"].to_numpy()

        # Plot 1: Latencies (prox vs dist)
        ax1 = axes[0, 0]
        ax1.bar(x - width/2, df_combined["Proximal_Latency (ms)"], width, label="Proximal", alpha=0.8)
        ax1.bar(x + width/2, df_combined["Distal_Latency (ms)"], width, label="Distal", alpha=0.8)
        ax1.set_xlabel("Trial (MVIC Set)")
        ax1.set_ylabel("Latency (ms)")
        ax1.set_title("Onset to Peak Latencies", fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(mvic_sets)
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Plot 2: Delay
        ax2 = axes[0, 1]
        ax2.bar(x, df_combined["Proximal_to_Distal_Delay (ms)"], alpha=0.8)
        ax2.axhline(y=0, linestyle="--", linewidth=1, alpha=0.5)
        ax2.set_xlabel("Trial (MVIC Set)")
        ax2.set_ylabel("Delay (ms)")
        ax2.set_title("Proximal-to-Distal Peak Delay", fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(mvic_sets)
        ax2.grid(alpha=0.3)

        # Plot 3: Conduction velocity (red = flagged)
        ax3 = axes[1, 0]
        ax3.bar(x, df_combined["Conduction_Velocity (m_per_s)"], color=colors, alpha=0.8)
        ax3.set_xlabel("Trial (MVIC Set)")
        ax3.set_ylabel("Conduction Velocity (m/s)")
        ax3.set_title("Estimated Conduction Velocity\n(Red = Flagged)", fontweight="bold")
        ax3.set_xticks(x)
        ax3.set_xticklabels(mvic_sets)
        ax3.grid(alpha=0.3)

        # Plot 4: Amplitude comparison (prox vs dist)
        ax4 = axes[1, 1]
        if "Proximal_Amplitude_First (mV)" in df_combined.columns and "Distal_Amplitude_First (mV)" in df_combined.columns:
            ax4.scatter(
                df_combined["Proximal_Amplitude_First (mV)"],
                df_combined["Distal_Amplitude_First (mV)"],
                c=colors, s=80, alpha=0.7, edgecolors="black", linewidth=0.5
            )
            ax4.set_xlabel("Proximal Amplitude First (mV)")
            ax4.set_ylabel("Distal Amplitude First (mV)")
            ax4.set_title("Proximal vs Distal Amplitude\n(Red = Flagged)", fontweight="bold")
            ax4.grid(alpha=0.3)

            max_amp = max(
                float(np.nanmax(df_combined["Proximal_Amplitude_First (mV)"].to_numpy())),
                float(np.nanmax(df_combined["Distal_Amplitude_First (mV)"].to_numpy())),
            )
            ax4.plot([0, max_amp], [0, max_amp], "k--", alpha=0.3, linewidth=1)
        else:
            ax4.text(0.5, 0.5, "Amplitude columns not available", ha="center", va="center")
            ax4.set_axis_off()

        plt.tight_layout()

        if save:
            os.makedirs(results_ut, exist_ok=True)
            fig_path = os.path.join(results_ut, "M_wave_latency_analysis.png")
            fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
            if verbose:
                print(f"\n✓ Visualization saved to: {fig_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

    # ----------------------------
    # STEP 11: Save CSVs
    # ----------------------------
    if save:
        os.makedirs(results_ut, exist_ok=True)
        df_m_wave_cv_amp.to_csv(os.path.join(results_ut, "M_wave_latency_and_conduction_velocity.csv"), index=False)
        df_summary.to_csv(os.path.join(results_ut, "M_wave_summary_statistics.csv"), index=False)
        if verbose:
            print("\n✓ Saved latency/CV CSVs")

    if return_fig:
        if fig is None:
            fig = plt.figure()
        return df_m_wave_cv_amp, df_summary, fig
    return df_m_wave_cv_amp, df_summary


def run_emg_mwave_nma(
    df_emg_mwave_filt: pd.DataFrame,
    NMA_1_comments: pd.DataFrame,
    NMA_2_comments: pd.DataFrame,
    NMA_3_comments: pd.DataFrame,
    results_ut: str,
    stim_threshold: float = 4.9,
    emg_threshold_multiplier: float = 5.0,
    baseline_window: float = 0.01,
    artifact_mode: str = "fixed",
    fixed_artifact_pre: float = 0.008,
    fixed_artifact_post: float = 0.007,
    artifact_overrides: Optional[Dict[str, Dict[str, Any]]] = None,  # ✅ ADD
    derivative_search_window: float = 0.015,
    baseline_eps: float = 0.0,
    second_phase_min_after_max: bool = True,
    include_bipolar: bool = True,
    bipolar_col: str = "Bipolar EMG",
    show: bool = True,
    save: bool = True,
    save_csv: bool = True,
) -> Dict[str, pd.DataFrame]:

    """
    Convenience runner (artifact window controls exposed).

    Returns a dict containing:
      - UT_time_ranges (as a DataFrame)
      - proximal, distal, bipolar (if computed)
      - m_wave_cv_amp (merged latency/CV + prox/dist/bipolar amps & AUCs)
      - latency_summary
    """
    UT_time_ranges = build_ut_time_ranges(NMA_1_comments, NMA_2_comments, NMA_3_comments)

    common_kwargs = dict(
        stim_threshold=stim_threshold,
        emg_threshold_multiplier=emg_threshold_multiplier,
        baseline_window=baseline_window,
        artifact_mode=artifact_mode,
        fixed_artifact_pre=fixed_artifact_pre,
        fixed_artifact_post=fixed_artifact_post,
        artifact_overrides=artifact_overrides,
        derivative_search_window=derivative_search_window,
        baseline_eps=baseline_eps,
        second_phase_min_after_max=second_phase_min_after_max,
        show=show,
        save=save,
    )

    df_prox = analyze_proximal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **common_kwargs)
    df_dist = analyze_distal_mwave(df_emg_mwave_filt, UT_time_ranges, results_ut, **common_kwargs)

    df_bip = pd.DataFrame()
    if include_bipolar:
        if bipolar_col in df_emg_mwave_filt.columns:
            df_bip = analyze_bipolar_mwave(
                df_emg_mwave_filt,
                UT_time_ranges,
                results_ut,
                emg_col=bipolar_col,
                **common_kwargs
            )
        else:
            print(f"⚠ Bipolar requested but '{bipolar_col}' not found in df_emg_mwave_filt. Skipping bipolar.")

    df_m_wave_cv_amp, df_summary, _fig = compute_latency_and_conduction_velocity(
        df_M_wave_proximal_results=df_prox,
        df_M_wave_distal_results=df_dist,
        df_M_wave_bipolar_results=(df_bip if not df_bip.empty else None),
        results_ut=results_ut,
        save=save_csv,
        verbose=True,
        make_plots=True,
        show=show,
        return_fig=True,
    )

    if save_csv:
        os.makedirs(results_ut, exist_ok=True)
        df_prox.to_csv(os.path.join(results_ut, "M_wave_proximal_results.csv"), index=False)
        df_dist.to_csv(os.path.join(results_ut, "M_wave_distal_results.csv"), index=False)
        if include_bipolar and not df_bip.empty:
            df_bip.to_csv(os.path.join(results_ut, "M_wave_bipolar_results.csv"), index=False)

    out: Dict[str, pd.DataFrame] = {
        "UT_time_ranges": pd.DataFrame(
            [(k, a, b) for k, ranges in UT_time_ranges.items() for (a, b) in ranges],
            columns=["set_key", "start_time", "end_time"]
        ),
        "proximal": df_prox,
        "distal": df_dist,
        "m_wave_cv_amp": df_m_wave_cv_amp,
        "latency_summary": df_summary,
    }
    if include_bipolar:
        out["bipolar"] = df_bip

    return out
