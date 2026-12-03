# MOSTLY_QIF_EMG_M_WAVE_NORMAL.py
"""
Segment-wise EMG amplitude normalisation to M-wave amplitudes.

UPDATED (Bipolar-aware)
-----------------------
Supports using measured Bipolar M-wave amplitudes directly from
df_M_wave_complete_results_full:
    - "Bipolar_Amplitude_First (mV)"
    - "Bipolar_Amplitude_Full (mV)"

If bipolar metrics are missing/invalid for a given set, a legacy fallback can be used
(mean/prox/dist).

Returns a dict:
{
  "set_time_ranges": pd.DataFrame,
  "norm_map": pd.DataFrame,
  "df_emg_amp_norm": pd.DataFrame,
  "df_emg_amp_norm_qif": pd.DataFrame,
  "missing_sets": list[int],
  "warnings": list[str],
}
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# Helpers
# =============================================================================

def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _to_float(x: Any) -> Optional[float]:
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


def _find_time_for_label(
    df_comments: pd.DataFrame,
    label: str,
    time_col: str,
    comment_col: str
) -> Optional[float]:
    if df_comments is None or df_comments.empty:
        return None
    m = df_comments.loc[df_comments[comment_col].astype(str) == label, time_col]
    if m.empty:
        return None
    return _to_float(m.iloc[0])


def build_set_time_ranges(
    df_qif_comments: pd.DataFrame,
    *,
    max_sets: Optional[int] = None,
    time_col: str = "time_s",
    comment_col: str = "comments",
    prefix: str = "set_",
    start_suffix: str = "_start",
    end_suffix: str = "_end",
    verbose: bool = True,
) -> Dict[int, Tuple[float, float]]:
    if df_qif_comments is None or df_qif_comments.empty:
        if verbose:
            print("⚠ build_set_time_ranges: df_qif_comments is empty.")
        return {}

    labels = df_qif_comments[comment_col].astype(str).tolist()

    idxs = set()
    pat = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(start_suffix)}$")
    for lab in labels:
        m = pat.match(lab)
        if m:
            idxs.add(int(m.group(1)))

    if max_sets is not None:
        max_sets = int(max_sets)
        idxs = {i for i in idxs if i <= max_sets}
        idxs = idxs.union(set(range(1, max_sets + 1)))

    out: Dict[int, Tuple[float, float]] = {}
    for i in sorted(idxs):
        start_label = f"{prefix}{i}{start_suffix}"
        end_label = f"{prefix}{i}{end_suffix}"
        st = _find_time_for_label(df_qif_comments, start_label, time_col, comment_col)
        en = _find_time_for_label(df_qif_comments, end_label, time_col, comment_col)

        if st is None or en is None:
            if verbose:
                print(f"⚠ Missing start/end for Set {i}: {start_label}={st}, {end_label}={en}")
            continue
        if en <= st:
            if verbose:
                print(f"⚠ Invalid Set {i} window (end<=start): {st} -> {en}")
            continue
        out[i] = (float(st), float(en))

    if verbose:
        print(f"✓ Built {len(out)} set windows from df_qif_comments.")
        if len(out) > 0:
            k0 = next(iter(out))
            print(f"  Example: Set {k0} = {out[k0][0]:.3f}s to {out[k0][1]:.3f}s")
    return out


@dataclass
class EMGMWaveNormalConfig:
    # divisors: primary + fallback
    prox_metric: str = "Proximal_Amplitude_First (mV)"
    dist_metric: str = "Distal_Amplitude_First (mV)"
    bipolar_metric: str = "Bipolar_Amplitude_First (mV)"

    prox_metric_fallback: Optional[str] = "Proximal_Amplitude_Full (mV)"
    dist_metric_fallback: Optional[str] = "Distal_Amplitude_Full (mV)"
    bipolar_metric_fallback: Optional[str] = "Bipolar_Amplitude_Full (mV)"

    # EMG columns to normalise
    prox_emg_col: str = "Proximal EMG_RMS"
    dist_emg_col: str = "Distal EMG_RMS"
    bipolar_emg_col: str = "Bipolar EMG_RMS"

    # If bipolar metric missing/invalid, fallback divisor: mean/prox/dist
    bipolar_divisor_fallback_mode: str = "mean"  # "mean"|"prox"|"dist"

    time_col: str = "time_s"
    set_col: str = "Set"

    baseline_set_value: int = 0
    drop_baseline_in_qif_copy: bool = True

    min_divisor_mV: float = 1e-6
    allow_negative_divisor: bool = False

    append_normalised_cols: bool = True
    norm_suffix: str = "_mwave_norm"

    save_csv: bool = True
    filename_norm: str = "EMG_amp_normalised_to_M_wave.csv"
    filename_norm_qif: str = "EMG_amp_normalised_to_M_wave_QIF_only.csv"
    filename_norm_map: str = "EMG_amp_normalisation_map.csv"


def _get_divisor_for_set(
    df_m: pd.DataFrame,
    set_value: int,
    metric: str,
    metric_fallback: Optional[str],
    *,
    set_col: str,
    min_divisor_mV: float,
    allow_negative: bool,
) -> Tuple[Optional[float], Optional[str]]:

    if df_m is None or df_m.empty or metric is None:
        return None, None

    # IMPORTANT: make Set comparable
    df_m = df_m.copy()
    df_m[set_col] = pd.to_numeric(df_m[set_col], errors="coerce")

    rows = df_m.loc[df_m[set_col] == float(set_value)]
    if rows.empty:
        return None, None

    def _valid(v: Optional[float]) -> bool:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return False
        if (not allow_negative) and v < 0:
            return False
        if abs(v) < float(min_divisor_mV):
            return False
        return True

    def _first_valid_value(col: str) -> Optional[float]:
        if col not in rows.columns:
            return None
        vals = pd.to_numeric(rows[col], errors="coerce").to_numpy(dtype=float)
        for vv in vals:
            if np.isfinite(vv) and _valid(float(vv)):
                return float(vv)
        return None

    # Try primary metric across ALL duplicate rows
    v = _first_valid_value(metric)
    if v is not None:
        return v, metric

    # Try fallback across ALL duplicate rows
    if metric_fallback:
        v2 = _first_valid_value(metric_fallback)
        if v2 is not None:
            return v2, metric_fallback

    return None, None



def normalise_emg_by_set(
    df_emg_amp_filt: pd.DataFrame,
    df_M_wave_complete_results_full: pd.DataFrame,
    set_time_ranges: Dict[int, Tuple[float, float]],
    *,
    cfg: EMGMWaveNormalConfig,
    results_ut: Optional[str] = None,
    show: bool = True,  # kept for API compat (unused)
    save: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    warnings: List[str] = []
    missing_sets: List[int] = []

    if df_emg_amp_filt is None or df_emg_amp_filt.empty:
        raise ValueError("df_emg_amp_filt is empty.")
    if df_M_wave_complete_results_full is None or df_M_wave_complete_results_full.empty:
        raise ValueError("df_M_wave_complete_results_full is empty.")
    if cfg.set_col not in df_M_wave_complete_results_full.columns:
        raise KeyError(f"df_M_wave_complete_results_full must contain '{cfg.set_col}' column.")

    norm_slices: List[pd.DataFrame] = []
    norm_map_rows: List[Dict[str, Any]] = []

    for set_idx, (st, en) in sorted(set_time_ranges.items(), key=lambda kv: kv[0]):
        prox_div, prox_metric_used = _get_divisor_for_set(
            df_M_wave_complete_results_full, set_idx, cfg.prox_metric, cfg.prox_metric_fallback,
            set_col=cfg.set_col, min_divisor_mV=cfg.min_divisor_mV, allow_negative=cfg.allow_negative_divisor
        )
        dist_div, dist_metric_used = _get_divisor_for_set(
            df_M_wave_complete_results_full, set_idx, cfg.dist_metric, cfg.dist_metric_fallback,
            set_col=cfg.set_col, min_divisor_mV=cfg.min_divisor_mV, allow_negative=cfg.allow_negative_divisor
        )
        bip_div, bip_metric_used = _get_divisor_for_set(
            df_M_wave_complete_results_full, set_idx, cfg.bipolar_metric, cfg.bipolar_metric_fallback,
            set_col=cfg.set_col, min_divisor_mV=cfg.min_divisor_mV, allow_negative=cfg.allow_negative_divisor
        )

        if prox_div is None or dist_div is None:
            missing_sets.append(set_idx)
            warnings.append(f"Set {set_idx}: missing/invalid divisor(s) (prox={prox_div}, dist={dist_div}); skipped.")
            continue

        bip_mode = "metric"
        if bip_div is None:
            mode = str(cfg.bipolar_divisor_fallback_mode).lower()
            if mode == "prox":
                bip_div = prox_div
                bip_mode = "fallback_prox"
            elif mode == "dist":
                bip_div = dist_div
                bip_mode = "fallback_dist"
            else:
                bip_div = float(np.mean([prox_div, dist_div]))
                bip_mode = "fallback_mean"
            warnings.append(f"Set {set_idx}: bipolar metric missing/invalid; using {bip_mode} divisor ({bip_div:.6g}).")

        mask = (df_emg_amp_filt[cfg.time_col] >= st) & (df_emg_amp_filt[cfg.time_col] <= en)
        seg = df_emg_amp_filt.loc[mask].copy()
        if seg.empty:
            warnings.append(f"Set {set_idx}: no rows found in df_emg_amp_filt for {st}–{en}s.")
            continue

        seg[cfg.set_col] = int(set_idx)

        def _norm(series: pd.Series, div: float) -> pd.Series:
            return series.astype(float) / float(div)

        if cfg.append_normalised_cols:
            if cfg.prox_emg_col in seg.columns:
                seg[cfg.prox_emg_col + cfg.norm_suffix] = _norm(seg[cfg.prox_emg_col], prox_div)
            if cfg.dist_emg_col in seg.columns:
                seg[cfg.dist_emg_col + cfg.norm_suffix] = _norm(seg[cfg.dist_emg_col], dist_div)
            if cfg.bipolar_emg_col in seg.columns and bip_div is not None:
                seg[cfg.bipolar_emg_col + cfg.norm_suffix] = _norm(seg[cfg.bipolar_emg_col], bip_div)
        else:
            if cfg.prox_emg_col in seg.columns:
                seg[cfg.prox_emg_col] = _norm(seg[cfg.prox_emg_col], prox_div)
            if cfg.dist_emg_col in seg.columns:
                seg[cfg.dist_emg_col] = _norm(seg[cfg.dist_emg_col], dist_div)
            if cfg.bipolar_emg_col in seg.columns and bip_div is not None:
                seg[cfg.bipolar_emg_col] = _norm(seg[cfg.bipolar_emg_col], bip_div)

        norm_slices.append(seg)

        norm_map_rows.append({
            "Set": int(set_idx),
            "Start_Time_s": float(st),
            "End_Time_s": float(en),

            "Prox_Divisor_mV": float(prox_div),
            "Prox_Metric_Used": prox_metric_used,

            "Dist_Divisor_mV": float(dist_div),
            "Dist_Metric_Used": dist_metric_used,

            "Bipolar_Divisor_mV": float(bip_div) if bip_div is not None else np.nan,
            "Bipolar_Metric_Used": bip_metric_used,
            "Bipolar_Mode": bip_mode,

            "Rows": int(len(seg)),
        })

    df_norm = pd.concat(norm_slices, ignore_index=True) if norm_slices else pd.DataFrame()
    df_norm_map = pd.DataFrame(norm_map_rows)

    if cfg.drop_baseline_in_qif_copy:
        df_norm_qif = df_norm.loc[df_norm[cfg.set_col] != cfg.baseline_set_value].copy() if not df_norm.empty else pd.DataFrame()
    else:
        df_norm_qif = df_norm.copy()

    if save and cfg.save_csv and results_ut and not df_norm.empty:
        _ensure_dir(results_ut)
        p1 = os.path.join(results_ut, cfg.filename_norm)
        df_norm.to_csv(p1, index=False)
        if verbose:
            print(f"✓ Saved: {p1}")

        p2 = os.path.join(results_ut, cfg.filename_norm_qif)
        if not df_norm_qif.empty:
            df_norm_qif.to_csv(p2, index=False)
            if verbose:
                print(f"✓ Saved: {p2}")

        p3 = os.path.join(results_ut, cfg.filename_norm_map)
        df_norm_map.to_csv(p3, index=False)
        if verbose:
            print(f"✓ Saved: {p3}")

    return {
        "set_time_ranges": pd.DataFrame(
            [(k, v[0], v[1]) for k, v in sorted(set_time_ranges.items())],
            columns=["Set", "Start_Time_s", "End_Time_s"]
        ),
        "norm_map": df_norm_map,
        "df_emg_amp_norm": df_norm,
        "df_emg_amp_norm_qif": df_norm_qif,
        "missing_sets": sorted(set(missing_sets)),
        "warnings": warnings,
    }


def run_emg_m_wave_normal(
    df_emg_amp_filt: pd.DataFrame,
    df_qif_comments: pd.DataFrame,
    df_M_wave_complete_results_full: pd.DataFrame,
    *,
    results_ut: Optional[str] = None,
    cfg: Optional[EMGMWaveNormalConfig] = None,
    metrics_mode: str = "first",   # "first" or "full"
    set_col: str = "Set",
    baseline_set_value: int = 0,
    drop_first_row: bool = False,
    max_sets: Optional[int] = None,
    show: bool = True,
    save: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    cfg = cfg or EMGMWaveNormalConfig()
    cfg.set_col = set_col
    cfg.baseline_set_value = int(baseline_set_value)

    mode_tag = f"mwave_{metrics_mode}"
    cfg.norm_suffix = f"_mwave_{metrics_mode}_norm"
    cfg.filename_norm = f"EMG_amp_normalised_{mode_tag}.csv"
    cfg.filename_norm_qif = f"EMG_amp_normalised_{mode_tag}_QIF_only.csv"
    cfg.filename_norm_map = f"EMG_amp_normalisation_map_{mode_tag}.csv"

    if str(metrics_mode).lower() == "full":
        cfg.prox_metric = "Proximal_Amplitude_Full (mV)"
        cfg.dist_metric = "Distal_Amplitude_Full (mV)"
        cfg.bipolar_metric = "Bipolar_Amplitude_Full (mV)"

        cfg.prox_metric_fallback = "Proximal_Amplitude_First (mV)"
        cfg.dist_metric_fallback = "Distal_Amplitude_First (mV)"
        cfg.bipolar_metric_fallback = "Bipolar_Amplitude_First (mV)"
    else:
        cfg.prox_metric = "Proximal_Amplitude_First (mV)"
        cfg.dist_metric = "Distal_Amplitude_First (mV)"
        cfg.bipolar_metric = "Bipolar_Amplitude_First (mV)"

        cfg.prox_metric_fallback = "Proximal_Amplitude_Full (mV)"
        cfg.dist_metric_fallback = "Distal_Amplitude_Full (mV)"
        cfg.bipolar_metric_fallback = "Bipolar_Amplitude_Full (mV)"

    set_time_ranges = build_set_time_ranges(
        df_qif_comments,
        max_sets=max_sets,
        time_col=cfg.time_col,
        comment_col="comments",
        verbose=verbose,
    )

    out = normalise_emg_by_set(
        df_emg_amp_filt=df_emg_amp_filt,
        df_M_wave_complete_results_full=df_M_wave_complete_results_full,
        set_time_ranges=set_time_ranges,
        cfg=cfg,
        results_ut=results_ut,
        show=show,
        save=save,
        verbose=verbose,
    )

    if drop_first_row and isinstance(out.get("df_emg_amp_norm"), pd.DataFrame) and not out["df_emg_amp_norm"].empty:
        out["df_emg_amp_norm"] = out["df_emg_amp_norm"].iloc[1:].reset_index(drop=True)
        if isinstance(out.get("df_emg_amp_norm_qif"), pd.DataFrame) and not out["df_emg_amp_norm_qif"].empty:
            out["df_emg_amp_norm_qif"] = out["df_emg_amp_norm_qif"].iloc[1:].reset_index(drop=True)

    return out
