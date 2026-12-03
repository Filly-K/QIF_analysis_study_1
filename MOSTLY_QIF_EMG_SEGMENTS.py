"""
MOSTLY_QIF_EMG_SEGMENTS.py

EMG segment builder for Study 1.

Centralizes ALL time-window definitions (segments) used downstream:
- Peak / max RMS (MVIC & MVDC; NMA and post-QIF)
- RMS/AUC/PSD drift across QIF sets
- UT segments after each QIF set (for fatigue progression analysis)
- M-wave analyses for rested UT replicates (separate UT file) and NMA_i_UT blocks

Robust to "dirty" UT files that contain metadata/header rows in the time column
(e.g., "TimeFormat="). We coerce the time column to numeric and drop rows where
time is NaN. NOTE: this cleaning is for df_ut_raw (rested UT file), not for
df_qif_comments (your QIF comments are already numeric as you showed).

Label conventions supported (matches your example outputs)
---------------------------------------------------------
QIF comments (main file):
- QIF_start / QIF_end
- set_1_start / set_1_end
- UT_1_start / UT_1_end          (post-set UTs)
- MVIC_1_start / MVIC_1_end
- MVDC_1_start / MVDC_1_end
...

NMA comments (separate per NMA; usually provided as a dict):
- NMA_3_UT_start / NMA_3_UT_end
- NMA_3_MVIC_start / NMA_3_MVIC_end
- NMA_3_MVDC_start / NMA_3_MVDC_end
...

Rested UT comments (separate file):
- UT_1_start / UT_1_end
- UT_2_start / UT_2_end
...

Design choices
--------------
- We return ALL replicates for each family (indexed segments). No singleton FT_UT.
- We return convenience ordered lists of keys for deterministic downstream loops.
- We include BOTH:
  (a) post-set UTs from df_qif_comments (fatigue progression),
  (b) rested UT replicates from df_ut_raw + ut_comments (baseline M-wave quality).

"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union, Iterable

import os
import pandas as pd


DEFAULT_TIME_COL = "time_s"
DEFAULT_EMG_CHANNELS = ("Proximal EMG", "Distal EMG", "Bipolar EMG")


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------

@dataclass
class EMGSegmentsConfig:
    time_col: str = DEFAULT_TIME_COL
    emg_channels: Tuple[str, ...] = DEFAULT_EMG_CHANNELS

    # ---- Main QIF families ----
    nma_mvic_template: str = "NMA_{i}_MVIC_{edge}"
    nma_mvdc_template: str = "NMA_{i}_MVDC_{edge}"
    nma_ut_template: str = "NMA_{i}_UT_{edge}"

    postset_ut_template: str = "UT_{i}_{edge}"        # from df_qif_comments
    postset_mvic_template: str = "MVIC_{i}_{edge}"
    postset_mvdc_template: str = "MVDC_{i}_{edge}"

    qif_set_template: str = "set_{i}_{edge}"

    # Optional clamp for QIF extraction
    qif_window_start_label: Optional[str] = None  # e.g., "QIF_start"
    qif_window_end_label: Optional[str] = None    # e.g., "QIF_end"

    max_nma: int = 10
    max_postset: int = 80
    max_sets_infer: int = 80

    inclusive_end: bool = True

    # ---- Rested UT families (separate UT file) ----
    ut_numbered_template: str = "UT_{i}_{edge}"
    max_ut_numbered: int = 80

    # Cleaning behavior for "dirty" rested UT file
    drop_rows_with_non_numeric_time: bool = True

    # Optional export
    save_segments_csv: bool = False
    save_segments_dir_key: str = "results_emg"
    save_prefix: str = "EMG_SEG"


# ------------------------------------------------------------------------------
# Helpers: comment label lookup
# ------------------------------------------------------------------------------

def _detect_comments_col(df_comments: pd.DataFrame) -> Optional[str]:
    if df_comments is None or df_comments.empty:
        return None
    for c in ["comments", "comment", "Comments", "Comment", "label", "Label", "text", "Text"]:
        if c in df_comments.columns:
            return c
    obj_cols = [c for c in df_comments.columns if df_comments[c].dtype == object]
    return obj_cols[0] if obj_cols else None


def _iter_comment_frames(*maybe_frames) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for item in maybe_frames:
        if item is None:
            continue
        if isinstance(item, pd.DataFrame):
            if not item.empty:
                frames.append(item)
        elif isinstance(item, dict):
            for _, df in item.items():
                if isinstance(df, pd.DataFrame) and not df.empty:
                    frames.append(df)
        else:
            try:
                for df in item:
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        frames.append(df)
            except TypeError:
                pass
    return frames


def find_label_time(label: str, time_col: str, *comment_frames, pick: str = "first") -> Optional[float]:
    """
    Find time (seconds) for a given comment label across one or more comment dfs.
    label is a STRING (e.g., "UT_1_start"); time_col must be numeric seconds.
    """
    for dfc in _iter_comment_frames(*comment_frames):
        if dfc is None or dfc.empty or time_col not in dfc.columns:
            continue
        ccol = _detect_comments_col(dfc)
        if ccol is None:
            continue
        mask = dfc[ccol].astype(str) == str(label)
        if not mask.any():
            continue
        times = pd.to_numeric(dfc.loc[mask, time_col], errors="coerce").dropna()
        if times.empty:
            continue
        return float(times.max()) if pick == "last" else float(times.min())
    return None


# ------------------------------------------------------------------------------
# Core utilities
# ------------------------------------------------------------------------------

def _coerce_time_numeric(df: pd.DataFrame, time_col: str) -> Tuple[pd.DataFrame, int]:
    """Coerce time column to numeric; drop rows where time is NaN."""
    if df is None or df.empty or time_col not in df.columns:
        return df, 0
    t = pd.to_numeric(df[time_col], errors="coerce")
    keep = t.notna()
    n_drop = int((~keep).sum())
    if n_drop:
        df2 = df.loc[keep].copy()
        df2[time_col] = t.loc[keep].astype(float)
        return df2, n_drop
    df2 = df.copy()
    df2[time_col] = t.astype(float)
    return df2, 0


def _scan_template_ranges(template: str, max_i: int, time_col: str, comment_frames: Tuple[Any, ...], pick: str = "first") -> Dict[int, Tuple[float, float]]:
    out: Dict[int, Tuple[float, float]] = {}
    for i in range(1, int(max_i) + 1):
        s = template.format(i=i, edge="start")
        e = template.format(i=i, edge="end")
        t0 = find_label_time(s, time_col, *comment_frames, pick=pick)
        t1 = find_label_time(e, time_col, *comment_frames, pick=pick)
        if t0 is None or t1 is None:
            continue
        if float(t1) <= float(t0):
            continue
        out[i] = (float(t0), float(t1))
    return out


def _infer_completed_sets(cfg: EMGSegmentsConfig, comment_frames: Tuple[Any, ...]) -> int:
    last_ok = 0
    for i in range(1, int(cfg.max_sets_infer) + 1):
        s = cfg.qif_set_template.format(i=i, edge="start")
        e = cfg.qif_set_template.format(i=i, edge="end")
        if find_label_time(s, cfg.time_col, *comment_frames) is not None and find_label_time(e, cfg.time_col, *comment_frames) is not None:
            last_ok = i
        else:
            break
    return last_ok


def _slice_df(df: Optional[pd.DataFrame], time_col: str, t0: float, t1: float, inclusive_end: bool) -> Optional[pd.DataFrame]:
    if df is None or df.empty or time_col not in df.columns:
        return None
    if inclusive_end:
        m = (df[time_col] >= t0) & (df[time_col] <= t1)
    else:
        m = (df[time_col] >= t0) & (df[time_col] < t1)
    return df.loc[m].copy()


def _safe_out_dir(results_paths: Optional[Dict[str, str]], fallback: Optional[str], key: str) -> str:
    if isinstance(results_paths, dict) and key in results_paths and results_paths[key]:
        out = results_paths[key]
        os.makedirs(out, exist_ok=True)
        return out
    if fallback:
        os.makedirs(fallback, exist_ok=True)
        return fallback
    return os.getcwd()


def _keys_sorted_by_suffix_int(keys: List[str], prefix: str) -> List[str]:
    def _k(x: str) -> int:
        try:
            return int(x.replace(prefix, "").split("_")[0])
        except Exception:
            return 10**9
    return sorted(keys, key=_k)


def _format_ranges(rng: Dict[int, Tuple[float, float]]) -> List[str]:
    return [f"{i}: {t0:.3f}–{t1:.3f}" for i, (t0, t1) in sorted(rng.items(), key=lambda x: x[0])]


# ------------------------------------------------------------------------------
# Segment object
# ------------------------------------------------------------------------------

@dataclass
class EMGSegment:
    name: str
    start_s: float
    end_s: float
    source: str  # "QIF" or "UT_REST"
    n_samples_raw: int
    n_samples_amp: int
    n_samples_mwave: int
    df_raw: Optional[pd.DataFrame] = None
    df_amp: Optional[pd.DataFrame] = None
    df_mwave: Optional[pd.DataFrame] = None


# ------------------------------------------------------------------------------
# Builder
# ------------------------------------------------------------------------------

def build_emg_segments(
    df_emg_raw: Optional[pd.DataFrame],
    df_emg_amp_filt: Optional[pd.DataFrame],
    df_emg_mwave_filt: Optional[pd.DataFrame],
    df_qif_comments: Optional[pd.DataFrame],
    nma_comments: Optional[Union[Dict[str, pd.DataFrame], Iterable[pd.DataFrame]]] = None,
    completed_sets: Optional[int] = None,

    # Optional separate rested UT source (recommended baseline M-wave)
    df_ut_raw: Optional[pd.DataFrame] = None,
    df_ut_mwave_filt: Optional[pd.DataFrame] = None,
    ut_comments: Optional[pd.DataFrame] = None,

    cfg: Optional[EMGSegmentsConfig] = None,
    results_paths: Optional[Dict[str, str]] = None,
    fallback_output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if cfg is None:
        cfg = EMGSegmentsConfig()

    time_col = cfg.time_col
    warnings: List[str] = []

    main_comment_frames = (df_qif_comments, nma_comments)

    # --------------------------
    # QIF segments (main file)
    # --------------------------
    qif = {
        "overall_window_s": None,
        "completed_sets": 0,
        "ranges": {},
        "ranges_pretty": {},
        "segments": {},
        "ordered_keys": {
            "nma_ut_keys": [],
            "nma_mvic_keys": [],
            "nma_mvdc_keys": [],
            "ut_keys": [],
            "mvic_keys": [],
            "mvdc_keys": [],
            "set_keys": [],
        },
    }

    if df_emg_raw is None:
        warnings.append("df_emg_raw is None; QIF segmentation skipped.")
    else:
        if time_col not in df_emg_raw.columns:
            raise ValueError(f"df_emg_raw missing time column '{time_col}'")

        overall_t0 = float(pd.to_numeric(df_emg_raw[time_col], errors="coerce").dropna().min())
        overall_t1 = float(pd.to_numeric(df_emg_raw[time_col], errors="coerce").dropna().max())

        if cfg.qif_window_start_label:
            t = find_label_time(cfg.qif_window_start_label, time_col, *main_comment_frames)
            if t is None:
                warnings.append(f"QIF window_start_label '{cfg.qif_window_start_label}' not found; using raw start.")
            else:
                overall_t0 = max(overall_t0, float(t))
        if cfg.qif_window_end_label:
            t = find_label_time(cfg.qif_window_end_label, time_col, *main_comment_frames)
            if t is None:
                warnings.append(f"QIF window_end_label '{cfg.qif_window_end_label}' not found; using raw end.")
            else:
                overall_t1 = min(overall_t1, float(t))

        if overall_t1 <= overall_t0:
            warnings.append("QIF overall window invalid after clamp; using full raw range.")
            overall_t0 = float(pd.to_numeric(df_emg_raw[time_col], errors="coerce").dropna().min())
            overall_t1 = float(pd.to_numeric(df_emg_raw[time_col], errors="coerce").dropna().max())

        qif["overall_window_s"] = (overall_t0, overall_t1)

        # ranges
        rng_nma_ut = _scan_template_ranges(cfg.nma_ut_template, cfg.max_nma, time_col, main_comment_frames)
        rng_nma_mvic = _scan_template_ranges(cfg.nma_mvic_template, cfg.max_nma, time_col, main_comment_frames)
        rng_nma_mvdc = _scan_template_ranges(cfg.nma_mvdc_template, cfg.max_nma, time_col, main_comment_frames)

        rng_ut = _scan_template_ranges(cfg.postset_ut_template, cfg.max_postset, time_col, (df_qif_comments,))
        rng_post_mvic = _scan_template_ranges(cfg.postset_mvic_template, cfg.max_postset, time_col, (df_qif_comments,))
        rng_post_mvdc = _scan_template_ranges(cfg.postset_mvdc_template, cfg.max_postset, time_col, (df_qif_comments,))

        if completed_sets is None:
            completed_sets = _infer_completed_sets(cfg, (df_qif_comments, nma_comments))
            if completed_sets == 0:
                warnings.append("Could not infer completed_sets from set_i labels; SET ranges empty.")
        completed_sets = int(completed_sets)
        rng_set = _scan_template_ranges(cfg.qif_set_template, completed_sets, time_col, (df_qif_comments,))

        # clamp helper
        def _clamp(d: Dict[int, Tuple[float, float]]) -> Dict[int, Tuple[float, float]]:
            out = {}
            for i, (t0, t1) in d.items():
                t0c = max(float(t0), overall_t0)
                t1c = min(float(t1), overall_t1)
                if t1c > t0c:
                    out[i] = (t0c, t1c)
            return out

        rng_nma_ut = _clamp(rng_nma_ut)
        rng_nma_mvic = _clamp(rng_nma_mvic)
        rng_nma_mvdc = _clamp(rng_nma_mvdc)
        rng_ut = _clamp(rng_ut)
        rng_post_mvic = _clamp(rng_post_mvic)
        rng_post_mvdc = _clamp(rng_post_mvdc)
        rng_set = _clamp(rng_set)

        qif["completed_sets"] = completed_sets
        qif["ranges"] = {
            "NMA_UT": rng_nma_ut,
            "NMA_MVIC": rng_nma_mvic,
            "NMA_MVDC": rng_nma_mvdc,
            "UT": rng_ut,
            "MVIC": rng_post_mvic,
            "MVDC": rng_post_mvdc,
            "SET": rng_set,
        }
        qif["ranges_pretty"] = {k: _format_ranges(v) for k, v in qif["ranges"].items()}

        # build segments
        segments: Dict[str, EMGSegment] = {}

        def _add(prefix: str, ranges: Dict[int, Tuple[float, float]]):
            for i, (t0, t1) in ranges.items():
                name = f"{prefix}_{i}"
                raw_seg = _slice_df(df_emg_raw, time_col, t0, t1, cfg.inclusive_end)
                amp_seg = _slice_df(df_emg_amp_filt, time_col, t0, t1, cfg.inclusive_end) if df_emg_amp_filt is not None else None
                mw_seg = _slice_df(df_emg_mwave_filt, time_col, t0, t1, cfg.inclusive_end) if df_emg_mwave_filt is not None else None
                segments[name] = EMGSegment(
                    name=name, start_s=float(t0), end_s=float(t1), source="QIF",
                    n_samples_raw=0 if raw_seg is None else int(len(raw_seg)),
                    n_samples_amp=0 if amp_seg is None else int(len(amp_seg)),
                    n_samples_mwave=0 if mw_seg is None else int(len(mw_seg)),
                    df_raw=raw_seg, df_amp=amp_seg, df_mwave=mw_seg
                )

        _add("NMA_UT", rng_nma_ut)
        _add("NMA_MVIC", rng_nma_mvic)
        _add("NMA_MVDC", rng_nma_mvdc)
        _add("UT", rng_ut)
        _add("MVIC", rng_post_mvic)
        _add("MVDC", rng_post_mvdc)
        _add("SET", rng_set)

        qif["segments"] = segments

        # ordered key lists
        qif["ordered_keys"]["nma_ut_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("NMA_UT_")], "NMA_UT_")
        qif["ordered_keys"]["nma_mvic_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("NMA_MVIC_")], "NMA_MVIC_")
        qif["ordered_keys"]["nma_mvdc_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("NMA_MVDC_")], "NMA_MVDC_")
        qif["ordered_keys"]["ut_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("UT_")], "UT_")
        qif["ordered_keys"]["mvic_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("MVIC_")], "MVIC_")
        qif["ordered_keys"]["mvdc_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("MVDC_")], "MVDC_")
        qif["ordered_keys"]["set_keys"] = _keys_sorted_by_suffix_int([k for k in segments if k.startswith("SET_")], "SET_")

    # --------------------------
    # Rested UT segments (separate file) - ALL replicates
    # --------------------------
    ut_rest = {
        "overall_window_s": None,
        "ranges": {},
        "ranges_pretty": {},
        "segments": {},
        "ut_replicate_keys": [],
    }

    if df_ut_raw is None:
        warnings.append("df_ut_raw is None; rested UT segmentation skipped.")
    else:
        if cfg.drop_rows_with_non_numeric_time:
            df_ut_raw, n_drop = _coerce_time_numeric(df_ut_raw, time_col)
            if n_drop:
                warnings.append(f"UT_REST df_ut_raw: dropped {n_drop} rows with non-numeric {time_col} (e.g., header/meta lines).")
            if df_ut_mwave_filt is not None:
                df_ut_mwave_filt, n_drop2 = _coerce_time_numeric(df_ut_mwave_filt, time_col)
                if n_drop2:
                    warnings.append(f"UT_REST df_ut_mwave_filt: dropped {n_drop2} rows with non-numeric {time_col}.")

        if df_ut_raw is None or df_ut_raw.empty or time_col not in df_ut_raw.columns:
            warnings.append(f"df_ut_raw missing usable numeric time column '{time_col}'; rested UT segmentation skipped.")
        else:
            ut_rest["overall_window_s"] = (float(df_ut_raw[time_col].min()), float(df_ut_raw[time_col].max()))

            rng_ut_num = _scan_template_ranges(cfg.ut_numbered_template, cfg.max_ut_numbered, time_col, (ut_comments,))
            ut_rest["ranges"] = {"UT_REST": rng_ut_num}
            ut_rest["ranges_pretty"] = {"UT_REST": _format_ranges(rng_ut_num)}

            ut_segments: Dict[str, EMGSegment] = {}
            for i, (t0, t1) in rng_ut_num.items():
                name = f"UT_REST_{i}"
                raw_seg = _slice_df(df_ut_raw, time_col, t0, t1, cfg.inclusive_end)
                mw_seg = _slice_df(df_ut_mwave_filt, time_col, t0, t1, cfg.inclusive_end) if df_ut_mwave_filt is not None else None
                ut_segments[name] = EMGSegment(
                    name=name, start_s=float(t0), end_s=float(t1), source="UT_REST",
                    n_samples_raw=0 if raw_seg is None else int(len(raw_seg)),
                    n_samples_amp=0,
                    n_samples_mwave=0 if mw_seg is None else int(len(mw_seg)),
                    df_raw=raw_seg, df_amp=None, df_mwave=mw_seg
                )

            ut_rest["segments"] = ut_segments
            ut_rest["ut_replicate_keys"] = _keys_sorted_by_suffix_int(list(ut_segments.keys()), "UT_REST_")

    # --------------------------
    # Optional CSV export
    # --------------------------
    saved_csv_paths: List[str] = []
    if cfg.save_segments_csv:
        out_dir = _safe_out_dir(results_paths, fallback_output_dir, cfg.save_segments_dir_key)

        def _save(seg: EMGSegment):
            nonlocal saved_csv_paths
            if seg.df_raw is not None:
                p = os.path.join(out_dir, f"{cfg.save_prefix}_{seg.source}_{seg.name}_RAW.csv")
                seg.df_raw.to_csv(p, index=False); saved_csv_paths.append(p)
            if seg.df_amp is not None:
                p = os.path.join(out_dir, f"{cfg.save_prefix}_{seg.source}_{seg.name}_AMP.csv")
                seg.df_amp.to_csv(p, index=False); saved_csv_paths.append(p)
            if seg.df_mwave is not None:
                p = os.path.join(out_dir, f"{cfg.save_prefix}_{seg.source}_{seg.name}_MWAVE.csv")
                seg.df_mwave.to_csv(p, index=False); saved_csv_paths.append(p)

        for seg in qif.get("segments", {}).values():
            _save(seg)
        for seg in ut_rest.get("segments", {}).values():
            _save(seg)

    return {"cfg": cfg.__dict__.copy(), "warnings": warnings, "qif": qif, "ut_rest": ut_rest, "saved_csv_paths": saved_csv_paths}


def quick_emg_segments_summary(seg_pkg: Dict[str, Any]) -> None:
    warnings = seg_pkg.get("warnings", [])
    if warnings:
        print("Warnings:")
        for w in warnings:
            print(f"  ⚠️ {w}")

    qif = seg_pkg.get("qif", {})
    ut_rest = seg_pkg.get("ut_rest", {})

    print("\n--- QIF ---")
    print(f"Overall window: {qif.get('overall_window_s')}")
    print(f"Completed sets: {qif.get('completed_sets')}")

    rp = qif.get("ranges_pretty", {})
    if rp:
        print("\nTime ranges (QIF):")
        for fam in ["NMA_MVIC", "NMA_MVDC", "NMA_UT", "UT", "MVIC", "MVDC", "SET"]:
            lst = rp.get(fam, [])
            print(f"  {fam}:")
            for s in lst:
                print(f"    {s}")

    ok = qif.get("ordered_keys", {})
    print("\nOrdered QIF keys (counts):")
    for k in ["nma_ut_keys", "nma_mvic_keys", "nma_mvdc_keys", "ut_keys", "mvic_keys", "mvdc_keys", "set_keys"]:
        print(f"  {k}: {len(ok.get(k, []))}")

    print("\n--- UT_REST (separate file) ---")
    print(f"Overall window: {ut_rest.get('overall_window_s')}")
    rp2 = ut_rest.get("ranges_pretty", {})
    if rp2:
        print("\nTime ranges (UT_REST):")
        for s in rp2.get("UT_REST", []):
            print(f"  {s}")

    print(f"ut_replicate_keys: {len(ut_rest.get('ut_replicate_keys', []))}")
