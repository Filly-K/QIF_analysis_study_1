# ---------------------------------------------------------------------
#  MOSTLY_QIF_LOADER.py  (updated to support Study 1 + Study 2)
# ---------------------------------------------------------------------

import os
import glob
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------
# Helper: determine how many QIF sets were completed from comments
# ---------------------------------------------------------------------
def determine_completed_sets(df_qif_comments, max_sets=10):
    """
    Count how many QIF sets (set_1 ... set_N) have both start and end
    comments present in df_qif_comments['comments'].
    """
    if df_qif_comments is None or df_qif_comments.empty:
        return 0

    if "comments" not in df_qif_comments.columns:
        # Try to auto-detect comment text column
        for c in ["Text", "Comment", "Comments", "text", "comment"]:
            if c in df_qif_comments.columns:
                df_qif_comments = df_qif_comments.rename(columns={c: "comments"})
                break

    comments = set(df_qif_comments["comments"].astype(str))
    completed = 0
    for i in range(1, max_sets + 1):
        if f"set_{i}_start" in comments and f"set_{i}_end" in comments:
            completed += 1
        else:
            break
    return completed


def extract_vm_skinfold(row) -> float | None:
    """
    Safely extract VM skinfold (mm) as a scalar float from a participant row.
    Tries multiple possible column names. Returns None if not available/invalid.
    """
    for key in ["VM skinfold (mm)"]:
        if key in row.index:
            val = row.get(key, None)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


# ---------------------------------------------------------------------
# Helper: minimal "DEXA-like" dataframe builder for Study 1
# ---------------------------------------------------------------------
def build_anthro_like_dexa(df_row):
    """
    For Study 1 there is no DEXA. This helper converts basic anthropometry
    (weight/height etc.) into a tiny DEXA-like DataFrame so that downstream
    code expecting 'Weight (kg)' and 'Height (m)' still works.

    df_row should be a single-row DataFrame.
    """
    if df_row is None or df_row.empty:
        return None

    row = df_row.iloc[0]
    out = {}

    # Body mass
    for key in ["weight", "Weight", "Body weight (kg)", "Body mass (kg)"]:
        if key in df_row.columns:
            out["Weight (kg)"] = float(row[key])
            break

    # Height
    h_val = None
    for key in ["height", "Height", "Stature (cm)", "Height (cm)", "height_cm"]:
        if key in df_row.columns:
            h_val = float(row[key])
            break

    if h_val is not None:
        if h_val > 3:
            h_val = h_val / 100.0
        out["Height (m)"] = h_val

    # VM skinfold if present
    for key in ["VM skinfold (mm) edge TR", "VM skinfold (mm)", "VM_skinfold_mm"]:
        if key in df_row.columns:
            out["VM skinfold (mm)"] = float(row[key])
            break

    # Optional: carry ID / Sex / participant_code etc.
    for key in ["ID", "Sex", "participant_code", "dominant_leg"]:
        if key in df_row.columns:
            out[key] = row[key]

    if not out:
        return None

    return pd.DataFrame([out])


# ---------------------------------------------------------------------
# STUDY 2 LOADER (original logic, slight tidy)
# ---------------------------------------------------------------------
def load_qif_study2_data(condition, participant_id,
                         base_dir="./data_study2"):
    """
    Load all QIF-related data for Study 2 (FOR vs PLA) for a given participant.

    Parameters
    ----------
    condition : str
        'X' or 'Y' (corresponds to V_X / V_Y folders).
    participant_id : int
        Numeric participant ID (e.g. 21).
    base_dir : str
        Root path of Study 2 data folder.

    Returns
    -------
    pkg : dict
        {
          "data": df_qif,
          "comments": df_qif_comments,
          "completed_sets": int,
          "participant_info": df_participant,
          "dexa_processed": df_dexa_final,
          "meta_peak_torque": float or None,
          "target_torque": list[float],
          "paths": dict_of_paths
        }
    """
    condition = str(condition).upper()
    if not condition.startswith("V_"):
        condition_dir = f"V_{condition}"
    else:
        condition_dir = condition

    visit_dir = os.path.join(base_dir, condition_dir)
    text_dir = os.path.join(visit_dir, "text")
    comments_dir = os.path.join(visit_dir, "comments")
    results_dir = os.path.join(visit_dir, "results", f"ID{participant_id}")

    # Create results subfolders
    analysis_types = ["ITT", "MVIC", "ST", "UT", "UT vs Qtp", "MVDC", "fatigue", "delay"]
    paths = {"results_main": results_dir}
    os.makedirs(results_dir, exist_ok=True)
    for a in analysis_types:
        sub = os.path.join(results_dir, a)
        os.makedirs(sub, exist_ok=True)
        key = f"results_{a.lower().replace(' ', '_').replace('vs_', '').replace('/', '_')}"
        paths[key] = sub

    # --- QIF & comments ---
    qif_path = os.path.join(text_dir, f"QIF_ID{participant_id}.txt")
    comments_path = os.path.join(comments_dir, f"QIF_ID{participant_id}.csv")
    df_qif = pd.read_csv(qif_path, delimiter='\t') if os.path.exists(qif_path) else None
    df_qif_comments = pd.read_csv(comments_path) if os.path.exists(comments_path) else None
    completed_sets = determine_completed_sets(df_qif_comments) if df_qif_comments is not None else 0

    # --- Metadata & DEXA ---
    meta_path = os.path.join(base_dir, "QIF_participants.csv")
    try:
        df_meta = pd.read_csv(meta_path, encoding='utf-8')
    except UnicodeDecodeError:
        print("⚠️ UTF-8 decoding failed — retrying with Latin-1 encoding...")
        df_meta = pd.read_csv(meta_path, encoding='latin1')

    df_meta.columns = df_meta.columns.astype(str).str.strip()
    df_participant = df_meta[df_meta["participant_code"] == participant_code].copy()

    # Default
    vm_skinfold_mm = None

    if df_participant.empty:
        print(f"⚠️ No metadata found for participant_code = {participant_code}.")
        df_dexa_like = None
        meta_peak_torque = None
        target_torque = []
    else:
        df_dexa_like = build_anthro_like_dexa(df_participant)
        meta_peak_torque = None     # determined later from MVDC analysis
        target_torque = []          # filled once MVDC peak is known
        print(f"✓ Study 1 results folders ready under: {results_dir}\n")
        
        
    # NEW: canonical VM skinfold scalar
    vm_skinfold_mm = None
    if df_dexa_like is not None and "VM skinfold (mm)" in df_dexa_like.columns:
        raw_vm = df_dexa_like["VM skinfold (mm)"].iloc[0]
    elif not df_participant.empty:
        row = df_participant.iloc[0]
        raw_vm = row.get(
            "VM skinfold (mm) edge TR",
            row.get("VM skinfold (mm)", row.get("VM_skinfold_mm", None)),
        )
    else:
        raw_vm = None

    # Force to a simple float or None
    try:
        if raw_vm is not None:
            # handle tuples / arrays like (10.0,) or array([10.0])
            if hasattr(raw_vm, "__len__") and not isinstance(raw_vm, str):
                raw_vm = raw_vm[0]
            if not pd.isna(raw_vm):
                vm_skinfold_mm = float(raw_vm)
    except Exception:
        vm_skinfold_mm = None


    # Normalize participant_info to a single-row DataFrame
    if isinstance(df_participant, pd.Series):
        df_participant = df_participant.to_frame().T
    elif isinstance(df_participant, pd.DataFrame) and len(df_participant) > 1:
        df_participant = df_participant.iloc[[0]].copy()
        
    return {
        "data": df_qif,
        "comments": df_qif_comments,
        "completed_sets": completed_sets,
        "participant_info": df_participant,
        "dexa_processed": df_dexa_final,
        "meta_peak_torque": meta_peak_torque,
        "target_torque": target_torque,
        "vm_skinfold_mm": vm_skinfold_mm,
        "paths": paths,
    }


# ---------------------------------------------------------------------
# STUDY 1 LOADER (new)
# ---------------------------------------------------------------------
def load_qif_study1_data(
    visit,
    participant_code,
    base_dir="./data",
):
    """
    Load all QIF-related data for Study 1 (test–retest, no DEXA).

    Directory layout (per visit):
        Study 1\\data\\V1\\V1_{participant_code}\\
            ├─ comments\\
            │   ├─ NMA_1_{DDMMYY}_comments.csv
            │   ├─ NMA_2_{DDMMYY}_comments.csv
            │   ├─ NMA_3_{DDMMYY}_comments.csv
            │   ├─ QIF_sets_{DDMMYY}_comments.csv
            │   └─ UT_fiber_type_{DDMMYY}_comments.csv
            ├─ text\\
            │   ├─ NMA_1_{DDMMYY}.txt
            │   ├─ NMA_2_{DDMMYY}.txt
            │   ├─ NMA_3_{DDMMYY}.txt
            │   ├─ QIF_{participant_code}_{DDMMYY}.txt
            │   └─ UT_fiber_type_{DDMMYY}.txt
            └─ FYER\\
                └─ qif_{participant_code}_{DDMMYY}.csv

        Results are stored under:
        Study 1\\data\\V1\\results\\{participant_code}\\...

    Returns
    -------
    pkg : dict
        QIF main data, NMA data, UT stim data, FYER, metadata, and paths.
    """
    visit = str(visit).upper()
    if visit not in {"V1", "V2"}:
        raise ValueError("visit must be 'V1' or 'V2' for Study 1.")

    # ------------------------------------------------------------------
    # Core paths
    # ------------------------------------------------------------------
    visit_dir = os.path.join(base_dir, visit)
    participant_folder = os.path.join(visit_dir, f"{visit}_{participant_code}")
    text_dir = os.path.join(participant_folder, "text")
    comments_dir = os.path.join(participant_folder, "comments")
    fyer_dir = os.path.join(participant_folder, "FYER")

    # Sanity print to confirm this function is actually being called
    print(f"\n[Study 1 loader] visit={visit}, participant_code={participant_code}")
    print(f"  participant_folder: {participant_folder}")

    # ------------------------------------------------------------------
    # Results paths (per visit, per participant_code)
    # ------------------------------------------------------------------
    results_dir = os.path.join(visit_dir, "results", participant_code)
    analysis_types = [
        "ITT",
        "MVIC",
        "ST",
        "UT",
        "UT vs Qtp",
        "MVDC",
        "fatigue",
        "delay",
        "NIRS",
    ]

    paths = {"results_main": results_dir}
    os.makedirs(results_dir, exist_ok=True)
    for a in analysis_types:
        sub = os.path.join(results_dir, a)
        os.makedirs(sub, exist_ok=True)
        key = f"results_{a.lower().replace(' ', '_').replace('vs_', '').replace('/', '_')}"
        paths[key] = sub

    # ------------------------------------------------------------------
    # QIF main file + QIF_sets comments
    # ------------------------------------------------------------------
    qif_pattern = os.path.join(text_dir, f"QIF_{participant_code}_*.txt")
    qif_files = glob.glob(qif_pattern)
    if not qif_files:
        raise FileNotFoundError(f"No QIF text file found for pattern: {qif_pattern}")
    qif_path = sorted(qif_files)[0]

    qif_comments_pattern = os.path.join(comments_dir, "QIF_sets_*_comments.csv")
    qif_comment_files = glob.glob(qif_comments_pattern)
    if not qif_comment_files:
        raise FileNotFoundError(f"No QIF_sets comments file found in: {comments_dir}")
    qif_comments_path = sorted(qif_comment_files)[0]

    df_qif = pd.read_csv(qif_path, delimiter="\t")
    df_qif_comments = pd.read_csv(qif_comments_path)
    completed_sets = determine_completed_sets(df_qif_comments)

    # ------------------------------------------------------------------
    # Locate NMA and UT file paths
    # ------------------------------------------------------------------
    nma_text_pattern = os.path.join(text_dir, "NMA_*.txt")
    nma_comment_pattern = os.path.join(comments_dir, "NMA_*_comments.csv")
    ut_text_pattern = os.path.join(text_dir, "UT_fiber_type*.txt")
    ut_comment_pattern = os.path.join(comments_dir, "UT_fiber_type*_comments.csv")

    nma_text_files = sorted(glob.glob(nma_text_pattern))
    nma_comment_files = sorted(glob.glob(nma_comment_pattern))
    ut_text_files = sorted(glob.glob(ut_text_pattern))
    ut_comment_files = sorted(glob.glob(ut_comment_pattern))

    print("\n[Study 1 loader] File discovery:")
    print(f"  text_dir:     {text_dir}")
    print(f"  comments_dir: {comments_dir}")
    print(f"  NMA text pattern:     {nma_text_pattern}")
    print(f"    -> found: {[os.path.basename(f) for f in nma_text_files]}")
    print(f"  NMA comments pattern: {nma_comment_pattern}")
    print(f"    -> found: {[os.path.basename(f) for f in nma_comment_files]}")
    print(f"  UT text pattern:      {ut_text_pattern}")
    print(f"    -> found: {[os.path.basename(f) for f in ut_text_files]}")
    print(f"  UT comments pattern:  {ut_comment_pattern}")
    print(f"    -> found: {[os.path.basename(f) for f in ut_comment_files]}")
    print()

    # ------------------------------------------------------------------
    # Load NMA_1/2/3 text + comments
    # ------------------------------------------------------------------
    nma_dfs = []
    for f in nma_text_files:
        try:
            df = pd.read_csv(f, delimiter="\t")
            if "time_s" in df.columns:
                df = df.sort_values("time_s").reset_index(drop=True)
            nma_dfs.append(df)
        except Exception as e:
            print(f"⚠️ Failed to load NMA text file {f}: {e}")
            nma_dfs.append(None)

    nma_coms = []
    for f in nma_comment_files:
        try:
            dfc = pd.read_csv(f)
            if "time_s" in dfc.columns:
                dfc = dfc.sort_values("time_s").reset_index(drop=True)
            nma_coms.append(dfc)
        except Exception as e:
            print(f"⚠️ Failed to load NMA comments file {f}: {e}")
            nma_coms.append(None)

    df_1 = nma_dfs[0] if len(nma_dfs) >= 1 else None
    df_2 = nma_dfs[1] if len(nma_dfs) >= 2 else None
    df_3 = nma_dfs[2] if len(nma_dfs) >= 3 else None

    NMA_1_comments = nma_coms[0] if len(nma_coms) >= 1 else None
    NMA_2_comments = nma_coms[1] if len(nma_coms) >= 2 else None
    NMA_3_comments = nma_coms[2] if len(nma_coms) >= 3 else None

    nma_data = {
        "NMA_1": df_1,
        "NMA_2": df_2,
        "NMA_3": df_3,
    }
    nma_comments = {
        "NMA_1": NMA_1_comments,
        "NMA_2": NMA_2_comments,
        "NMA_3": NMA_3_comments,
    }

    # ------------------------------------------------------------------
    # Load UT_fiber_type (pre-test stim / fibre-type analysis)
    # ------------------------------------------------------------------
    ut_df = None
    ut_comments = None

    if ut_text_files:
        try:
            ut_df = pd.read_csv(ut_text_files[0], delimiter="\t")
            if "time_s" in ut_df.columns:
                ut_df = ut_df.sort_values("time_s").reset_index(drop=True)
        except Exception as e:
            print(f"⚠️ Failed to load UT_fiber_type text file {ut_text_files[0]}: {e}")

    if ut_comment_files:
        try:
            ut_comments = pd.read_csv(ut_comment_files[0])
            if "time_s" in ut_comments.columns:
                ut_comments = ut_comments.sort_values("time_s").reset_index(drop=True)
        except Exception as e:
            print(f"⚠️ Failed to load UT_fiber_type comments file {ut_comment_files[0]}: {e}")

    # ------------------------------------------------------------------
    # FYER / NIRS (optional)
    # ------------------------------------------------------------------
    fyer_pattern = os.path.join(fyer_dir, f"qif_{participant_code}_*.csv")
    fyer_files = glob.glob(fyer_pattern)
    df_fyer = pd.read_csv(fyer_files[0]) if fyer_files else None

     # ------------------------------------------------------------------
    # Participant metadata (QIF_participants.csv)
    # ------------------------------------------------------------------
    meta_path = os.path.join(base_dir, "QIF_participants.csv")
    try:
        df_meta = pd.read_csv(meta_path, encoding="utf-8")
    except UnicodeDecodeError:
        print("⚠️ UTF-8 decoding failed — retrying with Latin-1 encoding...")
        df_meta = pd.read_csv(meta_path, encoding="latin1")

    df_meta.columns = df_meta.columns.astype(str).str.strip()
    df_participant = df_meta[df_meta["participant_code"] == participant_code].copy()

    # Default
    vm_skinfold_mm = None

    if df_participant.empty:
        print(f"⚠️ No metadata found for participant_code = {participant_code}.")
        df_dexa_like = None
        meta_peak_torque = None
        target_torque = []
    else:
        # Build DEXA-like stub (this already tries to include "VM skinfold (mm)" if present)
        df_dexa_like = build_anthro_like_dexa(df_participant)
        meta_peak_torque = None     # determined later from MVDC analysis
        target_torque = []          # filled once MVDC peak is known

        # Extract VM skinfold as a convenient scalar for NIRS modelling
        row = df_participant.iloc[0]
        raw_vm = row.get(
            "VM skinfold (mm) edge TR",
            row.get("VM skinfold (mm)", row.get("VM_skinfold_mm", None)),
        )

        try:
            if raw_vm is not None and not pd.isna(raw_vm):
                vm_skinfold_mm = float(raw_vm)
            else:
                vm_skinfold_mm = None
        except (TypeError, ValueError):
            vm_skinfold_mm = None

        print(f"✓ Study 1 results folders ready under: {results_dir}\n")


    # ------------------------------------------------------------------
    # Build participant_meta
    # ------------------------------------------------------------------
    participant_meta = None
    vm_skinfold_mm = None
    if df_participant is not None and not df_participant.empty:
        row = df_participant.iloc[0]
        
        vm_skinfold_mm = row.get("VM skinfold (mm)", None),
  
        pm = {}
        pm["ID"] = row.get("ID", None)
        pm["participant_code"] = row.get("participant_code", None)
        pm["age"] = row.get("age", row.get("Age", None))
        pm["background"] = row.get("background/history", row.get("background", None))
        pm["background_type"] = row.get("type", None)
        pm["current_RT_week"] = row.get("current RT/week", None)
        pm["current_ET_week"] = row.get("current ET/week", None)
        pm["VM_skinfold_mm"] = row.get("VM skinfold (mm)", None)
        
        visit_col = visit
        time_col = f"{visit}_time"
        pm["visit"] = visit_col
        pm["visit_date"] = row.get(visit_col, None)
        pm["visit_time"] = row.get(time_col, None)
        participant_meta = pm

    # ------------------------------------------------------------------
    # Return package
    # ------------------------------------------------------------------
    return {
        # QIF main
        "data": df_qif,
        "comments": df_qif_comments,
        "completed_sets": completed_sets,

        # Participant info & anthropometry
        "participant_info": df_participant,
        "participant_meta": participant_meta,
        "dexa_processed": df_dexa_like,

        # Torque meta (filled later by MVDC analysis)
        "meta_peak_torque": meta_peak_torque,
        "target_torque": target_torque,

        # Results and path info
        "paths": paths,
        "paths_extra": {
            "participant_folder": participant_folder,
            "text_dir": text_dir,
            "comments_dir": comments_dir,
            "fyer_dir": fyer_dir,
            "nma_text_files": nma_text_files,
            "nma_comment_files": nma_comment_files,
            "ut_text_files": ut_text_files,
            "ut_comment_files": ut_comment_files,
        },

        # FYER / NIRS
        "fyer": df_fyer,
        
         # NEW: convenient scalar for NIRS amplitude modeling
        "vm_skinfold_mm": vm_skinfold_mm,

        # NMA dataframes & comments
        "nma_data": nma_data,
        "nma_comments": nma_comments,
        "df_1": df_1,
        "df_2": df_2,
        "df_3": df_3,
        "NMA_1_comments": NMA_1_comments,
        "NMA_2_comments": NMA_2_comments,
        "NMA_3_comments": NMA_3_comments,

        # UT fibre-type stim
        "ut_data": ut_df,
        "ut_comments": ut_comments,
        "df_ut": ut_df,
        "UT_comments": ut_comments,
    }


# ---------------------------------------------------------------------
# Utility: quick_summary(pkg)
# ---------------------------------------------------------------------
def quick_summary(pkg):
    """
    Print a concise participant summary from an existing QIF package dictionary.
    Works for both Study 1 and Study 2 loaders.
    """
    if not pkg or "participant_info" not in pkg:
        print("⚠️ Invalid or empty QIF package.")
        return

    info = pkg["participant_info"]
    if info is None or (isinstance(info, pd.DataFrame) and info.empty):
        print("⚠️ participant_info is empty.")
        return

    # Handle both DataFrame and Series input safely
    if isinstance(info, pd.Series):
        row = info
    elif isinstance(info, pd.DataFrame):
        row = info.iloc[0]
    else:
        print("⚠️ Unrecognized participant_info type.")
        return

    # Basic ID / condition
    pid = row.get("ID", row.get("participant_code", "N/A"))
    results_main = pkg.get("paths", {}).get("results_main", "")
    bits = results_main.split("\\")
    cond = bits[-3] if len(bits) >= 3 else "N/A"  # e.g. V_X, V1, V2
    cond_display = cond.replace("V_", "")  # Study 2: V_X → X, Study 1: V1 stays V1

    completed = pkg.get("completed_sets", "N/A")
    meta_torque = pkg.get("meta_peak_torque", None)
    t_torques = pkg.get("target_torque", [])

    # Basic anthro
    sex = row.get("Sex", row.get("sex", "N/A"))
    height = row.get("Height (m)", row.get("height", "N/A"))
    weight = row.get("Weight (kg)", row.get("weight", "N/A"))
    dom_leg = row.get("dominant_leg", "N/A")

    # Extra fields from metadata
    age = row.get("age", row.get("Age", "N/A"))
    background = row.get("background/history", row.get("background", "N/A"))
    background_type = row.get("type", "N/A")
    rt_week = row.get("current RT/week", row.get("current_RT_week", "N/A"))
    et_week = row.get("current ET/week", row.get("current_ET_week", "N/A"))
    vm_skinfold_mm = pkg.get("vm_skinfold_mm", "N/A")

    # Visit-specific date/time if available (Study 1: V1/V2; Study 2: V_X/V_Y if present)
    visit_date = row.get(cond, "N/A")
    visit_time = row.get(f"{cond}_time", "N/A")

    print("\n" + "=" * 80)
    print(f"🧍 Participant: {pid} | Condition/Visit: {cond_display}")
    print("=" * 80)
    print(f"Sex: {sex}")
    print(f"Age: {age}")
    print(f"Height: {height}")
    print(f"Weight: {weight}")
    print(f"Dominant leg: {dom_leg}")
    print(f"Background: {background}")
    print(f"Background type: {background_type}")
    print(f"Current RT/week: {rt_week}")
    print(f"Current ET/week: {et_week}")
    print(f"VM skinfold (mm): {vm_skinfold_mm}")
    print(f"Visit date ({cond}): {visit_date}")
    print(f"Visit time ({cond}_time): {visit_time}")
    print("-" * 80)
    print(f"Completed QIF sets: {completed}")
    print(f"Meta peak torque (if any): {meta_torque}")
    print(f"Target torque progression (if any): {t_torques}")
    print("=" * 80 + "\n")


