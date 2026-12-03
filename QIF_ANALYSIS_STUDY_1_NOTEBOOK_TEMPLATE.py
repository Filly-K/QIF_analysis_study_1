#%% md
# ## ***🦵⚡🔬🐐 QIF MASTER ANALYSER - STUDY 1***
#%% md
# ## ***🚚 Import the source code***
#%%
#  Define environment paths and imports

import sys, os, inspect, glob
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

# Define absolute path to source_code"
source_code_path = os.environ.get("QIF_SOURCE_CODE", "./source_code")
data_root = os.environ.get("QIF_DATA_ROOT", "./data")

# Add to Python import search path if not already there
if source_code_path not in sys.path:
    sys.path.append(source_code_path)
    print(f"✅ Added source_code path: {source_code_path}")
else:
    print("🔁 source_code path already in sys.path")
#%%
# Import source code analysis modules
import importlib

# Loaders & Torque Analysers
import MOSTLY_QIF_LOADER_STUDY_1 as qif_loader
import MOSTLY_QIF_NMA_4 as nma_analysis
import MOSTLY_QIF_NMA_identifier as nma_id
import MOSTLY_QIF_visualisation as qif_visual
import MOSTLY_QIF_FT_UT_2 as ft_ut
import MOSTLY_QIF_MVDC_peak as mvdc_peak
import MOSTLY_QIF_sets_torque as sets_torque

import MOSTLY_QIF_UT_CORE_2 as ut_core
import MOSTLY_QIF_UT_NMA_2 as nma_ut
import MOSTLY_QIF_UT_SETS as qif_sets_ut

# EMG RMS-AUC-PSD Drift Analysers
import MOSTLY_QIF_EMG_PREP as emg_prep
import MOSTLY_QIF_EMG_FILTER as emg_filter
import MOSTLY_QIF_EMG_SEGMENTS as emg_segments
import MOSTLY_QIF_EMG_RMS_PREP_2 as emg_rms_prep
import MOSTLY_QIF_EMG_RMS_NORMAL_4 as emg_rms_norm
import MOSTLY_QIF_EMG_RMS_NMA_HELPER_3 as nma_rms_helper
import MOSTLY_QIF_EMG_RMS_MVIC_MVDC_2 as emg_mvic_mvdc
import MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE as emg_fatigue
import MOSTLY_QIF_EMG_RMS_DRIFT_3 as emg_rms_drift
import MOSTLY_QIF_EMG_RMS_DRIFT_EXPLORE as emg_rms_drift_explore
import MOSTLY_QIF_EMG_AUC_DRIFT_2 as emg_auc_drift
import MOSTLY_QIF_EMG_AUC_DRIFT_EXPLORE as emg_auc_drift_explore
import MOSTLY_QIF_EMG_PSD_DRIFT_2 as emg_psd_drift
import MOSTLY_QIF_EMG_PSD_DRIFT_EXPLORE as emg_psd_explore
import MOSTLY_QIF_EMG_RMS_M_WAVE_DRIFT_EXPLORE as emg_rms_m_wave_drift_explore

# EMG M-Wave Analysers
import MOSTLY_QIF_EMG_M_WAVE_NMA_7 as emg_m_wave_nma
import MOSTLY_QIF_EMG_M_WAVE_SETS_4 as emg_m_wave_qif
import MOSTLY_QIF_EMG_M_WAVE_CONCAT as emg_m_wave_concat
import MOSTLY_QIF_EMG_M_WAVE_EXPLORE_5 as emg_m_wave_explore
import MOSTLY_QIF_EMG_M_WAVE_FATIGUE_4 as emg_m_wave_fatigue
import MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS as emg_m_wave_full
import MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS_SAFE as emg_m_wave_full_safe
import MOSTLY_QIF_EMG_M_WAVE_NORMAL_3 as emg_m_wave_normal
import MOSTLY_QIF_FT_UT_M_WAVE_STUDY_1 as ft_ut_m_wave
#import MOSTLY_QIF_FT_UT_M_WAVE_FULL_METRICS as ft_ut_m_wave_full
#import MOSTLY_QIF_FT_UT_M_WAVE_EXPLORE as ft_ut_m_wave_explore

# NIRS Analysers
import MOSTLY_QIF_NIRS_utils as nirs_utils
import MOSTLY_QIF_NIRS_CALI_PLOT as nirs_cali_burrito_plot
import MOSTLY_QIF_NIRS_CALIBRATION as nirs_cali_burrito
import MOSTLY_QIF_NIRS_THB as nirs_thb_flow
import MOSTLY_QIF_NIRS_SLOPES as nirs_slopes
import MOSTLY_QIF_NIRS_KINETICS as nirs_kinetics
import MOSTLY_QIF_NIRS_MVIC as nirs_mvic
#import MOSTLY_QIF_NIRS_CALI_KINETICS as nirs_cali_burrito_kinetics
#import MOSTLY_QIF_NIRS_CALI_KINETICS_v2 as nirs_cali_burrito_kinetics_v2

# reloads modules dynamically

importlib.reload(qif_loader)
importlib.reload(nma_analysis)
importlib.reload(nma_id)
importlib.reload(qif_visual)
importlib.reload(ft_ut)
importlib.reload(mvdc_peak)
importlib.reload(sets_torque)

importlib.reload(ut_core)
importlib.reload(nma_ut)
importlib.reload(qif_sets_ut)

importlib.reload(emg_prep)
importlib.reload(emg_filter)
importlib.reload(emg_segments)
importlib.reload(emg_rms_prep)
importlib.reload(emg_rms_norm)
importlib.reload(nma_rms_helper)
importlib.reload(emg_mvic_mvdc)
importlib.reload(emg_fatigue)
importlib.reload(emg_rms_drift)
importlib.reload(emg_rms_drift_explore)
importlib.reload(emg_auc_drift)
importlib.reload(emg_auc_drift_explore)
importlib.reload(emg_psd_drift)
importlib.reload(emg_psd_explore)
importlib.reload(emg_rms_m_wave_drift_explore)

importlib.reload(emg_m_wave_nma)
importlib.reload(emg_m_wave_qif)
importlib.reload(emg_m_wave_concat)
importlib.reload(emg_m_wave_explore)
importlib.reload(emg_m_wave_fatigue)
importlib.reload(emg_m_wave_full)
importlib.reload(emg_m_wave_normal)
importlib.reload(ft_ut_m_wave)
importlib.reload(emg_m_wave_full_safe)
#importlib.reload(ft_ut_m_wave_explore)
importlib.reload(emg_m_wave_normal)

importlib.reload(nirs_utils)
importlib.reload(nirs_cali_burrito_plot)
importlib.reload(nirs_cali_burrito)
importlib.reload(nirs_thb_flow)
importlib.reload(nirs_slopes)
importlib.reload(nirs_kinetics)
importlib.reload(nirs_mvic)
#importlib.reload(nirs_cali_burrito_kinetics)
#importlib.reload(nirs_cali_burrito_kinetics_v2)
#%% md
# ## ***📘 Define if analysing the test or retest visit (V1 or V2) and participant_code***
#%%
visit='V2'
participant_code="participant_001"  # Replace with your local pseudonymous code.
#%% md
# ## ***📢 Call MOSTLY_QIF_LOADER and🔍 Inspect the extraction summary*** 
#%%
pkg = qif_loader.load_qif_study1_data(visit, participant_code, base_dir=data_root)
#%%
# ------------------------------------------------------------------
# UNPACK CORE QIF OBJECTS (Study 1)
# ------------------------------------------------------------------
df_qif          = pkg.get("data", None)          # full QIF trace
df_qif_comments = pkg.get("comments", None)      # QIF_sets_*_comments.csv
completed_sets  = pkg.get("completed_sets", 0)

participant_info = pkg.get("participant_info", None)
participant_meta = pkg.get("participant_meta", None)

vm_skinfold_mm = pkg.get("vm_skinfold_mm", None)

dexa_processed   = pkg.get("dexa_processed", None)   # DEXA-like anthro stub
meta_peak_torque = pkg.get("meta_peak_torque", None) # Study 1: None initially
target_torque    = pkg.get("target_torque", [])      # Study 1: filled post-MVDC

results_paths = pkg.get("paths", {})
paths_extra   = pkg.get("paths_extra", {})

df_fyer = pkg.get("fyer", None)   # FYER / NIRS (optional)

# ------------------------------------------------------------------
# UNPACK STUDY-1 NMA DATA (SEPARATE FILES)
# ------------------------------------------------------------------
df_1 = pkg.get("df_1")
df_2 = pkg.get("df_2")
df_3 = pkg.get("df_3")

NMA_1_comments = pkg.get("NMA_1_comments")
NMA_2_comments = pkg.get("NMA_2_comments")
NMA_3_comments = pkg.get("NMA_3_comments")

# Dict versions (preferred for passing downstream)
nma_data     = pkg.get("nma_data", {})
nma_comments = pkg.get("nma_comments", {})

# ------------------------------------------------------------------
# UNPACK UT_fiber_type (PRE-TEST STIM / FIBRE-TYPE ANALYSIS)
# ------------------------------------------------------------------
df_ut       = pkg.get("ut_data")
UT_comments = pkg.get("UT_comments", None)
if UT_comments is None:
    UT_comments = pkg.get("ut_comments", None)

# ------------------------------------------------------------------
# QUICK SANITY CHECKS
# ------------------------------------------------------------------
# Personal metadata and local-path diagnostics omitted from the public template.

print("\nLoaded NMA segments:")
for name, df in nma_data.items():
    shape = "None" if df is None else df.shape
    print(f"  {name}: {shape}")

print("\nUT_fiber_type data:")
print(f"  df_ut:        {'None' if df_ut is None else df_ut.shape}")
print(f"  UT_comments:  {'None' if UT_comments is None else UT_comments.shape}")

#%% md
# ## ***📢 Call MOSTLY_QIF_NMA_identifier***
#%%
# Build segments + optional overlay plot
nma_result = nma_id.build_nma_segments_from_separate(
    nma_data=nma_data,
    nma_comments=nma_comments,
    visualize=True,   # overlay NMA_1/2/3 with time rebased to 0
)

# Pretty print summary
nma_id.summarize_nma_segments(
    nma_result,
    max_segments=3,
    show_head=5,
    show_tail=5,
    show_comments=10,
)

nma_id.visualize_nma_separate_original_time(nma_data)
#%% md
# ## ***📢 Call MOSTLY_QIF_visualisation***
#%%
qif_visual.visualize_qif_trace(df_qif, df_qif_comments=df_qif_comments)
qif_visual.visualize_ut_trace(df_ut, ut_comments=UT_comments)
#%% md
# ## ***🔍 Inspect df_qif***
#%%
# -------------------------------------------------------------
# Quick Summary of Loaded DataFrames
# -------------------------------------------------------------

print("\n" + "="*80)
print("📄 QIF MAIN DATA SUMMARY")
print("="*80)
if df_qif is not None and not df_qif.empty:
    print(f"Shape: {df_qif.shape}")
    print(f"Columns: {list(df_qif.columns)}")
    print(f"Time range: {df_qif['time_s'].min():.2f} – {df_qif['time_s'].max():.2f} s")
    print("\n--- Head (5 rows) ---")
    print(df_qif.head(5))
    print("\n--- Tail (5 rows) ---")
    print(df_qif.tail(5))
else:
    print("⚠️ df is empty or missing!")

print("\n" + "="*80)
print("💬 QIF COMMENTS SUMMARY")
print("="*80)
if df_qif_comments is not None and not df_qif_comments.empty:
    print(f"Shape: {df_qif_comments.shape}")
    print(f"Columns: {list(df_qif_comments.columns)}")
    print(f"Number of unique comment labels: {df_qif_comments['comments'].nunique()}")
    print(f"Total comments: {len(df_qif_comments)}")
else:
    print("⚠️ df_qif_comments is empty or missing!")
#%% md
# ## ***🔍 Inspect dexa_processed - Study 1 just holds anthro***
#%%
print("\n" + "="*80)
print("📄 UPDATED PARTICPANT INFO SUMMARY")
print("="*80)
if dexa_processed is not None and not dexa_processed.empty:
    print(f"Shape: {dexa_processed.shape}")
    #print(f"Columns: {list(dexa_processed.columns)}")
    print("\n--- Head ---")
    print(dexa_processed.head())
    
else:
    print("⚠️ df is empty or missing!")

#%% md
# # ***⚙️Torque Analysis***
#%% md
# ## ***⚙️📘 Execute MOSTLY_QIF_FT_UT.py module***
#%%
onset_overrides = {
    1: {
        "onset_2nd_deriv_threshold": 2,  # less sensitive
        "onset_2nd_deriv_window": 5,       # more smoothing
        "max_onset_lag_s": 0.10,
    },
    2: {
        "onset_2nd_deriv_threshold": 2,  # more sensitive if twitch is small
        "onset_2nd_deriv_window": 5,
    }
}


duration_overrides = {
    1: {"min_duration_s": 0.05, "max_duration_s": 0.60},
    2: {"min_duration_s": 0.05, "max_duration_s": 0.60},
}


reset_overrides = {
    1: {"reset_window_mult": 5.0, "max_cap_s": 0.60},
    2: {"reset_window_mult": 6.0, "max_cap_s": 0.70},  # if rep2 relaxes slower
}
#%%
df_ft_reps, df_ft_mean, df_ft_best = ft_ut.analyze_ft_ut_fibertype(
    df_ut=df_ut,
    df_ut_comments=UT_comments,
    results_ut=results_paths["results_ut"],
    dataset_name=f"FT_UT_{visit}",
    # optionally tweak globals:
    onset_2nd_deriv_threshold=2,
    onset_2nd_deriv_window=5,
    max_onset_lag_s=0.20,
    min_pre_peak_gap_s=0.08,
    onset_overrides=None,
    duration_overrides=None,
    reset_overrides=None,
)

display(df_ft_reps)
display(df_ft_mean)
display(df_ft_best)
#%% md
# ## ***⚙️📘 Execute MOSTLY_QIF_NMA_ANALYSIS.py module***
#%%
nma_out = nma_analysis.run_qif_nma_analysis(
    # NMA data
    df_1=df_1,
    df_2=df_2,
    df_3=df_3,
    NMA_1_comments=NMA_1_comments,
    NMA_2_comments=NMA_2_comments,
    NMA_3_comments=NMA_3_comments,

    # QIF data
    df_qif=df_qif,
    df_qif_comments=df_qif_comments,

    # Metadata
    completed_sets=completed_sets,  

    # Results paths
    results_paths=results_paths
)
#%% md
# ## ***⚙️🦵📘 MOSTLY_QIF_UT_CORE.py - UT analysis engine -> imported***
#%% md
# ## ***⚙️🦵📘 MOSTLY_QIF_NMA_UT.py - NMA UT analysis***
#%% raw
# # ============================================================
# # ONSET OVERRIDES (per baseline set)
# # ============================================================
# 
# nma_onset_overrides = {
#     1: {
#         "stim_threshold_v": 4.9,
#         "onset_2nd_deriv_window": 5,
#         "onset_2nd_deriv_threshold": 3.0,
#         "max_onset_lag_s": 0.20,
#     },
# 
#     2: {
#         "stim_threshold_v": 4.9,
#         "onset_2nd_deriv_window": 5,
#         "onset_2nd_deriv_threshold": 3.0,
#         "max_onset_lag_s": 0.20,
#     },
# 
#     3: {
#         "stim_threshold_v": 4.9,
#         "onset_2nd_deriv_window": 5,
#         "onset_2nd_deriv_threshold": 3.0,
#         "max_onset_lag_s": 0.20,
#     },
# }
# 
# 
# # ============================================================
# # RESET OVERRIDES (optional)
# # ============================================================
# 
# nma_reset_overrides = {
#     1: {"reset_window_mult": 5.0},
#     2: {"reset_window_mult": 5.0},
#     3: {"reset_window_mult": 5.0},
# }
#%%
nma_onset_overrides = {
    1: {
        "stim_threshold_v": 4.9,
        "onset_2nd_deriv_window": 5,
        "onset_2nd_deriv_threshold": 3,
        "max_onset_lag_s": 0.3,
        "min_pre_peak_gap_s":0.2,
    },
}
#%%
df_nma_ut_results, df_nma_ut_mean, df_nma_ut_best = nma_ut.analyze_nma_ut(

    df_1=df_1,
    df_2=df_2,
    df_3=df_3,

    NMA_1_comments=NMA_1_comments,
    NMA_2_comments=NMA_2_comments,
    NMA_3_comments=NMA_3_comments,

    results_ut=results_paths["results_ut"],
    dataset_name=f"NMA_UT_{visit}",

    visit=visit,
    participant_code=participant_code,

    # customize
    onset_overrides=None,
    reset_overrides=None,

    onset_2nd_deriv_threshold=2.5,   # global sensitivity tweak
    max_onset_lag_s=0.2,
    min_pre_peak_gap_s=0.1,
)

display(df_nma_ut_results)
display(df_nma_ut_mean)
display(df_nma_ut_best)
#%% md
# ## ***⚙️🦵📘 MOSTLY_QIF_SETS_UT.py - QIF sets UT analysis and merge with df_best***
#%% md
# qif_onset_overrides = {
#     1: dict(stim_threshold_v=4.5),
#     2: dict(stim_threshold_v=4.5),
#     3: dict(stim_threshold_v=4.5),
#     4: dict(stim_threshold_v=4.5),
# }
#%%
df_qif_ut_results, df_ut_results_full = qif_sets_ut.analyze_qif_sets_ut(
    df_qif=df_qif,
    df_qif_comments=df_qif_comments,

    # <-- THIS is the single-row baseline representative you already computed in NMA_UT
    df_nma_ut_best=df_nma_ut_best,

    results_ut=results_paths["results_ut"],
    dataset_name=f"QIF_UT_{visit}",
    visit=visit,
    participant_code=participant_code,

    # core controls (same vibe as NMA_UT)
    baseline_window=10,
    onset_2nd_deriv_window=5,
    onset_2nd_deriv_threshold=2.5,
    max_onset_lag_s=0.1,
    min_pre_peak_gap_s=0.05,
    baseline_tail_frac=0.2,
    baseline_tail_min_n=10,

    # overrides (optional)
    onset_overrides=None,
    duration_overrides=None,
    reset_overrides=None,

    save_csv=True,
    save_plots=True,
    show_plots=True,
)

display(df_qif_ut_results)
display(df_ut_results_full)
#%%
for i in df_ut_results_full['MVIC Set']:
    print(i)
#%% md
# ## ***⚙️📘🏔️ Execute MOSTLY_QIF_MVDC_peak.py module - identify meta_peak_torque***
#%%
meta_peak_torque = mvdc_peak.get_baseline_mvdc_peak_torque(
    results_mvdc=results_paths["results_mvdc"])
#%%
target_torque = mvdc_peak.build_qif_target_torque(meta_peak_torque, completed_sets)
#%% md
# ## ***⚙️📘🦵 Execute MOSTLY_QIF_sets_torque.py module (Full Pipeline + Visualization)***
#%% raw
# import inspect
# 
# print("MODULE FILE:", sets_torque.__file__)
# print("RUN_TORQUE_ANALYSIS starts with:\n")
# print(inspect.getsource(sets_torque.run_torque_analysis)[:1200])
# 
#%%
sets_torque.run_torque_analysis(
    df=df_qif,
    df_qif_comments=df_qif_comments,
    dexa_processed=dexa_processed,
    results_paths=results_paths,
    meta_peak_torque=meta_peak_torque,
    target_torque=target_torque
)
#%% md
# # ***⚙️📘🚨 NIRS analysis***
#%% md
# ### ***🚨📈📉 MOSTLY_QIF_NIRS_utils.py (renaming, unifrom and hampel filtering + sec-by-sec interpolation)***
#%%
print(df_fyer.columns.tolist())
#%%
results_nirs = results_paths["results_nirs"]  # from qif_loader
nirs_prep = nirs_utils.run_fyer_preanalysis_pipeline(
    df_fyer=df_fyer,               # already loaded by loader
    results_path=results_nirs,
    uniform_size=50,
    hampel_size=50,
    n_sigmas=3,
    do_interpolate=True,
    do_plot=True,
    show_plot=True
)
#%% md
# ### ***😮‍💨🧠 NIRS_utils sanity checks***
#%%
nirs_prep.keys()
#%%
nirs_prep["df_fyer_prepared"].columns.tolist()
#%%
nirs_prep["df_fyer_hampel_interpolated"].columns.tolist()
#%%
nirs_prep["df_fyer_smoothed_interpolated"].columns.tolist()
#%% md
# ### ***📦🚨 Unpack NIRS_utils output dataframes***
#%%
df_fyer_prepared = nirs_prep["df_fyer_prepared"]
df_fyer_hampel_interpolated = nirs_prep["df_fyer_hampel_interpolated"]
df_fyer_smoothed_interpolated = nirs_prep["df_fyer_smoothed_interpolated"]
#%% md
# ### ***🚨🌯 Call nirs_cali_burrito_plot - marks min and max within START or END window***
#%%
cali_check = nirs_cali_burrito_plot.plot_cali_decision_suite(
    df_fyer_prepared=df_fyer_prepared,
    df_fyer_hampel_interpolated=df_fyer_hampel_interpolated,
    df_fyer_smoothed_interpolated=df_fyer_smoothed_interpolated,
    cali_plot="start",          # or "end" in Study 2
    minutes=12,
    results_nirs=results_paths["results_nirs"],
    save_plots=True,
    show_plots=True
)
#%% md
# ### ***🚨🌯🔧 Call nirs_cali_burrito - marks min and max within START or END window***
#%%
nirs_cali_out = nirs_cali_burrito.run_ischaemic_calibration_suite(
    df_fyer_prepared=nirs_prep["df_fyer_prepared"],
    df_fyer_hampel_interpolated=nirs_prep["df_fyer_hampel_interpolated"],
    df_fyer_smoothed_interpolated=nirs_prep["df_fyer_smoothed_interpolated"],
    calibration_time=720,                 # the end point in Study 1
    calibration_position="start",         # Study 1
    results_nirs=results_paths["results_nirs"],
    save_plots=True,
    show_plots=True,
    clip=False
)
#%% md
# ### ***📦🌯🔧 Unpack nirs_cali_burrito output dataframes***
#%%
df_fyer_prepared_calibrated = nirs_cali_out["df_fyer_prepared_calibrated"]
df_fyer_hampel_calibrated = nirs_cali_out["df_fyer_hampel_calibrated"]
df_fyer_smoothed_calibrated = nirs_cali_out["df_fyer_smoothed_calibrated"]
#%% md
# ### ***😮‍💨🧠🌯🔧 nirs_cali_burrito sanity check - check dimensions and column names***
#%%
nirs_calibrated_dfs = {
    "RAW (prepared)": df_fyer_prepared_calibrated,
    "HAMPEL (interp)": df_fyer_hampel_calibrated,
    "UNIFORM (interp)": df_fyer_smoothed_calibrated,
}

for name, df in nirs_calibrated_dfs.items():
    if df is None:
        print(f"\n{name}: ❌ dataframe is None")
        continue

    print("\n" + "="*70)
    print(f"{name}")
    print("="*70)
    print(f"shape: {df.shape}")
    print("columns:")
    for col in df.columns:
        print(f"  • {col}")

#%% md
# ### ***🚨🩸🔧 Call nirs_thb_flow - computes normalised HHb and O2Hb (calibrated) signals to THb to correct for blood flow***
#%%
thb_norm = nirs_thb_flow.run_thb_normalisation_suite(
    df_fyer_prepared_calibrated=df_fyer_prepared_calibrated,
    df_fyer_hampel_calibrated=df_fyer_hampel_calibrated,
    df_fyer_smoothed_calibrated=df_fyer_smoothed_calibrated,
)

df_fyer_prepared_calibrated_thb = thb_norm["df_fyer_prepared_calibrated_thb"]
df_fyer_hampel_calibrated_thb   = thb_norm["df_fyer_hampel_calibrated_thb"]
df_fyer_smoothed_calibrated_thb = thb_norm["df_fyer_smoothed_calibrated_thb"]

#%%
thb_normalised_dfs = {
    "RAW (prepared)": df_fyer_prepared_calibrated_thb,
    "HAMPEL (interp)": df_fyer_hampel_calibrated_thb,
    "UNIFORM (interp)": df_fyer_smoothed_calibrated_thb,
}

for name, df in thb_normalised_dfs.items():
    if df is None:
        print(f"\n{name}: ❌ dataframe is None")
        continue

    print("\n" + "="*70)
    print(f"{name}")
    print("="*70)
    print(f"shape: {df.shape}")
    print("columns:")
    for col in df.columns:
        print(f"  • {col}")

#%% md
# ### ***📦🌯🔧 Unpack nirs_cali_burrito minmax (amplitude) dataframes***
#%%
minmax_raw     = nirs_cali_out["minmax_prepared"]
minmax_hampel  = nirs_cali_out.get("minmax_hampel")
minmax_uniform = nirs_cali_out.get("minmax_smoothed")

minmax_all     = nirs_cali_out["minmax_all"]        # combined table (raw + hampel + uniform)
minmax_all_csv = nirs_cali_out["minmax_all_csv"]    # path to saved CSV
#%%
print(
    minmax_all[["signal", "source", "min_used", "max_used", "amplitude"]]
          .round(2)
)
print("Min/max summary CSV:", minmax_all_csv)

#%% md
# ### ***🔎🧈 Verify VM skinfold (mm)***
#%%
print("VM skinfold object:", vm_skinfold_mm)
print("Participant meta VM:", pkg.get("participant_meta", {}).get("VM_skinfold_mm"))
print("Participant row VM:", participant_info.iloc[0].get("VM skinfold (mm)"))
#%% md
# ### ***⚙️📈📉 Call nirs_slopes module for SmO2***
#%%
nirs_slopes_full_suite = nirs_slopes.run_nirs_slopes_suite(
    df_fyer_prepared_calibrated=df_fyer_prepared_calibrated,
    df_fyer_hampel_calibrated=df_fyer_hampel_calibrated,
    df_fyer_smoothed_calibrated=df_fyer_smoothed_calibrated,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    results_nirs=results_paths["results_nirs"],
    signal_col="SmO2",
    save_plots=True,
    show_plots=True,
)
#%% md
# ### ***⚙️📈📉 Call nirs_slopes module for THb***
#%%
nirs_slopes_full_suite = nirs_slopes.run_nirs_slopes_suite(
    df_fyer_prepared_calibrated=df_fyer_prepared_calibrated,
    df_fyer_hampel_calibrated=df_fyer_hampel_calibrated,
    df_fyer_smoothed_calibrated=df_fyer_smoothed_calibrated,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    results_nirs=results_paths["results_nirs"],
    signal_col="THb",
    save_plots=True,
    show_plots=True,
)
#%% md
# ### ***🚨🚅 Call nirs_kinetics on df_fyer_prepared_calibrated***
#%%
kinetics_fyer_raw = nirs_kinetics.run_nirs_kinetics_single(
    df_nirs=df_fyer_prepared_calibrated_thb,  # RAW calibrated FYER (+THb)
    df_qif_comments=df_qif_comments,
    sets_completed=completed_sets,        # or None if you want all sets in comments
    signal_cols=("HHb", "HHb_over_THb"),  # what we decided to fit
    time_column=None,                     # auto-detect time_I or time_s
    start_exclude_seconds=0.0,            # 0 → use full set
    end_exclude_seconds=0.0,
    results_path=results_paths["results_nirs"],
    dataset_label="raw",             # used in filenames
    save_plots=True,                      # per-set fit plots
    show_plots=True,                      # show them in the notebook
    save_csv=True,                        # save params → CSV
    make_param_plots=True,                # also make param-vs-set plots
    verbose=True,
)
#%% md
# ### ***🚨🚅 Call nirs_kinetics on df_fyer_hampel_calibrated***
#%%
kinetics_fyer_hampel = nirs_kinetics.run_nirs_kinetics_single(
    df_nirs=df_fyer_hampel_calibrated_thb,  # RAW calibrated FYER (+THb)
    df_qif_comments=df_qif_comments,
    sets_completed=completed_sets,        # or None if you want all sets in comments
    signal_cols=("HHb", "HHb_over_THb"),  # what we decided to fit
    time_column=None,                     # auto-detect time_I or time_s
    start_exclude_seconds=0.0,            # 0 → use full set
    end_exclude_seconds=0.0,
    results_path=results_paths["results_nirs"],
    dataset_label="hampel",             # used in filenames
    save_plots=True,                      # per-set fit plots
    show_plots=True,                      # show them in the notebook
    save_csv=True,                        # save params → CSV
    make_param_plots=True,                # also make param-vs-set plots
    verbose=True,
)
#%% md
# ### ***🚨🚅 Call nirs_kinetics on df_fyer_smoothed_calibrated***
#%%
kinetics_fyer_smoothed = nirs_kinetics.run_nirs_kinetics_single(
    df_nirs=df_fyer_smoothed_calibrated_thb,  # RAW calibrated FYER (+THb)
    df_qif_comments=df_qif_comments,
    sets_completed=completed_sets,        # or None if you want all sets in comments
    signal_cols=("HHb", "HHb_over_THb"),  # what we decided to fit
    time_column=None,                     # auto-detect time_I or time_s
    start_exclude_seconds=0.0,            # 0 → use full set
    end_exclude_seconds=0.0,
    results_path=results_paths["results_nirs"],
    dataset_label="smoothed",             # used in filenames
    save_plots=True,                      # per-set fit plots
    show_plots=True,                      # show them in the notebook
    save_csv=True,                        # save params → CSV
    make_param_plots=True,                # also make param-vs-set plots
    verbose=True,
)
#%%
df_fyer_prepared_calibrated_thb   # time_s
#%%
df_fyer_hampel_calibrated_thb     # time_I
#%%
df_fyer_smoothed_calibrated_thb   # time_I
#%% md
# ### ***🦵1️⃣𝓣🚨 Define top MVIC for nirs_mvic module use***
#%%
top_mvic_label_for_nirs = nma_out["top_mvic_label_for_nirs"]
#%%
top_mvic_label_for_nirs
#%% md
# ### ***🦵𝓣 🚨 nirs_mvic - NIRS linear, exponential or sigmoidal fitting during MVICs***
#%%
mvic_nirs_raw_kinetics = nirs_mvic.run_nirs_mvic_analysis(
    df_nirs=df_fyer_prepared_calibrated_thb,  
    df_qif_comments=df_qif_comments,
    nma_comments=nma_comments,               # dict {"NMA_1": df, ...}
    results_path=results_paths["results_nirs"],
    top_mvic_label=top_mvic_label_for_nirs,
    save_plots=True,
    show_plots=True,
    make_param_trend_plots=True,
)
#%% md
# mvic_nirs_raw_kinetics = nirs_mvic.run_nirs_mvic_analysis(
#     df_nirs=df_fyer_prepared_calibrated_thb,
#     df_qif_comments=df_qif_comments,
#     nma_comments=nma_comments,
#     results_path=results_paths["results_nirs"],
#     top_mvic_label=top_mvic_label_for_nirs,
#     show_plots=True,
#     save_plots=True,
#     make_param_trend_plots=True
# )
#%% md
# ### ***🚨🌯🚅 nirs_cali_burrito_kinetics - exponential and sigmoidal fitting from***
# ### ***1) onset to min_point***
# ### ***2) min_point to max_point***
#%% raw
# occlusion_onset_s=10
#%% raw
# cali_kin_out = nirs_cali_burrito_kinetics.run_cali_kinetics_suite(
#     nirs_cali_out=nirs_cali_out,
#     occlusion_onset_s=occlusion_onset_s,
#     df_prepared_thb=df_fyer_prepared_calibrated_thb,
#     df_hampel_thb=df_fyer_hampel_calibrated_thb,
#     df_smoothed_thb=df_fyer_smoothed_calibrated_thb,
#     results_nirs=results_paths["results_nirs"],  # or wherever you want
#     save_plots=True,
#     show_plots=True,
# )
# 
# df_cali_kin_all = cali_kin_out["combined_df"]
# df_cali_kin_all.head()
#%% md
# ### ***🚨🌯🚅 nirs_cali_burrito_kinetics_v2 - exponential and sigmoidal fitting from***
# ### ***1) onset to 1st extremum***
# ### ***2) 1st to 2nd extremum***
#%% raw
# # 1) You already have this from earlier:
# # nirs_cali_out = nirs_cali_burrito.run_ischaemic_calibration_suite(...)
# 
# # 2) Your THb-calibrated dfs with ratios:
# # df_fyer_prepared_calibrated_thb
# # df_fyer_hampel_calibrated_thb
# # df_fyer_smoothed_calibrated_thb
# 
# cali_kinetics_out = nirs_cali_burrito_kinetics_v2.run_cali_kinetics_suite(
#     nirs_cali_out=nirs_cali_out,
#     occlusion_onset_s=occlusion_onset_s,
#     df_prepared_thb=df_fyer_prepared_calibrated_thb,
#     df_hampel_thb=df_fyer_hampel_calibrated_thb,
#     df_smoothed_thb=df_fyer_smoothed_calibrated_thb,
#     results_nirs=results_paths["results_nirs"],
#     save_plots=True,
#     show_plots=True,
# )
# 
# # Inspect:
# print(cali_kinetics_out.keys())  # e.g. dict_keys(['prepared', 'hampel', 'smoothed'])
# 
# for src, bundle in cali_kinetics_out.items():
#     print("\n", src, "→", bundle["df_kinetics"].shape)
#     display(bundle["df_kinetics"].head())
# 
#%% md
# # ***🦵🏼📶🌊 EMG Analysis***
#%% md
# ### ***🦵🏼📶🌊 MOSTLY_QIF_EMG_PREP - prepares and visualizes df_emg***
#%%
cfg_emg = emg_prep.EMGPrepConfig(
    fs_hz=2000,
    emg_units="V",                   # V → mV
    trim_start_label="NMA_1_start",  # found in nma_comments
    trim_end_label="QIF_end",        # likely in df_qif_comments (or nma if you use it there)
    make_overview_plot=True,
    show_overview_plot=True,
    make_nma_overview=True,
    show_nma_overview=True,
)

prep_pkg = emg_prep.prepare_emg_dataframe(
    df_qif=df_qif,
    df_qif_comments=df_qif_comments,
    nma_comments=nma_comments,       # ✅ needed for NMA labels
    results_paths=results_paths,
    cfg=cfg_emg,
    participant_code=participant_code,
    visit=visit,
)


emg_prep.quick_emg_prep_summary(prep_pkg)

df_emg = prep_pkg["df_emg"]

# paths to saved figures
prep_pkg["fig_path"], prep_pkg["nma_fig_path"]
#%% md
# ### ***🦵🏼📶🔊🌊 MOSTLY_QIF_EMG_FILTER***
#%% md
# ### *1) Harmonics/FFT inspection on a chosen segment (by comment labels)*
# ### *2) Zero-phase notch filtering at mains (50 Hz) + optional harmonics*
# ### *3) 2-stream zero-phase Butterworth bandpass filtering: 1 -> RMS, AUC & PSD @ 20–500 Hz, 2 -> M-wave @ 20-999 Hz (no Notch)*
# ### *4) Phase sanity check around the first stim event (overlays raw vs filtered)*
#%% raw
# Voluntary EMG amplitude metrics were computed from signals band-pass filtered at 20–500 Hz 
# following removal of mains interference (notch frequency = 50 Hz, quality factor = 30),
# whereas M-wave waveform characteristics were derived from a separately filtered signal (20–1000 Hz)
# without notch filtering to preserve temporal and amplitude fidelity.
#%%
cfg_filt = emg_filter.EMGFilterConfig(
    fs_hz=2000,

    # amplitude stream (YES notch, optionally harmonics)
    apply_notch=True,
    notch_freqs=(50.0,),
    notch_q=30.0,
    notch_harmonics=(3,),   # (3, ) to include 150 Hz Harmonic
    apply_bandpass=True,
    bp_low_hz=10.0,
    bp_high_hz=500.0,
    bp_order=5,

    # M-wave stream (NO notch)
    make_mwave_stream=True,
    mwave_apply_notch=False,   # no NOTCH applied to M-wave stream
    mwave_apply_bandpass=True,
    mwave_bp_low_hz=10.0,
    mwave_bp_high_hz=999.0,   # higher upper band to preserve waveform fidelity, 999 Hz as Nyquist = 1000
    mwave_bp_order=2,
)

filt_pkg = emg_filter.run_emg_filter(
    df_emg=df_emg,
    cfg=cfg_filt,
    results_paths=results_paths,
    df_qif_comments=df_qif_comments,
    nma_comments=nma_comments,
    fft_segments=[
        ("NMA_1_MVDC_end", "NMA_2_start", "REC12"),
        ("NMA_2_MVDC_end", "NMA_3_start", "REC23"),
    ],
)

emg_filter.quick_emg_filter_summary(filt_pkg)

df_emg_amp_filt   = filt_pkg["df_emg_amp_filt"]
df_emg_mwave_filt = filt_pkg["df_emg_mwave_filt"]
#%% md
# ### ***🦵🏼📶📏🌊 MOSTLY_QIF_EMG_RMS_PREP - RMS envelope of the band-passed signals and visualise***
#%%
cfg_rms = emg_rms_prep.EMGRMSPrepConfig(
    fs_hz=2000,
    rms_window_samples=100,
    nan_policy="bfill",          # handling policy of NaNs introduced at the start by RMS rolling

    trim_start_label="NMA_1_start",
    trim_end_label="QIF_end",

    make_overview_plot=True,
    show_overview_plot=True,

    make_nma_overview=True,
    show_nma_overview=True,

    make_nma_mvdc_overview=True,     
    show_nma_mvdc_overview=True,

    plot_stimulator=False,
    save_figs=True,
)

rms_pkg = emg_rms_prep.prepare_emg_rms_dataframe(
    df_qif=df_emg_amp_filt,          # filtered amplitude stream dataframe
    df_qif_comments=df_qif_comments,
    nma_comments=nma_comments,
    results_paths=results_paths,
    cfg=cfg_rms,
    participant_code=participant_code,
    visit=visit,
)

emg_rms_prep.quick_emg_rms_prep_summary(rms_pkg)
df_emg_amp_rms = rms_pkg["df_emg_amp_rms"]
#%% md
# ### ***🦵🏼📶📏🌊 Sanity check - verify creation of df_emg_amp_rms for the drift MVIC/MVDC and sets drift analysis***
#%%
df_emg_amp_rms.columns
#%% md
# ### ***🦵🏼📶📏🌊 MOSTLY_QIF_EMG_RMS_NORMAL - quantifies MVIC/MVDC RMS amplitude as 0.2 sec epoc MAX or Peak and normalises channels to correpsponding MVDC peak***
#%%
cfg_rms = emg_rms_norm.EMGRMSNormalConfig(
    fs_hz=2000,
    rms_window_s=0.2,
    make_plots=True,
    show_plots=True,
    save_plots=True,
)

pkg = emg_rms_norm.run_emg_rms_normalisation(
    df_emg_amp_rms=df_emg_amp_rms,      # from RMS_PREP
    df_qif_comments=df_qif_comments,    # from loader (post-set UT/MVIC/MVDC + SETs)
    nma_comments=nma_comments,          # ✅ REQUIRED for NMA_i_MVIC/MVDC labels
    results_paths=results_paths,
    cfg=cfg_rms,
    participant_code=participant_code,
    visit=visit,
)

df_emg_amp_rms_norm = pkg["df_emg_rms_normalised"]
df_MVIC_RMS = pkg["df_mvic_rms"]
df_MVDC_RMS = pkg["df_mvdc_rms"]
df_top_rms_mvic = pkg["top_mvic_row"]
df_top_rms_mvdc = pkg["top_mvdc_row"]
#%% md
# ### ***🦵🏼📶📏🌊 Transpose TOP MVIC and MVDC to dataframes + verify df_MVIC_RMS and df_MVDC_RMS***
#%%
# Convert top rows (Series) to single-row DataFrames
df_top_rms_mvic = df_top_rms_mvic.to_frame().T.reset_index(drop=True)
df_top_rms_mvdc = df_top_rms_mvdc.to_frame().T.reset_index(drop=True)
#%%
# Sanity check
print(type(df_top_rms_mvic))
print(df_top_rms_mvic.columns.tolist())
#%%
print(type(df_top_rms_mvdc))
print(df_top_rms_mvdc.columns.tolist())
#%%
df_top_rms_mvic
#%%
df_top_rms_mvdc
#%%
df_MVDC_RMS
#%%
df_MVIC_RMS
#%% md
# ### ***🦵🏼📶📏🌊 MOSTLY_QIF_EMG_NMA_RMS_HELPER - compare and visualise NMA RMS EMG and verify normalisation***
#%%
pkg = nma_rms_helper.build_nma_rms_comparison(
    df_MVIC_RMS=df_MVIC_RMS,
    df_MVDC_RMS=df_MVDC_RMS,
    top_mvic=df_top_rms_mvic,   # can be Series or DF
    top_mvdc=df_top_rms_mvdc,   # can be Series or DF
)

# show in notebook
display(pkg["df_paired"])
display(pkg["df_summary"])
display(pkg["df_top_compare"])

# SAVE CSVs
saved_csvs = nma_rms_helper.save_comparison_outputs(pkg, results_paths, tag=f"{participant_code}_{visit}_")
print("Saved CSVs:")
for p in saved_csvs:
    print(" -", p)

# SAVE + show barplot
p = nma_rms_helper.plot_top_compare(
    pkg["df_top_compare"],
    results_paths=results_paths,
    save=True,
    show=True,
    drop_mean=True,
    tag=f"{participant_code}_{visit}_",
)
print("Saved top-compare plot:", p)


#%%
channel = "Bipolar"   # or "Proximal", "Distal"

norm_cols = nma_rms_helper.get_norm_columns(
    df_emg_amp_rms_norm,
    channel=channel,
)

print("Normalisation columns found:")
for c in norm_cols:
    print(" -", c)

for norm_col in norm_cols:
    nma_rms_helper.plot_norm_timeseries_existing(
        df_emg_amp_rms_norm=df_emg_amp_rms_norm,
        channel=channel,
        norm_col=norm_col,
        results_paths=results_paths,
        save=True,
        show=True,
        tag=f"{participant_code}_{visit}_",
    )
#%% md
# ### ***🦵🏼📶📏🌊 MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - quantify QIF MVIC & MVDC EMG RMS + concat with NMA df_top_rms_mvic or df_top_rms_mvdc***
#%%
cfg_post = emg_mvic_mvdc.EMGRMSMVICMVDCConfig(
    fs_hz=2000,
    make_plots=True,
    show_plots=True,
    save_plots=True,
    nan_fill_method="bfill",
)

pkg_post = emg_mvic_mvdc.run_emg_rms_mvic_mvdc(
    df_emg_amp_rms=df_emg_amp_rms,
    df_qif_comments=df_qif_comments,
    df_top_rms_mvic=df_top_rms_mvic,   # Series or 1-row DF
    df_top_rms_mvdc=df_top_rms_mvdc,   # Series or 1-row DF
    results_paths=results_paths,
    cfg=cfg_post,
    participant_code=participant_code,
    visit=visit,
)

df_QIF_MVIC_post = pkg_post["df_qif_mvic_rms"]
df_QIF_MVDC_post = pkg_post["df_qif_mvdc_rms"]
df_MVIC_full     = pkg_post["df_mvic_full"]
df_MVDC_full     = pkg_post["df_mvdc_full"]

print("Saved to:", pkg_post["results_dir"])
print("Files:")
for f in pkg_post["saved_files"]:
    print(" -", f)

display(df_QIF_MVIC_post)
display(df_QIF_MVDC_post)
display(df_MVIC_full)
display(df_MVDC_full)

#%% md
# ### ***🦵🏼📶📏🌊 MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - characterise fatigue in MVIC and MVDC RMS as %change and slope***
#%%
cfg_emg_fatigue = emg_fatigue.EMGRMSFatigueConfig(
    make_plots=True,
    show_plots=True,
    save_plots=True,
    save_long_tables=True,
)

pkg_emg_fatigue = emg_fatigue.run_emg_rms_fatigue(
    df_mvic_full=df_MVIC_full,
    df_mvdc_full=df_MVDC_full,
    results_paths=results_paths,
    cfg=cfg_emg_fatigue,
    participant_code=participant_code,
    visit=visit,
    tag="",
)

df_mvic_fatigue = pkg_emg_fatigue["df_mvic_fatigue"]
df_mvdc_fatigue = pkg_emg_fatigue["df_mvdc_fatigue"]
df_long         = pkg_emg_fatigue["df_long"]

display(df_mvic_fatigue)
display(df_mvdc_fatigue)

print("Saved to:", pkg_emg_fatigue["results_dir"])
for f in pkg_emg_fatigue["saved_files"]:
    print(" -", f)
#%% md
# ### ***🦵🏼📉🌊 Verify the metrics of fatigue from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvic_fatigue***
#%%
for c in df_mvic_fatigue.columns:
    print(c)
#%% md
# ### ***🦵🏼📉🌊 Verify the metrics of fatigue from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvdc_fatigue***
#%%
for c in df_mvdc_fatigue.columns:
    print(c)
#%% md
# ### ***🦵🏼📉🌊 plot_pct_change_summary from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvic_fatigue***
#%%
emg_fatigue.plot_pct_change_summary(
    df_mvic_fatigue,
    rms_metric="Peak Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVIC_",
)

#%%
emg_fatigue.plot_pct_change_summary(
    df_mvic_fatigue,
    rms_metric="Max_Mean Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVIC_",
)

#%% md
# ### ***🦵🏼📉🌊 plot_slope_summary from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvic_fatigue***
#%%
emg_fatigue.plot_slope_summary(
    df_mvic_fatigue,
    rms_metric="Peak Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVIC_",
)

#%%
emg_fatigue.plot_slope_summary(
    df_mvic_fatigue,
    rms_metric="Max_Mean Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVIC_",
)

#%% md
# ### ***🦵🏼📉🌊 plot_pct_change_summary from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvdc_fatigue***
#%%
emg_fatigue.plot_pct_change_summary(
    df_mvdc_fatigue,
    rms_metric="MVDC Peak Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVDC_",
)
#%%
emg_fatigue.plot_pct_change_summary(
    df_mvdc_fatigue,
    rms_metric="MVDC Max_Mean Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVDC_",
)
#%% md
# ### ***🦵🏼📉🌊 plot_slope_summary from MOSTLY_QIF_EMG_RMS_MVIC_MVDC_FATIGUE - df_mvdc_fatigue***
#%%
emg_fatigue.plot_slope_summary(
    df_mvdc_fatigue,
    rms_metric="MVDC Peak Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVDC_",
)
#%%
emg_fatigue.plot_slope_summary(
    df_mvdc_fatigue,
    rms_metric="MVDC Max_Mean Bipolar RMS (mV)",
    results_paths=results_paths,
    title_prefix="MVDC_",
)
#%% md
# ### ***🦵🏼📶📈🌊 MOSTLY_QIF_EMG_RMS_DRIFT***
#%% md
# ###
# Characterise neuromuscular fatigue accumulation across the QIF test using EMG RMS:
# 1) Extension-isolated RMS metrics per set (and per repetition)
# 2) Within-set amplitude drift across repetitions (slope, Δ5, Δ10, ΔHalf)
# 3) Across-set drift regression for any set-level metric
# 
# Designed to work with:
# - df_qif_comments (comment-driven set segmentation)
# - df_emg_amp_rms / df_emg_amp_rms_norm (RMS columns, optionally normalised)
# - Torque direction column for extension detection
# ###
#%% md
# ### ***🦵⬆️⬇️Create a copy view of df_emg_amp_rms_norm with 'Torque direction'***
#%%
# Ensure sorted by time
qif_torque_direction = df_qif[['time_s', 'Torque direction']].sort_values('time_s')
df_with_emg_norm = df_emg_amp_rms_norm.sort_values('time_s').copy()

# Align torque direction onto EMG timestamps
df_emg_norm_with_torque_direction = pd.merge_asof(
    df_with_emg_norm,
    qif_torque_direction,
    on='time_s',
    direction='nearest',          # nearest sample
    tolerance=0.0005               # 0.5 ms tolerance for 2 kHz fs
    )

# Check how many didn't match (NaN torque direction)
print("NaN Torque direction rows:", df_emg_norm_with_torque_direction['Torque direction'].isna().sum())

#%%
signal_groups_rms = {
    "EMG_RMS": {
        "Proximal": "Proximal EMG_RMS",
        "Distal": "Distal EMG_RMS",
        "Bipolar": "Bipolar EMG_RMS",
    }
}

signal_groups_norm = {
    "MVIC_Max": {
        "Proximal": "Proximal EMG_RMS_Normal_Max",
        "Distal": "Distal EMG_RMS_Normal_Max",
        "Bipolar": "Bipolar EMG_RMS_Normal_Max",
    },
    "MVIC_Peak": {
        "Proximal": "Proximal EMG_RMS_Normal_Peak",
        "Distal": "Distal EMG_RMS_Normal_Peak",
        "Bipolar": "Bipolar EMG_RMS_Normal_Peak",
    },
    "MVDC_Max": {
        "Proximal": "MVDC Proximal EMG_RMS_Normal_Max",
        "Distal": "MVDC Distal EMG_RMS_Normal_Max",
        "Bipolar": "MVDC Bipolar EMG_RMS_Normal_Max",
    },
    "MVDC_Peak": {
        "Proximal": "MVDC Proximal EMG_RMS_Normal_Peak",
        "Distal": "MVDC Distal EMG_RMS_Normal_Peak",
        "Bipolar": "MVDC Bipolar EMG_RMS_Normal_Peak",
    },
}

rms_drift_out = emg_rms_drift.run_emg_rms_drift_with_figures(
    df_emg=df_emg_norm_with_torque_direction,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    signal_groups_raw=signal_groups_rms,
    signal_groups_normalised=signal_groups_norm,   # or omit if you don’t want these
    results_dir=results_paths["results_fatigue"],
    show_plots=True,  # displays in notebook + saves to results_fatigue
)
#%%
df_raw_rms_drift = rms_drift_out["df_raw"]
df_raw_rms_drift.head()
#%%
df_norm_rms_drift = rms_drift_out["df_norm"]
df_norm_rms_drift.head()
#%% md
# ### ***🦵🏼📶🟦🟥🌊 MOSTLY_QIF_EMG_RMS_DRIFT_EXPLORE***
#%% md
# ##
# Exploration + visualisation utilities for EMG RMS drift output (df_norm_rms_drift) produced by MOSTLY_QIF_EMG_RMS_DRIFT.py
# 
# Key columns assumed (examples):
# 1) 'Set'
# 2) 'Extension Repetitions (raw)'
# 3) '{NORM} {CHANNEL} - Drift Slope ({METRIC})'
# 4) '{NORM} {CHANNEL} - Δ5 (%) ({METRIC})'
# 5) '{NORM} {CHANNEL} - Δ10 (%) ({METRIC})'
# 6) '{NORM} {CHANNEL} - ΔHalf (%) ({METRIC})'
# 
# Where:
# 1)  NORM   ∈ {'MVIC_Max','MVIC_Peak','MVDC_Max','MVDC_Peak'}
# 2)  CHANNEL∈ {'Proximal','Distal','Bipolar'}
# 3)  METRIC ∈ {'Mean','Peak','Max0.2s'}
# ##
#%%
emg_rms_drift_explore.set_plot_style(dpi=92, font_size=10, seaborn_whitegrid=True)

# run the exact “Step 1–6” workflow in one call
emg_rms_drift_explore.run_full_rms_drift_exploration(
    df_norm_rms_drift,
    save_dir=results_paths['results_fatigue'],
    show_plots=True,
    make_heatmaps=True,
)
#%% md
# ### ***🦵🏼∫📈🌊 MOSTLY_QIF_EMG_AUC_DRIFT***
#%% md
# ###
# Extension-only EMG AUC (integral) drift analysis across QIF sets.
# 1) Splits EMG dataframe into sets using df_qif_comments markers: set_1_start/end ... set_N_start/end
# 2) Detects extension reps using 'Torque direction' < threshold (default 4.96)
# 3) For each rep window, computes AUC on filtered+rectified EMG (20–500 Hz bandpass if not already filtered; trapezoid integration)
# 4) Summarises per set: duration, reps, mean AUC, totals (raw + optional norm-to-100 for 96–99 reps),
#    between-rep variability (SD/CV), and drift metrics (slope, Δ5/Δ10/ΔHalf avg & total, plus %)
# 5) Stops drift calculations after the first set with <20 detected reps
# 6) Includes optional across-set regression plots for every numeric metric
# ###
#%% md
# ### ***🦵⬆️⬇️Create a copy view of df_emg_amp_rms_norm with 'Torque direction'***
#%%
fs = 2000
qif_torque_direction = df_qif[['time_s', 'Torque direction']].copy()

df_emg_filt_with_torque_direction = pd.merge_asof(
    df_emg_amp_filt.sort_values('time_s'),
    qif_torque_direction.sort_values('time_s'),
    on='time_s',
    direction='nearest',
    tolerance=1/fs  # 0.0005
)

print("NaN Torque direction rows:", df_emg_filt_with_torque_direction['Torque direction'].isna().sum())
#%%
out_emg_auc_drift = emg_auc_drift.run_emg_auc_drift_with_figures(
    df_emg=df_emg_filt_with_torque_direction,          # df_emg_amp_filt + Torque direction merged in
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    fs=2000,
    results_dir=results_paths["results_fatigue"],
    show_plots=True
)
#%%
df_auc_drift = out_emg_auc_drift["df_auc"]
df_auc_drift.head()
#%% md
# ### ***🦵🏼∫🟦🟥🌊 MOSTLY_QIF_EMG_AUC_DRIFT_EXPLORE***
#%% md
# ###
# Exploration + visualisation utilities for EMG AUC drift output (df_auc_drift) produced by MOSTLY_QIF_EMG_AUC_DRIFT.py
# 
# Key columns assumed:
# 1) 'Set'
# 2) 'Extension Repetitions (raw)'
# 3) '{CHANNEL} - Drift Slope ({METRIC})'
# 4) '{CHANNEL} - Δ5 (%) ({METRIC})'
# 5) '{CHANNEL} - Δ10 (%) ({METRIC})'
# 6) '{CHANNEL} - ΔHalf (%) ({METRIC})'
# 
# Where:
# 1)  CHANNEL∈ {'Proximal','Distal','Bipolar'}
# 2)  METRIC ∈ {'Mean','Peak','Max0.2s'}
# ###
#%%
emg_auc_drift_explore.set_plot_style(dpi=92, font_size=10, seaborn_whitegrid=True)

#df_auc_drift = out_emg_auc_drift["df_auc"]

emg_auc_drift_explore.run_full_auc_drift_exploration(
    df_auc_drift,
    save_dir=results_paths['results_fatigue'],
    show_plots=True,
    make_heatmaps=True,   # will auto-skip if seaborn missing
)
#%% md
# ### ***🦵🏼🎼📈🌊 MOSTLY_QIF_EMG_PSD_DRIFT***
#%% md
# ### Power Spectral Density (PSD) analysis and drift quantification for EMG data
# recorded during the Quadriceps Intermittent Fatigue (QIF) protocol.
# 
# This module extends classical EMG frequency-domain analysis by combining:
# • Welch-based PSD estimation
# • Frequency-band decomposition (20–500 Hz)
# • Set-wise and window-wise drift metrics
# • Publication-ready visualisation outputs
# 
# The implementation is designed to be fully consistent with the existing
# RMS and AUC drift pipelines and operates on isolated extension phases
# derived from continuous EMG recordings.
# 
# 
# Core functionalities
# --------------------
# 1. PSD feature extraction (per set)
#    - Welch’s method with adaptive nperseg (4096 → 2048 fallback)
#    - Frequency bands:
#        B1: 20–60 Hz
#        B2: 60–100 Hz
#        B3: 100–200 Hz
#        B4: 200–350 Hz
#        B5: 350–500 Hz
#    - Derived metrics:
#        • Individual band powers (B1–B5)
#        • Lower-frequency power (B1 + B2)
#        • Higher-frequency power (B4 + B5)
#        • Mean Power Frequency (MPF)
# 
# 2. Visualisation
#    - EMG harmonic spectra (FFT magnitude, Hanning window)
#    - Overlay plots across sets and channels
#    - Band power bar plots
#    - Lower vs higher frequency power comparisons
#    - MPF trends across QIF sets
# 
# 3. PSD regression statistics
#    - Linear regression across sets for all PSD metrics
#    - Outputs slope, r, r², and p-values
#    - Enables assessment of frequency-domain fatigue trends
# 
# 4. PSD drift analysis (within-set)
#    - Operates on isolated extension contractions
#    - Multi-window approach within each set
#    - Drift metrics per channel and frequency band:
#        • Linear slope across windows
#        • ΔHalf (second half vs first half)
#        • ΔHalf (%)
#        • Δ10 (endpoint difference)
#        • Δ10 (%)
#    - Automatically skips sets with insufficient repetitions
# 
# 5. QIF-compatible workflow
#    - Uses df_qif_comments and completed_sets to define set boundaries
#    - Internally derives continuous sets and extension-only segments
#    - No FFT performed on discontinuous or truncated signals
# 
# 
# Inputs
# ------
# df_emg : pd.DataFrame
#     Continuous EMG dataframe containing:
#     - time_s
#     - Torque direction
#     - EMG channels (Proximal, Distal, Bipolar)
# 
# df_qif_comments : pd.DataFrame
#     QIF comment log containing set start/end markers
# 
# completed_sets : int
#     Number of completed QIF sets
# 
# fs : float
#     Sampling frequency (Hz), typically 2000 Hz
# 
# 
# Outputs
# -------
# Returned as a dictionary for consistency with RMS and AUC pipelines:
# 
# out_emg_psd = {
#     "df_psd"       : pd.DataFrame  # Set-wise PSD features
#     "df_psd_stats" : pd.DataFrame  # Regression statistics across sets
#     "df_psd_drift" : pd.DataFrame  # Within-set PSD drift metrics
# }
# 
# All figures are optionally displayed inline and saved to the specified
# results directory using consistent naming conventions.
# 
# 
# Intended use
# ------------
# This module supports mechanistic investigation of neuromuscular fatigue
# by tracking frequency-domain EMG behaviour across and within QIF sets,
# with particular relevance to:
# • Motor unit recruitment shifts
# • Conduction velocity changes
# • Fatigue-induced spectral compression
# 
# Designed for integration into WADA-funded QIF analyses and aligned with
# best practices in EMG signal processing.
# """
#%%
out_emg_psd = emg_psd_drift.run_emg_psd_drift_with_figures(
    df_emg=df_emg_filt_with_torque_direction,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    fs=2000,
    results_dir=results_paths["results_fatigue"],
    show_plots=True,
    n_windows=10,
    min_reps=20,
)
#%%
df_psd = out_emg_psd["df_psd"]
df_psd.head(10)
#%%
df_psd_stats = out_emg_psd["df_psd_stats"]
df_psd_stats.head(30)
#%%
df_psd_drift = out_emg_psd["df_psd_drift"]
df_psd_drift.head(10)
#%% md
# ### ***🦵🏼🎼🟦🟥🌊 MOSTLY_QIF_EMG_PSD_DRIFT_EXPLORE***
#%% md
# ###
# Exploration + visualisation utilities for EMG Power Spectral Density (PSD) drift
# output (df_psd_drift) produced by MOSTLY_QIF_EMG_PSD_DRIFT.py
# 
# This notebook operates on PSD drift metrics computed from isolated QIF
# extension phases using Welch-based spectral analysis.
# 
# Key columns assumed:
# 1) 'Set'
# 2) 'Total_Reps'
# 3) '{CHANNEL}_{METRIC}_{STAT}'
# 
# Where:
# 1) CHANNEL ∈ {'Proximal EMG','Distal EMG','Bipolar EMG'}
# 2) METRIC  ∈ {'B1','B2','B3','B4','B5','Lower','Higher','MPF'}
# 3) STAT    ∈ {'Slope','ΔHalf','ΔHalf_%','Δ10','Δ10_%'}
# 
# Outputs:
# - Console summary (missingness + descriptive stats + heuristic interpretation)
# - Figures saved to save_dir (heatmaps, LTMU vs HTMU comparisons, MPF drift, per-band drift per channel)
# - Optional interactive display in-notebook when show_plots=True
# ###
#%%
emg_psd_explore.run_full_psd_drift_exploration(
    results_psd_drift=df_psd_drift,
    save_dir=results_paths["results_fatigue"],
    show_plots=True
)
#%% md
# # ***Ⓜ️🌊 M-Wave Analysis***
#%% md
# ### ***🦵🏼Ⓜ️🌊 MOSTLY_QIF_EMG_M_WAVE_NMA***
#%% md
# ###
# Core functionalities:
# ---------------------
# 1. **Stimulation onset detection**
#    - Primary detection using the stimulator channel.
#    - Robust EMG-based fallback detection when stimulator signal is unreliable.
# 
# 2. **Artifact removal**
#    - Fixed equilibration window around stimulation onset (pre- and post-stimulus)
#      to flatten stimulus artefacts to baseline.
#    - Optional derivative-based artefact handling (disabled by default for proximal EMG).
# 
# 3. **Proximal and distal M-wave analysis**
#    - Baseline estimation from a pre-stimulus window.
#    - Identification of first (positive) and second (negative) M-wave phases.
#    - Computation of peak amplitudes (mV) for each phase.
#    - Numerical integration (Simpson’s rule) to quantify phase-specific AUCs.
# 
# 4. **Latency and conduction velocity analysis**
#    - Onset-to-peak latencies for proximal and distal EMG (ms).
#    - Proximal-to-distal peak delay (ms).
#    - Estimation of muscle fibre conduction velocity (m/s) using inter-electrode distance.
#    - Automated quality-control flags for physiologically implausible values.
# 
# 5. **Outputs and visualisation**
#    - Trial-level results for proximal and distal M-waves.
#    - Combined conduction velocity, latency and prox + dist amplitudes dataframe (`df_m_wave_cv_amp`).
#    - Summary statistics computed from unflagged (clean) trials.
#    - Multi-panel visualisations illustrating latencies, delays, conduction velocity,
#      and proximal–distal amplitude relationships.
# 
# The module is designed to be executed either step-by-step within this notebook
# or via a single runner function, with all plots and result tables optionally
# saved to disk for downstream analysis and reporting.
# ###
# 
#%%
nma_artifact_overrides = {
    "df_1": {
        "Proximal": {"fixed_artifact_post": 0.035},
        "Bipolar":  {"fixed_artifact_post": 0.043},
        # optional:
        # "all": {"fixed_artifact_pre": 0.010},
    },
    "df_2": {
        "Proximal": {"fixed_artifact_post": 0.004},
        "Bipolar":  {"fixed_artifact_post": 0.048},
    },
    "df_3": {
        "Proximal": {"fixed_artifact_post": 0.020},
        "Bipolar":  {"fixed_artifact_post": 0.098},
    },
}

nma_onset_overrides = {
    ("df_1", "all"): 1.055,
    ("df_2", "all"): 1.36,
    ("df_3", "all"): 0.702,   # seconds on time0 axis
}
#%%
out_emg_m_wave_nma = emg_m_wave_nma.run_emg_mwave_nma(
    df_emg_mwave_filt=df_emg_mwave_filt,
    NMA_1_comments=NMA_1_comments,
    NMA_2_comments=NMA_2_comments,
    NMA_3_comments=NMA_3_comments,
    results_ut=results_paths['results_ut'],
    artifact_mode="fixed",
    fs_hz=2000,
    baseline_pre_s=0.015,
    baseline_post_s=0.005,
    min_first_amp_mV=1500,
    max_peak_latency_s=0.30,
    fixed_artifact_pre=0.015,
    fixed_artifact_post=0.005,
    artifact_overrides=None,

    # nma onset overrides
    onset_overrides=nma_onset_overrides,
    
    force_second_phase_end=True,
    second_phase_max_dur_s=0.1,   # 100 ms after trough
    baseline_eps=0.0002,
    include_bipolar=True,
    bipolar_col="Bipolar EMG",
    show=True,
    save=True,
    save_csv=True,
)



df_prox = out_emg_m_wave_nma["proximal"]
df_dist = out_emg_m_wave_nma["distal"]
df_bip  = out_emg_m_wave_nma["bipolar"]     
df_m_wave_cv_amp   = out_emg_m_wave_nma["m_wave_cv_amp"]
df_summary   = out_emg_m_wave_nma["latency_summary"]
#%%
df_prox
#%%
df_dist
#%%
df_bip
#%%
df_bip.columns.tolist()
#%%
df_m_wave_cv_amp
#%%
df_m_wave_cv_amp.columns.tolist()
#%% md
# ### ***🦵🏼Ⓜ️🌊 MOSTLY_QIF_EMG_M_WAVE_SETS***
#%% md
# Core functionalities:
# ---------------------
# Same jig as MOSTLY_QIF_M_WAVE_NMA but for QIF SETS functionalities 1 -> 5
#%%
qif_artifact_overrides = {
    "UT_1": {
        "Proximal": {"fixed_artifact_post": 0.01},
        "Bipolar":  {"fixed_artifact_post": 0.027},
        # optional:
        # "all": {"fixed_artifact_pre": 0.010},
    },
    "UT_2": {
        "Proximal": {"fixed_artifact_post": 0.03},
        "Bipolar":  {"fixed_artifact_post": 0.147},
    },
    "UT_3": {
        "Proximal": {"fixed_artifact_post": 0.032},
        "Bipolar":  {"fixed_artifact_post": 0.091},
    },
    "UT_4": {
        "Proximal": {"fixed_artifact_post": 0.035},
        "Bipolar":  {"fixed_artifact_post": 0.109},
    },
    "UT_5": {
        "Proximal": {"fixed_artifact_post": 0.105},
        "Bipolar":  {"fixed_artifact_post": 0.097},
    },
}

qif_onset_overrides = {
    ("UT_1", "all"): 0.135,   # seconds on your *time_s* axis
    ("UT_2", "all"): 1.025,   # seconds on your *time_s* axis
    ("UT_3", "all"): 1.515,   # seconds on your *time_s* axis
    ("UT_4", "all"): 0.36,   # seconds on your *time_s* axis
    #("UT_5", "all"): 0.181,   # seconds on your *time_s* axis
}
#%%
out_emg_m_wave_qif = emg_m_wave_qif.run_emg_m_wave_qif(
    df_emg_mwave_filt=df_emg_mwave_filt,
    df_qif_comments=df_qif_comments,
    results_ut=results_paths["results_ut"],

    # --- Detection ---
    stim_threshold=4.9,
    emg_threshold_multiplier=5.0,

    # --- Artifact handling ---
    artifact_mode="fixed",
    fixed_artifact_pre=0.015,
    fixed_artifact_post=0.005,
    artifact_overrides=None,      # optional per-UT overrides

    # onset overrides are TIME0 seconds (x-axis), per UT + channel
    onset_overrides=qif_onset_overrides,

    # --- Baseline / AUC behaviour ---
    fs_hz=2000.0,
    baseline_pre_s=0.015,     # local baseline window starts (onset - pre)
    baseline_post_s=0.005,    # local baseline window ends   (onset - post)
    baseline_eps=0.0002,
    second_phase_min_after_max=True,

    min_first_amp_mV=200.0,
    max_peak_latency_s=0.30,

    force_second_phase_end=True,
    second_phase_max_dur_s=0.1,   # 100 ms after trough

    # --- Channels ---
    include_bipolar=True,
    bipolar_col="Bipolar EMG",

    # --- Output ---
    show=True,
    save=True,
    save_csv=True,
)
#%%
df_prox_qif = out_emg_m_wave_qif["proximal"]
df_dist_qif = out_emg_m_wave_qif["distal"]
df_bip_qif = out_emg_m_wave_qif["bipolar"]
df_m_wave_cv_amp_qif = out_emg_m_wave_qif["m_wave_cv_amp"]
df_ut_ranges = out_emg_m_wave_qif["ut_time_ranges"]
#%%
df_prox_qif
#%%
df_dist_qif
#%%
df_m_wave_cv_amp_qif
#%% md
# ### ***🦵🏼Ⓜ️🌊 MOSTLY_QIF_EMG_M_WAVE_CONCAT - selects representative M-wave from baseline NMAs (best MVIC "Peak Bipolar RMS (mV)") and concatenates with df_m_wave_cv_amp_qif***
#%%
out_emg_m_wave_concat = emg_m_wave_concat.concat_representative_mwave(
    df_MVIC_RMS=df_MVIC_RMS,
    df_m_wave_cv_amp=df_m_wave_cv_amp,          # baseline combined (NMA)
    df_qif_m_wave_cv_amp=df_m_wave_cv_amp_qif,   # QIF UT combined
    rms_col="Peak Bipolar RMS (mV)",
    baseline_set_value=0,
    renumber_set_sequential=True,
    save_csv=True,
    results_dir=results_paths['results_ut'],
    filename="M_wave_complete_results.csv",
)

df_M_wave_complete_results = out_emg_m_wave_concat["df_M_wave_complete_results"]
print("Top MVIC index:", out_emg_m_wave_concat["top_mvic_index"])
display(df_M_wave_complete_results.head(10))
#%%
for c in df_M_wave_complete_results.columns:
    print(c)
#%% md
# ### ***🦵🏼Ⓜ️🥛🌊 MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS - calculates full amplitudes and AUCs + creates a baseline -ve copy full metrics df***
#%%
out_emg_m_wave_full = emg_m_wave_full.run_emg_m_wave_full_metrics(
    df_M_wave_complete_results=df_M_wave_complete_results,
    results_ut=results_paths['results_ut'],        # optional (needed if you want CSVs)
    set_col="Set",
    baseline_set_value=0,
    drop_first_row=True,          # <- literally drop the first row (your baseline row)
    save_csv=True,                # writes two CSVs into results_ut
    verbose=True,
)

df_M_wave_complete_results_full = out_emg_m_wave_full["df_full"]
df_M_wave_complete_results_qif  = out_emg_m_wave_full["df_qif_only"]  # baseline removed
#%%
df_M_wave_complete_results_full
#%%
df_M_wave_complete_results_qif
#%% md
# ### ***🦵🏼Ⓜ️🟦🟥🌊 MOSTLY_QIF_EMG_M_WAVE_EXPLORE - Linear Regressions for a full and baseline -ve M-wave Amps, AUCs trends***
#%%
out = emg_m_wave_explore.run_emg_m_wave_explore(
    df_M_wave_complete_results_full,   # output from your MOSYLY_QIF_EMG_M_WAVE_FULL_METRICS module
    results_ut=results_paths['results_ut'],
    set_col="Set",
    baseline_set_value=0,
    baseline_label="Baseline",
    make_twinY_plots=True,
    show=True,
    save=True,
    dpi=150,
    verbose=True,
)

reg_table = out["regression_table"]
fig_paths = out["fig_paths"]
twinY = out["twinY"]

#%% md
# ### ***🦵🏼Ⓜ️🟦🟥🌊 MOSTLY_QIF_EMG_M_WAVE_FATIGUE - M-wave Amps, AUCs trends***
#%%
m_wave_metrics = [
    "Proximal_Amplitude_First (mV)",
    "Proximal_Amplitude_Second (mV)",
    "Proximal_AUC_First",
    "Proximal_AUC_Second",
    'Proximal_Amplitude_Full (mV)',
    'Proximal_AUC_Full',
    "Distal_Amplitude_First (mV)",
    "Distal_Amplitude_Second (mV)",
    "Distal_AUC_First",
    "Distal_AUC_Second",
    'Distal_Amplitude_Full (mV)',
    'Distal_AUC_Full',
    ## Bipolar signals
    "Bipolar_Amplitude_First (mV)",
    "Bipolar_Amplitude_Second (mV)",
    "Bipolar_AUC_First",
    "Bipolar_AUC_Second",
    "Bipolar_Amplitude_Full (mV)",
    "Bipolar_AUC_Full",
]

out_emg_m_wave_fatigue = emg_m_wave_fatigue.run_emg_m_wave_fatigue(
    df_M_wave_complete_results=df_M_wave_complete_results_full,
    metrics=m_wave_metrics,
    set_col="Set",
    baseline_set_value=0,
    show=True,          # display figures
    save=True,          # save figures
    make_plots=True,    # generate plots at all
    dpi=150,
    results_ut=results_paths['results_ut'],
    verbose=True,
)
#%%
df_m_wave_fatigue = out_emg_m_wave_fatigue["fatigue_table"]
df_m_wave_fatigue
#%% md
# ### ***🦵⬆️⬇️Create a copy view of df_emg_amp_rms with 'Torque direction'***
#%%
# Ensure sorted by time
qif_torque_direction = df_qif[['time_s', 'Torque direction']].sort_values('time_s')
df_with_emg_amp_rms = df_emg_amp_rms.sort_values('time_s').copy()

# Align torque direction onto EMG timestamps
df_emg_amp_rms_with_torque_direction = pd.merge_asof(
    df_with_emg_amp_rms,
    qif_torque_direction,
    on='time_s',
    direction='nearest',          # nearest sample
    tolerance=0.0005               # 0.5 ms tolerance for 2 kHz fs
    )

# Check how many didn't match (NaN torque direction)
n_nan = df_emg_amp_rms_with_torque_direction["Torque direction"].isna().sum()
print("NaN Torque direction rows:", n_nan)
print("NaN %:", 100 * n_nan / len(df_emg_amp_rms_with_torque_direction))
#%% md
# ### ***🦵🏼Ⓜ️🌊 MOSTLY_QIF_EMG_M_WAVE_NORMAL - normalises EMG_RMS signals to M-wave Amps (First or Full)***
#%%
# pass emg_rms df with torque direction to allow drift analysis with isolated knee extensions
df_emg_amp_rms_with_torque_direction
#%% md
# ### ***🌊/Ⓜ️1️⃣ EMG_RMS signals/Amplitude_First***
#%%
out_emg_m_wave_first_normal = emg_m_wave_normal.run_emg_m_wave_normal(
   df_emg_amp_filt=df_emg_amp_rms_with_torque_direction, # pass emg_rms df with torque direction to allow drift analysis with isolated knee extensions
    df_qif_comments=df_qif_comments, 
    df_M_wave_complete_results_full=df_M_wave_complete_results_full,  # <- QIF-only (Set 1..N)
    results_ut=results_paths['results_ut'],
    metrics_mode="first",     # or "full"
    set_col="Set",
    baseline_set_value=0,     # harmless; there is no Set 0 in QIF slicing anyway
    max_sets=None,
    show=True,
    save=True,
    verbose=True,
)

df_emg_m_wave_first_norm = out_emg_m_wave_first_normal["df_emg_amp_norm_qif"] 
df_norm_first_map = out_emg_m_wave_first_normal["norm_map"]  
#%%
df_emg_m_wave_first_norm
#%%
df_norm_first_map
#%% md
# ### ***🌊/Ⓜ️🥛 EMG_RMS signals/Amplitude_Full***
#%%
out_emg_m_wave_full_normal = emg_m_wave_normal.run_emg_m_wave_normal(
   df_emg_amp_filt=df_emg_amp_rms_with_torque_direction, # pass emg_rms df with torque direction to allow drift analysis with isolated knee extensions
    df_qif_comments=df_qif_comments,
    df_M_wave_complete_results_full=df_M_wave_complete_results_full,  # <- QIF-only (Set 1..N)
    results_ut=results_paths['results_ut'],
    metrics_mode="full",     # or "first"
    set_col="Set",
    baseline_set_value=0,     # harmless; there is no Set 0 in QIF slicing anyway
    max_sets=None,
    show=True,
    save=True,
    verbose=True,
)

df_emg_m_wave_full_norm = out_emg_m_wave_full_normal["df_emg_amp_norm_qif"] 
df_norm_full_map = out_emg_m_wave_full_normal["norm_map"]   
#%%
df_emg_m_wave_full_norm
#%%
df_norm_full_map
#%% md
# ### ***🦵🏼📶📏🌊 Reuse MOSTLY_QIF_EMG_NMA_RMS_HELPER - compare and visualise RMS_EMG with RMS_EMG_normal and RMS_EMG_m_wave_normal***
#%% md
# ### ***MDVC Bipolar Normal Peak vs Bipolar First***
#%%
out_m_wave_first_norm_nma_rms_helper = nma_rms_helper.plot_norm_comparison_by_set(
    df_emg_amp_rms_norm=df_emg_amp_rms_norm,
    df_emg_m_wave_norm=df_emg_m_wave_first_norm,
    df_qif_comments=df_qif_comments,
    norm_col="MVDC Bipolar EMG_RMS_Normal_Peak",
    channel="Bipolar",
    mwave_mode="first",
    results_paths=results_paths["results_fatigue"],
    m_convert_ratio=300,
    save=True,
    show=True,
    tag="QIF_",
)
#%% md
# ### ***MDVC Bipolar Normal Peak vs Bipolar Full***
#%%
out_m_wave_first_norm_nma_rms_helper = nma_rms_helper.plot_norm_comparison_by_set(
    df_emg_amp_rms_norm=df_emg_amp_rms_norm,
    df_emg_m_wave_norm=df_emg_m_wave_full_norm, # df_emg_m_wave_full_norm
    df_qif_comments=df_qif_comments,
    norm_col="MVDC Bipolar EMG_RMS_Normal_Peak",
    channel="Bipolar",
    mwave_mode="full",
    results_paths=results_paths["results_fatigue"],
    m_convert_ratio=300,
    save=True,
    show=True,
    tag="QIF_",
)
#%% md
# ### ***MDVC Proximal Normal Peak vs Proximal First***
#%%
out_m_wave_first_norm_nma_rms_helper = nma_rms_helper.plot_norm_comparison_by_set(
    df_emg_amp_rms_norm=df_emg_amp_rms_norm,
    df_emg_m_wave_norm=df_emg_m_wave_first_norm,
    df_qif_comments=df_qif_comments,
    norm_col="Proximal EMG_RMS_Normal_Peak",
    channel="Proximal",
    mwave_mode="first",
    results_paths=results_paths["results_fatigue"],
    m_convert_ratio=300,
    save=True,
    show=True,
    tag="QIF_",
)
#%% md
# ### ***MDVC Proximal Normal Peak vs Proximal Full***
#%%
out_m_wave_first_norm_nma_rms_helper = nma_rms_helper.plot_norm_comparison_by_set(
    df_emg_amp_rms_norm=df_emg_amp_rms_norm,
    df_emg_m_wave_norm=df_emg_m_wave_full_norm, # df_emg_m_wave_full_norm
    df_qif_comments=df_qif_comments,
    norm_col="MVDC Proximal EMG_RMS_Normal_Peak",
    channel="Proximal",
    mwave_mode="full",
    results_paths=results_paths["results_fatigue"],
    m_convert_ratio=300,
    save=True,
    show=True,
    tag="QIF_",
)
#%% md
# ### ***🦵🏼📶📈🌊/Ⓜ️ Reuse MOSTLY_QIF_EMG_RMS_DRIFT - quantify drift of m_wave_normal RMS signals across QIF sets***
#%%
# --- M-wave normalised signal groups (FIRST) ---
signal_groups_m_wave_first = {
    "M_WAVE_FIRST": {
        "Proximal": "Proximal EMG_RMS_mwave_first_norm",
        "Distal":   "Distal EMG_RMS_mwave_first_norm",
        "Bipolar":  "Bipolar EMG_RMS_mwave_first_norm",
    }
}

# --- M-wave normalised signal groups (FULL) ---
signal_groups_m_wave_full = {
    "M_WAVE_FULL": {
        "Proximal": "Proximal EMG_RMS_mwave_full_norm",
        "Distal":   "Distal EMG_RMS_mwave_full_norm",
        "Bipolar":  "Bipolar EMG_RMS_mwave_full_norm",
    }
}
#%%
df_rms_m_wave_first_drift = emg_rms_drift.run_emg_rms_extension_sets_drift(
    df_emg=df_emg_m_wave_first_norm,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    signal_groups=signal_groups_m_wave_first,
    results_dir=results_paths["results_fatigue"],
    csv_name="QIF_EMG_MWAVE_FIRST_extension_sets_drift.csv",
)
#%%
df_rms_m_wave_first_drift
#%%
df_rms_m_wave_full_drift = emg_rms_drift.run_emg_rms_extension_sets_drift(
    df_emg=df_emg_m_wave_full_norm,
    df_qif_comments=df_qif_comments,
    completed_sets=completed_sets,
    signal_groups=signal_groups_m_wave_full,
    results_dir=results_paths["results_fatigue"],
    csv_name="QIF_EMG_MWAVE_FULL_extension_sets_drift.csv",
)
#%%
df_rms_m_wave_full_drift
#%%
stats_rms_m_wave_first_drift = emg_rms_drift.save_regression_plots_and_stats(
    df_rms_m_wave_first_drift,
    results_dir=results_paths["results_fatigue"],
    subdir="qif_emg_mwave_first_extension_sets_regression_plots",
    stats_csv_name="qif_emg_mwave_first_extension_sets_regression_statistics.csv",
    line_color="steelblue",
    show=True,
)
#%%
stats_rms_m_wave_full_drift = emg_rms_drift.save_regression_plots_and_stats(
    df_rms_m_wave_full_drift,
    results_dir=results_paths["results_fatigue"],
    subdir="qif_emg_mwave_full_extension_sets_regression_plots",
    stats_csv_name="qif_emg_mwave_full_extension_sets_regression_statistics.csv",
    line_color="aqua",
    show=True,
)
#%% md
# ### ***🦵🏼📶🟦🟥🌊/Ⓜ️ MOSTLY_QIF_EMG_RMS_DRIFT_EXPLORE - explore the drift of m_wave_normal RMS signals across QIF sets***
#%% md
# ### ***🟦🟥 M_WAVE_FIRST***
#%%
emg_rms_m_wave_drift_explore.run_full_mwave_pct_exploration(
    df_rms_m_wave_first_drift,
    save_dir=results_paths["results_fatigue"],
    mwave_tag="M_WAVE_FIRST",
    tag="M_WAVE_FIRST_",
    show_plots=True,
    make_heatmaps=True,
    vmin=-100, vmax=100,   # adjust if your % deltas are tighter
)

#%% md
# ### ***🟦🟥 M_WAVE_FULL***
#%%
emg_rms_m_wave_drift_explore.run_full_mwave_pct_exploration(
    df_rms_m_wave_full_drift,
    save_dir=results_paths["results_fatigue"],
    mwave_tag="M_WAVE_FULL",
    tag="M_WAVE_FULL_",
    show_plots=True,
    make_heatmaps=True,
    vmin=-100, vmax=100,  
)

#%% md
# # ***Ⓜ️🌊 M-Wave FT_UT Analysis***
#%% md
# ### ***🦵🏼📶🌊 Reuse MOSTLY_QIF_EMG_PREP - create df_ft_ut_emg***
#%%
cfg_emg = emg_prep.EMGPrepConfig(
    fs_hz=2000,
    emg_units="V",                   # V → mV
    trim_start_label="UT_1_start",  # found in nma_comments
    trim_end_label="UT_2_end",        # likely in df_qif_comments (or nma if you use it there)
    make_overview_plot=True,
    show_overview_plot=True,
    make_nma_overview=False,
    show_nma_overview=False,
)

prep_pkg = emg_prep.prepare_emg_dataframe(
    df_qif=df_ut,
    df_qif_comments=UT_comments,
    nma_comments=None,       # ✅ needed for NMA labels
    results_paths=results_paths,
    cfg=cfg_emg,
    participant_code=participant_code,
    visit=visit,
)


emg_prep.quick_emg_prep_summary(prep_pkg)

df_ft_ut_emg = prep_pkg["df_emg"]

# paths to saved figures
prep_pkg["fig_path"]
#%% md
# ### ***🦵🏼📶🔊🌊 Resue MOSTLY_QIF_EMG_FILTER for df_ft_ut_emg on M-Waves stream***
#%%
cfg_filt = emg_filter.EMGFilterConfig(
    fs_hz=2000,

    # amplitude stream (YES notch, optionally harmonics)
    apply_notch=True,
    notch_freqs=(50.0,),
    notch_q=30.0,
    notch_harmonics=(3,),   # (3, ) to include 150 Hz Harmonic
    apply_bandpass=True,
    bp_low_hz=10.0,
    bp_high_hz=500.0,
    bp_order=5,

    # M-wave stream (NO notch)
    make_mwave_stream=True,
    mwave_apply_notch=False,   # no NOTCH applied to M-wave stream
    mwave_apply_bandpass=True,
    mwave_bp_low_hz=10.0,
    mwave_bp_high_hz=999.0,   # higher upper band to preserve waveform fidelity, 999 Hz as Nyquist = 1000
    mwave_bp_order=2,
)

filt_pkg = emg_filter.run_emg_filter(
    df_emg=df_ft_ut_emg,
    cfg=cfg_filt,
    results_paths=results_paths,
    df_qif_comments=UT_comments,
    nma_comments=None,
    fft_segments=[
        ("UT_1_end", "UT_2_start", "REC12"),
    ],
)

emg_filter.quick_emg_filter_summary(filt_pkg)

df_ft_ut_emg_amp_filt   = filt_pkg["df_emg_amp_filt"]
df_ft_ut_emg_mwave_filt = filt_pkg["df_emg_mwave_filt"]
#%% md
# ### ***🦵🏼Ⓜ️🌊 MOSTLY_QIF_FT_UT_M_WAVE_STUDY_1***
#%%
ft_ut_artifact_overrides = {
    "UT_1": {
        "Proximal": {"fixed_artifact_post": 0.01},
        "Bipolar":  {"fixed_artifact_post": 0.027},
        # optional:
        # "all": {"fixed_artifact_pre": 0.010},
    },
    "UT_2": {
        "Proximal": {"fixed_artifact_post": 0.03},
        "Bipolar":  {"fixed_artifact_post": 0.147},
    },
}

ft_ut_onset_overrides = {
    ("UT_1", "all"): 2.875,   # seconds on your *time_s* axis
    ("UT_2", "all"): 1.26,   # seconds on your *time_s* axis
}
#%%
out_ft_ut_m_wave = ft_ut_m_wave.run_emg_m_wave_ft_ut(
    df_emg_mwave_filt=df_ft_ut_emg_mwave_filt,  # from df_ut
    UT_comments=UT_comments,
    results_ut=results_paths['results_ut'],
    # --- Detection ---
    stim_threshold=4.9,
    emg_threshold_multiplier=5.0,

    # --- Artifact handling ---
    artifact_mode="fixed",
    fixed_artifact_pre=0.015,
    fixed_artifact_post=0.005,
    artifact_overrides=None,      # optional per-UT overrides

    # onset overrides are TIME0 seconds (x-axis), per UT + channel
    onset_overrides=ft_ut_onset_overrides,

    # --- Baseline / AUC behaviour ---
    fs_hz=2000.0,
    baseline_pre_s=0.015,     # local baseline window starts (onset - pre)
    baseline_post_s=0.005,    # local baseline window ends   (onset - post)
    baseline_eps=0.0002,
    second_phase_min_after_max=True,

    min_first_amp_mV=200.0,
    max_peak_latency_s=0.30,

    force_second_phase_end=True,
    second_phase_max_dur_s=0.1,   # 100 ms after trough

    # --- Channels ---
    include_bipolar=True,
    bipolar_col="Bipolar EMG",

    # --- Output ---
    show=True,
    save=True,
    save_csv=True,
)

#df_ft_ut_cv = out["m_wave_cv_amp"]
#df_ft_ut_summary = out["m_wave_summary"]
#%%
df_prox_ft_ut = out_ft_ut_m_wave["proximal"]
df_dist_ft_ut = out_ft_ut_m_wave["distal"]
df_bip_ft_ut = out_ft_ut_m_wave["bipolar"]
df_m_wave_cv_amp_ft_ut = out_ft_ut_m_wave["m_wave_cv_amp"]
df_ft_ut_ranges = out_ft_ut_m_wave["ut_time_ranges"]
#%%
df_prox_ft_ut
#%%
df_dist_ft_ut
#%%
df_bip_ft_ut
#%%
df_m_wave_cv_amp_ft_ut
#%% md
# ### ***🦵🏼Ⓜ️🥛🌊 MOSTLY_QIF_EMG_M_WAVE_FULL_METRICS_SAFE - calculates full amplitudes and AUC and creates FT_UT csvs safely***
#%%
out_emg_m_wave_full_safe = emg_m_wave_full_safe.run_emg_m_wave_full_metrics(
    df_results=df_m_wave_cv_amp_ft_ut,
    results_dir=results_paths['results_ut'],
    set_col="UT Trial",              # whatever your UT results call it
    analysis_only_mode="none",       # if no baseline to remove
    save_csv=True,
    filename_prefix="FT_UT_",
    output_tag=None,
    save_mode="overwrite",
)
df_m_wave_cv_amp_ft_ut_full = out_emg_m_wave_full_safe['df_full']
df_m_wave_cv_amp_ft_ut_full
#%%
