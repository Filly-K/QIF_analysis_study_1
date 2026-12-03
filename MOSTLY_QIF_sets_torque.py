# -------------------------------------------------------------------
#  MOSTLY_QIF_sets_torque.py
#  Master torque analysis module
#  (Callable from Jupyter notebook without auto-executing on import)
# -------------------------------------------------------------------

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi

# -------------------------------------------------------------------
# MAIN EXECUTION FUNCTION
# -------------------------------------------------------------------

def run_torque_analysis(df, df_qif_comments, dexa_processed, results_paths, target_torque=None, meta_peak_torque=None):
    # --- Define all relevant results paths locally ---
    results_fatigue = results_paths["results_fatigue"]

    # --- Optional safety check (auto-create if missing) ---
    for path in [results_fatigue]:
        os.makedirs(path, exist_ok=True)

    # --- Define peak torque from metadata ---
    if meta_peak_torque is not None:
        peak_torque = float(meta_peak_torque)
    else:
        peak_torque = np.nan  # or handle gracefully if needed

    ## ***Verify duration***
    print(f"Total time in minutes {df['time_s'].max()/60}")
    print()
    print(df['Torque (Nm)'].describe())
    print()
    print(df['Torque smoothed'].describe())
    print()

    print("____________________________________________________________________________________")
    print(df.head())
    print(df.tail())

    ## Isolate the sets based comments: set_{#}_start -> set_{#}_end.

    ## Change number of sets range depending where participant reached task failure.

    time_ranges = []

    # Define the existing sets based on the comments in df_qif_comments
    existing_sets = [f'set_{i}_start' for i in range(1, 8) if f'set_{i}_start' in df_qif_comments['comments'].values]

    # Extract start and end times for each set
    for start_col in existing_sets:
        end_col = start_col.replace('start', 'end')  # Get the corresponding end column

        # Get the start and end times
        start_time_row = df_qif_comments.loc[df_qif_comments['comments'] == start_col, 'time_s']
        end_time_row = df_qif_comments.loc[df_qif_comments['comments'] == end_col, 'time_s']

        # Check if the start and end times exist
        if not start_time_row.empty and not end_time_row.empty:
            start_time = start_time_row.values[0]
            end_time = end_time_row.values[0]
            time_ranges.append((start_time, end_time))  # Store the time range as a tuple
        else:
            print(f"Warning: Missing time data for {start_col} or {end_col}.")

    # Now time_ranges contains the start and end times for each set
    print("Time Ranges:", time_ranges)

    # Create a list to hold the new DataFrames
    df_sets = []

    # Split the DataFrame into sets based on the defined time ranges
    for start_time, end_time in time_ranges:
        df_set = df[(df['time_s'] >= start_time) & (df['time_s'] < end_time)].reset_index(drop=True)
        df_sets.append(df_set)

    ## Torque across sets

    # Loop through each set and create a separate plot
    for i, df_set in enumerate(df_sets, start=1):
        # Print the torque values for the current set
        print(f'Torque values for Set {i}:')
        print(df_set['Torque (Nm)'])  # Adjust the column name if necessary

        # Create a new figure for each set
        plt.figure(figsize=(10, 6))
        plt.plot(df_set['time_s'], df_set['Torque (Nm)'], marker=',', color='black')  # Plot with markers
        plt.xlabel('Time (seconds)')  # Change to seconds if needed
        plt.ylabel('Torque (Nm)')
        plt.title(f'Torque for Set {i}')
        plt.grid()
        plt.show()  # Show the plot for the current set

    ## Torque direction across sets

    # Loop through each set and create a separate plot
    for i, df_set in enumerate(df_sets, start=1):
        # Print the torque values for the current set
        print(f'Torque values for Set {i}:')
        print(df_set['Torque direction'])  # Adjust the column name if necessary

        # Create a new figure for each set
        plt.figure(figsize=(10, 6))
        plt.plot(df_set['time_s'], df_set['Torque direction'], marker=',', color='darkgreen')  # Plot with markers
        plt.xlabel('Time (seconds)')  # Change to seconds if needed
        plt.ylabel('Torque direction')
        plt.title(f'Torque direction for Set {i}')
        plt.grid()
        plt.show()  # Show the plot for the current set

    ## Torque summary per set (Based on raw torque signal)

    # Loop through each DataFrame in df_sets to calculate peak and mean torque
    for i, df_set in enumerate(df_sets, start=1):
        print(f"Torque Summary - Set {i}:")
        max_torque = df_set['Torque (Nm)'].max()
        mean_torque = df_set['Torque (Nm)'].mean()
        median_torque = df_set['Torque (Nm)'].median()

        print(f"Peak Torque: {max_torque:.2f} Nm")
        print(f"Mean Torque: {mean_torque:.2f} Nm")
        print(f"Median Torque: {median_torque:.2f} Nm")
        print("__________________")

    ## Extension torque summary across sets

    # Initialize lists to hold the total times and average peak torques
    total_times = []
    average_peak_torques = []
    total_extension_torque_per_set = []  # To hold total extension torque for each set
    total_extension_torque_all_sets = 0  # To hold total extension torque for all sets


    # Loop through each DataFrame in df_sets
    for i, df_set in enumerate(df_sets, start=1):
        # Create a mask for extension phases (where Torque direction < 4.96)
        extension_mask = df_set['Torque direction'] < 4.96

        # Identify the start and end indices of extension periods
        extension_starts = df_set.index[(extension_mask) & (df_set['Torque direction'].shift(1) >= 4.96)].tolist()
        extension_ends = df_set.index[~extension_mask & (df_set['Torque direction'].shift(1) < 4.96)].tolist()

        # If the first extension starts at the beginning, add it to the starts
        if extension_mask.iloc[0]:  # Check if the first value is an extension
            extension_starts.insert(0, df_set.index[0])  # Include the start of the first extension

        # Initialize lists to hold the durations, peak torques, average torques, and work of each extension period
        extension_durations = []
        peak_torques = []
        average_torques = []
        total_torque = 0  # Initialize total torque for the current set

        # Loop through the identified starts and ends to calculate durations, peak torques, and average torques
        for start in extension_starts:
            for end in extension_ends:
                if end > start:
                    duration = df_set['time_s'].iloc[end] - df_set['time_s'].iloc[start]

                    # Filter out durations less than 0.5 seconds
                    if duration >= 0.5:
                        extension_durations.append(duration)

                        # Find the peak torque during this extension period
                        peak_torque_value = df_set['Torque (Nm)'].iloc[start:end].max()
                        peak_torques.append(peak_torque_value)

                        # Calculate average torque during this extension period
                        average_torque_value = df_set['Torque (Nm)'].iloc[start:end].mean()
                        average_torques.append(average_torque_value)

                        # Calculate total torque during this extension period
                        total_torque += df_set['Torque (Nm)'].iloc[start:end].sum()  # Sum of torque values
                    break  # Move to the next start after finding the corresponding end

        # Calculate the total time spent in the extension
        total_time = sum(extension_durations)
        total_extensions = len(extension_durations)
        average_extension_time = total_time / total_extensions if total_extensions > 0 else 0

        # Calculate the peak torque statistics per set
        average_peak_torque = np.mean(peak_torques) if peak_torques else 0
        total_times.append(total_time)

        # Calculate the average torque for the set
        average_torque_set = np.mean(average_torques) if average_torques else 0

        # Check for missing contractions
        if total_extensions < 100 and total_extensions > 96:
            missing_contractions = 100 - total_extensions
            total_torque += missing_contractions * average_torque_set  # Add missing contractions at average torque

        # Append the total torque for the current set to the list
        total_extension_torque_per_set.append(total_torque)
        total_extension_torque_all_sets += total_torque  # Accumulate total torque for all sets

        # Print the summary for the current DataFrame
        print(f"Extensions Summary - Set {i}:")
        print(f"Total extension time: {total_time:.2f} s, {total_time/60:.2f} min")
        print(f"Extension repetitions: {total_extensions}")
        print(f"Average extension time: {average_extension_time:.2f} s")
        print(f"Average peak torque: {average_peak_torque:.2f} Nm")
        print(f"Average torque for extensions: {average_torque_set:.2f} Nm")
        print(f"Total extension torque: {total_torque:.2f} Nm")
        print("_______________________________________________________")

    # Print the total extension torque for all sets
    print(f"Total Extension Torque for All Sets: {total_extension_torque_all_sets:.2f} Nm")

    # --- NEW: Total torque pipeline WITH lean-mass/dominant-leg normalisation ---

    # 1) Pull normalisation factors from the processed DEXA row (robust to missing cols)
    def _get_first_available(row, candidates):
        for c in candidates:
            if c in row and pd.notna(row[c]):
                return float(row[c])
        return None

    dx = dexa_processed.iloc[0] if (isinstance(dexa_processed, pd.DataFrame) and not dexa_processed.empty) else pd.Series(dtype=float)

    # Body weight in kg
    weight_kg = _get_first_available(
        dx, ["Weight", "Weight (kg)", "CompositionResults/Total/TotalMass"]
    )


    # 2) Helper to normalise safely. For "mass in g", pass mass_g and we convert to kg.
    def _norm_per_kg(x, kg):
        return (x / kg) if (kg is not None and kg > 0) else None

    results = []

    for i, df_set in enumerate(df_sets, start=1):
        extension_mask = df_set['Torque direction'] < 4.96
        extension_starts = df_set.index[(extension_mask) & (df_set['Torque direction'].shift(1) >= 4.96)].tolist()
        extension_ends = df_set.index[~extension_mask & (df_set['Torque direction'].shift(1) < 4.96)].tolist()

        if extension_mask.iloc[0]:
            extension_starts.insert(0, df_set.index[0])

        extension_periods = []
        end_idx = 0
        for start in extension_starts:
            while end_idx < len(extension_ends) and extension_ends[end_idx] <= start:
                end_idx += 1
            if end_idx < len(extension_ends):
                extension_periods.append((start, extension_ends[end_idx]))
                end_idx += 1

        extension_durations = []
        peak_torques = []
        average_torques = []
        torque_time_products = []
        sd_torques = []
        cv_torques = []
        torque_time_integrals = []
        total_torque = 0
        total_torque_time = 0
        total_torque_time_integral = 0

        for start, end in extension_periods:
            duration = df_set['time_s'].iloc[end] - df_set['time_s'].iloc[start]
            if duration >= 0.5:
                extension_durations.append(duration)
                torque_values = df_set['Torque (Nm)'].iloc[start:end]

                peak_torques.append(torque_values.max())
                avg_torque = torque_values.mean()
                average_torques.append(avg_torque)

                torque_time_products.append(avg_torque * duration)
                total_torque += torque_values.sum()
                total_torque_time += avg_torque * duration

                sd = np.std(torque_values)
                cv = (sd / avg_torque * 100) if avg_torque != 0 else 0
                sd_torques.append(sd)
                cv_torques.append(cv)

                # Calculate torque-time integral
                torque_time_integral = np.trapezoid(torque_values, df_set['time_s'].iloc[start:end])
                torque_time_integrals.append(torque_time_integral)
                total_torque_time_integral += torque_time_integral

        total_time = sum(extension_durations)
        total_extensions = len(extension_durations)
        average_extension_time = total_time / total_extensions if total_extensions else 0
        average_peak_torque = np.mean(peak_torques) if peak_torques else 0
        average_torque_set = np.mean(average_torques) if average_torques else 0
        average_torque_time_set = np.mean(torque_time_products) if torque_time_products else 0
        average_torque_time_integral_set = np.mean(torque_time_integrals) if torque_time_integrals else 0
        average_sd = np.mean(sd_torques) if sd_torques else 0
        average_cv = np.mean(cv_torques) if cv_torques else 0

        if 96 < total_extensions < 100:
            missing_contractions = 100 - total_extensions
            total_torque += missing_contractions * average_torque_set
            total_torque_time += missing_contractions * average_torque_time_set
            total_torque_time_integral += missing_contractions * average_torque_time_integral_set
            total_extensions = 100

        # --- Existing body-mass normalisation (Nm/kg) ---
        if weight_kg is None or weight_kg == 0:
            raise ValueError("Body weight could not be read from 'dexa_processed' (needed for Nm/kg).")

        norm_tot_torque_w   = _norm_per_kg(total_torque, weight_kg)
        norm_tot_tt_w       = _norm_per_kg(total_torque_time, weight_kg)
        norm_tot_tti_w      = _norm_per_kg(total_torque_time_integral, weight_kg)


        result_row = {
            'Set': i,
            'Total Extension Time (s)': round(total_time, 2),
            'Extension Repetitions': total_extensions,
            'Average Extension Time (s)': round(average_extension_time, 2),
            'Average Peak Torque (Nm)': round(average_peak_torque, 2),
            'Average Extension Torque (Nm)': round(average_torque_set, 2),
            'Total Extension Torque (Nm)': round(total_torque, 2),
            'Total Extension Torque-Time (Nm.s)': round(total_torque_time, 2),
            'Total Extension Torque-Time Integral (Nm.s)': round(total_torque_time_integral, 2),

            # Existing
            'Normalized Total Torque (Nm/kg)': round(norm_tot_torque_w, 2) if norm_tot_torque_w is not None else None,
            'Normalized Total Torque-Time (Nm.s/kg)': round(norm_tot_tt_w, 2) if norm_tot_tt_w is not None else None,
            'Normalized Total Torque-Time Integral (Nm.s/kg)': round(norm_tot_tti_w, 2) if norm_tot_tti_w is not None else None,
            'Average SD of Torque (Nm)': round(average_sd, 2),
            'Average CV of Torque (%)': round(average_cv, 2)
        }

        results.append(result_row)

    # Per-set results table
    df_results = pd.DataFrame(results)

    # Build totals/means row (keeps normalised columns if factors were present)
    def _sum_if_numeric(s):
        return s.sum(skipna=True) if pd.api.types.is_numeric_dtype(s) else None
    def _mean_if_numeric(s):
        return s.mean(skipna=True) if pd.api.types.is_numeric_dtype(s) else None

    total_summary = {
        'Set': 'Total',
        'Total Extension Time (s)': round(_sum_if_numeric(df_results['Total Extension Time (s)']), 2),
        'Extension Repetitions': int(_sum_if_numeric(df_results['Extension Repetitions'])),
        'Average Extension Time (s)': round(_mean_if_numeric(df_results['Average Extension Time (s)']), 2),
        'Average Peak Torque (Nm)': round(_mean_if_numeric(df_results['Average Peak Torque (Nm)']), 2),
        'Average Extension Torque (Nm)': round(_mean_if_numeric(df_results['Average Extension Torque (Nm)']), 2),
        'Total Extension Torque (Nm)': round(_sum_if_numeric(df_results['Total Extension Torque (Nm)']), 2),
        'Total Extension Torque-Time (Nm.s)': round(_sum_if_numeric(df_results['Total Extension Torque-Time (Nm.s)']), 2),
        'Total Extension Torque-Time Integral (Nm.s)': round(_sum_if_numeric(df_results['Total Extension Torque-Time Integral (Nm.s)']), 2),
    }

    # Include sums for any normalised columns present
    for col in df_results.columns:
        if col.startswith('Norm ') or col.startswith('Normalized '):
            if pd.api.types.is_numeric_dtype(df_results[col]):
                total_summary[col] = round(_sum_if_numeric(df_results[col]), 4)

    df_results = pd.concat([df_results, pd.DataFrame([total_summary])], ignore_index=True)

    # Save
    csv_path = os.path.join(results_fatigue, "QIF_total_torque_results_norm.csv")
    df_results.to_csv(csv_path, index=False)

    print("✓ Saved:", csv_path)
    display(df_results)


    # Set Seaborn style
    sns.set_style("whitegrid")
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9

    def plot_torque_method_1_separate_subplots(df_results, results_fatigue):
        """
        Creates separate subplots for Torque, Torque-Time, and Torque-Time Integral.
        Each subplot shows all normalization methods on the same scale.

        Best for: Comparing absolute values across normalization methods
        """

        metric_groups = {
            "Total Torque": {
                "Absolute (Nm)": "Total Extension Torque (Nm)",
                "Per BW (Nm/kg)": "Normalized Total Torque (Nm/kg)"
            },
            "Torque-Time": {
                "Absolute (Nm.s)": "Total Extension Torque-Time (Nm.s)",
                "Per BW (Nm.s/kg)": "Normalized Total Torque-Time (Nm.s/kg)"
            },
            "Torque-Time Integral": {
                "Absolute (Nm.s)": "Total Extension Torque-Time Integral (Nm.s)",
                "Per BW (Nm.s/kg)": "Normalized Total Torque-Time Integral (Nm.s/kg)"
            }
        }

        df_total = df_results[df_results["Set"] == "Total"].copy()

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('QIF Total Torque Metrics - All Normalization Methods',
                     fontsize=16, weight='bold', y=1.02)

        colors = sns.color_palette("husl", 7)

        for idx, (metric_name, norm_dict) in enumerate(metric_groups.items()):
            ax = axes[idx]

            labels = []
            values = []
            bar_colors = []

            for i, (label, col) in enumerate(norm_dict.items()):
                if col in df_total.columns:
                    labels.append(label)
                    values.append(df_total[col].values[0])
                    bar_colors.append(colors[i])

            bars = ax.barh(labels, values, color=bar_colors, edgecolor='black', linewidth=0.5)

            for i, (bar, val) in enumerate(zip(bars, values)):
                if val >= 1000:
                    label_text = f'{val:,.0f}'
                elif val >= 10:
                    label_text = f'{val:.1f}'
                else:
                    label_text = f'{val:.2f}'

                ax.text(val, bar.get_y() + bar.get_height() / 2,
                        f'  {label_text}',
                        va='center', ha='left', fontsize=9, weight='bold')

            ax.set_xlabel('Value', fontsize=11, weight='bold')
            ax.set_title(metric_name, fontsize=12, weight='bold', pad=10)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))

        plt.tight_layout()
        save_path = os.path.join(results_fatigue, 'torque_method1_separate_subplots.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Saved Method 1 → {save_path}")

    def plot_torque_method_2_normalized_comparison(df_results, results_fatigue):
        """
        Normalizes each metric to 0-100% scale for easy comparison.
        Shows relative differences between normalization methods.

        Best for: Understanding which normalization method gives highest/lowest values
        """

        metric_groups = {
            "Total Torque": [
                "Total Extension Torque (Nm)",
                "Normalized Total Torque (Nm/kg)"
            ],
            "Torque-Time": [
                "Total Extension Torque-Time (Nm.s)",
                "Normalized Total Torque-Time (Nm.s/kg)"
            ],
            "Torque-Time Integral": [
                "Total Extension Torque-Time Integral (Nm.s)",
                "Normalized Total Torque-Time Integral (Nm.s/kg)"
            ]
        }

        df_total = df_results[df_results["Set"] == "Total"].copy()

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('QIF Total Torque - Normalized Comparison (% of Maximum)',
                     fontsize=16, weight='bold', y=1.02)

        for idx, (metric_name, cols) in enumerate(metric_groups.items()):
            ax = axes[idx]

            existing_cols = [c for c in cols if c in df_total.columns]
            values = df_total[existing_cols].values[0]
            max_val = values.max()
            normalized_values = (values / max_val) * 100

            labels = ["Absolute", "Body Weight"][:len(existing_cols)]

            colors = sns.color_palette("viridis", len(labels))
            bars = ax.barh(labels, normalized_values, color=colors,
                           edgecolor='black', linewidth=0.5)

            for bar, val in zip(bars, normalized_values):
                ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
                        f'{val:.1f}%',
                        va='center', ha='left', fontsize=9, weight='bold')

            ax.set_xlabel('Percentage of Maximum (%)', fontsize=11, weight='bold')
            ax.set_title(metric_name, fontsize=12, weight='bold', pad=10)
            ax.set_xlim(0, 110)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

        plt.tight_layout()
        save_path = os.path.join(results_fatigue, 'torque_method2_normalized_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Saved Method 2 → {save_path}")


    def plot_torque_method_3_heatmap(df_results, results_fatigue):
        """
        Creates a heatmap showing torque-time metrics across sets.

        Hardened against:
          - object dtypes (strings/None/mixed)
          - pandas dtype contamination from 'Total' row
          - inf/-inf
          - zero-variance normalization columns
          - seaborn/matplotlib refusing non-float inputs

        Best for: Seeing patterns and trends across sets
        """

        key_metrics = [
            "Total Extension Torque-Time (Nm.s)",
            "Normalized Total Torque-Time (Nm.s/kg)",
        ]

        # --- Only real sets (exclude Total row) ---
        df_sets = df_results[df_results["Set"] != "Total"].copy()

        # --- Enforce Set numeric (prevents weird index issues) ---
        df_sets["Set"] = pd.to_numeric(df_sets["Set"], errors="coerce")
        df_sets = df_sets.dropna(subset=["Set"])
        df_sets["Set"] = df_sets["Set"].astype(int)

        # --- Extract heatmap table (sets x metrics) ---
        # Keep only metrics that actually exist (robust if a column is missing)
        present_metrics = [m for m in key_metrics if m in df_sets.columns]
        if not present_metrics:
            print("⚠️ Heatmap skipped: none of the requested key_metrics exist in df_results.")
            return

        df_heatmap = df_sets[["Set"] + present_metrics].set_index("Set")

        # --- Coerce to numeric + clean infinities ---
        df_heatmap = df_heatmap.apply(pd.to_numeric, errors="coerce")
        df_heatmap = df_heatmap.replace([np.inf, -np.inf], np.nan)

        # If everything is NaN, bail early
        if df_heatmap.isna().all().all():
            print("⚠️ Heatmap skipped: all values are NaN after numeric coercion.")
            return

        # Fill NaNs so matplotlib/seaborn always get finite floats
        df_heatmap = df_heatmap.fillna(0.0)

        # --- Normalize 0–1 per metric (column-wise), safe for zero variance ---
        col_min = df_heatmap.min()
        col_max = df_heatmap.max()
        denom = (col_max - col_min).replace(0, np.nan)

        df_normalized = (df_heatmap - col_min) / denom
        df_normalized = df_normalized.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # --- Build labels aligned to present_metrics (in case 1 metric missing) ---
        label_map = {
            "Total Extension Torque-Time (Nm.s)": "Absolute\n(Nm.s)",
            "Normalized Total Torque-Time (Nm.s/kg)": "Body Weight\n(Nm.s/kg)",
        }
        short_labels = [label_map.get(m, m) for m in present_metrics]

        # --------------------------------------------------
        # FINAL HARDEN: bypass pandas objects and feed floats
        # --------------------------------------------------
        heatmap_data = df_normalized.T.to_numpy(dtype=float)  # (metrics x sets)
        heatmap_annot = df_heatmap.T.to_numpy(dtype=float)    # (metrics x sets)

        fig, ax = plt.subplots(figsize=(14, 6))

        sns.heatmap(
            heatmap_data,
            annot=heatmap_annot,
            fmt=".1f",
            cmap="YlOrRd",
            cbar_kws={"label": "Normalized Intensity"},
            linewidths=0.5,
            linecolor="gray",
            ax=ax,
            xticklabels=df_heatmap.index.tolist(),  # Set numbers
            yticklabels=short_labels,               # Metric labels
        )

        ax.set_title(
            "QIF Torque-Time Across Sets - All Normalization Methods",
            fontsize=14,
            weight="bold",
            pad=15,
        )
        ax.set_xlabel("Set Number", fontsize=12, weight="bold")
        ax.set_ylabel("Normalization Method", fontsize=12, weight="bold")

        plt.tight_layout()
        save_path = os.path.join(results_fatigue, "torque_method3_heatmap.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"✅ Saved Method 3 → {save_path}")


    def plot_torque_method_4_faceted_sets(df_results, results_fatigue):
        """
        Shows progression across all 5 sets for each normalization method.

        Best for: Tracking fatigue progression across sets
        """

        metrics = {
            "Absolute": "Total Extension Torque-Time (Nm.s)",
            "Body Weight": "Normalized Total Torque-Time (Nm.s/kg)"
        }

        df_sets = df_results[df_results["Set"] != "Total"].copy()
        df_sets["Set"] = df_sets["Set"].astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(16, 10))
        axes = axes.flatten()

        fig.suptitle('QIF Torque-Time Progression Across Sets',
                     fontsize=16, weight='bold', y=0.995)

        colors = sns.color_palette("Set2", 5)

        for idx, (label, col) in enumerate(metrics.items()):
            ax = axes[idx]

            if col in df_sets.columns:
                values = df_sets[col].values
                sets = df_sets["Set"].values

                bars = ax.bar(sets, values, color=colors, edgecolor='black',
                              linewidth=1, width=0.7)

                for bar, val in zip(bars, values):
                    height = bar.get_height()
                    if val >= 1000:
                        label_text = f'{val:,.0f}'
                    elif val >= 10:
                        label_text = f'{val:.1f}'
                    else:
                        label_text = f'{val:.2f}'

                    ax.text(bar.get_x() + bar.get_width() / 2, height,
                            label_text, ha='center', va='bottom',
                            fontsize=8, weight='bold')

                ax.set_title(label, fontsize=11, weight='bold', pad=8)
                ax.set_xlabel('Set', fontsize=10)
                ax.set_ylabel('Value', fontsize=10)
                ax.set_xticks(sets)
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.set_axisbelow(True)

                if values.max() > 10000:
                    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

        plt.tight_layout()
        save_path = os.path.join(results_fatigue, 'torque_method4_faceted_sets.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Saved Method 4 → {save_path}")


    def plot_all_torque_visualizations(df_results, results_fatigue):
        """
        Convenience function to generate all 5 visualization methods at once.

        Args:
            df_results: DataFrame with QIF torque results
            results_fatigue: Path to save output files
        """
        print("\n" + "=" * 70)
        print("GENERATING QIF TORQUE VISUALIZATIONS")
        print("=" * 70 + "\n")

        plot_torque_method_1_separate_subplots(df_results, results_fatigue)
        plot_torque_method_2_normalized_comparison(df_results, results_fatigue)
        plot_torque_method_3_heatmap(df_results, results_fatigue)
        plot_torque_method_4_faceted_sets(df_results, results_fatigue)

        print("\n" + "=" * 70)
        print("✅ ALL VISUALIZATIONS COMPLETED!")
        print(f"📁 Saved to: {results_fatigue}/")
        print("=" * 70)

    # ============================================================================
    # RUN ALL VISUALIZATIONS
    # ============================================================================

    # Example 1: Generate all visualizations
    plot_all_torque_visualizations(df_results, results_fatigue)


    ## Extension work & power summary across sets

    # Work (ft-lbs) = Torque(ft-lbs) * Angle(deg) * 0.0175(rad/deg)
    # Work (J) = Work (ft-lbs) * 1.3558179 J
    # Power (J/s) = dW/dt (J/s)

    # Initialize a list to hold the cumulative work for each set
    cumulative_work_sum_repetition = []
    total_work_all_sets = 0  # Variable to hold total work for all sets

    print(f"Cumulative Work using Summation for 'Work Labchart channel' divided by the ROM (60 degrees):")

    # Loop through each DataFrame in df_sets
    for i, df_set in enumerate(df_sets, start=1):
        # Create a mask for extension phases (where Torque direction < 4.96)
        extension_mask = df_set['Torque direction'] < 4.96

        # Identify the start and end indices of extension periods
        extension_starts = df_set.index[(extension_mask) & (df_set['Torque direction'].shift(1) >= 4.96)].tolist()
        extension_ends = df_set.index[~extension_mask & (df_set['Torque direction'].shift(1) < 4.96)].tolist()

        # If the first extension starts at the beginning, add it to the starts
        if extension_mask.iloc[0]:  # Check if the first value is an extension
            extension_starts.insert(0, df_set.index[0])  # Include the start of the first extension

        # Initialize variables to hold the total work and average work for the current set
        total_work_sum = 0
        average_work_list = []  # List to hold work for each valid extension period
        total_power_sum = 0
        average_power_list = [] # List to hold work for each valid extension period

        # Loop through the identified starts and ends to sum 'Work (J)' for each extension period
        for start in extension_starts:
            for end in extension_ends:
                if end > start:
                    # Calculate the duration of the extension period using the 'time_s' column
                    duration = df_set['time_s'].iloc[end] - df_set['time_s'].iloc[start]

                    # Filter out durations less than 0.5 seconds
                    if duration >= 0.5:
                        # Sum the work values for the current extension period and divide by the total ROM angle, multiplied by J conversion
                        work_sum = df_set['Work per repetition (J)'].iloc[start:end].sum() / 60 * 1.3558179
                        total_work_sum += work_sum
                        average_work_list.append(work_sum)  # Store the work for this extension
                        rep_power = work_sum / duration
                        total_power_sum += rep_power
                        average_power_list.append(rep_power)  # Store the work for this extension

                    break  # Move to the next start after finding the corresponding end

        # Calculate the average work for the set
        average_work_set = np.mean(average_work_list) if average_work_list else 0

        # Calculate the average power for the set
        average_power_set = np.mean(average_power_list) if average_power_list else 0

        # Check for missing contractions
        total_extensions = len(average_work_list)
        if total_extensions < 100 and total_extensions > 96:
            missing_contractions = 100 - total_extensions
            total_work_sum += missing_contractions * average_work_set  # Add missing contractions at average work

        # Append the total work for the set to the cumulative list
        cumulative_work_sum_repetition.append(total_work_sum)

        # Add to the total work for all sets
        total_work_all_sets += total_work_sum

        # Convert total work from joules to kilocalories
        total_work_kcal = total_work_sum / 4184  # Convert to kcal

        # Print the cumulative work for the current set
        print(f"Set {i}: {total_work_sum:.2f} J ({total_work_kcal:.2f} kcal)")

    # Print the total work for all sets
    total_work_all_sets_kcal = total_work_all_sets / 4184  # Convert to kcal for total
    print(f"Total Work for All Sets: {total_work_all_sets:.2f} J ({total_work_all_sets_kcal:.2f} kcal)")

    # Initialize a list to hold the cumulative work for each set
    cumulative_work_sum_repetition = []
    total_work_all_sets = 0  # Variable to hold total work for all sets

    print(f"Cumulative Work using Summation for 'Work Labchart channel' divided by the ROM (60 degrees):")

    # Loop through each DataFrame in df_sets
    for i, df_set in enumerate(df_sets, start=1):
        # Create a mask for extension phases (where Torque direction < 4.96)
        extension_mask = df_set['Torque direction'] < 4.96

        # Identify the start and end indices of extension periods
        extension_starts = df_set.index[(extension_mask) & (df_set['Torque direction'].shift(1) >= 4.96)].tolist()
        extension_ends = df_set.index[~extension_mask & (df_set['Torque direction'].shift(1) < 4.96)].tolist()

        # If the first extension starts at the beginning, add it to the starts
        if extension_mask.iloc[0]:  # Check if the first value is an extension
            extension_starts.insert(0, df_set.index[0])  # Include the start of the first extension

        # Initialize variables to hold the total work and average work for the current set
        total_work_sum = 0
        average_work_list = []  # List to hold work for each valid extension period
        total_power_sum = 0
        average_power_list = [] # List to hold work for each valid extension period


        # Loop through the identified starts and ends to sum 'Work (J)' for each extension period
        for start in extension_starts:
            for end in extension_ends:
                if end > start:
                    # Calculate the duration of the extension period using the 'time_s' column
                    duration = df_set['time_s'].iloc[end] - df_set['time_s'].iloc[start]

                    # Filter out durations less than 0.5 seconds
                    if duration >= 0.5:
                        # Sum the work values for the current extension period and divide by the total ROM angle, multiplied by J conversion
                        work_sum = df_set['Work per repetition (J)'].iloc[start:end].sum() / 60 * 1.3558179
                        total_work_sum += work_sum
                        average_work_list.append(work_sum)  # Store the work for this extension
                        rep_power = work_sum / duration
                        total_power_sum += rep_power
                        average_power_list.append(rep_power)  # Store the work for this extension

                    break  # Move to the next start after finding the corresponding end

        # Calculate the average work for the set
        average_work_set = np.mean(average_work_list) if average_work_list else 0

        # Calculate the average power for the set
        average_power_set = np.mean(average_power_list) if average_power_list else 0

        # Check for missing contractions
        total_extensions = len(average_work_list)
        if total_extensions < 100 and total_extensions > 96:
            missing_contractions = 100 - total_extensions
            total_work_sum += missing_contractions * average_work_set  # Add missing contractions at average work

        normal_total_work_sum = total_work_sum / weight_kg

        # Append the total work for the set to the cumulative list
        cumulative_work_sum_repetition.append(total_work_sum)

        # Add to the total work for all sets
        total_work_all_sets += total_work_sum

        normal_total_work_all_sets = total_work_all_sets / weight_kg

        # Convert total work from joules to kilocalories
        total_work_kcal = total_work_sum / 4184  # Convert to kcal

        # Print the cumulative work for the current set
        print(f"Set {i}: {total_work_sum:.2f} J ({total_work_kcal:.2f} kcal)")

    # Print the total work for all sets
    total_work_all_sets_kcal = total_work_all_sets / 4184  # Convert to kcal for total
    print(f"Total Work for All Sets: {total_work_all_sets:.2f} J ({total_work_all_sets_kcal:.2f} kcal)")

    # Prepare data for the table
    work_results = []
    for i, work in enumerate(cumulative_work_sum_repetition, start=1):
        percentage_contribution = (work / total_work_all_sets) * 100 if total_work_all_sets > 0 else 0
        work_results.append({
            'Set': i,
            'Total Work (J)': round(work, 2),
            'Total Work (kcal)': round(work / 4184, 2),
            '% Total Work': round(percentage_contribution, 2),
            'Normalized Total Work (J/kg)': round(work / weight_kg, 2)
        })

    # Add total work summary
    work_results.append({
        'Set': 'Total',
        'Total Work (J)': round(total_work_all_sets, 2),
        'Total Work (kcal)': round(total_work_all_sets_kcal, 2),
        '% Total Work': 100.00,  # Total work contributes 100%
        'Normalized Total Work (J/kg)': round(normal_total_work_all_sets, 2),
    })

    # Create a DataFrame from the work results
    df_work_results = pd.DataFrame(work_results)

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_fatigue, "QIF_total_work_results.csv")
    df_work_results.to_csv(csv_path, index=False)

    df_work_results


    # Create a figure for the table
    fig, ax = plt.subplots(figsize=(12, 6))  # Increase the size of the figure
    ax.axis('tight')
    ax.axis('off')

    # Create a table
    table = ax.table(cellText=df_work_results.values, colLabels=df_work_results.columns, cellLoc='center', loc='center')

    # Set the background color for the header
    for (i, j), cell in table.get_celld().items():
        if i == 0:  # Header row
            cell.set_facecolor('greenyellow')
            cell.set_text_props(weight='bold')  # Increase header font size
            cell.set_fontsize(25)  # Increase data font size
            cell.set_height(0.2)  # Set row height for better readability
        else:  # Data rows
            cell.set_facecolor('mintcream')
            cell.set_fontsize(25)  # Increase data font size
            cell.set_height(0.1)  # Set row height for better readability

    # Adjust column widths
    for j in range(len(df_work_results.columns)):
        table.auto_set_column_width(j)  # Automatically adjust column width
        table.scale(1.2, 1.2)  # Scale the table for better visibility

    # Save the figure as an image
    #plt.savefig(f"{results_fatigue}/total_work_table.png")

    # Show the table figure
    #plt.show()


    # ## Visualise torque and work across sets

    # Calculate total torque across all sets
    total_torque_all_sets = sum(total_extension_torque_per_set)

    # Calculate percentage contributions for labeling
    percentage_contributions_torque = [(torque / total_torque_all_sets) * 100 for torque in total_extension_torque_per_set]

    # Plot accumulated torque
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(1, len(total_extension_torque_per_set) + 1), total_extension_torque_per_set, color='cornflowerblue', alpha=0.7)

    # Add percentage labels above each bar
    for bar, percentage in zip(bars, percentage_contributions_torque):
        yval = bar.get_height()  # Get the height of the bar
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{percentage:.2f}%', ha='center', va='bottom')  # Add text label

    plt.title('Accumulated Extension Torque Across Sets')
    plt.xlabel('QIF Set')
    plt.ylabel('Total Torque (Nm)')
    plt.xticks(range(1, len(total_extension_torque_per_set) + 1))
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(f"{results_fatigue}/total_torque_barchart.png")
    plt.show()

    # Calculate percentage contributions for labeling
    percentage_contributions = [(work / total_work_all_sets) * 100 for work in cumulative_work_sum_repetition]

    # Plot accumulated work
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(1, len(cumulative_work_sum_repetition) + 1), cumulative_work_sum_repetition, color='yellowgreen', alpha=0.7)

    # Add percentage labels above each bar
    for bar, percentage in zip(bars, percentage_contributions):
        yval = bar.get_height()  # Get the height of the bar
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{percentage:.2f}%', ha='center', va='bottom')  # Add text label

    plt.title('Accumulated Work Across Sets')
    plt.xlabel('QIF Set')
    plt.ylabel('Total Work (J)')
    plt.xticks(range(1, len(cumulative_work_sum_repetition) + 1))
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(f"{results_fatigue}/total_work_barchart.png")
    plt.show()

    # Initialize lists to hold the average peak torques, their corresponding indices, SD, and CV
    average_peak_torques = []
    set_indices = []
    sd_peak_torques = []
    cv_peak_torques = []

    # Loop through each DataFrame in df_sets
    for i, df_set in enumerate(df_sets, start=1):
        # Create a mask for extension phases (where Torque direction < 4.96)
        extension_mask = df_set['Torque direction'] < 4.96

        # Identify the start and end indices of extension periods
        extension_starts = df_set.index[(extension_mask) & (df_set['Torque direction'].shift(1) >= 4.96)].tolist()
        extension_ends = df_set.index[~extension_mask & (df_set['Torque direction'].shift(1) < 4.96)].tolist()

        # If the first extension starts at the beginning, add it to the starts
        if extension_mask.iloc[0]:  # Check if the first value is an extension
            extension_starts.insert(0, df_set.index[0])  # Include the start of the first extension

        # Initialize lists to hold the durations and peak torques of each extension period
        peak_torques = []

        # Loop through the identified starts and ends to calculate durations and peak torques
        for start in extension_starts:
            for end in extension_ends:
                if end > start:
                    duration = df_set['time_s'].iloc[end] - df_set['time_s'].iloc[start]

                    # Filter out durations less than 0.5 seconds
                    if duration >= 0.5:
                        # Find the peak torque during this extension period
                        peak_torque_value = df_set['Torque (Nm)'].iloc[start:end].max()
                        peak_torques.append(peak_torque_value)

        # Calculate the average peak torque for the current set and append to the list
        average_peak_torque = np.mean(peak_torques) if peak_torques else 0
        average_peak_torques.append(average_peak_torque)
        set_indices.append(i)  # Store the index of the current DataFrame

        # Calculate SD and CV for peak torques
        if peak_torques:
            sd = np.std(peak_torques)
            cv = (sd / average_peak_torque) * 100 if average_peak_torque != 0 else 0
            sd_peak_torques.append(sd)
            cv_peak_torques.append(cv)
        else:
            sd_peak_torques.append(0)
            cv_peak_torques.append(0)

    # Create a results DataFrame
    df_results = pd.DataFrame({
        'Set': set_indices,
        'Average Peak Torque (Nm)': average_peak_torques,
        'Target Torque (Nm)': target_torque,
        'Torque Difference (Nm)': [avg - tgt for avg, tgt in zip(average_peak_torques, target_torque)],
        'Torque Difference (%)': [(avg - tgt) / tgt * 100 if tgt != 0 else 0 for avg, tgt in zip(average_peak_torques, target_torque)],
        'SD of Peak Torques (Nm)': sd_peak_torques,
        'CV of Peak Torques (%)': cv_peak_torques
    })


    csv_path = os.path.join(results_fatigue, "QIF_target_torque_results.csv")
    df_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_results)

    # Create a figure
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot average peak torques
    bars1 = ax1.bar(range(1, len(average_peak_torques) + 1), average_peak_torques, color='cornflowerblue', alpha=0.7, label='Average Peak Torque')
    ax1.set_xlabel('QIF Set')
    ax1.set_ylabel('Average Peak Torque (Nm)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_ylim(0, peak_torque)

    # Add percentage labels above each bar for average peak torque
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        percentage = (height / peak_torque) * 100
        ax1.text(bar.get_x() + bar.get_width() / 2, height, f'{percentage:.1f}%', ha='center', va='bottom', color='black')

    # Create a second y-axis for target torques
    ax2 = ax1.twinx()
    bars2 = ax2.bar(range(1, len(target_torque) + 1), target_torque, color='r', alpha=0.5, label='Target Torque', width=0.4)
    ax2.set_ylabel('Target Torque (Nm)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.set_ylim(0, peak_torque)

    # Add target torque labels inside each bar
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, height / 2, f'{target_torque[i]:.1f} Nm', ha='center', va='center', color='black')

    # Add titles and legends
    plt.title('Average Peak Torque (% Target) Across Sets')
    ax1.set_xticks(range(1, len(average_peak_torques) + 1))
    ax1.set_xticklabels(range(1, len(average_peak_torques) + 1))
    ax1.grid(axis='y')

    # Add legends
    ax1.legend(loc='upper left', bbox_to_anchor=(0, 1))
    ax2.legend(loc='upper left', bbox_to_anchor=(0, 0.94))

    # Show the plot
    plt.tight_layout()
    plt.savefig(f"{results_fatigue}/target_torque_barchart.png")
    plt.show()


    # At the end:
    print(f"\n✅ Torque analysis complete. Results saved to: {results_paths['results_fatigue']}")
    return  # optional if you want to return summary DataFrames


# -------------------------------------------------------------------
# Main guard — prevents auto-execution on import
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("⚙️ This module is designed to be imported, not run directly.")
