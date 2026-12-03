# -----------------------------------------------------------------------------
#  MOSTLY_QIF_NMA.py
#  QIF NMA Analysis Module
# (Callable from Jupyter notebook without auto-executing on import)
#  Author: Filip & AI
# -----------------------------------------------------------------------------

# Cell 0
import pandas as pd
import numpy as np
import os
import platform
import glob
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import MinMaxScaler
import math
from matplotlib.patches import Rectangle

# -----------------------------------------------------------------------------
# CONFIGURATION CONSTANTS
# -----------------------------------------------------------------------------

# Baseline calculation
BASELINE_WINDOW_SIZE = 10  # Number of points to average for baseline (conservative)

# Onset detection
STIMULATOR_THRESHOLD_V = 4.0  # Voltage threshold for stimulator signal
ONSET_2ND_DERIV_WINDOW = 5  # Smoothing window for 2nd derivative onset detection
ONSET_2ND_DERIV_THRESHOLD_FACTOR = 10.0  # Sensitivity for 2nd derivative onset

# Safety thresholds
MIN_TIME_INTERVAL_S = 0.001  # Minimum time interval to avoid divide-by-zero (1 ms)



# -----------------------------------------------------------------------------
# MAIN EXECUTION FUNCTION
# -----------------------------------------------------------------------------

def run_qif_nma_analysis(
    # NMA data (3 separate dataframes + comments)
    df_1=None, df_2=None, df_3=None,
    NMA_1_comments=None, NMA_2_comments=None, NMA_3_comments=None,
    
    # QIF data
    df_qif=None, df_qif_comments=None,
    
    # Metadata
    completed_sets=None, 
    
    # Results paths from MOSTLY_QIF_LOADER.py
    results_paths=None
):
    """
    Execute the complete QIF NMA analysis pipeline.
    
    Parameters:
    -----------
    df_1, df_2, df_3 : DataFrame
        Isolated NMA data for each of the 3 baseline measurements
    NMA_1_comments, NMA_2_comments, NMA_3_comments : DataFrame
        Timestamp comments for each NMA measurement
    df_qif : DataFrame
        Main QIF data
    df_qif_comments : DataFrame
        QIF timestamp comments
    df_FT, df_FT_2, df_FT_3 : DataFrame
        Isolated fiber type (FT) data for PRE/FULL/POST stages
    df_FT_comments, df_FT_comments_2, df_FT_comments_3 : DataFrame
        Timestamp comments for each FT measurement
    dexa_processed : DataFrame
        Anthropometric and body composition metadata
        (for potential normalization: MVIC/MVDC relative to LBM)
    results_paths : dict
        Dictionary containing output paths for different analysis types.
        Expected keys: "results_ut", "results_mvic", "results_st", etc.
        Created by MOSTLY_QIF_LOADER.load_qif_study2_data()
    
    Returns:
    --------
    None (saves results to disk via results_paths)
    
    Notes:
    ------
    - All results are saved to directories specified in results_paths
    - Generates plots and CSV files for MVIC, UT, and QIF set analyses
    - Performs statistical comparisons across experimental stages
    
    Execute the complete QIF NMA analysis pipeline.
    
    This function runs all analysis steps including:
    - MVIC torque analysis
    - Unpotentiated twitch analysis
    - QIF set analysis
    - Statistical comparisons
    - Visualization generation
    
    Returns:
    --------
    None (saves results to disk)
    """
    
    # --- Define all relevant results paths locally ---
    results_fatigue   = results_paths["results_fatigue"]
    results_ut        = results_paths["results_ut"]
    results_mvic      = results_paths["results_mvic"]
    results_st        = results_paths["results_st"]
    results_mvdc      = results_paths["results_mvdc"]
    results_itt       = results_paths["results_itt"]
    results_ut_qtp    = results_paths["results_ut_qtp"]
    results_delay     = results_paths["results_delay"]

    # --- Optional safety check (auto-create if missing) ---
    for path in [
        results_fatigue,
        results_ut,
        results_mvic,
        results_st,
        results_mvdc,
        results_itt,
        results_ut_qtp,
        results_delay
    ]:
        os.makedirs(path, exist_ok=True)


    # ------------------------------------------------------------------------------
    # MVIC selection - baseline NMAs
    # ------------------------------------------------------------------------------

    # Initialize a list to hold time ranges for each DataFrame
    MVIC_time_ranges = {
        'df_1': [],
        'df_2': [],
        'df_3': []
    }

    # Define the existing sets based on the comments in each comments DataFrame
    comment_sets = {
        'df_1': ['NMA_1_MVIC_start', 'NMA_1_MVIC_end'],
        'df_2': ['NMA_2_MVIC_start', 'NMA_2_MVIC_end'],
        'df_3': ['NMA_3_MVIC_start', 'NMA_3_MVIC_end']
    }

    # Extract start and end times for each DataFrame
    for df_key, comments in comment_sets.items():
        for i in range(0, len(comments), 2):  # Process pairs of start and end comments
            start_col = comments[i]
            end_col = comments[i + 1]
            
            # Get the corresponding comments DataFrame
            if df_key == 'df_1':
                comments_df = NMA_1_comments
            elif df_key == 'df_2':
                comments_df = NMA_2_comments
            else:
                comments_df = NMA_3_comments


            # --- SAFETY CHECK: Skip if comments_df is None or empty ---
            if comments_df is None or comments_df.empty:
                print(f"⚠️ Skipping {df_key} — no comments data found.")
                continue
            
            # Get the start and end times
            start_time_row = comments_df.loc[comments_df['comments'] == start_col, 'time_s']
            end_time_row = comments_df.loc[comments_df['comments'] == end_col, 'time_s']
            
            # Check if the start and end times exist
            if not start_time_row.empty and not end_time_row.empty:
                start_time = start_time_row.values[0]
                end_time = end_time_row.values[0]
                MVIC_time_ranges[df_key].append((start_time, end_time))  # Store the time range as a tuple
            else:
                print(f"Warning: Missing time data for {start_col} or {end_col} in {df_key}.")

    # Now UT_time_ranges contains the start and end times for each DataFrame
    print("Time Ranges (seconds):", MVIC_time_ranges)


    # --- Safe copy for NMA DataFrames ---
    df_1_mvic = df_1.copy() if df_1 is not None else None
    df_2_mvic = df_2.copy() if df_2 is not None else None
    df_3_mvic = df_3.copy() if df_3 is not None else None

    # Filter the DataFrames based on the defined time ranges
    for df_key in MVIC_time_ranges.keys():
        for start_time, end_time in MVIC_time_ranges[df_key]:
            if df_key == 'df_1':
                df_1_mvic = df_1_mvic[(df_1_mvic['time_s'] >= start_time) & (df_1_mvic['time_s'] <= end_time)]
            elif df_key == 'df_2':
                df_2_mvic = df_2_mvic[(df_2_mvic['time_s'] >= start_time) & (df_2_mvic['time_s'] <= end_time)]
            elif df_key == 'df_3':
                df_3_mvic = df_3_mvic[(df_3_mvic['time_s'] >= start_time) & (df_3_mvic['time_s'] <= end_time)]

    # ------------------------------------------------------------------------------
    # Peak Torque - baseline NMAs (noise correction from 1st data point)
    # ------------------------------------------------------------------------------


    # Cell 13
    df_mvcs = [df_1_mvic, df_2_mvic, df_3_mvic]
    df_keys = ['df_1_mvic', 'df_2_mvic', 'df_3_mvic']

    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for i, (df_mvc, df_key) in enumerate(zip(df_mvcs, df_keys), start=1):  # start=1 for integer indexing

        # Skip if DataFrame is None
        if df_mvc is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue
        
        # Skip if DataFrame is empty
        if df_mvc.empty:
            print(f"⚠️ Skipping {df_key} — DataFrame is empty after filtering.")
            continue
        
        plt.figure(figsize=(10, 6))

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = df_mvc['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {df_key}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        df_mvc['Torque (Nm)'] = df_mvc['Torque (Nm)'] - baseline_torque

        plt.plot(df_mvc['time_s'], df_mvc['Torque (Nm)'], marker=',', linestyle='-', color='blue')
        
        
        # Shade the baseline window region (FIRST N points for UT)
        baseline_start_time = df_mvc['time_s'].iloc[0]
        baseline_end_time = df_mvc['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        plt.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)
        

        # Calculate maximum and minimum values
        max_value = df_mvc['Torque (Nm)'].max()  # Calculate maximum value
        min_value = df_mvc['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Calculate 10%, 20%, 80%, and 90% of delta peak
        ten_percent = 0.1 * delta_peak
        twenty_percent = 0.2 * delta_peak
        eighty_percent = 0.8 * delta_peak
        ninety_percent = 0.9 * delta_peak

        # Draw horizontal lines for min, max, 10%, 20%, 80%, and 90%
        plt.axhline(y=0, color='r', linestyle='--', label=f'Baseline: {baseline_torque:.2f} Nm')
        plt.axhline(y=max_value, color='g', linestyle='--', label=f'Max: {max_value:.2f} Nm')
        plt.axhline(y=min_value, color='purple', linestyle='--', label=f'Min: {min_value:.2f} Nm')
        plt.axhline(y=ten_percent, color='orange', linestyle='--', label=f'10% Delta Peak: {ten_percent:.2f} Nm')
        plt.axhline(y=twenty_percent, color='peachpuff', linestyle='--', label=f'20% Delta Peak: {twenty_percent:.2f} Nm')
        plt.axhline(y=eighty_percent, color='purple', linestyle='--', label=f'80% Delta Peak: {eighty_percent:.2f} Nm')
        plt.axhline(y=ninety_percent, color='indigo', linestyle='--', label=f'90% Delta Peak: {ninety_percent:.2f} Nm')

        # Reset index for the filtered DataFrame
        df_mvc.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = df_mvc['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(df_mvc):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = df_mvc['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Identify the increasing portion of the torque data
        increasing_df = df_mvc[df_mvc['Torque (Nm)'].diff() > 0]

        # Check if increasing_df is empty
        if increasing_df.empty:
            print(f"Warning: No increasing portion found in {df_key}. Skipping this DataFrame.")
            continue

        # Find the time taken to reach 10%, 20%, 80%, and 90% of delta peak in the increasing portion
        time_10 = increasing_df[increasing_df['Torque (Nm)'] >= ten_percent]['time_s'].iloc[0]  # Time in seconds
        time_20 = increasing_df[increasing_df['Torque (Nm)'] >= twenty_percent]['time_s'].iloc[0]  # Time in seconds
        time_80 = increasing_df[increasing_df['Torque (Nm)'] >= eighty_percent]['time_s'].iloc[0]  # Time in seconds
        time_90 = increasing_df[increasing_df['Torque (Nm)'] >= ninety_percent]['time_s'].iloc[0]  # Time in seconds

        # Calculate the time taken and the amplitude between ten_percent and ninety_percent
        time_taken_10_90 = time_90 - time_10
        amplitude_10_90 = ninety_percent - ten_percent

        # Calculate the rate of increase (slope) between ten_percent and ninety_percent
        rate_of_increase_10_90 = amplitude_10_90 / time_taken_10_90 if time_taken_10_90 > 0 else 0  # Nm/s

        # Calculate the time taken and the amplitude between twenty_percent and eighty_percent
        time_taken_20_80 = time_80 - time_20
        amplitude_20_80 = eighty_percent - twenty_percent

        # Calculate the rate of increase (slope) between twenty_percent and eighty_percent
        rate_of_increase_20_80 = amplitude_20_80 / time_taken_20_80 if time_taken_20_80 > 0 else 0  # Nm/s

        # Mark the 10%, 20%, 80%, and 90% points
        plt.scatter([time_10], [ten_percent], color='orange', s=100, label=f'10% Delta {time_10:.2f} s', zorder=5)
        plt.scatter([time_20], [twenty_percent], color='peachpuff', s=100, label=f'20% Delta {time_20:.2f} s', zorder=5)
        plt.scatter([time_80], [eighty_percent], color='purple', s=100, label=f'80% Delta {time_80:.2f} s', zorder=5)
        plt.scatter([time_90], [ninety_percent], color='indigo', s=100, label=f'90% Delta {time_90:.2f} s', zorder=5)
        plt.scatter([time_max], [max_value], color='green', s=100, label=f'Peak Torque {time_max:.2f} s', zorder=5)

        # Display delta peak and rate of increase in a bounding box
        plt.text(1.02, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\nRate of Increase (10%-90%): {rate_of_increase_10_90:.2f} Nm/s\nRate of Increase (20%-80%): {rate_of_increase_20_80:.2f} Nm/s\n10%-to-90% = {time_taken_10_90:.2f} s\n20%-to-80% = {time_taken_20_80:.2f} s', 
                 bbox=dict(facecolor='white', edgecolor='black'), 
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

        # Labels and legend
        plt.title(f'MVIC Torque Analysis - NMA Set {i}')
        plt.xlabel('Time (s)')
        plt.ylabel('Torque (Nm)')
        plt.legend(loc='upper left', bbox_to_anchor=(1, 0.8), edgecolor='black')
        plt.grid(True)

        # Save the figure with a unique name
        plt.savefig(f"{results_mvic}/MVIC_Torque_Analysis_NMA_{i}.png")

        # Show the plot
        plt.show()

        # Append results to the results list
        results_list.append({
            'MVIC Set': i,
            'Baseline Torque (Nm)': baseline_torque,
            'Max Torque (Nm)': max_value,
            'Min Torque (Nm)': min_value,
            'Delta Peak (Nm)': delta_peak,
            'Rate of Increase (10%-90%) (Nm/s)': rate_of_increase_10_90,
            'Rate of Increase (20%-80%) (Nm/s)': rate_of_increase_20_80,
            'Time Taken (10%-90%) (s)': time_taken_10_90,
            'Time Taken (20%-80%) (s)': time_taken_20_80,
        })

    # Create a DataFrame from the results list
    df_MVIC_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvic, "MVIC_results.csv")
    df_MVIC_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_MVIC_results)


    # ------------------------------------------------------------------------------
    # Torque variability and complexity - baseline NMAs
    # ------------------------------------------------------------------------------


    # ------------------------------------------------------------------------------
    # **Updated complexity functions**
    # ------------------------------------------------------------------------------


    # Cell 16
    def approximate_entropy(time_series, m, r):
        """
        Calculate the Approximate Entropy (ApEn) of a time series.

        Approximate Entropy quantifies the amount of regularity and unpredictability 
        in fluctuations of a time series. A lower ApEn value indicates a more regular 
        and predictable signal, while a higher ApEn suggests more complexity and randomness.

        Parameters:
        ----------
        time_series : array-like
             time series data to be analyzed.
        m : int
            Length of sequences to be compared (embedding dimension).
        r : float
            Tolerance threshold (typically 0.1-0.25 x std of the time series).

        Returns:
        -------
        float
            The approximate entropy value (ApEn).
        """

        N = len(time_series)
        def _phi(m):
            """Helper function to calculate phi."""
            x = np.array([time_series[i:i + m] for i in range(N - m + 1)])
            C = np.array([np.sum(np.max(np.abs(x - x[i]), axis=1) <= r) for i in range(len(x))])
            return np.log(np.sum(C) / len(x))

        return _phi(m) - _phi(m + 1)

    def sample_entropy(time_series, m, r):
        """
        Calculate the Sample Entropy (SampEn) of a time series.

        Sample Entropy improves upon Approximate Entropy by excluding self-matches
        and providing a more consistent estimate of complexity, especially in short time series.

        A lower SampEn indicates a more regular signal, while a higher value suggests greater irregularity.

        Parameters:
        ----------
        time_series : array-like
             time series data to be analyzed.
        m : int
            Embedding dimension: length of sequences to compare.
        r : float
            Tolerance threshold (commonly 0.1-0.25 x standard deviation).

        Returns:
        -------
        float
            The sample entropy value (SampEn). Returns 'inf' if no matches are found.
        """

        N = len(time_series)

        def _phi(m):
            """Helper function to calculate phi."""
            x = np.array([time_series[i:i + m] for i in range(N - m + 1)])
            C = []

            for i in range(len(x)):
                # Exclude self-match
                count = np.sum(np.max(np.abs(x - x[i]), axis=1) <= r) - 1
                C.append(count)
            return np.sum(C) / (len(x) * (len(x) - 1))

        phi_m = _phi(m)
        phi_m1 = _phi(m + 1)

        if phi_m == 0:
            return float('inf') # Return infinity if phi_m is zero


        return -np.log(phi_m1 / phi_m)

    def detrended_fluctuation_analysis(time_series, scales):
        """
        Perform Detrended Fluctuation Analysis (DFA) to estimate long-range 
        correlations in non-stationary time series data.

        DFA evaluates the self-similarity of a signal by detrending local 
        segments at different scales and quantifying how fluctuations scale.
        The result is a scaling exponent (alpha), interpreted as follows:

            - alpha ~ 0.5: uncorrelated (white noise)
            - alpha > 0.5 and < 1: persistent (long-range correlations)
            - alpha ~ 1: 1/f noise
            - alpha > 1: non-stationary (e.g., Brownian motion)

        Parameters:
        ----------
        time_series : array-like
             time series signal to be analyzed.
        scales : list or array-like
            List of segment sizes (integers) to evaluate fluctuation at multiple scales.

        Returns:
        -------
        float
            The DFA scaling exponent alpha.
        """

        # Step 1: Integrate the time series
        n = len(time_series)
        y = np.cumsum(time_series - np.mean(time_series))

        # Step 2: Initialize lists to store the fluctuation values
        fluctuations = []

        # Step 3: Loop over segment sizes
        for s in scales:
            # Step 4: Detrend the signal in segments of size s
            n_segments = n // s
            rms = []

            for i in range(n_segments):
                segment = y[i * s:(i + 1) * s]
                x = np.arange(s)
                coeffs = np.polyfit(x, segment, 1)  # Linear fit
                trend = np.polyval(coeffs, x)
                detrended = segment - trend
                rms.append(np.sqrt(np.mean(detrended**2)))

            # Store the fluctuation
            fluctuations.append(np.mean(rms))

        # Step 5: Fit a line to the log-log plot of scales vs fluctuations
        log_scales = np.log(scales)
        log_fluctuations = np.log(fluctuations)
        alpha, _ = np.polyfit(log_scales, log_fluctuations, 1)

        return alpha

    def hk_exponent(data):
        """
        Estimate the Hurst exponent (H) of a time series using the 
        rescaled range (R/S) analysis - also known as the Hurst-Kolmogorov method.

        The Hurst exponent quantifies the tendency of a time series to regress to the mean 
        or persist in a direction. It is interpreted as follows:

            - H ~ 0.5: uncorrelated (random walk)
            - H > 0.5: persistent behavior (trends are likely to continue)
            - H < 0.5: anti-persistent behavior (mean-reverting, switching directions)

        Parameters:
        ----------
        data : array-like
             time series data to analyze.

        Returns:
        -------
        float
            Estimated Hurst exponent (H).
        """

        # Step 1: Rescale the data
        data = np.array(data)
        n = len(data)
        mean = np.mean(data)
        std_dev = np.std(data)
        rescaled_data = (data - mean) / std_dev

        # Step 2: Calculate the cumulative sum
        cumulative_sum = np.cumsum(rescaled_data)

        # Step 3: Calculate the range for different segment lengths
        scales = np.arange(2, n // 2)  # Segment lengths
        ranges = []

        for scale in scales:
            # Step 4: Segment the cumulative sum
            segments = [cumulative_sum[i:i + scale] for i in range(0, len(cumulative_sum), scale) if i + scale <= len(cumulative_sum)]
            segment_ranges = [np.max(seg) - np.min(seg) for seg in segments]
            ranges.append(np.mean(segment_ranges))

        # Step 5: Fit a line to the log-log plot of scales vs fluctuations
        log_scales = np.log(scales)
        log_ranges = np.log(ranges)

        # Fit a line to the log-log data
        coeffs = np.polyfit(log_scales, log_ranges, 1)
        H = coeffs[0]  # The slope is the Hurst exponent

        return H


    # Cell 17
    df_mvcs = [df_1_mvic, df_2_mvic, df_3_mvic]
    df_keys = ['df_1_mvic', 'df_2_mvic', 'df_3_mvic']

    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for i, (df_mvc, df_key) in enumerate(zip(df_mvcs, df_keys), start=1):  # start=1 for integer indexing

        # Skip if DataFrame is None
        if df_mvc is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue
    
        # Skip if DataFrame is empty
        if df_mvc.empty:
            print(f"⚠️ Skipping {df_key} — DataFrame is empty after filtering.")
            continue

        plt.figure(figsize=(10, 6))

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = df_mvc['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {df_key}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        df_mvc['Torque (Nm)'] = df_mvc['Torque (Nm)'] - baseline_torque

        plt.plot(df_mvc['time_s'], df_mvc['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Calculate maximum and minimum values
        max_value = df_mvc['Torque (Nm)'].max()  # Calculate maximum value
        min_value = df_mvc['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Reset index for the filtered DataFrame
        df_mvc.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = df_mvc['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(df_mvc):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = df_mvc['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(df_mvc['time_s'], df_mvc['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = df_mvc['time_s'].iloc[0]
        baseline_end_time = df_mvc['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = df_mvc[df_mvc['Stimulator'] > 4].index.min()  # Get the first index where Stimulator exceeds 4

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate onset_torque as amplitude from min_torque
        onset_torque = df_mvc['Torque (Nm)'].iloc[onset_index] - min_value # Get the corresponding Torque (Nm) minus min_torque
        onset_time = df_mvc['time_s'].iloc[onset_index]  # Get the corresponding time


        # Initialize variables to find the least variable window
        window_size = 8000  # 4 seconds at 2 kHz sampling rate
        least_variable_cv = float('inf')  # Start with infinity
        least_variable_start_index = None

        # Iterate through the DataFrame to find the least variable window
        for start_index in range(len(df_mvc) - window_size + 1):
            window_data = df_mvc['Torque (Nm)'].iloc[start_index:start_index + window_size]
            window_sd = window_data.std()
            window_mean = window_data.mean()

            # Calculate CV, avoiding division by zero
            if window_mean != 0:
                window_cv = window_sd / window_mean
            else:
                window_cv = float('inf')  # Assign infinity if mean is zero

            # Update least variable window if current CV is lower
            if window_cv < least_variable_cv:
                least_variable_cv = window_cv
                least_variable_start_index = start_index

        # Highlight the least variable window on the plot
        if least_variable_start_index is not None:
            start_time = df_mvc['time_s'].iloc[least_variable_start_index]
            plt.axvspan(start_time, start_time + 4, color='yellow', alpha=0.5, label='Least Variable Window')
            plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.77), edgecolor='black')

            # Extract the least variable window data
            least_variable_window_data = df_mvc['Torque (Nm)'].iloc[least_variable_start_index:least_variable_start_index + window_size]

            # Calculate Approximate Entropy
            m = 2  # Length of sequences to compare
            r = 0.1 * np.std(least_variable_window_data)  # Tolerance level
            apen_value = approximate_entropy(least_variable_window_data, m, r)

            # Calculate Sample Entropy
            sampen_value = sample_entropy(least_variable_window_data, m, r)

            # Create 57 segment sizes ranging from 4 to 1250
            scales = np.linspace(4, 1250, 57, dtype=int)

            # Calculate DFA with the specified scales
            dfa_alpha = detrended_fluctuation_analysis(least_variable_window_data, scales)

            # Calculate Hurst exponent
            hurst_exponent = hk_exponent(least_variable_window_data)

            # Append results
            results_list.append({
                'MVIC Set': i,
                'Baseline Torque (Nm)': baseline_torque,
                'Max Torque (Nm)': max_value,
                'Min Torque (Nm)': min_value,
                'Delta Peak (Nm)': delta_peak,
                'Least Variable Time': df_mvc['time_s'].iloc[least_variable_start_index],
                'Least Variable CV': least_variable_cv,
                'Approximate Entropy': apen_value,
                'Sample Entropy': sampen_value,
                'DFA Alpha': dfa_alpha,
                'Hurst Exponent': hurst_exponent
            })

        # Display delta peak, ApEn, SampEn, DFA, and Hurst exponent in a bounding box
        plt.text(1.05, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\n4-sec CV: {least_variable_cv:.4f}\nApEn: {apen_value:.4f}\nSampEn: {sampen_value:.4f}\nDFA Alpha: {dfa_alpha:.4f}\nHurst Exponent: {hurst_exponent:.4f}' if least_variable_start_index is not None else f'Delta Peak: {delta_peak:.2f} Nm',
            bbox=dict(facecolor='white', edgecolor='black'), 
            transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

        # Labels and legend
        plt.title(f'MVIC Torque Complexity - NMA Set {i}')
        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(df_mvc['time_s'], df_mvc['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator', color='firebrick')  # Label for the secondary y-axis
        plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.20), edgecolor='black')
        ax1.grid()

        # Save the figure with a unique name
        #plt.savefig(f"{results_mvic}/MVIC_Torque_complexity_NMA_{i}.png")

        # Show the plot
        #plt.show()
        plt.close()

    # Create a DataFrame from the results list
    df_MVIC_CX_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvic, "MVIC_complexity_results.csv")
    df_MVIC_CX_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_MVIC_CX_results)


    # Cell 18
    df_mvcs = [df_1_mvic, df_2_mvic, df_3_mvic]
    df_keys = ['df_1_mvic', 'df_2_mvic', 'df_3_mvic']

    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for i, (df_mvc, df_key) in enumerate(zip(df_mvcs, df_keys), start=1):  # start=1 for integer indexing
        # Skip if DataFrame is None
        if df_mvc is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue
    
        # Skip if DataFrame is empty
        if df_mvc.empty:
            print(f"⚠️ Skipping {df_key} — DataFrame is empty after filtering.")
            continue

        plt.figure(figsize=(10, 6))

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = df_mvc['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {df_key}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        df_mvc['Torque (Nm)'] = df_mvc['Torque (Nm)'] - baseline_torque

        # Calculate maximum and minimum values
        max_value = df_mvc['Torque (Nm)'].max()  # Calculate maximum value
        min_value = df_mvc['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Reset index for the filtered DataFrame
        df_mvc.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = df_mvc['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(df_mvc):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = df_mvc[df_mvc['Stimulator'] > 4].index.min()  # Get the first index where Stimulator exceeds 4

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate the stimulation time
        stimulation_time = df_mvc['time_s'].iloc[onset_index]  # Get the corresponding time

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(df_mvc['time_s'], df_mvc['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = df_mvc['time_s'].iloc[0]
        baseline_end_time = df_mvc['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Initialize variables to find the least variable window
        window_size = 8000  # 4 seconds at 2 kHz sampling rate
        least_variable_cv = float('inf')  # Start with infinity
        least_variable_start_index = None

        # Iterate through the DataFrame to find the least variable window
        for start_index in range(len(df_mvc) - window_size + 1):
            window_data = df_mvc['Torque (Nm)'].iloc[start_index:start_index + window_size]
            window_sd = window_data.std()
            window_mean = window_data.mean()

            # Calculate CV, avoiding division by zero
            if window_mean != 0:
                window_cv = window_sd / window_mean
            else:
                window_cv = float('inf')  # Assign infinity if mean is zero

            # Update least variable window if current CV is lower
            if window_cv < least_variable_cv:
                least_variable_cv = window_cv
                least_variable_start_index = start_index

        # Highlight the least variable window on the plot
        if least_variable_start_index is not None:
            start_time = df_mvc['time_s'].iloc[least_variable_start_index]

            # Extract the least variable window data up to the stimulation index
            end_index = min(onset_index, least_variable_start_index + window_size)
            least_variable_window_data = df_mvc['Torque (Nm)'].iloc[least_variable_start_index:end_index]

            # Calculate CV for pre_stim least variable data
            least_variable_cv_stim = least_variable_window_data.std() / least_variable_window_data.mean()

            # Highlight the adjusted least variable window
            plt.axvspan(start_time, df_mvc['time_s'].iloc[end_index], color='yellow', alpha=0.5, label='Least Variable Window (pre stim)')
            plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.77), edgecolor='black')

            # Calculate Approximate Entropy
            m = 2  # Length of sequences to compare
            r = 0.1 * np.std(least_variable_window_data)  # Tolerance level
            apen_value = approximate_entropy(least_variable_window_data, m, r)

            # Calculate Sample Entropy
            sampen_value = sample_entropy(least_variable_window_data, m, r)

            # Create 57 segment sizes ranging from 4 to 1250
            scales = np.linspace(4, 1250, 57, dtype=int)

            # Calculate DFA with the specified scales
            dfa_alpha = detrended_fluctuation_analysis(least_variable_window_data, scales)

            # Calculate Hurst exponent
            hurst_exponent = hk_exponent(least_variable_window_data)

            # Append results
            results_list.append({
                'MVIC Set': i,
                'Baseline Torque (Nm)': baseline_torque,
                'Max Torque (Nm)': max_value,
                'Min Torque (Nm)': min_value,
                'Delta Peak (Nm)': delta_peak,
                'Least Variable Time': df_mvc['time_s'].iloc[least_variable_start_index],
                'Least Variable CV': least_variable_cv_stim,
                'Approximate Entropy': apen_value,
                'Sample Entropy': sampen_value,
                'DFA Alpha': dfa_alpha,
                'Hurst Exponent': hurst_exponent
            })

        # Display delta peak, ApEn, SampEn, DFA, and Hurst exponent in a bounding box
        plt.text(1.05, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\nPre-stim CV: {least_variable_cv_stim:.4f}\nApEn: {apen_value:.4f}\nSampEn: {sampen_value:.4f}\nDFA Alpha: {dfa_alpha:.4f}\nHurst Exponent: {hurst_exponent:.4f}' if least_variable_start_index is not None else f'Delta Peak: {delta_peak:.2f} Nm',
            bbox=dict(facecolor='white', edgecolor='black'), 
            transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

        # Labels and legend
        plt.title(f'MVIC Torque Complexity (pre stim) - NMA Set {i}')
        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(df_mvc['time_s'], df_mvc['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator', color='firebrick')  # Label for the secondary y-axis
        plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.5), edgecolor='black')
        ax1.grid()

        # Save the figure with a unique name
        #plt.savefig(f"{results_mvic}/MVIC_Torque_complexity_stim_NMA_{i}.png")

        # Show the plot
        plt.show()
        plt.close()

    # Create a DataFrame from the results list
    df_MVIC_CX_stim_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvic, "MVIC_complexity_stim_results.csv")
    df_MVIC_CX_stim_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_MVIC_CX_stim_results)


    # ------------------------------------------------------------------------------
    # Superimposed twitch - baseline NMAs
    # ------------------------------------------------------------------------------


    # Cell 21
    results_list = []

    df_mvcs = [df_1_mvic, df_2_mvic, df_3_mvic]
    df_keys = ['df_1_mvic', 'df_2_mvic', 'df_3_mvic']

    # Loop through each MVIC set and perform the analysis
    for i, (df_mvc, df_key) in enumerate(zip(df_mvcs, df_keys), start=1):

        if df_mvc is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue

        # Skip if DataFrame is empty
        if df_mvc.empty:
            print(f"⚠️ Skipping {df_key} — DataFrame is empty after filtering.")
            continue
    
        plt.figure(figsize=(10, 6))

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = df_mvc['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {df_key}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        df_mvc['Torque (Nm)'] = df_mvc['Torque (Nm)'] - baseline_torque

        # Calculate the minimum torque after normalization
        min_torque = df_mvc['Torque (Nm)'].min()  # Calculate minimum value

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(df_mvc['time_s'], df_mvc['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = df_mvc['time_s'].iloc[0]
        baseline_end_time = df_mvc['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = df_mvc[df_mvc['Stimulator'] > 4].index.min()  # Get the first index where Stimulator exceeds 4

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate onset_torque as amplitude from min_torque
        onset_torque = df_mvc['Torque (Nm)'].iloc[onset_index] - min_torque  # Get the corresponding Torque (Nm) minus min_torque
        onset_time = df_mvc['time_s'].iloc[onset_index]  # Get the corresponding time

        # Step 2: Find the peak Torque (Nm) within the next 0.1 seconds
        end_time = onset_time + 0.1  # Define the end time for the 0.1s window
        peak_window_df = df_mvc[(df_mvc['time_s'] > onset_time) & (df_mvc['time_s'] <= end_time)]  # Filter the DataFrame for the time window

        if peak_window_df.empty:
            print(f"Warning: No data found in the 0.1s window after onset in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no data is found in the window

        # Calculate stim_torque as amplitude from min_torque
        stim_torque = peak_window_df['Torque (Nm)'].max() - min_torque  # Find the peak Torque (Nm) in the window minus min_torque

        # Step 3: Calculate the difference
        superimposed_twitch = stim_torque - onset_torque

        # Append the results to the list
        results_list.append({
            'MVIC Set': i,
            'Onset Torque (Nm)': onset_torque,
            'Stim Torque (Nm)': stim_torque,
            'Superimposed Twitch (Nm)': superimposed_twitch,
            'Onset Time (s)': onset_time,
        })

        # Display results
        print(f"{df_key} - Onset Torque: {onset_torque:.2f} Nm, Stim Torque: {stim_torque:.2f} Nm, Superimposed Twitch: {superimposed_twitch:.2f} Nm")

        # Plotting the onset and stim torque points
        ax1.scatter([onset_time], [onset_torque + min_torque], color='palegreen', s=50, label='Onset Torque', zorder=5)
        ax1.scatter([end_time], [stim_torque + min_torque], color='sienna', s=50, label='Stim Torque', zorder=5)

        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(df_mvc['time_s'], df_mvc['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator')  # Label for the secondary y-axis
        plt.title(f'Superimposed Twitch - NMA Set {i}')  
        ax1.grid()  

        # Create a combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', bbox_to_anchor=(1.04, 0.88), edgecolor='black')

        # Display calculated values in the legend
        plt.text(1.02, 0.98, f'Onset Torque: {onset_torque:.2f} Nm\nStim Torque: {stim_torque:.2f} Nm\nSuperimposed Twitch: {superimposed_twitch:.2f} Nm', 
                 bbox=dict(facecolor='white', edgecolor='black'), 
                 transform=ax1.transAxes, fontsize=10, verticalalignment='top')

        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_st}/ST_NMA_{i}.png")

        plt.show()

    # Create a DataFrame from the results list
    df_ST_results = pd.DataFrame(results_list)

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_st, "ST_results.csv")
    df_ST_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_ST_results)


    # ------------------------------------------------------------------------------
    # **Merge PT & ST results**
    # ------------------------------------------------------------------------------


    # Cell 23
    print(df_MVIC_results.columns.tolist())
    print(df_ST_results.columns.tolist())


    # Cell 24
    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for i, (df_mvc, df_key) in enumerate(zip(df_mvcs, df_keys), start=1):  # start=1 for integer indexing

        # Skip if DataFrame is None
        if df_mvc is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue
    
        # Skip if DataFrame is empty
        if df_mvc.empty:
            print(f"⚠️ Skipping {df_key} — DataFrame is empty after filtering.")
            continue

        # Get the baseline torque (first data point)
        baseline_torque = df_mvc['Torque (Nm)'].iloc[0]

        # Normalize the torque values by subtracting the baseline
        df_mvc['Torque (Nm)'] = df_mvc['Torque (Nm)'] - baseline_torque


        # Calculate maximum and minimum values
        max_value = df_mvc['Torque (Nm)'].max()  # Calculate maximum value
        min_value = df_mvc['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Calculate 10%, 20%, 80%, and 90% of delta peak
        ten_percent = 0.1 * delta_peak
        twenty_percent = 0.2 * delta_peak
        eighty_percent = 0.8 * delta_peak
        ninety_percent = 0.9 * delta_peak

        # Reset index for the filtered DataFrame
        df_mvc.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = df_mvc['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(df_mvc):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = df_mvc['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Identify the increasing portion of the torque data
        increasing_df = df_mvc[df_mvc['Torque (Nm)'].diff() > 0]

        # Check if increasing_df is empty
        if increasing_df.empty:
            print(f"Warning: No increasing portion found in {df_key}. Skipping this DataFrame.")
            continue

        # Find the time taken to reach 10%, 20%, 80%, and 90% of delta peak in the increasing portion
        time_10 = increasing_df[increasing_df['Torque (Nm)'] >= ten_percent]['time_s'].iloc[0]  # Time in seconds
        time_20 = increasing_df[increasing_df['Torque (Nm)'] >= twenty_percent]['time_s'].iloc[0]  # Time in seconds
        time_80 = increasing_df[increasing_df['Torque (Nm)'] >= eighty_percent]['time_s'].iloc[0]  # Time in seconds
        time_90 = increasing_df[increasing_df['Torque (Nm)'] >= ninety_percent]['time_s'].iloc[0]  # Time in seconds

        # Calculate the time taken and the amplitude between ten_percent and ninety_percent
        time_taken_10_90 = time_90 - time_10
        amplitude_10_90 = ninety_percent - ten_percent

        # Calculate the rate of increase (slope) between ten_percent and ninety_percent
        rate_of_increase_10_90 = amplitude_10_90 / time_taken_10_90 if time_taken_10_90 > 0 else 0  # Nm/s

        # Calculate the time taken and the amplitude between twenty_percent and eighty_percent
        time_taken_20_80 = time_80 - time_20
        amplitude_20_80 = eighty_percent - twenty_percent

        # Calculate the rate of increase (slope) between twenty_percent and eighty_percent
        rate_of_increase_20_80 = amplitude_20_80 / time_taken_20_80 if time_taken_20_80 > 0 else 0  # Nm/s

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = df_mvc[df_mvc['Stimulator'] > 4.0].index.min()  # Get the first index where Stimulator exceeds 4

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate onset_torque as amplitude from min_torque
        onset_torque = df_mvc['Torque (Nm)'].iloc[onset_index] - min_value  # Get the corresponding Torque (Nm) minus min_torque
        onset_time = df_mvc['time_s'].iloc[onset_index]  # Get the corresponding time

        # Step 2: Find the peak Torque (Nm) within the next 0.1 seconds
        end_time = onset_time + 0.1  # Define the end time for the 0.1s window
        peak_window_df = df_mvc[(df_mvc['time_s'] > onset_time) & (df_mvc['time_s'] <= end_time)]  # Filter the DataFrame for the time window

        if peak_window_df.empty:
            print(f"Warning: No data found in the 0.1s window after onset in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no data is found in the window

        # Calculate stim_torque as amplitude from min_torque
        stim_torque = peak_window_df['Torque (Nm)'].max() - min_value  # Find the peak Torque (Nm) in the window minus min_torque

        # Step 3: Calculate the difference
        superimposed_twitch = stim_torque - onset_torque

            # Append the results to the list
        results_list.append({
            'MVIC Set': i,
            'Delta Peak Torque (Nm)': delta_peak,
            'Delta 10% (Nm)': ten_percent,
            'Delta 20% (Nm)': twenty_percent,
            'Delta 80% (Nm)': eighty_percent,
            'Delta 90% (Nm)': ninety_percent,
            '10%-90% Torque time (s)': time_taken_10_90,
            '10%-90% Torque rate (Nm/s)': rate_of_increase_10_90,
            '20%-80% Torque time (s)': time_taken_20_80,
            '20%-80% Torque rate (Nm/s)': rate_of_increase_20_80,
        })

    # Create a DataFrame from the results list
    df_MVIC_results = pd.DataFrame(results_list)

    # Merge the DataFrames on 'MVIC Set'
    df_MVIC_results = pd.merge(df_MVIC_results, df_ST_results, on='MVIC Set', how='inner')

    # Define the path to save the CSV file
    csv_path = os.path.join(results_mvic, "MVIC_results.csv")

    # Save the merged DataFrame to a CSV file
    df_MVIC_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_MVIC_results)


    # ------------------------------------------------------------------------------
    # Define the top MVIC based on Delta Peak Torque (Nm)
    # ------------------------------------------------------------------------------


    # Cell 26
    top_mvic_index = df_MVIC_results['Delta Peak Torque (Nm)'].idxmax()
    top_mvic = df_MVIC_results.loc[top_mvic_index, 'MVIC Set']

    # Display the selected top_mvic
    print("The top_mvic based on maximum Delta Peak Torque (Nm) is:", top_mvic)
    
    top_mvic_label_for_nirs = f"NMA_{int(top_mvic)}_MVIC"        # FIX_NIRS
    print("Top MVIC label for NIRS:", top_mvic_label_for_nirs)   # FIX_NIRS


    # ------------------------------------------------------------------------------
    # Interpolated Twitch Technique selection - baseline NMAs (FIXED)
    # ------------------------------------------------------------------------------

    # Cell 29 (FIXED)
    ITT_time_ranges = {'df_1': [], 'df_2': [], 'df_3': []}

    comment_sets = {
        'df_1': ['NMA_1_ITT_start', 'NMA_1_ITT_end'],
        'df_2': ['NMA_2_ITT_start', 'NMA_2_ITT_end'],
        'df_3': ['NMA_3_ITT_start', 'NMA_3_ITT_end']
    }

    comments_map = {
        'df_1': NMA_1_comments,
        'df_2': NMA_2_comments,
        'df_3': NMA_3_comments
    }

    # Extract start and end times for each DataFrame (robust string matching)
    for df_key, labels in comment_sets.items():
        comments_df = comments_map.get(df_key)

        if comments_df is None or comments_df.empty:
            print(f"⚠️ Skipping {df_key} — no comments data found.")
            continue

        # Robust comment text (strip spaces, ensure string)
        comments_clean = comments_df['comments'].astype(str).str.strip()

        for i in range(0, len(labels), 2):
            start_label = labels[i]
            end_label   = labels[i + 1]

            start_time_row = comments_df.loc[comments_clean.eq(start_label), 'time_s']
            end_time_row   = comments_df.loc[comments_clean.eq(end_label), 'time_s']

            if not start_time_row.empty and not end_time_row.empty:
                start_time = float(start_time_row.values[0])
                end_time   = float(end_time_row.values[0])

                # Safety: ensure start <= end
                if end_time < start_time:
                    print(f"⚠️ Warning: end < start for {df_key} ({start_label}/{end_label}) "
                          f"({start_time:.3f}–{end_time:.3f}). Swapping.")
                    start_time, end_time = end_time, start_time

                ITT_time_ranges[df_key].append((start_time, end_time))
            else:
                print(f"⚠️ Warning: Missing time data for {start_label} or {end_label} in {df_key}.")

    print("Time Ranges (seconds):", ITT_time_ranges)

    # --- Build ITT-sliced DataFrames safely ---
    # If you ever have multiple ranges per df_key, you can either:
    #   A) concatenate windows (union), or
    #   B) keep a list of windows
    # Here: we'll do A) UNION via concat (safer than repeated filtering).

    df_map = {'df_1': df_1, 'df_2': df_2, 'df_3': df_3}
    df_itt_map = {}

    for df_key, ranges in ITT_time_ranges.items():
        df_src = df_map.get(df_key)

        if df_src is None or df_src.empty:
            df_itt_map[df_key] = None
            print(f"⚠️ {df_key}: source df missing/empty.")
            continue

        if not ranges:
            df_itt_map[df_key] = None
            print(f"⚠️ {df_key}: no ITT ranges found.")
            continue

        # Union of all slices
        slices = []
        for (start_time, end_time) in ranges:
            sl = df_src[(df_src['time_s'] >= start_time) & (df_src['time_s'] <= end_time)].copy()
            if sl.empty:
                print(f"⚠️ {df_key}: empty slice for ({start_time:.3f}–{end_time:.3f}). "
                      f"df time range = {df_src['time_s'].min():.3f}–{df_src['time_s'].max():.3f}")
            else:
                slices.append(sl)

        if not slices:
            df_itt_map[df_key] = None
            print(f"⚠️ {df_key}: all slices empty after filtering.")
        else:
            df_itt_map[df_key] = pd.concat(slices, ignore_index=True)

    # Final ITT DataFrames
    df_1_ITT = df_itt_map.get('df_1')
    df_2_ITT = df_itt_map.get('df_2')
    df_3_ITT = df_itt_map.get('df_3')



    # ------------------------------------------------------------------------------
    # ITT torque - baseline from LAST N points to avoid residual MVIC torque (FIXED)
    # ------------------------------------------------------------------------------

    # Cell 31 (FIXED)
    df_itts = [df_1_ITT, df_2_ITT, df_3_ITT]
    df_keys = ['df_1_ITT', 'df_2_ITT', 'df_3_ITT']

    for i, (df_itt, df_key) in enumerate(zip(df_itts, df_keys), start=1):

        if df_itt is None or df_itt.empty:
            print(f"⚠️ Skipping {df_key} — no data available (None or empty).")
            continue

        # Work on a copy to avoid mutating shared dataframes
        df_plot = df_itt.copy()

        # Safe baseline window length
        n = min(BASELINE_WINDOW_SIZE, len(df_plot))
        if n <= 1:
            print(f"⚠️ Skipping {df_key} — too few samples ({len(df_plot)} rows) for baseline calc.")
            continue

        baseline_torque = df_plot['Torque (Nm)'].iloc[-n:].mean()
        print(f"Baseline torque for {df_key}: {baseline_torque:.2f} Nm (avg of LAST {n} points)")

        # Prefer creating a normalized column rather than overwriting Torque
        df_plot['Torque_norm (Nm)'] = df_plot['Torque (Nm)'] - baseline_torque

        plt.figure(figsize=(10, 6))

        # Primary axis (normalized torque)
        ax1 = plt.gca()
        ax1.plot(
            df_plot['time_s'],
            df_plot['Torque_norm (Nm)'],
            marker=',',
            linestyle='-',
            label='Torque (Nm) (baseline-normalized)',
            color='blue'
        )

        # Shade baseline window (last n points)
        baseline_start_time = df_plot['time_s'].iloc[-n]
        baseline_end_time = df_plot['time_s'].iloc[-1]
        ax1.axvspan(
            baseline_start_time,
            baseline_end_time,
            alpha=0.25,
            color='sandybrown',
            label=f'Baseline Window (LAST {n} pts)',
            zorder=0
        )

        # Secondary axis (stimulator)
        ax2 = ax1.twinx()
        ax2.plot(
            df_plot['time_s'],
            df_plot['Stimulator'],
            color='firebrick',
            linestyle='-',
            label='Stimulator',
            alpha=0.7,
            linewidth=0.5
        )

        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Torque (Nm)', color='blue')
        ax2.set_ylabel('Stimulator', color='firebrick')
        plt.title(f'ITT - NMA Set {i}')
        ax1.grid()

        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig(f"{results_itt}/ITT_NMA_{i}.png")
        plt.show()


    # Cell 32
    df_itts = [df_1_ITT, df_2_ITT, df_3_ITT]
    df_keys = ['df_1_ITT', 'df_2_ITT', 'df_3_ITT']
    stimulations = ['Db_100', 'Db_10', 'Qtp']  # Corresponding stimulation types

    # Initialize a list to hold peak torque results for each DataFrame
    results_list = []

    # Loop through each ITT set and analyze peak torque
    for df_itt, df_key in zip(df_itts, df_keys):
        
        # Skip if DataFrame is None
        if df_itt is None:
            print(f"⚠️ Skipping {df_key} — no data available.")
            continue
        
        if df_itt.empty:
            print(f"Warning: {df_key} is empty. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if it's empty

        # Find the first time point where 'Stimulator' exceeds 4
        first_exceed_index = df_itt[df_itt['Stimulator'] > 4.0].index.min()

        if first_exceed_index is None:
            print(f"Warning: No 'Stimulator' values exceed 4 in {df_key}.")
            continue

        # Get the reference time for the first stimulation event
        reference_time = df_itt.loc[first_exceed_index, 'time_s']

        # Define the time windows for peak torque search
        time_windows = {
            'Db_100': (reference_time, reference_time + 0.1),  # 0 to 0.1 seconds after
            'Db_10': (reference_time + 1.9, reference_time + 2.2),  # 1.9 to 2.2 seconds after
            'Qtp': (reference_time + 3.9, reference_time + 4.2)  # 3.9 to 4.2 seconds after
        }

        # Get the baseline torque (LAST 10 points average to avoid residual MVIC torque)
        baseline_torque_noise = df_itt['Torque (Nm)'].iloc[-BASELINE_WINDOW_SIZE:].mean()

        # Print the baseline torque for the current DataFrame
        print(f"Baseline torque for {df_key}: {baseline_torque_noise:.2f} Nm (LAST {BASELINE_WINDOW_SIZE} pts)")

        # For each stimulation type, find the peak torque in the defined window
        for stimulation in stimulations:
            time_window_start, time_window_end = time_windows[stimulation]

            # Filter the DataFrame for the time window
            window_df = df_itt[(df_itt['time_s'] >= time_window_start) & (df_itt['time_s'] <= time_window_end)]

            # Check if the window DataFrame is not empty
            if not window_df.empty:
                # Calculate the minimum and maximum torque within the window
                min_torque = window_df['Torque (Nm)'].min()
                max_torque = window_df['Torque (Nm)'].max()

                # Calculate the amplitude as the difference between max and min torque
                amplitude_torque = max_torque - min_torque

                # Append the results to the list
                results_list.append({
                    'MVIC Set': df_key.split('_')[1],  # Extract the set number (1, 2, or 3)
                    'Stimulation Type': stimulation,
                    'Normalized Peak Torque (Nm)': amplitude_torque,
                    'Min Torque (Nm)': min_torque,
                    'Max Torque (Nm)': max_torque,
                    'Baseline Torque (Nm)': baseline_torque_noise
                })
            else:
                print(f"Warning: No data available in the time window for {df_key} and stimulation {stimulation}.")

    # Create a DataFrame from the results list
    df_ITT_results = pd.DataFrame(results_list)


    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_itt, "ITT_results.csv")
    df_ITT_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_ITT_results)


    # Cell 33
    # Filter df_itt_results for relevant columns and Db_100 values
    df_qtp_results = df_ITT_results[df_ITT_results['Stimulation Type'] == 'Qtp'][['Normalized Peak Torque (Nm)', 'MVIC Set']].copy()

    # Rename the column 'Normalized Peak Torque (Nm)' to 'Db_100 Torque (Nm)'
    df_qtp_results.rename(columns={'Normalized Peak Torque (Nm)': 'Qtp Torque (Nm)'}, inplace=True)

    # Display the resulting DataFrame
    df_qtp_results.reset_index(drop=True, inplace=True)
    csv_path = os.path.join(results_ut_qtp, "qtp_results.csv")
    df_qtp_results.to_csv(csv_path, index=False)

    print(df_qtp_results)


    # ------------------------------------------------------------------------------
    # % Voluntary activation calculation - baseline NMAs (Brownstein et al. 2022)
    # ------------------------------------------------------------------------------


    # Cell 38
    print(df_MVIC_results)


    # Cell 39
    # Step 1: Filter df_mvc_results for relevant columns and MVIC Sets
    df_MVIC_filtered = df_MVIC_results[['Superimposed Twitch (Nm)', 'Onset Torque (Nm)', 
                                        'Delta Peak Torque (Nm)', 'MVIC Set']].copy()

    # Step 2: Filter df_itt_results for relevant columns and Db_100 values
    df_ITT_filtered = df_ITT_results[df_ITT_results['Stimulation Type'] == 'Db_100'][
        ['Normalized Peak Torque (Nm)', 'MVIC Set']
    ].copy()

    # Step 3: Ensure 'MVIC Set' is of the same dtype in both DataFrames
    df_MVIC_filtered['MVIC Set'] = df_MVIC_filtered['MVIC Set'].astype(str)
    df_ITT_filtered['MVIC Set'] = df_ITT_filtered['MVIC Set'].astype(str)

    # Step 4: Merge the two DataFrames on 'MVIC Set'
    df_VA_calculation = pd.merge(df_MVIC_filtered, df_ITT_filtered, on='MVIC Set', how='inner')

    # Step 5: Rename the column for clarity
    df_VA_calculation.rename(columns={'Normalized Peak Torque (Nm)': 'Db_100 Torque (Nm)'}, inplace=True)

    # Step 6: Reset index and display
    df_VA_calculation.reset_index(drop=True, inplace=True)
    print(df_VA_calculation)


    # Cell 40
    # Use 'Db_100 Torque (Nm)' directly in the calculation 
    
    ### we found a calcualtion error formula should be as follows:
 
    #torque_fraction = (
    #df_VA_calculation["Onset Torque (Nm)"]
    #/ df_VA_calculation["Delta Peak Torque (Nm)"]
    #)
    #
    #corrected_sit = (
    #    df_VA_calculation["Superimposed Twitch (Nm)"]
    #    * torque_fraction
    #)
    #
    #df_VA_calculation["%VA_corrected"] = (
    #    1
    #    - corrected_sit
    #   / df_VA_calculation["Db_100 Torque (Nm)"]
    #) * 100
    

    # Step 6: Calculate %VA_corrected
    df_VA_calculation['%VA_corrected'] = (
        1 - (
            df_VA_calculation['Superimposed Twitch (Nm)'] / 
            (df_VA_calculation['Onset Torque (Nm)'] / df_VA_calculation['Delta Peak Torque (Nm)'])
        ) / 
        df_VA_calculation['Db_100 Torque (Nm)']  # Use the renamed column
    ) * 100

    # Step 7: Create a new DataFrame with the results
    df_pct_VA_results = df_VA_calculation[['MVIC Set', '%VA_corrected']].copy()

    csv_path = os.path.join(results_mvic, "%VA_results.csv")
    df_pct_VA_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_pct_VA_results)


    # ------------------------------------------------------------------------------
    # MVIC, ITT and %VA - QIF sets
    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    # MVIC - QIF sets
    # ------------------------------------------------------------------------------


    # Cell 50
    # Initialize a list to hold MVIC time ranges
    MVIC_time_ranges = []

    # Extract MVIC start and end times
    i = 1  # Start with MVIC_1
    while True:
        start_comment = f'MVIC_{i}_start'
        end_comment = f'MVIC_{i}_end'

        # Get the start and end times
        start_time_row = df_qif_comments.loc[df_qif_comments['comments'] == start_comment, 'time_s']
        end_time_row = df_qif_comments.loc[df_qif_comments['comments'] == end_comment, 'time_s']

        # Check if the start and end times exist
        if not start_time_row.empty and not end_time_row.empty:
            start_time = start_time_row.values[0]
            end_time = end_time_row.values[0]
            MVIC_time_ranges.append((start_time, end_time))  # Store the time range as a tuple
            i += 1  # Move to the next MVIC segment
        else:
            break  # Exit the loop if no more MVIC segments are found

    # Initialize a dictionary to associate MVIC time ranges with QIF set indices
    qif_mvic_dict = {}
    for index, (start_time, end_time) in enumerate(MVIC_time_ranges):
        qif_set_index = index + 1  # Create a set index like 'set_1', 'set_2', etc.
        qif_mvic_dict[qif_set_index] = (start_time, end_time)  # Associate the time range with the set index

    # Now qif_mvic_dict contains the associations
    print("QIF MVIC Dictionary:", qif_mvic_dict)
    print()


    # Cell 51
    # Initialize a list to hold results
    results_list = []

    # Perform the MVIC torque analysis
    for set_index, (start_time, end_time) in qif_mvic_dict.items():
    
        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)]

        if filtered_df is None:
            print(f"Warning: No data found for {set_index}. Skipping this set.")
            continue  # Skip to the next set if no data is found

        if filtered_df.empty:
            print(f"Warning: {set_index} is empty. Skipping this set.")
            continue  # Skip to the next set if no data is found

        plt.figure(figsize=(10, 6))  # Create a new figure for each MVIC set

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        filtered_df.loc[:, 'Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        # Calculate the minimum torque after normalization
        min_torque = filtered_df['Torque (Nm)'].min()  # Calculate minimum value

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = filtered_df['time_s'].iloc[0]
        baseline_end_time = filtered_df['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Step 1: Find the onset time where Stimulator first exceeds 4 within the filtered time range
        onset_time_row = filtered_df[filtered_df['Stimulator'] > 4.0].head(1)  # Get the first row where Stimulator exceeds 4

        if onset_time_row.empty:
            print(f"Warning: No onset found in {set_index}. Skipping this set.")
            continue  # Skip if no onset is found

        # Get the corresponding time_s value
        corresponding_time_s = onset_time_row['time_s'].values[0]
        onset_index = onset_time_row.index[0]  # Get the index of the first occurrence
        onset_torque = filtered_df.loc[onset_index, 'Torque (Nm)'] - min_torque  # Get the onset torque

        print(f"The corresponding time_s value for onset in {set_index} is: {corresponding_time_s} seconds")

        # Step 2: Find the peak Torque (Nm) within the next 0.1 seconds
        end_time_window = corresponding_time_s + 0.1  # Define the end time for the 0.1s window
        peak_window_df = filtered_df[(filtered_df['time_s'] > corresponding_time_s) & (filtered_df['time_s'] <= end_time_window)]  # Filter the DataFrame for the time window

        if peak_window_df.empty:
            print(f"Warning: No data found in the 0.1s window after onset in {set_index}. Skipping this set.")
            continue  # Skip if no data is found in the window

        stim_torque = peak_window_df['Torque (Nm)'].max() - min_torque  # Find the peak Torque (Nm) in the window minus min_torque

        # Step 3: Calculate the difference
        superimposed_twitch = stim_torque - onset_torque  # Calculate the difference

        # Display results
        print(f"{set_index} - Onset Torque: {onset_torque:.2f} Nm, Stim Torque: {stim_torque:.2f} Nm, Superimposed Twitch: {superimposed_twitch:.2f} Nm")

         # Append the results to the list
        results_list.append({
            'MVIC Set': set_index,
            'Onset Torque (Nm)': onset_torque,
            'Stim Torque (Nm)': stim_torque,
            'Superimposed Twitch (Nm)': superimposed_twitch,
            'Onset Time (s)': corresponding_time_s,
        })

        # Plotting the onset and stim torque points
        ax1.scatter([corresponding_time_s], [onset_torque + min_torque], color='palegreen', s=50, label='Onset Torque', zorder=5)
        ax1.scatter([end_time_window], [stim_torque + min_torque], color='sienna', s=50, label='Stim Torque', zorder=5)

        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(filtered_df['time_s'], filtered_df['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator')  # Label for the secondary y-axis
        plt.title(f'Superimposed Twitch - QIF Set {set_index}')  
        ax1.grid()  

        # Create a combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', bbox_to_anchor=(1.04, 0.88), edgecolor='black')

        # Display calculated values in the legend
        plt.text(1.02, 0.98, f'Onset Torque: {onset_torque:.2f} Nm\nStim Torque: {stim_torque:.2f} Nm\nSuperimposed Twitch: {superimposed_twitch:.2f} Nm', 
                 bbox=dict(facecolor='white', edgecolor='black'), 
                 transform=ax1.transAxes, fontsize=10, verticalalignment='top')

        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_st}/ST_QIF_Set_{set_index}.png")

        plt.show()

    # Create a DataFrame from the results list
    df_qif_ST_results = pd.DataFrame(results_list)

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_st, "QIF_ST_results.csv")
    df_qif_ST_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_qif_ST_results)


    # Cell 52
    results_list = []

    # Perform the MVIC torque analysis
    for set_index, (start_time, end_time) in qif_mvic_dict.items():
        plt.figure(figsize=(10, 6))  # Create a new figure for each MVIC set

        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)]

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} within the time range {start_time} to {end_time}. Skipping this set.")
            continue  # Skip to the next set if no data is found

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        filtered_df.loc[:, 'Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        plt.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-', color='blue')
        
        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = filtered_df['time_s'].iloc[0]
        baseline_end_time = filtered_df['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)
        
        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = filtered_df['time_s'].iloc[0]
        baseline_end_time = filtered_df['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)


        # Calculate maximum value and delta peak
        max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
        min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Calculate 10%, 20%, 80%, and 90% of delta peak
        ten_percent = 0.1 * delta_peak
        twenty_percent = 0.2 * delta_peak
        eighty_percent = 0.8 * delta_peak
        ninety_percent = 0.9 * delta_peak

        # --- Safety check: Ensure 90% threshold does not exceed actual max torque ---
        if ninety_percent > max_value:
            print(f"⚠️ Warning: 90% threshold ({ninety_percent:.2f} Nm) exceeds max torque ({max_value:.2f} Nm) in {set_index}. Adjusting to 90% of max torque.")
            ninety_percent = 0.9 * max_value

        # Draw horizontal lines for min, max, 10%, 20%, 80%, and 90%
        plt.axhline(y=0, color='r', linestyle='--', label=f'Baseline: {baseline_torque:.2f} Nm')
        plt.axhline(y=max_value, color='g', linestyle='--', label=f'Max: {max_value:.2f} Nm')
        plt.axhline(y=ten_percent, color='orange', linestyle='--', label=f'10% Delta Peak: {ten_percent:.2f} Nm')
        plt.axhline(y=twenty_percent, color='peachpuff', linestyle='--', label=f'20% Delta Peak: {twenty_percent:.2f} Nm')
        plt.axhline(y=eighty_percent, color='indigo', linestyle='--', label=f'80% Delta Peak: {eighty_percent:.2f} Nm')
        plt.axhline(y=ninety_percent, color='purple', linestyle='--', label=f'90% Delta Peak: {ninety_percent:.2f} Nm')

        # Reset index for the filtered DataFrame
        filtered_df.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = filtered_df['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(filtered_df):
            print(f"Warning: No valid maximum index found in Set {set_index}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = filtered_df['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Identify the increasing portion of the torque data
        increasing_df = filtered_df[filtered_df['Torque (Nm)'].diff() > 0]

        # Check if increasing_df is empty
        if increasing_df.empty:
            print(f"Warning: No increasing portion found in {df_key}. Skipping this DataFrame.")
            continue

        # Find the time taken to reach 10%, 20%, 80%, and 90% of delta peak in the increasing portion
        time_10 = increasing_df[increasing_df['Torque (Nm)'] >= ten_percent]['time_s'].iloc[0]  # Time in seconds
        time_20 = increasing_df[increasing_df['Torque (Nm)'] >= twenty_percent]['time_s'].iloc[0]  # Time in seconds
        time_80 = increasing_df[increasing_df['Torque (Nm)'] >= eighty_percent]['time_s'].iloc[0]  # Time in seconds
        time_90 = increasing_df[increasing_df['Torque (Nm)'] >= ninety_percent]['time_s'].iloc[0]  # Time in seconds

        # Calculate the time taken and the amplitude between ten_percent and ninety_percent
        time_taken_10_90 = time_90 - time_10
        amplitude_10_90 = ninety_percent - ten_percent

        # Calculate the rate of increase (slope) between ten_percent and ninety_percent
        rate_of_increase_10_90 = amplitude_10_90 / time_taken_10_90 if time_taken_10_90 > 0 else 0  # Nm/s

        # Calculate the time taken and the amplitude between twenty_percent and eighty_percent
        time_taken_20_80 = time_80 - time_20
        amplitude_20_80 = eighty_percent - twenty_percent

        # Calculate the rate of increase (slope) between twenty_percent and eighty_percent
        rate_of_increase_20_80 = amplitude_20_80 / time_taken_20_80 if time_taken_20_80 > 0 else 0  # Nm/s

        # Mark the 10%, 20%, 80%, and 90% points
        plt.scatter([time_10], [ten_percent], color='orange', s=100, label=f'10% Delta {time_10:.2f} s', zorder=5)
        plt.scatter([time_20], [twenty_percent], color='peachpuff', s=100, label=f'20% Delta {time_20:.2f} s', zorder=5)
        plt.scatter([time_80], [eighty_percent], color='indigo', s=100, label=f'80% Delta {time_80:.2f} s', zorder=5)
        plt.scatter([time_90], [ninety_percent], color='purple', s=100, label=f'90% Delta {time_90:.2f} s', zorder=5)
        plt.scatter([time_max], [max_value], color='green', s=100, label=f'Peak Torque {time_max:.2f} s', zorder=5)

        # Display delta peak and rate of increase in a bounding box
        plt.text(1.02, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\nRate of Increase (10%-90%): {rate_of_increase_10_90:.2f} Nm/s\nRate of Increase (20%-80%): {rate_of_increase_20_80:.2f} Nm/s\n10%-to-90% = {time_taken_10_90:.2f} s\n20%-to-80% = {time_taken_20_80:.2f} s', 
                 bbox=dict(facecolor='white', edgecolor='black'), 
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

            # Labels and title
        plt.xlabel('Time (s)')  
        plt.ylabel('Torque (Nm)')  
        plt.title(f'MVIC - QIF Set {set_index}')  
        plt.grid(True)  
        plt.legend(loc='upper left', bbox_to_anchor=(1, 0.8), edgecolor='black')
        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_mvic}/MVIC_Torque_Analysis_QIF_Set_{set_index}.png")

        plt.show()

        # Append the results to the results list
        results_list.append({
            'MVIC Set': set_index,
            'Delta Peak Torque (Nm)': delta_peak,
            'Delta 10% (Nm)': ten_percent,
            'Delta 20% (Nm)': twenty_percent,
            'Delta 80% (Nm)': eighty_percent,
            'Delta 90% (Nm)': ninety_percent,
            '10%-90% Torque time (s)': time_taken_10_90,
            '10%-90% Torque rate (Nm/s)': rate_of_increase_10_90,
            '20%-80% Torque time (s)': time_taken_20_80,
            '20%-80% Torque rate (Nm/s)': rate_of_increase_20_80,
        })

    # Create a DataFrame from the results list
    df_qif_MVIC_results = pd.DataFrame(results_list)

    df_qif_MVIC_results = pd.merge(df_qif_MVIC_results, df_qif_ST_results, on='MVIC Set', how='inner')

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_mvic, "QIF_MVIC_results.csv")
    df_qif_MVIC_results.to_csv(csv_path, index=False)

    # Display the resulting DataFrame
    print(df_qif_MVIC_results)


    # ------------------------------------------------------------------------------
    # **MVIC Torque variability and complexity - QIF sets**
    # ------------------------------------------------------------------------------


    # Cell 54
    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for set_index, (start_time, end_time) in qif_mvic_dict.items():
        plt.figure(figsize=(10, 6))  # Create a new figure for each MVIC set

        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)]

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} within the time range {start_time} to {end_time}. Skipping this set.")
            continue  # Skip to the next set if no data is found

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        filtered_df.loc[:, 'Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        ax1.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-')

        # Calculate maximum value and delta peak
        max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
        min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Reset index for the filtered DataFrame
        filtered_df.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = filtered_df['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(filtered_df):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = filtered_df['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-', color='blue')
        
        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = filtered_df['time_s'].iloc[0]
        baseline_end_time = filtered_df['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = filtered_df[filtered_df['Stimulator'] > 4.0].index.min()  # Get the first index where Stimulator exceeds 9

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate onset_torque as amplitude from min_torque
        onset_torque = filtered_df['Torque (Nm)'].iloc[onset_index] - min_value  # Get the corresponding Torque (Nm) minus min_torque
        onset_time = filtered_df['time_s'].iloc[onset_index]  # Get the corresponding time


        # Initialize variables to find the least variable window
        window_size = 8000  # 4 seconds at 2 kHz sampling rate
        least_variable_cv = float('inf')  # Start with infinity
        least_variable_start_index = None

        # Iterate through the DataFrame to find the least variable window
        for start_index in range(len(filtered_df) - window_size + 1):
            window_data = filtered_df['Torque (Nm)'].iloc[start_index:start_index + window_size]
            window_sd = window_data.std()
            window_mean = window_data.mean()

            # Calculate CV, avoiding division by zero
            if window_mean != 0:
                window_cv = window_sd / window_mean
            else:
                window_cv = float('inf')  # Assign infinity if mean is zero

            # Update least variable window if current CV is lower
            if window_cv < least_variable_cv:
                least_variable_cv = window_cv
                least_variable_start_index = start_index

        # Highlight the least variable window on the plot
        if least_variable_start_index is not None:
            start_time = filtered_df['time_s'].iloc[least_variable_start_index]
            plt.axvspan(start_time, start_time + 4, color='yellow', alpha=0.5, label='Least Variable Window')
            plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.77), edgecolor='black')

            # Extract the least variable window data
            least_variable_window_data = filtered_df['Torque (Nm)'].iloc[least_variable_start_index:least_variable_start_index + window_size]

            # Calculate Approximate Entropy
            m = 2  # Length of sequences to compare
            r = 0.1 * np.std(least_variable_window_data)  # Tolerance level
            apen_value = approximate_entropy(least_variable_window_data, m, r)

            # Calculate Sample Entropy
            sampen_value = sample_entropy(least_variable_window_data, m, r)

            # Create 57 segment sizes ranging from 4 to 1250
            scales = np.linspace(4, 1250, 57, dtype=int)

            # Calculate DFA with the specified scales
            dfa_alpha = detrended_fluctuation_analysis(least_variable_window_data, scales)

            # Calculate Hurst exponent
            hurst_exponent = hk_exponent(least_variable_window_data)

            # Append results
            results_list.append({
                'MVIC Set': set_index,
                'Baseline Torque (Nm)': baseline_torque,
                'Max Torque (Nm)': max_value,
                'Min Torque (Nm)': min_value,
                'Delta Peak (Nm)': delta_peak,
                'Least Variable Time': filtered_df['time_s'].iloc[least_variable_start_index],
                'Least Variable CV': least_variable_cv,
                'Approximate Entropy': apen_value,
                'Sample Entropy': sampen_value,
                'DFA Alpha': dfa_alpha,
                'Hurst Exponent': hurst_exponent
            })

        # Display delta peak, ApEn, SampEn, DFA, and Hurst exponent in a bounding box
        plt.text(1.05, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\n4-sec CV: {least_variable_cv:.4f}\nApEn: {apen_value:.4f}\nSampEn: {sampen_value:.4f}\nDFA Alpha: {dfa_alpha:.4f}\nHurst Exponent: {hurst_exponent:.4f}' if least_variable_start_index is not None else f'Delta Peak: {delta_peak:.2f} Nm',
            bbox=dict(facecolor='white', edgecolor='black'), 
            transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

        # Labels and legend
        plt.title(f'MVIC Torque Complexity - QIF Set {set_index}')
        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(filtered_df['time_s'], filtered_df['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator', color='firebrick')  # Label for the secondary y-axis
        plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.20), edgecolor='black')
        ax1.grid()

        # Save the figure with a unique name
        #plt.savefig(f"{results_mvic}/MVIC_Torque_complexity_QIF_set_{i}.png")

        # Show the plot
        #plt.show()
        plt.close()
        
    # Create a DataFrame from the results list
    df_qif_MVIC_CX_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvic, "QIF_MVIC_complexity_results.csv")
    df_qif_MVIC_CX_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_qif_MVIC_CX_results)


    # Cell 55
    # Initialize a list to store results
    results_list = []

    # Loop through each MVIC set and create a separate plot
    for set_index, (start_time, end_time) in qif_mvic_dict.items():
        plt.figure(figsize=(10, 6))  # Create a new figure for each MVIC set

        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)]

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} within the time range {start_time} to {end_time}. Skipping this set.")
            continue  # Skip to the next set if no data is found

        # Get the baseline torque (average of FIRST N points for robustness)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[:BASELINE_WINDOW_SIZE].mean()
        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (avg of FIRST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline
        filtered_df.loc[:, 'Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        ax1.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-', color='blue')

        # Calculate maximum value and delta peak
        max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
        min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
        delta_peak = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Reset index for the filtered DataFrame
        filtered_df.reset_index(drop=True, inplace=True)

        # Find the index of the maximum value (peak torque)
        max_index = filtered_df['Torque (Nm)'].idxmax()  # Get the index of the maximum value

        if max_index is None or max_index >= len(filtered_df):
            print(f"Warning: No valid maximum index found in {df_key}. Skipping this DataFrame.")
            continue  # Skip to the next DataFrame if no valid maximum index

        time_max = filtered_df['time_s'].iloc[max_index]  # Get the corresponding time in seconds

        # Create a primary y-axis for Torque (Nm)
        ax1 = plt.gca()
        ax1.plot(filtered_df['time_s'], filtered_df['Torque (Nm)'], marker=',', linestyle='-', color='blue')
        
        # Shade the baseline window region (FIRST N points for MVIC)
        baseline_start_time = filtered_df['time_s'].iloc[0]
        baseline_end_time = filtered_df['time_s'].iloc[BASELINE_WINDOW_SIZE - 1]
        ax1.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (n={BASELINE_WINDOW_SIZE})', zorder=0)

        # Step 1: Find the onset_torque where Stimulator first exceeds 4
        onset_index = filtered_df[filtered_df['Stimulator'] > 4.0].index.min()  # Get the first index where Stimulator exceeds 4

        if pd.isna(onset_index):
            print(f"Warning: No onset found in {df_key}. Skipping this DataFrame.")
            continue  # Skip if no onset is found

        # Calculate onset_torque as amplitude from min_torque
        onset_torque = filtered_df['Torque (Nm)'].iloc[onset_index] - min_value  # Get the corresponding Torque (Nm) minus min_torque
        onset_time = filtered_df['time_s'].iloc[onset_index]  # Get the corresponding time


        # Initialize variables to find the least variable window
        window_size = 8000  # 4 seconds at 2 kHz sampling rate
        least_variable_cv = float('inf')  # Start with infinity
        least_variable_start_index = None

        # Iterate through the DataFrame to find the least variable window
        for start_index in range(len(filtered_df) - window_size + 1):
            window_data = filtered_df['Torque (Nm)'].iloc[start_index:start_index + window_size]
            window_sd = window_data.std()
            window_mean = window_data.mean()

            # Calculate CV, avoiding division by zero
            if window_mean != 0:
                window_cv = window_sd / window_mean
            else:
                window_cv = float('inf')  # Assign infinity if mean is zero

            # Update least variable window if current CV is lower
            if window_cv < least_variable_cv:
                least_variable_cv = window_cv
                least_variable_start_index = start_index

    # Highlight the least variable window on the plot
        if least_variable_start_index is not None:
            start_time = filtered_df['time_s'].iloc[least_variable_start_index]

            # Extract the least variable window data up to the stimulation index
            end_index = min(onset_index, least_variable_start_index + window_size)
            least_variable_window_data = filtered_df['Torque (Nm)'].iloc[least_variable_start_index:end_index]

            # Calculate CV for pre_stim least variable data
            least_variable_cv_stim = least_variable_window_data.std() / least_variable_window_data.mean()

            # Highlight the adjusted least variable window
            plt.axvspan(start_time, filtered_df['time_s'].iloc[end_index], color='yellow', alpha=0.5, label='Least Variable Window (pre stim)')
            plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.77), edgecolor='black')

            # Calculate Approximate Entropy
            m = 2  # Length of sequences to compare
            r = 0.1 * np.std(least_variable_window_data)  # Tolerance level
            apen_value = approximate_entropy(least_variable_window_data, m, r)

            # Calculate Sample Entropy
            sampen_value = sample_entropy(least_variable_window_data, m, r)

            # Create 57 segment sizes ranging from 4 to 1250
            scales = np.linspace(4, 1250, 57, dtype=int)

            # Calculate DFA with the specified scales
            dfa_alpha = detrended_fluctuation_analysis(least_variable_window_data, scales)

            # Calculate Hurst exponent
            hurst_exponent = hk_exponent(least_variable_window_data)

            # Append results
            results_list.append({
                'MVIC Set': set_index,
                'Baseline Torque (Nm)': baseline_torque,
                'Max Torque (Nm)': max_value,
                'Min Torque (Nm)': min_value,
                'Delta Peak (Nm)': delta_peak,
                'Least Variable Time': filtered_df['time_s'].iloc[least_variable_start_index],
                'Least Variable CV': least_variable_cv_stim,
                'Approximate Entropy': apen_value,
                'Sample Entropy': sampen_value,
                'DFA Alpha': dfa_alpha,
                'Hurst Exponent': hurst_exponent
            })

        # Display delta peak, ApEn, SampEn, DFA, and Hurst exponent in a bounding box
        plt.text(1.05, 0.98, f'Delta Peak: {delta_peak:.2f} Nm\nPre-stim CV: {least_variable_cv_stim:.4f}\nApEn: {apen_value:.4f}\nSampEn: {sampen_value:.4f}\nDFA Alpha: {dfa_alpha:.4f}\nHurst Exponent: {hurst_exponent:.4f}' if least_variable_start_index is not None else f'Delta Peak: {delta_peak:.2f} Nm',
            bbox=dict(facecolor='white', edgecolor='black'), 
            transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

        # Labels and legend
        plt.title(f'MVIC Torque Complexity (pre stim) - QIF Set {set_index}')
        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(filtered_df['time_s'], filtered_df['Stimulator'], color='firebrick', linestyle='-', linewidth=0.5, label='Stimulator', alpha=0.7)

        # Labels and title
        ax1.set_xlabel('Time (s)')  
        ax1.set_ylabel('Torque (Nm)')  
        ax2.set_ylabel('Stimulator', color='firebrick')  # Label for the secondary y-axis
        plt.legend(loc='upper left', bbox_to_anchor=(1.05, 0.20), edgecolor='black')
        ax1.grid()

        # Save the figure with a unique name
        #plt.savefig(f"{results_mvic}/MVIC_Torque_complexity_QIF_set_stim_{i}.png")

        # Show the plot
        plt.show()
        plt.close()

    # Create a DataFrame from the results list
    df_qif_MVIC_CX_stim_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvic, "QIF_MVIC_complexity_stim_results.csv")
    df_qif_MVIC_CX_stim_results.to_csv(csv_path, index=False)

    # Display the results DataFrame
    print(df_qif_MVIC_CX_stim_results)


    # ------------------------------------------------------------------------------
    # **MVIC complexity - NMA & QIF**
    # ------------------------------------------------------------------------------


    # Cell 57
    print("NMA columns:")
    print(len(df_MVIC_CX_results.columns))
    print("QIF columns:")
    print(len(df_qif_MVIC_CX_results.columns))
    print("NMA (pre-stim) columns:")
    print(len(df_MVIC_CX_stim_results.columns))
    print("QIF (pre_stim) columns:")
    print(len(df_qif_MVIC_CX_stim_results.columns))


    # Cell 58
    # Selecting the row from df_mvic_results based on top_mvic
    df_top_mvic_cx = df_MVIC_CX_results.loc[df_MVIC_CX_results['MVIC Set'] == top_mvic]

    # Appending df_qif_mvic_results to df_top_mvic
    df_MVIC_CX_results_full = pd.concat([df_top_mvic_cx, df_qif_MVIC_CX_results], ignore_index=True)

    df_MVIC_CX_results_full['MVIC Set'] = range(len(df_MVIC_CX_results_full))

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_mvic, "QIF_MVIC_complexity_results_full.csv")
    df_MVIC_CX_results_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_mvic_results_full):")
    print(df_MVIC_CX_results_full)


    # Cell 59
    # Selecting the row from df_mvic_results based on top_mvic
    df_top_mvic_cx_stim = df_MVIC_CX_stim_results.loc[df_MVIC_CX_stim_results['MVIC Set'] == top_mvic]

    # Appending df_qif_mvic_results to df_top_mvic
    df_MVIC_CX_stim_results_full = pd.concat([df_top_mvic_cx_stim, df_qif_MVIC_CX_stim_results], ignore_index=True)

    df_MVIC_CX_stim_results_full['MVIC Set'] = range(len(df_MVIC_CX_stim_results_full))


    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_mvic, "QIF_MVIC_complexity_pre_stim_results_full.csv")
    df_MVIC_CX_stim_results_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_mvic_results_full):")
    print(df_MVIC_CX_stim_results_full)


    # Cell 60
    # Step 1: Prepare data
    X_full = np.array(range(len(df_MVIC_CX_results_full))).reshape(-1, 1)  # Full dataset including baseline
    y_full = df_MVIC_CX_results_full['Sample Entropy'].values  # Full dataset including baseline

    # Prepare data excluding the baseline
    X_no_baseline = np.array(range(1, len(df_MVIC_CX_results_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline = df_MVIC_CX_results_full['Sample Entropy'].values[1:]  # Exclude baseline value

    # Step 2: Fit linear regression for both datasets
    model_full = LinearRegression()
    model_full.fit(X_full, y_full)
    y_pred_full = model_full.predict(X_full)

    model_no_baseline = LinearRegression()
    model_no_baseline.fit(X_no_baseline, y_no_baseline)
    y_pred_no_baseline = model_no_baseline.predict(X_no_baseline)

    # Step 3: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(X_full.flatten(), y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(X_no_baseline.flatten(), y_no_baseline)[0, 1]  # No baseline correlation

    # Step 4: Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(X_full, y_full, color='black', label='Sample Entropy', s=100)
    plt.plot(X_full, y_pred_full, color='mediumseagreen', label=f'With Baseline: Slope: {model_full.coef_[0]:.2f} Nm/set\nr: {r_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline, y_no_baseline, color='gray', label='Sample Entropy Excluding Baseline', s=100)
    plt.plot(X_no_baseline, y_pred_no_baseline, color='yellowgreen', label=f'Without Baseline: Slope: {model_no_baseline.coef_[0]:.2f} Nm/set\nr: {r_no_baseline:.2f}', linestyle='-')

    plt.title('Sample Entropy - QIF Sets')
    plt.xlabel('Set')
    plt.ylabel('Sample Entropy')

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_MVIC_CX_results_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_MVIC_CX_results_full)), labels=x_ticks_labels)  # Set custom x-ticks

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Save the figure
    plt.savefig(f"{results_mvic}/MVIC_SampEn_QIF_Sets_Both_Regression_Lines.png")

    plt.show()

    # Print the slopes of the regression lines
    print(f"Slope of the regression line (with baseline): {model_full.coef_[0]:.2f} per MVIC Set")
    print(f"Correlation coefficient (r) with baseline: {r_full:.2f}")
    print(f"Slope of the regression line (without baseline): {model_no_baseline.coef_[0]:.2f} per MVIC Set")
    print(f"Correlation coefficient (r) without baseline: {r_no_baseline:.2f}")


    # Cell 61
    # Step 1: Prepare data
    X_full = np.array(range(len(df_MVIC_CX_stim_results_full))).reshape(-1, 1)  # Full dataset including baseline
    y_full = df_MVIC_CX_stim_results_full['Sample Entropy'].values  # Full dataset including baseline

    # Prepare data excluding the baseline
    X_no_baseline = np.array(range(1, len(df_MVIC_CX_stim_results_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline = df_MVIC_CX_stim_results_full['Sample Entropy'].values[1:]  # Exclude baseline value

    # Step 2: Fit linear regression for both datasets
    model_full = LinearRegression()
    model_full.fit(X_full, y_full)
    y_pred_full = model_full.predict(X_full)

    model_no_baseline = LinearRegression()
    model_no_baseline.fit(X_no_baseline, y_no_baseline)
    y_pred_no_baseline = model_no_baseline.predict(X_no_baseline)

    # Step 3: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(X_full.flatten(), y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(X_no_baseline.flatten(), y_no_baseline)[0, 1]  # No baseline correlation

    # Step 4: Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(X_full, y_full, color='black', label='Sample Entropy', s=100)
    plt.plot(X_full, y_pred_full, color='mediumseagreen', label=f'With Baseline: Slope: {model_full.coef_[0]:.2f} Nm/set\nr: {r_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline, y_no_baseline, color='gray', label='Sample Entropy Excluding Baseline', s=100)
    plt.plot(X_no_baseline, y_pred_no_baseline, color='yellowgreen', label=f'Without Baseline: Slope: {model_no_baseline.coef_[0]:.2f} Nm/set\nr: {r_no_baseline:.2f}', linestyle='-')

    plt.title('Sample Entropy (pre-stim) - QIF Sets')
    plt.xlabel('Set')
    plt.ylabel('Sample Entropy')

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_MVIC_CX_stim_results_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_MVIC_CX_stim_results_full)), labels=x_ticks_labels)  # Set custom x-ticks

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Save the figure
    plt.savefig(f"{results_mvic}/MVIC_SampEn_pre_stim_QIF_Sets_Both_Regression_Lines.png")

    plt.show()

    # Print the slopes of the regression lines
    print(f"Slope of the regression line (with baseline): {model_full.coef_[0]:.2f} per MVIC Set")
    print(f"Correlation coefficient (r) with baseline: {r_full:.2f}")
    print(f"Slope of the regression line (without baseline): {model_no_baseline.coef_[0]:.2f} per MVIC Set")
    print(f"Correlation coefficient (r) without baseline: {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # MVIC peak torque and RTD results - NMA & QIF
    # ------------------------------------------------------------------------------


    # Cell 63
    print(df_MVIC_results)
    print()
    print("columns:")
    print(len(df_MVIC_results.columns))


    # Cell 64
    print(df_qif_MVIC_results)
    print()
    print("columns:")
    print(len(df_qif_MVIC_results.columns))


    # Cell 65
    # Selecting the row from df_mvic_results based on top_mvic
    df_top_mvic = df_MVIC_results.loc[df_MVIC_results['MVIC Set'] == top_mvic]

    # Appending df_qif_mvic_results to df_top_mvic
    df_MVIC_results_full = pd.concat([df_top_mvic, df_qif_MVIC_results], ignore_index=True)

    df_MVIC_results_full['MVIC Set'] = range(len(df_MVIC_results_full))


    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_mvic, "QIF_MVIC_results_full.csv")
    df_MVIC_results_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_mvic_results_full):")
    print(df_MVIC_results_full)


    # Cell 66
    # Step 1: Prepare data
    X_full = np.array(range(len(df_MVIC_results_full))).reshape(-1, 1)  # Full dataset including baseline
    y_full = df_MVIC_results_full['Delta Peak Torque (Nm)'].values  # Full dataset including baseline

    # Prepare data excluding the baseline
    X_no_baseline = np.array(range(1, len(df_MVIC_results_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline = df_MVIC_results_full['Delta Peak Torque (Nm)'].values[1:]  # Exclude baseline value

    # Step 2: Fit linear regression for both datasets
    model_full = LinearRegression()
    model_full.fit(X_full, y_full)
    y_pred_full = model_full.predict(X_full)

    model_no_baseline = LinearRegression()
    model_no_baseline.fit(X_no_baseline, y_no_baseline)
    y_pred_no_baseline = model_no_baseline.predict(X_no_baseline)

    # Step 3: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(X_full.flatten(), y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(X_no_baseline.flatten(), y_no_baseline)[0, 1]  # No baseline correlation

    # Step 4: Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(X_full, y_full, color='black', label='MVIC Torque (Nm)', s=100)
    plt.plot(X_full, y_pred_full, color='mediumseagreen', label=f'With Baseline: Slope: {model_full.coef_[0]:.2f} Nm/set\nr: {r_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline, y_no_baseline, color='gray', label='MVIC Torque (Nm) Excluding Baseline', s=100)
    plt.plot(X_no_baseline, y_pred_no_baseline, color='yellowgreen', label=f'Without Baseline: Slope: {model_no_baseline.coef_[0]:.2f} Nm/set\nr: {r_no_baseline:.2f}', linestyle='-')

    plt.title('MVIC Peak Torque - QIF Sets')
    plt.xlabel('Set')
    plt.ylabel('Torque (Nm)')

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_MVIC_results_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_MVIC_results_full)), labels=x_ticks_labels)  # Set custom x-ticks

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Save the figure
    plt.savefig(f"{results_mvic}/MVIC_peak_torque_QIF_Sets_Both_Regression_Lines.png")

    plt.show()

    # Print the slopes of the regression lines
    print(f"Slope of the regression line (with baseline): {model_full.coef_[0]:.2f} Nm per MVIC Set")
    print(f"Correlation coefficient (r) with baseline: {r_full:.2f}")
    print(f"Slope of the regression line (without baseline): {model_no_baseline.coef_[0]:.2f} Nm per MVIC Set")
    print(f"Correlation coefficient (r) without baseline: {r_no_baseline:.2f}")


    # Cell 67
    # Prepare data for the first plot (20%-80% Torque rate)
    X_full = np.array(range(len(df_MVIC_results_full))).reshape(-1, 1)  # Full dataset including baseline
    y_20_80 = df_MVIC_results_full['20%-80% Torque rate (Nm/s)'].values  # 20%-80% Torque rate values

    # Fit linear regression for 20%-80% including baseline
    model_20_80_full = LinearRegression()
    model_20_80_full.fit(X_full, y_20_80)
    y_pred_20_80_full = model_20_80_full.predict(X_full)

    # Prepare data excluding the baseline for 20%-80%
    X_no_baseline_20_80 = np.array(range(1, len(df_MVIC_results_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline_20_80 = df_MVIC_results_full['20%-80% Torque rate (Nm/s)'].values[1:]  # Exclude baseline value

    # Fit linear regression for 20%-80% excluding baseline
    model_20_80_no_baseline = LinearRegression()
    model_20_80_no_baseline.fit(X_no_baseline_20_80, y_no_baseline_20_80)
    y_pred_20_80_no_baseline = model_20_80_no_baseline.predict(X_no_baseline_20_80)

    # Calculate correlation coefficients
    r_20_80_full = np.corrcoef(X_full.flatten(), y_20_80)[0, 1]
    r_20_80_no_baseline = np.corrcoef(X_no_baseline_20_80.flatten(), y_no_baseline_20_80)[0, 1]

    # Prepare data for the second plot (10%-90% Torque rate)
    y_10_90 = df_MVIC_results_full['10%-90% Torque rate (Nm/s)'].values  # 10%-90% Torque rate values

    # Fit linear regression for 10%-90% including baseline
    model_10_90_full = LinearRegression()
    model_10_90_full.fit(X_full, y_10_90)
    y_pred_10_90_full = model_10_90_full.predict(X_full)

    # Prepare data excluding the baseline for 10%-90%
    X_no_baseline_10_90 = np.array(range(1, len(df_MVIC_results_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline_10_90 = df_MVIC_results_full['10%-90% Torque rate (Nm/s)'].values[1:]  # Exclude baseline value

    # Fit linear regression for 10%-90% excluding baseline
    model_10_90_no_baseline = LinearRegression()
    model_10_90_no_baseline.fit(X_no_baseline_10_90, y_no_baseline_10_90)
    y_pred_10_90_no_baseline = model_10_90_no_baseline.predict(X_no_baseline_10_90)

    # Calculate correlation coefficients
    r_10_90_full = np.corrcoef(X_full.flatten(), y_10_90)[0, 1]
    r_10_90_no_baseline = np.corrcoef(X_no_baseline_10_90.flatten(), y_no_baseline_10_90)[0, 1]

    # Creating subplots with 1 row and 2 columns
    plt.figure(figsize=(12, 6))

    # First subplot for 20%-80% Torque rate
    plt.subplot(1, 2, 1)
    plt.scatter(X_full, y_20_80, color='black', label='RTD (20%-80% PT)', s=100)
    plt.plot(X_full, y_pred_20_80_full, color='teal', label=f'With Baseline: Slope: {model_20_80_full.coef_[0]:.2f} Nm.s^-^1/set\nr: {r_20_80_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline_20_80, y_no_baseline_20_80, color='gray', label='RTD (20%-80% PT) Excluding Baseline', s=100)
    plt.plot(X_no_baseline_20_80, y_pred_20_80_no_baseline, color='paleturquoise', label=f'Without Baseline: Slope: {model_20_80_no_baseline.coef_[0]:.2f} Nm.s^-^1/set\nr: {r_20_80_no_baseline:.2f}', linestyle='-')
    plt.title('RTD (20%-80% PT) - QIF Sets')
    plt.xlabel('Set')
    plt.ylabel('RTD (Nm/s)')

    # Customizing x-ticks for the first subplot
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_MVIC_results_full))]
    plt.xticks(ticks=np.arange(len(df_MVIC_results_full)), labels=x_ticks_labels)

    plt.grid(True)
    plt.legend()

    # Second subplot for 10%-90% Torque rate
    plt.subplot(1, 2, 2)
    plt.scatter(X_full, y_10_90, color='black', label='RTD (10%-90% PT)', s=100)
    plt.plot(X_full, y_pred_10_90_full, color='orange', label=f'With Baseline: Slope: {model_10_90_full.coef_[0]:.2f} Nm.s^-^1/set\nr: {r_10_90_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline_10_90, y_no_baseline_10_90, color='gray', label='RTD (10%-90% PT) Excluding Baseline', s=100)
    plt.plot(X_no_baseline_10_90, y_pred_10_90_no_baseline, color='tan', label=f'Without Baseline: Slope: {model_10_90_no_baseline.coef_[0]:.2f} Nm.s^-^1/set\nr: {r_10_90_no_baseline:.2f}', linestyle='-')
    plt.title('RTD (10%-90% PT) - QIF Sets')
    plt.xlabel('Set')
    plt.ylabel('RTD (Nm/s)')

    # Customizing x-ticks for the second subplot
    plt.xticks(ticks=np.arange(len(df_MVIC_results_full)), labels=x_ticks_labels)

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # Save the figure
    plt.savefig(f"{results_mvic}/RTD_QIF_Sets_Both_Regression_Lines.png")

    plt.show()

    # Print the slopes of the regression lines
    print(f"Slope of the 20%-80% regression line (with baseline): {model_20_80_full.coef_[0]:.2f} Nm.s^-^1 per MVIC Set")
    print(f"Correlation coefficient (r) for 20%-80% (with baseline): {r_20_80_full:.2f}")
    print(f"Slope of the 20%-80% regression line (without baseline): {model_20_80_no_baseline.coef_[0]:.2f} Nm.s^-^1 per MVIC Set")
    print(f"Correlation coefficient (r) for 20%-80% (without baseline): {r_20_80_no_baseline:.2f}")
    print(f"Slope of the 10%-90% regression line (with baseline): {model_10_90_full.coef_[0]:.2f} Nm.s^-^1 per MVIC Set")
    print(f"Correlation coefficient (r) for 10%-90% (with baseline): {r_10_90_full:.2f}")
    print(f"Slope of the 10%-90% regression line (without baseline): {model_10_90_no_baseline.coef_[0]:.2f} Nm.s^-^1 per MVIC Set")
    print(f"Correlation coefficient (r) for 10%-90% (without baseline): {r_10_90_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # ITT
    # ------------------------------------------------------------------------------


    # Cell 69
    # Initialize a list to hold ITT time ranges
    ITT_time_ranges = []

    # Extract ITT start and end times
    i = 1  # Start with ITT_1
    while True:
        start_comment = f'ITT_{i}_start'
        end_comment = f'ITT_{i}_end'

        # Get the start and end times
        start_time_row = df_qif_comments.loc[df_qif_comments['comments'] == start_comment, 'time_s']
        end_time_row = df_qif_comments.loc[df_qif_comments['comments'] == end_comment, 'time_s']

        # Check if the start and end times exist
        if not start_time_row.empty and not end_time_row.empty:
            start_time = start_time_row.values[0]
            end_time = end_time_row.values[0]
            ITT_time_ranges.append((start_time, end_time))  # Store the time range as a tuple
            i += 1  # Move to the next ITT segment
        else:
            break  # Exit the loop if no more ITT segments are found

    # Now ITT_time_ranges contains the start and end times for each ITT segment
    print("ITT Time Ranges (seconds):", ITT_time_ranges)

    # Initialize a dictionary to associate ITT time ranges with QIF set indices
    qif_itt_dict = {}

    # Extract QIF set indices and associate them with ITT time ranges
    for index, (start_time, end_time) in enumerate(ITT_time_ranges):
        # Assuming the QIF set index corresponds to the ITT segment number
        qif_set_index = index + 1  # Create a set index like 'set_1', 'set_2', etc.
        qif_itt_dict[qif_set_index] = (start_time, end_time)  # Associate the time range with the set index

    # Now qif_itt_dict contains the associations
    print("QIF ITT Dictionary:", qif_itt_dict)


    # Cell 70 (FIXED)
    # Loop through each ITT set and create a separate plot
    for set_index, (start_time, end_time) in qif_itt_dict.items():

        # Filter first (CRITICAL FIX)
        df_itt = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)].copy()

        # Skip if empty after filtering
        if df_itt.empty:
            print(
                f"⚠️ Skipping {set_index} — empty after filtering "
                f"({float(start_time):.3f} to {float(end_time):.3f}). "
                f"df_qif time range = {df_qif['time_s'].min():.3f}–{df_qif['time_s'].max():.3f}"
            )
            continue

        plt.figure(figsize=(10, 6))  # Create a new figure for each ITT set

        # Create the primary axis for Torque
        ax1 = plt.gca()
        ax1.plot(
            df_itt['time_s'],
            df_itt['Torque (Nm)'],
            marker=',',
            linestyle='-',
            label='Torque (Nm)',
            color='blue'
        )

        # Shade the baseline window region (LAST N points for ITT to avoid residual MVIC torque)
        n = min(BASELINE_WINDOW_SIZE, len(df_itt))  # SAFE FIX
        baseline_start_time = df_itt['time_s'].iloc[-n]
        baseline_end_time = df_itt['time_s'].iloc[-1]

        ax1.axvspan(
            baseline_start_time,
            baseline_end_time,
            alpha=0.25,
            color='sandybrown',
            label=f'Baseline Window (LAST {n} pts)',
            zorder=0
        )

        # Create a secondary y-axis for Stimulator
        ax2 = ax1.twinx()
        ax2.plot(
            df_itt['time_s'],
            df_itt['Stimulator'],
            color='firebrick',
            linestyle='-',
            label='Stimulator',
            alpha=0.7,
            linewidth=0.5
        )

        # Labels and title
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Torque (Nm)', color='blue')
        ax2.set_ylabel('Stimulator', color='firebrick')
        plt.title(f'ITT - QIF Set {set_index}')
        ax1.grid()

        # Legends for both axes
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_itt}/ITT_QIF_Set_{set_index}.png")

        plt.show()



    # Cell 71 (FIXED) - QIF ITT Analysis (LAST N pts baseline + robust stim detection)
    results_list = []

    for mvic_set_num, (set_index, (start_time, end_time)) in enumerate(qif_itt_dict.items(), start=1):

        # Filter first
        df_itt = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)].copy()

        # Skip if empty after filtering
        if df_itt.empty:
            print(
                f"⚠️ Skipping {set_index} — DataFrame is empty after filtering "
                f"({float(start_time):.3f} to {float(end_time):.3f}). "
                f"df_qif time range = {df_qif['time_s'].min():.3f}–{df_qif['time_s'].max():.3f}"
            )
            continue

        # Robust stimulation detection (avoid .index.min() None/nan trap)
        stim_mask = df_itt['Stimulator'] > 4.0
        if not stim_mask.any():
            print(f"⚠️ Warning: No 'Stimulator' values exceed 4.0 in {set_index}.")
            continue

        first_exceed_index = df_itt.index[stim_mask][0]
        reference_time = float(df_itt.loc[first_exceed_index, 'time_s'])

        # Define time windows for peak torque search
        time_windows = {
            'Db_100': (reference_time, reference_time + 0.1),       # 0–0.1 s
            'Db_10':  (reference_time + 1.9, reference_time + 2.2), # 1.9–2.2 s
            'Qtp':    (reference_time + 3.9, reference_time + 4.2)  # 3.9–4.2 s
        }

        # Baseline torque from LAST N points (safe if segment short)
        n = min(BASELINE_WINDOW_SIZE, len(df_itt))
        baseline_torque = df_itt['Torque (Nm)'].iloc[-n:].mean()

        print(f"Baseline torque for {set_index}: {baseline_torque:.2f} Nm (LAST {n} pts)")

        # For each stimulation type, find amplitude (max-min) in the defined window
        for stimulation in stimulations:
            if stimulation not in time_windows:
                print(f"⚠️ Warning: stimulation '{stimulation}' not in time_windows keys: {list(time_windows.keys())}")
                continue

            time_window_start, time_window_end = time_windows[stimulation]

            window_df = df_itt[
                (df_itt['time_s'] >= time_window_start) &
                (df_itt['time_s'] <= time_window_end)
            ]

            if window_df.empty:
                print(f"⚠️ Warning: No data in window for {set_index} | {stimulation} "
                      f"({time_window_start:.3f}–{time_window_end:.3f} s).")
                continue

            min_torque = window_df['Torque (Nm)'].min()
            max_torque = window_df['Torque (Nm)'].max()
            amplitude_torque = max_torque - min_torque

            results_list.append({
                'MVIC Set': str(mvic_set_num),
                'Stimulation Type': stimulation,
                'Normalized Peak Torque (Nm)': amplitude_torque,
                'Min Torque (Nm)': min_torque,
                'Max Torque (Nm)': max_torque,
                'Baseline Torque (Nm)': baseline_torque
            })

    df_qif_ITT_results = pd.DataFrame(results_list)

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_itt, "QIF_ITT_results.csv")
    df_qif_ITT_results.to_csv(csv_path, index=False)

    print(df_qif_ITT_results)

    # ------------------------------------------------------------------------------
    # Db100 - QIF sets (decrease should indicate increasing fatigue of high frequency MUs)
    # ------------------------------------------------------------------------------

    # Cell 73
    print(df_ITT_results)


    # Cell 74
    # Step 1: Filter the DataFrame for Db_100
    df_db_100 = df_ITT_results[df_ITT_results['Stimulation Type'] == 'Db_100']

    # Step 2: Select relevant columns
    df_db_100 = df_db_100[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_db_100.rename(columns={'Normalized Peak Torque (Nm)': 'Db_100 Torque (Nm)'}, inplace=True)

    # Display the new DataFrame
    print(df_db_100)


    # Cell 75
    # Step 1: Filter the DataFrame for Db_100
    df_qif_db_100 = df_qif_ITT_results[df_qif_ITT_results['Stimulation Type'] == 'Db_100']

    # Step 2: Select relevant columns
    df_qif_db_100 = df_qif_db_100[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_qif_db_100.rename(columns={'Normalized Peak Torque (Nm)': 'Db_100 Torque (Nm)'}, inplace=True)

    # Update the 'MVIC Set' column to be integers 1, 2, 3
    df_qif_db_100['MVIC Set'] = range(1, len(df_qif_db_100) + 1)

    # Display the new DataFrame
    print(df_qif_db_100)


    # Cell 76
    print(top_mvic)


    # Cell 77
    # Ensure 'MVIC Set' is of integer type
    df_db_100['MVIC Set'] = df_db_100['MVIC Set'].astype(int)

    # Create a new DataFrame based on the condition 'MVIC Set' == top_mvic
    df_top_db_100 = df_db_100.loc[df_db_100['MVIC Set'] == top_mvic]

    print(df_top_db_100)


    # Cell 78
    # Step 3: Appending the selected row to df_qif_db_100
    df_db_100_full = pd.concat([df_top_db_100, df_qif_db_100], ignore_index=True)

    # Step 4: Reindexing the 'MVIC Set' column to start from 0
    df_db_100_full['MVIC Set'] = range(len(df_db_100_full))

    # Display the appended DataFrame
    print("Appended DataFrame (df_db_100_full):")
    print(df_db_100_full)


    # Cell 79
    # Step 1: Prepare data
    X_full = np.array(range(len(df_db_100_full))).reshape(-1, 1)  # Full dataset including baseline
    y_full = df_db_100_full['Db_100 Torque (Nm)'].values  # Full dataset including baseline

    # Prepare data excluding the baseline
    X_no_baseline = np.array(range(1, len(df_db_100_full))).reshape(-1, 1)  # Exclude baseline
    y_no_baseline = df_db_100_full['Db_100 Torque (Nm)'].values[1:]  # Exclude baseline value

    # Step 2: Fit linear regression for both datasets
    model_full = LinearRegression()
    model_full.fit(X_full, y_full)
    y_pred_full = model_full.predict(X_full)

    model_no_baseline = LinearRegression()
    model_no_baseline.fit(X_no_baseline, y_no_baseline)
    y_pred_no_baseline = model_no_baseline.predict(X_no_baseline)

    # Step 3: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(X_full.flatten(), y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(X_no_baseline.flatten(), y_no_baseline)[0, 1]  # No baseline correlation

    # Step 4: Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(X_full, y_full, color='black', label='Db_100 Torque (Nm)', s=100)
    plt.plot(X_full, y_pred_full, color='darkolivegreen', label=f'With Baseline: Slope: {model_full.coef_[0]:.2f} Nm/set\nr: {r_full:.2f}', linestyle='-')
    plt.scatter(X_no_baseline, y_no_baseline, color='gray', label='Db_100 Torque (Nm) Excluding Baseline', s=100)
    plt.plot(X_no_baseline, y_pred_no_baseline, color='royalblue', label=f'Without Baseline: Slope: {model_no_baseline.coef_[0]:.2f} Nm/set\nr: {r_no_baseline:.2f}', linestyle='-')

    plt.title('Db_100 Torque - QIF Sets')
    plt.xlabel('QIF Set')
    plt.ylabel('Torque (Nm)')

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_db_100_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_db_100_full)), labels=x_ticks_labels)  # Set custom x-ticks

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_itt}/Db_100_QIF_Sets.png")

    plt.show()

    # Print the slopes of the regression lines
    print(f"Slope of the regression line (including baseline): {model_full.coef_[0]:.2f} Nm per QIF Set")
    print(f"Slope of the regression line (excluding baseline): {model_no_baseline.coef_[0]:.2f} Nm per QIF Set")
    print(f"Correlation coefficient (including baseline): {r_full:.2f}")
    print(f"Correlation coefficient (excluding baseline): {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # Db10:Db100 ratio - QIF sets (decrease should indicate increasing fatigue of low frequency MUs)
    # ------------------------------------------------------------------------------


    # Cell 81
    # Step 1: Filter the DataFrame for Db_10
    df_db_10 = df_ITT_results[df_ITT_results['Stimulation Type'] == 'Db_10']

    # Step 2: Select relevant columns
    df_db_10 = df_db_10[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_db_10.rename(columns={'Normalized Peak Torque (Nm)': 'Db_10 Torque (Nm)'}, inplace=True)

    # Display the new DataFrame
    print(df_db_10)


    # Cell 82
    # Ensure 'MVIC Set' is of integer type
    df_db_10['MVIC Set'] = df_db_10['MVIC Set'].astype(int)

    # Create a new DataFrame based on the condition 'MVIC Set' == top_mvic
    df_top_db_10 = df_db_10.loc[df_db_10['MVIC Set'] == top_mvic]

    print(df_top_db_10)


    # Cell 83
    # Step 1: Filter the DataFrame for Db_10
    df_qif_db_10 = df_qif_ITT_results[df_qif_ITT_results['Stimulation Type'] == 'Db_10']

    # Step 2: Select relevant columns
    df_qif_db_10 = df_qif_db_10[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_qif_db_10.rename(columns={'Normalized Peak Torque (Nm)': 'Db_10 Torque (Nm)'}, inplace=True)

    # Update the 'MVIC Set' column to be integers 1, 2, 3
    df_qif_db_10['MVIC Set'] = range(1, len(df_qif_db_10) + 1)

    # Display the new DataFrame
    print(df_qif_db_10)


    # Cell 84
    top_mvic_index = df_MVIC_results['Delta Peak Torque (Nm)'].idxmax()
    top_mvic = df_MVIC_results.loc[top_mvic_index, 'MVIC Set']

    # Selecting the row from df_db_10 based on top_mvic
    df_top_db_10 = df_db_10.loc[df_db_10['MVIC Set'] == top_mvic]

    # Appending df_top_db_10 to df_db_10
    df_db_10_full = pd.concat([df_top_db_10, df_qif_db_10], ignore_index=True)

    df_db_10_full['MVIC Set'] = range(len(df_db_10_full))

    # Display the appended DataFrame
    print("Appended DataFrame:")
    print(df_db_10_full)


    # Cell 85
    # Step 2: Merge the two DataFrames on 'MVIC Set'
    merged_df = pd.merge(df_db_10_full, df_db_100_full, on='MVIC Set', suffixes=('_Db_10', '_Db_100'))

    # Step 3: Calculate the ratio
    merged_df['Db10:Db100'] = merged_df['Db_10 Torque (Nm)'] / merged_df['Db_100 Torque (Nm)']

    # Step 4: Create the new DataFrame with relevant columns
    df_db_10_db_100 = merged_df

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_itt, "QIF_db_10_db_100_results.csv")
    df_db_10_db_100.to_csv(csv_path, index=False)

    # Display the new DataFrame
    print(df_db_10_db_100)


    # Cell 86
    # Step 1: Prepare data for fitting
    x_full = np.arange(len(df_db_10_db_100))  # Create an array for the x-axis (0, 1, 2, ..., n-1)
    y_full = df_db_10_db_100['Db10:Db100'].values  # Get the ratio values

    # Prepare data excluding the baseline
    x_no_baseline = np.arange(1, len(df_db_10_db_100))  # Exclude the first index (baseline)
    y_no_baseline = df_db_10_db_100['Db10:Db100'].values[1:]  # Exclude the baseline value

    # Step 2: Create a scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df_db_10_db_100['MVIC Set'][0], y_full[0], color='black', label='Baseline (Db_10 / Db_100 Ratio)', s=100)  # Baseline point
    plt.scatter(df_db_10_db_100['MVIC Set'][1:], y_no_baseline, color='gray', label='Db_10 / Db_100 Ratio (Excluding Baseline)', s=100)  # Other points

    # Step 3: Fit a line to the full dataset
    slope_full, intercept_full = np.polyfit(x_full, y_full, 1)  # Linear fit (1st degree polynomial)
    line_full = slope_full * x_full + intercept_full  # Calculate the line of best fit

    # Fit a line to the dataset excluding the baseline
    slope_no_baseline, intercept_no_baseline = np.polyfit(x_no_baseline, y_no_baseline, 1)  # Linear fit
    line_no_baseline = slope_no_baseline * x_no_baseline + intercept_no_baseline  # Calculate the line of best fit

    # Step 4: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(x_full, y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(x_no_baseline, y_no_baseline)[0, 1]  # No baseline correlation

    # Step 5: Plot the lines of best fit
    plt.plot(df_db_10_db_100['MVIC Set'], line_full, color='darkolivegreen', linestyle='-', 
             label=f'With Baseline: Slope: {slope_full:.2f} ratio/set\nr: {r_full:.2f}')
    plt.plot(df_db_10_db_100['MVIC Set'][1:], line_no_baseline, color='royalblue', linestyle='-', 
             label=f'Without Baseline: Slope: {slope_no_baseline:.2f} ratio/set\nr: {r_no_baseline:.2f}')

    # Step 6: Add labels and title
    plt.xlabel('QIF Set')
    plt.ylabel('Db10:Db100')
    plt.title('Db10:Db100 Torque - QIF Sets')

    # Adjust legend position
    plt.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), borderaxespad=0)

    plt.grid(True)

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_db_10_db_100))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_db_10_db_100)), labels=x_ticks_labels)  # Set custom x-ticks

    # Step 7: Show the plot
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_itt}/Db_10_to_Db_100_QIF_Sets.png")

    plt.show()

    # Print the slopes and correlation coefficients
    print(f"Slope of the regression line (including baseline): {slope_full:.2f} ratio/set")
    print(f"Slope of the regression line (excluding baseline): {slope_no_baseline:.2f} ratio/set")
    print(f"Correlation coefficient (including baseline): {r_full:.2f}")
    print(f"Correlation coefficient (excluding baseline): {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # Potentiated Twitch (Qtp) - QIF Sets
    # ------------------------------------------------------------------------------


    # Cell 88
    # Step 1: Filter the DataFrame for Qtp
    df_Qtp = df_ITT_results[df_ITT_results['Stimulation Type'] == 'Qtp']

    # Step 2: Select relevant columns
    df_Qtp = df_Qtp[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_Qtp.rename(columns={'Normalized Peak Torque (Nm)': 'Qtp Torque (Nm)'}, inplace=True)

    # Display the new DataFrame
    print(df_Qtp)


    # Cell 89
    # Ensure 'MVIC Set' is of integer type
    df_Qtp['MVIC Set'] = df_Qtp['MVIC Set'].astype(int)

    # Create a new DataFrame based on the condition 'MVIC Set' == top_mvic
    df_top_Qtp = df_Qtp.loc[df_Qtp['MVIC Set'] == top_mvic]

    print(df_top_Qtp)


    # Cell 90
    # Step 1: Filter the DataFrame for Qtp
    df_qif_Qtp = df_qif_ITT_results[df_qif_ITT_results['Stimulation Type'] == 'Qtp']

    # Step 2: Select relevant columns
    df_qif_Qtp = df_qif_Qtp[['MVIC Set', 'Normalized Peak Torque (Nm)']]

    # Step 3: Rename columns for clarity
    df_qif_Qtp.rename(columns={'Normalized Peak Torque (Nm)': 'Qtp Torque (Nm)'}, inplace=True)

    # Update the 'MVIC Set' column to be integers 1, 2, 3
    df_qif_Qtp['MVIC Set'] = range(1, len(df_qif_Qtp) + 1)

    # Display the new DataFrame
    print(df_qif_Qtp)


    # Cell 91
    # Appending df_qif_UT_results to df_UT_results
    df_Qtp_full = pd.concat([df_top_Qtp, df_qif_Qtp], ignore_index=True)

    df_Qtp_full['MVIC Set'] = range(len(df_Qtp_full))

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_ut_qtp, "QIF_Qtp_results.csv")
    df_Qtp_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_Qtp_full):")
    print(df_Qtp_full)


    # Cell 92
    # Step 1: Prepare data for fitting
    x_full = df_Qtp_full['MVIC Set'].values  # Use the 'MVIC Set' column for the x-axis
    y_full = df_Qtp_full['Qtp Torque (Nm)'].values  # Get the torque values

    # Prepare data excluding the baseline
    x_no_baseline = x_full[1:]  # Exclude the first index (baseline)
    y_no_baseline = y_full[1:]  # Exclude the baseline value

    # Step 2: Create a scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(x_full[0], y_full[0], color='black', label='Baseline (Qtp Torque)', s=100)  # Baseline point
    plt.scatter(x_full[1:], y_full[1:], color='gray', label='Qtp Torque (Nm) Excluding Baseline', s=100)  # Other points

    # Step 3: Fit a line to the full dataset
    slope_full, intercept_full = np.polyfit(x_full, y_full, 1)  # Linear fit (1st degree polynomial)
    line_full = slope_full * x_full + intercept_full  # Calculate the line of best fit

    # Fit a line to the dataset excluding the baseline
    slope_no_baseline, intercept_no_baseline = np.polyfit(x_no_baseline, y_no_baseline, 1)  # Linear fit
    line_no_baseline = slope_no_baseline * x_no_baseline + intercept_no_baseline  # Calculate the line of best fit

    # Step 4: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(x_full, y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(x_no_baseline, y_no_baseline)[0, 1]  # No baseline correlation

    # Step 5: Plot the lines of best fit
    plt.plot(x_full, line_full, color='darkseagreen', linestyle='-', 
             label=f'With Baseline: Slope: {slope_full:.2f} Nm/set\nr: {r_full:.2f}')
    plt.plot(x_no_baseline, line_no_baseline, color='olive', linestyle='-', 
             label=f'Without Baseline: Slope: {slope_no_baseline:.2f} Nm/set\nr: {r_no_baseline:.2f}')

    # Step 6: Add labels and title
    plt.xlabel('MVIC Set')
    plt.ylabel('Torque (Nm)')
    plt.title('Potentiated Twitch (Qtp) - QIF Sets')

    # Adjust legend position
    plt.legend(loc='upper right', bbox_to_anchor=(0.65, 0.25), borderaxespad=0)

    plt.grid(True)

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_Qtp_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_Qtp_full)), labels=x_ticks_labels)  # Set custom x-ticks

    # Step 7: Show the plot
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_ut_qtp}/Qtp_Torque_QIF_Sets.png")

    plt.show()

    # Print the slopes and correlation coefficients
    print(f"Slope of the regression line (including baseline): {slope_full:.2f} Nm per MVIC Set")
    print(f"Slope of the regression line (excluding baseline): {slope_no_baseline:.2f} Nm per MVIC Set")
    print(f"Correlation coefficient (including baseline): {r_full:.2f}")
    print(f"Correlation coefficient (excluding baseline): {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # % Voluntary activation calculation - QIF sets (Brownstein et al. 2022)
    # ------------------------------------------------------------------------------


    # Cell 97
    print(df_pct_VA_results)


    # Cell 98
    # Ensure 'MVIC Set' is of integer type
    df_pct_VA_results['MVIC Set'] = df_pct_VA_results['MVIC Set'].astype(int)

    # Create a new DataFrame based on the condition 'MVIC Set' == top_mvic
    df_top_va = df_pct_VA_results.loc[df_pct_VA_results['MVIC Set'] == top_mvic]

    print(df_top_va)


    # Cell 99
    # Step 1: Filter df_mvic_results for relevant columns and MVIC Sets
    df_qif_MVIC_filtered = df_qif_MVIC_results[['Superimposed Twitch (Nm)', 'Onset Torque (Nm)', 'Delta Peak Torque (Nm)', 'MVIC Set']].copy()

    # Step 2: Filter df_itt_results for relevant columns and Db_100 values
    df_qif_ITT_filtered = df_qif_ITT_results[df_qif_ITT_results['Stimulation Type'] == 'Db_100'][['Normalized Peak Torque (Nm)', 'MVIC Set']].copy()

    # Step 3: Ensure 'MVIC Set' is of the same dtype in both DataFrames
    df_qif_MVIC_filtered['MVIC Set'] = df_qif_MVIC_filtered['MVIC Set'].astype(str)
    df_qif_ITT_filtered['MVIC Set'] = df_qif_ITT_filtered['MVIC Set'].astype(str)

    # Step 4: Merge the two DataFrames on 'MVIC Set'
    df_qif_VA_calculation = pd.merge(df_qif_MVIC_filtered, df_qif_ITT_filtered, on='MVIC Set', how='inner')

    # Step 5: Rename the column 'Normalized Peak Torque (Nm)' to 'Db_100 Torque (Nm)'
    df_qif_VA_calculation.rename(columns={'Normalized Peak Torque (Nm)': 'Db_100 Torque (Nm)'}, inplace=True)

    # Display the resulting DataFrame
    df_qif_VA_calculation.reset_index(drop=True, inplace=True)
    print(df_qif_VA_calculation)


    # Cell 100
    # Use 'Db_100 Torque (Nm)' directly in the calculation

    # Step 6: Calculate %VA_corrected
    df_qif_VA_calculation['%VA_corrected'] = (
        1 - (
            df_qif_VA_calculation['Superimposed Twitch (Nm)'] / 
            (df_qif_VA_calculation['Onset Torque (Nm)'] / df_qif_VA_calculation['Delta Peak Torque (Nm)'])  # Adjusted to use Onset Torque
        ) / 
        df_qif_VA_calculation['Db_100 Torque (Nm)']  # Use the renamed column
    ) * 100

    # Step 7: Create a new DataFrame with the results
    df_qif_pct_VA_results = df_qif_VA_calculation[['MVIC Set', '%VA_corrected']].copy()

    # Display the results DataFrame
    print(df_qif_pct_VA_results)


    # Cell 101
    # Appending df_qif_UT_results to df_UT_results
    df_pct_VA_full = pd.concat([df_top_va, df_qif_pct_VA_results], ignore_index=True)

    df_pct_VA_full['MVIC Set'] = range(len(df_pct_VA_full))

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_fatigue, "QIF_%VA_results.csv")
    df_pct_VA_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_pct_va_full):")
    print(df_pct_VA_full)


    # Cell 102
    # Step 1: Prepare data for fitting
    x_full = df_pct_VA_full['MVIC Set'].values  # Use the 'MVIC Set' column for the x-axis
    y_full = df_pct_VA_full['%VA_corrected'].values  # Get the % Voluntary Activation values

    # Prepare data excluding the baseline
    x_no_baseline = x_full[1:]  # Exclude the first index (baseline)
    y_no_baseline = y_full[1:]  # Exclude the baseline value

    # Step 2: Create a scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(x_full[0], y_full[0], color='black', label='Baseline (% Voluntary Activation)', s=100)  # Baseline point
    plt.scatter(x_full[1:], y_no_baseline, color='gray', label='% Voluntary Activation (Excluding Baseline)', s=100)  # Other points

    # Step 3: Fit a line to the full dataset
    slope_full, intercept_full = np.polyfit(x_full, y_full, 1)  # Linear fit (1st degree polynomial)
    line_full = slope_full * x_full + intercept_full  # Calculate the line of best fit

    # Fit a line to the dataset excluding the baseline
    slope_no_baseline, intercept_no_baseline = np.polyfit(x_no_baseline, y_no_baseline, 1)  # Linear fit
    line_no_baseline = slope_no_baseline * x_no_baseline + intercept_no_baseline  # Calculate the line of best fit

    # Step 4: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(x_full, y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(x_no_baseline, y_no_baseline)[0, 1]  # No baseline correlation

    # Step 5: Plot the lines of best fit
    plt.plot(x_full, line_full, color='steelblue', linestyle='-', 
             label=f'With Baseline: Slope: {slope_full:.2f} %VA/set\nr: {r_full:.2f}')
    plt.plot(x_no_baseline, line_no_baseline, color='blueviolet', linestyle='-', 
             label=f'Without Baseline: Slope: {slope_no_baseline:.2f} %VA/set\nr: {r_no_baseline:.2f}')

    # Step 6: Add labels and title
    plt.xlabel('QIF Set')
    plt.ylabel('% Voluntary Activation')
    plt.title('Corrected % Voluntary Activation - QIF Sets')

    # Adjust legend position
    plt.legend(loc='upper right', bbox_to_anchor=(0.4, 0.25), borderaxespad=0)

    plt.grid(True)

    # Customizing x-ticks
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, len(df_pct_VA_full))]  # Create labels
    plt.xticks(ticks=np.arange(len(df_pct_VA_full)), labels=x_ticks_labels)  # Set custom x-ticks

    # Step 7: Show the plot
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_fatigue}/%VA_QIF_Sets.png")

    plt.show()

    # Print the slopes and correlation coefficients
    print(f"Slope of the regression line (including baseline): {slope_full:.2f} %VA/set")
    print(f"Slope of the regression line (excluding baseline): {slope_no_baseline:.2f} %VA/set")
    print(f"Correlation coefficient (including baseline): {r_full:.2f}")
    print(f"Correlation coefficient (excluding baseline): {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # MVDC torque across sets
    # ------------------------------------------------------------------------------


    # Cell 104
    print(df_qif_comments.head(20))


    # Cell 105
    # Initialize an empty dictionary to hold the MVDC time ranges
    MVDC_time_ranges = {}

    # Loop through the DataFrame to find MVDC start and end times
    for set_index, row in df_qif_comments.iterrows():
        comment = row['comments']
        time = row['time_s']

        # Check for MVDC start comments
        if 'MVDC' in comment and 'start' in comment:
            # Extract the set number from the comment
            set_number = comment.split('_')[1]  # e.g., '1' from 'MVDC_1_start'
            MVDC_time_ranges[set_number] = [time]  # Initialize with start time

        # Check for MVDC end comments
        elif 'MVDC' in comment and 'end' in comment:
            # Extract the set number from the comment
            set_number = comment.split('_')[1]  # e.g., '1' from 'MVDC_1_end'
            if set_number in MVDC_time_ranges:
                MVDC_time_ranges[set_number].append(time)  # Append end time

    # Print the resulting MVDC_time_ranges
    print("MVDC time ranges:")
    print(MVDC_time_ranges)


    # Cell 106
    for set_index, (start_time, end_time) in MVDC_time_ranges.items():
        plt.figure(figsize=(10, 6))  # Create a new figure for each time window

        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)].copy()

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} within the time range {start_time} to {end_time}. Skipping this range.")
            continue  # Skip to the next range if no data is found

        # Get the baseline torque (average of LAST N points to avoid ITT artifacts)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[-BASELINE_WINDOW_SIZE:].mean()
        print(f"Baseline torque: {baseline_torque:.2f} Nm (avg of LAST {BASELINE_WINDOW_SIZE} points)")

        # Normalize the torque values by subtracting the baseline using .loc
        filtered_df.loc[:, 'Corrected Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        # Calculate maximum and minimum values
        max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
        min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
        peak_torque = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Draw horizontal lines for min, max, and baseline
        plt.axhline(y=0, color='r', linestyle='--', label=f'Baseline: {baseline_torque:.2f} Nm')
        plt.axhline(y=max_value - baseline_torque, color='g', linestyle='--', label=f'Max: {max_value:.2f} Nm')
        plt.axhline(y=min_value - baseline_torque, color='purple', linestyle='--', label=f'Min: {min_value:.2f} Nm')

        # Calculate and draw lines for 10%, 20%, 80%, and 90% of peak torque
        for percentage in [0.1, 0.2, 0.8, 0.9]:
            level = baseline_torque + (peak_torque * percentage)
            plt.axhline(y=level - baseline_torque, linestyle=':', label=f'{int(percentage * 100)}% Peak: {level:.2f} Nm')

        # Plotting the corrected torque values against time
                    
        # Shade the baseline window region (LAST N points for MVDC to avoid ITT artifacts)
        baseline_start_time = filtered_df['time_s'].iloc[-BASELINE_WINDOW_SIZE]
        baseline_end_time = filtered_df['time_s'].iloc[-1]
        plt.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                    label=f'Baseline Window (LAST {BASELINE_WINDOW_SIZE} pts)', zorder=0)


        plt.plot(filtered_df['time_s'], filtered_df['Corrected Torque (Nm)'], marker=',', linestyle='-')


        # Calculate percentage thresholds and find time points
        torque_10_pct = 0.1 * peak_torque
        torque_20_pct = 0.2 * peak_torque
        torque_80_pct = 0.8 * peak_torque
        torque_90_pct = 0.9 * peak_torque

        # Find time points where corrected torque crosses these thresholds
        time_10_plot = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_10_pct].iloc[0] if not filtered_df[filtered_df['Corrected Torque (Nm)'] >= torque_10_pct].empty else None
        time_20_plot = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_20_pct].iloc[0] if not filtered_df[filtered_df['Corrected Torque (Nm)'] >= torque_20_pct].empty else None
        time_80_plot = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_80_pct].iloc[0] if not filtered_df[filtered_df['Corrected Torque (Nm)'] >= torque_80_pct].empty else None
        time_90_plot = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_90_pct].iloc[0] if not filtered_df[filtered_df['Corrected Torque (Nm)'] >= torque_90_pct].empty else None

        # Add scatter markers for percentage threshold points (same as MVIC style)
        if time_10_plot is not None:
            plt.scatter([time_10_plot], [torque_10_pct], color='orange', s=100, label=f'10% at {time_10_plot:.3f}s', zorder=5)
        if time_20_plot is not None:
            plt.scatter([time_20_plot], [torque_20_pct], color='peachpuff', s=100, label=f'20% at {time_20_plot:.3f}s', zorder=5)
        if time_80_plot is not None:
            plt.scatter([time_80_plot], [torque_80_pct], color='purple', s=100, label=f'80% at {time_80_plot:.3f}s', zorder=5)
        if time_90_plot is not None:
            plt.scatter([time_90_plot], [torque_90_pct], color='indigo', s=100, label=f'90% at {time_90_plot:.3f}s', zorder=5)

        # Add labels and title
        plt.title(f'MVDC Torque - QIF Set {set_index}')
        plt.xlabel('Time (s)')
        plt.ylabel('Torque (Nm)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_mvdc}/MVDC_QIF_Set_{set_index}.png")    

        plt.show()


    # Cell 107
    # Initialize an empty list to hold the results
    mvdc_results_list = []

    # Iterate through each MVDC time range and calculate the peak torque values
    for set_index, (start_time, end_time) in MVDC_time_ranges.items():
        # Filter the df_qif DataFrame based on the time range
        filtered_df = df_qif[(df_qif['time_s'] >= start_time) & (df_qif['time_s'] <= end_time)].copy()

        if filtered_df.empty:
            print(f"Warning: No data found for {set_index} within the time range {start_time} to {end_time}. Skipping this range.")
            continue  # Skip to the next range if no data is found

        # Get the baseline torque (first data point)
        baseline_torque = filtered_df['Torque (Nm)'].iloc[0]

        # Normalize the torque values by subtracting the baseline using .loc
        filtered_df.loc[:, 'Corrected Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

        # Calculate maximum and minimum values
        max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
        min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
        peak_torque = max_value - min_value  # Calculate peak torque as amplitude between min and max

        # Calculate 10%, 20%, 80%, and 90% of peak torque
        # Note: peak_torque is already corrected (baseline-adjusted), so no baseline addition needed
        torque_10 = 0.1 * peak_torque
        torque_20 = 0.2 * peak_torque
        torque_80 = 0.8 * peak_torque
        torque_90 = 0.9 * peak_torque

        # Find the time points for 10%, 20%, 80%, and 90% of peak torque
        time_10 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_10].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_10].empty else None
        time_20 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_20].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_20].empty else None
        time_80 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_80].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_80].empty else None
        time_90 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_90].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_90].empty else None

        # Calculate the rate of change in torque (rtd) for 10% to 90% and 20% to 80%
        rtd_10_90 = (torque_90 - torque_10) / (time_90 - time_10) if time_10 is not None and time_90 is not None and (time_90 - time_10) > 0 else None
        rtd_20_80 = (torque_80 - torque_20) / (time_80 - time_20) if time_20 is not None and time_80 is not None and (time_80 - time_20) > 0 else None

        # Calculate the rate of change (slope) for all points with divide-by-zero protection
        time_diff = filtered_df['time_s'].diff()
        torque_diff = filtered_df['Corrected Torque (Nm)'].diff()
        filtered_df['Rate of Change (Nm/s)'] = np.where(
            time_diff.abs() > MIN_TIME_INTERVAL_S,
            torque_diff / time_diff,
            np.nan
            )


        # Find the maximum rate of change between 10% and 90% of peak torque
        if time_10 is not None and time_90 is not None:
            rtd_peak_10_90_df = filtered_df[(filtered_df['time_s'] >= time_10) & (filtered_df['time_s'] <= time_90)]
            rtd_peak_10_90 = rtd_peak_10_90_df['Rate of Change (Nm/s)'].max() if not rtd_peak_10_90_df.empty else None
        else:
            rtd_peak_10_90 = None

        # Find the maximum rate of change between 20% and 80% of peak torque
        if time_20 is not None and time_80 is not None:
            rtd_peak_20_80_df = filtered_df[(filtered_df['time_s'] >= time_20) & (filtered_df['time_s'] <= time_80)]
            rtd_peak_20_80 = rtd_peak_20_80_df['Rate of Change (Nm/s)'].max() if not rtd_peak_20_80_df.empty else None
        else:
            rtd_peak_20_80 = None

        # Append the results to the list
        mvdc_results_list.append({
            'MVDC Set': set_index,
            'Peak Torque (Nm)': peak_torque,
            'Baseline Torque (Nm)': baseline_torque,
            'RTD 10-90 (Nm/s)': rtd_10_90,
            'RTD 20-80 (Nm/s)': rtd_20_80,
            'Time 10% (s)': time_10,
            'Time 20% (s)': time_20,
            'Time 80% (s)': time_80,
            'Time 90% (s)': time_90,
            'RTD Peak (10-90%) (Nm/s)': rtd_peak_10_90,  # Store the peak RTD between 10% and 90%
            'RTD Peak (20-80%) (Nm/s)': rtd_peak_20_80,  # Store the peak RTD between 20% and 80%
        })

    # Create a DataFrame from the results list
    df_qif_MVDC_results = pd.DataFrame(mvdc_results_list)

    # Optionally, reset the index for the 'MVDC Set' column
    df_qif_MVDC_results['MVDC Set'] = range(1, len(df_qif_MVDC_results) + 1)

    # Display the results DataFrame
    print(df_qif_MVDC_results)


    # Cell 108
    # Initialize a list to hold time ranges for each DataFrame
    MVDC_time_ranges = {
        'df_1': [],
        'df_2': [],
        'df_3': []
    }

    # Define the existing sets based on the comments in each comments DataFrame
    comment_sets = {
        'df_1': ['NMA_1_MVDC_start', 'NMA_1_MVDC_end',],
        'df_2': ['NMA_2_MVDC_start', 'NMA_2_MVDC_end'],
        'df_3': ['NMA_3_MVDC_start', 'NMA_3_MVDC_end']
    }

    # Extract start and end times for each DataFrame
    for df_key, comments in comment_sets.items():
        for i in range(0, len(comments), 2):  # Process pairs of start and end comments
            start_col = comments[i]
            end_col = comments[i + 1]

            # Get the corresponding comments DataFrame
            if df_key == 'df_1':
                comments_df = NMA_1_comments
            elif df_key == 'df_2':
                comments_df = NMA_2_comments
            else:
                comments_df = NMA_3_comments

            # --- SAFETY CHECK: Skip if comments_df is None or empty ---
            if comments_df is None or comments_df.empty:
                print(f"⚠️ Skipping {df_key} — no comments data found.")
                continue

            # Get the start and end times
            start_time_row = comments_df.loc[comments_df['comments'] == start_col, 'time_s']
            end_time_row = comments_df.loc[comments_df['comments'] == end_col, 'time_s']

            # Check if the start and end times exist
            if not start_time_row.empty and not end_time_row.empty:
                start_time = start_time_row.values[0]
                end_time = end_time_row.values[0]
                MVDC_time_ranges[df_key].append((start_time, end_time))  # Store the time range as a tuple
            else:
                print(f"Warning: Missing time data for {start_col} or {end_col} in {df_key}.")

    # Now UT_time_ranges contains the start and end times for each DataFrame
    print("MVDC Time Ranges (seconds):", MVDC_time_ranges)


    # Cell 109
    results_list = []
    dataframes = [df_1, df_2, df_3]  # List of DataFrames

    for index, (set_index, time_ranges) in enumerate(MVDC_time_ranges.items(), start=1):  # start=1 for integer index
        for start_time, end_time in time_ranges:
            # Filter the corresponding DataFrame based on the time range and create a copy
            filtered_df = dataframes[int(set_index[-1]) - 1][
                (dataframes[int(set_index[-1]) - 1]['time_s'] >= start_time) & 
                (dataframes[int(set_index[-1]) - 1]['time_s'] <= end_time)
            ].copy()

            if filtered_df.empty:
                print(f"Warning: No data found for Set {set_index} within the time range {start_time} to {end_time}. Skipping this range.")
                continue  # Skip to the next range if no data is found

            # Get the baseline torque (average of LAST N points to avoid ITT artifacts)
            baseline_torque = filtered_df['Torque (Nm)'].iloc[-BASELINE_WINDOW_SIZE:].mean()
            print(f"Baseline torque: {baseline_torque:.2f} Nm (avg of LAST {BASELINE_WINDOW_SIZE} points)")

            # Normalize the torque values by subtracting the baseline using .loc
            filtered_df.loc[:, 'Corrected Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

            # Plotting the corrected torque values against time
            plt.plot(filtered_df['time_s'], filtered_df['Corrected Torque (Nm)'], marker=',', linestyle='-')

            # Shade the baseline window region (LAST N points for MVDC to avoid ITT artifacts)
            baseline_start_time = filtered_df['time_s'].iloc[-BASELINE_WINDOW_SIZE]
            baseline_end_time = filtered_df['time_s'].iloc[-1]
            plt.axvspan(baseline_start_time, baseline_end_time, alpha=0.25, color='sandybrown', 
                        label=f'Baseline Window (LAST {BASELINE_WINDOW_SIZE} pts)', zorder=0)

            # Calculate maximum and minimum values
            max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
            min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
            peak_torque = max_value - min_value  # Calculate peak torque as amplitude between min and max


            # Append the results to the list
            results_list.append({
            'MVDC Set': set_index,
            'Peak Torque (Nm)': peak_torque,
            'Baseline Torque (Nm)': baseline_torque,
            })

            # Draw horizontal lines for min, max, 10%, 20%, 80%, and 90%
            plt.axhline(y=0, color='r', linestyle='--', label=f'Baseline: {baseline_torque:.2f} Nm')
            plt.axhline(y=max_value - baseline_torque, color='g', linestyle='--', label=f'Max: {max_value:.2f} Nm')
            plt.axhline(y=min_value - baseline_torque, color='purple', linestyle='--', label=f'Min: {min_value:.2f} Nm')

            # Calculate and draw lines for 10%, 20%, 80%, and 90% of peak torque
            for percentage in [0.1, 0.2, 0.8, 0.9]:
                level = baseline_torque + (peak_torque * percentage)
                plt.axhline(y=level - baseline_torque, linestyle=':', label=f'{int(percentage * 100)}% Peak: {level:.2f} Nm')

            # Add labels and title
            plt.title(f'MVDC Torque - NMA {index}')
            plt.xlabel('Time (s)')
            plt.ylabel('Torque (Nm)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            # Save the figure with a unique name
            plt.savefig(f"{results_mvdc}/MVDC_NMA_Set_{index}.png")    

            plt.show()


    # Cell 110
    results_list = []
    for index, (set_index, time_ranges) in enumerate(MVDC_time_ranges.items(), start=1):  # start=1 for integer index
        for start_time, end_time in time_ranges:
            # Filter the corresponding DataFrame based on the time range and create a copy
            filtered_df = dataframes[int(set_index[-1]) - 1][
                (dataframes[int(set_index[-1]) - 1]['time_s'] >= start_time) &
                (dataframes[int(set_index[-1]) - 1]['time_s'] <= end_time)
            ].copy()

            if filtered_df.empty:
                print(f"Warning: No data found for Set {set_index} within the time range {start_time} to {end_time}. Skipping this range.")
                continue  # Skip to the next range if no data is found

            # Get the baseline torque (first data point)
            baseline_torque = filtered_df['Torque (Nm)'].iloc[0]

            # Normalize the torque values by subtracting the baseline using .loc
            filtered_df.loc[:, 'Corrected Torque (Nm)'] = filtered_df['Torque (Nm)'] - baseline_torque

            # Calculate maximum and minimum values
            max_value = filtered_df['Torque (Nm)'].max()  # Calculate maximum value
            min_value = filtered_df['Torque (Nm)'].min()  # Calculate minimum value
            peak_torque = max_value - min_value  # Calculate peak torque as amplitude between min and max

            # Calculate 10%, 20%, 80%, and 90% of peak torque
            # Note: peak_torque is already corrected (baseline-adjusted), so no baseline addition needed
            torque_10 = 0.1 * peak_torque
            torque_20 = 0.2 * peak_torque
            torque_80 = 0.8 * peak_torque
            torque_90 = 0.9 * peak_torque

            # Find the time points for 10%, 20%, 80%, and 90% of peak torque
            time_10 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_10].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_10].empty else None
            time_20 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_20].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_20].empty else None
            time_80 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_80].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_80].empty else None
            time_90 = filtered_df['time_s'][filtered_df['Corrected Torque (Nm)'] >= torque_90].iloc[0] if not filtered_df['Corrected Torque (Nm)'][filtered_df['Corrected Torque (Nm)'] >= torque_90].empty else None

            # Calculate the rate of change in torque (rtd) for 10% to 90% and 20% to 80%
            rtd_10_90 = (torque_90 - torque_10) / (time_90 - time_10) if time_10 is not None and time_90 is not None and (time_90 - time_10) > 0 else None
            rtd_20_80 = (torque_80 - torque_20) / (time_80 - time_20) if time_20 is not None and time_80 is not None and (time_80 - time_20) > 0 else None

            # Calculate the rate of change (slope) for all points with divide-by-zero protection
            time_diff = filtered_df['time_s'].diff()
            torque_diff = filtered_df['Corrected Torque (Nm)'].diff()
            filtered_df['Rate of Change (Nm/s)'] = np.where(
                time_diff.abs() > MIN_TIME_INTERVAL_S,
                torque_diff / time_diff,
                np.nan
            )

            # Find the maximum rate of change between 10% and 90% of peak torque
            if time_10 is not None and time_90 is not None:
                rtd_peak_10_90_df = filtered_df[(filtered_df['time_s'] >= time_10) & (filtered_df['time_s'] <= time_90)]
                rtd_peak_10_90 = rtd_peak_10_90_df['Rate of Change (Nm/s)'].max() if not rtd_peak_10_90_df.empty else None
            else:
                rtd_peak_10_90 = None

            # Find the maximum rate of change between 20% and 80% of peak torque
            if time_20 is not None and time_80 is not None:
                rtd_peak_20_80_df = filtered_df[(filtered_df['time_s'] >= time_20) & (filtered_df['time_s'] <= time_80)]
                rtd_peak_20_80 = rtd_peak_20_80_df['Rate of Change (Nm/s)'].max() if not rtd_peak_20_80_df.empty else None
            else:
                rtd_peak_20_80 = None

            # Append the results to the list
            results_list.append({
                'MVDC Set': set_index,
                'Peak Torque (Nm)': peak_torque,
                'Baseline Torque (Nm)': baseline_torque,
                'RTD 10-90 (Nm/s)': rtd_10_90,
                'RTD 20-80 (Nm/s)': rtd_20_80,
                'RTD Peak (10-90%) (Nm/s)': rtd_peak_10_90,  # Store the peak RTD between 10% and 90%
                'RTD Peak (20-80%) (Nm/s)': rtd_peak_20_80,  # Store the peak RTD between 20% and 80%
            })


    # Cell 111
    # Create a DataFrame from the results list
    df_MVDC_results = pd.DataFrame(results_list)
    csv_path = os.path.join(results_mvdc, "MVDC_results.csv")
    df_MVDC_results.to_csv(csv_path, index=False)

    # Update the 'MVIC Set' column to be integers 1, 2, 3
    df_MVDC_results['MVDC Set'] = range(1, len(df_MVDC_results) + 1)

    # Display the updated DataFrame
    print(df_MVDC_results)


    # Cell 112
    top_mvdc_index = df_MVDC_results['Peak Torque (Nm)'].idxmax()
    top_mvdc = df_MVDC_results.loc[top_mvdc_index, 'MVDC Set']

    # Display the selected top_mvic
    print("The top_mvdc based on maximum Delta Peak Torque (Nm) is:", top_mvdc)
    print()


    # Cell 113
    # Create a new DataFrame based on the condition 'MVIC Set' == top_mvic
    df_top_mvdc = df_MVDC_results.loc[df_MVDC_results['MVDC Set'] == top_mvdc]

    print(df_top_mvdc)


    # Cell 114
    df_MVDC_full = pd.concat([df_top_mvdc, df_qif_MVDC_results], ignore_index=True)

    # Reindexing the 'MVDC Set' column to start from 0
    df_MVDC_full['MVDC Set'] = range(len(df_MVDC_full))

    # Save the DataFrame to a CSV file
    csv_path = os.path.join(results_mvdc, "QIF_MVDC_results.csv")
    df_MVDC_full.to_csv(csv_path, index=False)

    # Display the appended DataFrame
    print("Appended DataFrame (df_MVDC_full):")
    print(df_MVDC_full)


    # Cell 115
    # Step 1: Prepare data for fitting
    x_full = df_MVDC_full['MVDC Set'].values  # Use the 'MVDC Set' column for the x-axis
    y_full = df_MVDC_full['Peak Torque (Nm)'].values  # Get the Peak Torque values

    # Prepare data excluding the baseline
    x_no_baseline = x_full[1:]  # Exclude the first index (baseline)
    y_no_baseline = y_full[1:]  # Exclude the baseline value

    # Step 2: Create a scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(x_full[0], y_full[0], color='black', label='Baseline (MVDC)', s=100)  # Baseline point
    plt.scatter(x_full[1:], y_no_baseline, color='gray', label='MVDC Torque (Excluding Baseline)', s=100)  # Other points

    # Step 3: Fit a line to the full dataset
    slope_full, intercept_full = np.polyfit(x_full, y_full, 1)  # Linear fit (1st degree polynomial)
    line_full = slope_full * x_full + intercept_full  # Calculate the line of best fit

    # Fit a line to the dataset excluding the baseline
    slope_no_baseline, intercept_no_baseline = np.polyfit(x_no_baseline, y_no_baseline, 1)  # Linear fit
    line_no_baseline = slope_no_baseline * x_no_baseline + intercept_no_baseline  # Calculate the line of best fit

    # Step 4: Calculate the correlation coefficients (r)
    r_full = np.corrcoef(x_full, y_full)[0, 1]  # Full dataset correlation
    r_no_baseline = np.corrcoef(x_no_baseline, y_no_baseline)[0, 1]  # No baseline correlation

    # Step 5: Plot the lines of best fit
    plt.plot(x_full, line_full, color='mediumorchid', linestyle='-', 
             label=f'With Baseline: Slope: {slope_full:.2f} Nm/set\nr: {r_full:.2f}')
    plt.plot(x_no_baseline, line_no_baseline, color='hotpink', linestyle='-', 
             label=f'Without Baseline: Slope: {slope_no_baseline:.2f} Nm/set\nr: {r_no_baseline:.2f}')

    # Step 6: Add labels and title
    plt.xlabel('MVDC Set')  # Update label to reflect MVDC
    plt.ylabel('Torque (Nm)')
    plt.title('MVDC Torque - QIF Sets')

    # Adjust legend position
    plt.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), borderaxespad=0)

    plt.grid(True)

    # Customizing x-ticks
    num_ticks = len(df_MVDC_full)  # Get the number of ticks based on the DataFrame length
    x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, num_ticks)]  # Create labels

    # Ensure the number of ticks matches the number of labels
    plt.xticks(ticks=np.arange(num_ticks), labels=x_ticks_labels[:num_ticks])  # Set custom x-ticks

    # Step 7: Show the plot
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_mvdc}/MVDC_QIF_Sets.png")

    plt.show()

    # Print the slopes and correlation coefficients
    print(f"Slope of the regression line (including baseline): {slope_full:.2f} Nm/set")
    print(f"Slope of the regression line (excluding baseline): {slope_no_baseline:.2f} Nm/set")
    print(f"Correlation coefficient (including baseline): {r_full:.2f}")
    print(f"Correlation coefficient (excluding baseline): {r_no_baseline:.2f}")


    # Cell 116
    print(df_MVDC_full.columns.tolist())


    # Cell 117
    df_MVDC_full = df_MVDC_full.rename(columns={'RTD 10-90 (Nm/s)': 'rtd_10_90'})
    df_MVDC_full = df_MVDC_full.rename(columns={'RTD 20-80 (Nm/s)': 'rtd_20_80'})
    df_MVDC_full = df_MVDC_full.rename(columns={'RTD Peak (10-90%) (Nm/s)': 'rtd_peak_10_90'})
    df_MVDC_full = df_MVDC_full.rename(columns={'RTD Peak (20-80%) (Nm/s)': 'rtd_peak_20_80'})
    print(df_MVDC_full.columns.tolist())
    rtd_columns = ['rtd_10_90', 'rtd_20_80'] # option ['rtd_peak_10_90', 'rtd_peak_20_80']


    # Cell 118
    # Iterate over each column in rtd_columns
    for column in rtd_columns:
        # Step 1: Prepare data for fitting
        x_full = df_MVDC_full['MVDC Set'].values  # Use the 'MVDC Set' column for the x-axis
        y_full = df_MVDC_full[column].values  # Get the values for the current RTD column

        # Prepare data excluding the baseline
        x_no_baseline = x_full[1:]  # Exclude the first index (baseline)
        y_no_baseline = y_full[1:]  # Exclude the baseline value

        # Step 2: Create a scatter plot
        plt.figure(figsize=(10, 6))
        plt.scatter(x_full[0], y_full[0], color='black', label='Baseline (MVDC)', s=100)  # Baseline point
        plt.scatter(x_full[1:], y_no_baseline, color='gray', label='MVDC Torque (Excluding Baseline)', s=100)  # Other points

        # Step 3: Fit a line to the full dataset
        slope_full, intercept_full = np.polyfit(x_full, y_full, 1)  # Linear fit (1st degree polynomial)
        line_full = slope_full * x_full + intercept_full  # Calculate the line of best fit

        # Fit a line to the dataset excluding the baseline
        slope_no_baseline, intercept_no_baseline = np.polyfit(x_no_baseline, y_no_baseline, 1)  # Linear fit
        line_no_baseline = slope_no_baseline * x_no_baseline + intercept_no_baseline  # Calculate the line of best fit

        # Step 4: Calculate the correlation coefficients (r)
        r_full = np.corrcoef(x_full, y_full)[0, 1]  # Full dataset correlation
        r_no_baseline = np.corrcoef(x_no_baseline, y_no_baseline)[0, 1]  # No baseline correlation

        # Step 5: Plot the lines of best fit
        plt.plot(x_full, line_full, color='mediumorchid', linestyle='-', 
                 label=f'With Baseline: Slope: {slope_full:.2f} Nm/set\nr: {r_full:.2f}')
        plt.plot(x_no_baseline, line_no_baseline, color='hotpink', linestyle='-', 
                 label=f'Without Baseline: Slope: {slope_no_baseline:.2f} Nm/set\nr: {r_no_baseline:.2f}')

        # Step 6: Add labels and title
        plt.xlabel('MVDC Set')  # Update label to reflect MVDC
        plt.ylabel(f'{column} (Nm/s)')  # Update ylabel to reflect the current column
        plt.title(f'MVDC Torque - QIF Sets for {column}')

        # Adjust legend position
        plt.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), borderaxespad=0)

        plt.grid(True)

        # Customizing x-ticks
        num_ticks = len(df_MVDC_full)  # Get the number of ticks based on the DataFrame length
        x_ticks_labels = ['Baseline'] + [str(i) for i in range(1, num_ticks)]  # Create labels

        # Ensure the number of ticks matches the number of labels
        plt.xticks(ticks=np.arange(num_ticks), labels=x_ticks_labels[:num_ticks])  # Set custom x-ticks

        # Step 7: Show the plot
        plt.tight_layout()

        # Save the figure with a unique name
        plt.savefig(f"{results_mvdc}/MVDC_{column}_QIF_Sets.png")

        plt.show()

        # Print the slopes and correlation coefficients
        print(f"Slope of the regression line (including baseline) for {column}: {slope_full:.2f} Nm/set")
        print(f"Slope of the regression line (excluding baseline) for {column}: {slope_no_baseline:.2f} Nm/set")
        print(f"Correlation coefficient (including baseline) for {column}: {r_full:.2f}")
        print(f"Correlation coefficient (excluding baseline) for {column}: {r_no_baseline:.2f}")


    # ------------------------------------------------------------------------------
    # Time delays from the end of each QIF set
    # ------------------------------------------------------------------------------


    # Cell 120
    # Initialize a dictionary to hold the delays for each set
    delays = {}

    for i in range(1, completed_sets + 1):
        set_end_comment = f'set_{i}_end'

        # Get the end time for the current set
        set_end_row = df_qif_comments.loc[df_qif_comments['comments'] == set_end_comment, 'time_s']

        if not set_end_row.empty:
            set_end_time = set_end_row.values[0]

            # Calculate delays for UT, MVIC, ITT, and MVDC
            delays[i] = {
                'UT_delay': None,
                'MVIC_delay': None,
                'ITT_delay': None,
                'MVDC_delay': None
            }

            # Calculate UT_delay
            ut_start_comment = f'UT_{i}_start'
            ut_start_row = df_qif_comments.loc[df_qif_comments['comments'] == ut_start_comment, 'time_s']
            if not ut_start_row.empty:
                ut_start_time = ut_start_row.values[0]
                delays[i]['UT_delay'] =  ut_start_time - set_end_time

            # Calculate MVIC_delay
            mvic_start_comment = f'MVIC_{i}_start'
            mvic_start_row = df_qif_comments.loc[df_qif_comments['comments'] == mvic_start_comment, 'time_s']
            if not mvic_start_row.empty:
                mvic_start_time = mvic_start_row.values[0]
                delays[i]['MVIC_delay'] = mvic_start_time - set_end_time

            # Calculate ITT_delay
            itt_start_comment = f'ITT_{i}_start'
            itt_start_row = df_qif_comments.loc[df_qif_comments['comments'] == itt_start_comment, 'time_s']
            if not itt_start_row.empty:
                itt_start_time = itt_start_row.values[0]
                delays[i]['ITT_delay'] = itt_start_time - set_end_time

            # Calculate MVDC_delay
            mvdc_start_comment = f'MVDC_{i}_start'
            mvdc_start_row = df_qif_comments.loc[df_qif_comments['comments'] == mvdc_start_comment, 'time_s']
            if not mvdc_start_row.empty:
                mvdc_start_time = mvdc_start_row.values[0]
                delays[i]['MVDC_delay'] = mvdc_start_time - set_end_time
        else:
            print(f"Warning: Missing end time for {set_end_comment}.")

    # Convert the delays dictionary to a DataFrame
    df_time_delays = pd.DataFrame.from_dict(delays, orient='index')

    # Reset the index to have a clean DataFrame
    df_time_delays.index.name = 'Set'
    df_time_delays.reset_index(inplace=True)

    # Display the resulting DataFrame
    print("Time Delays DataFrame:")
    print(df_time_delays)


    # ------------------------------------------------------------------------------
    # Stats - last set excluded
    # ------------------------------------------------------------------------------


    # Cell 122
    # Exclude the last set from the statistics calculations
    df_time_delays_excluded = df_time_delays.iloc[:-1]

    # Calculate mean, SD, and CV for each delay column
    stats = {}
    for column in ['UT_delay', 'MVIC_delay', 'ITT_delay', 'MVDC_delay']:
        mean = df_time_delays_excluded[column].mean()
        std_dev = df_time_delays_excluded[column].std()
        cv = (std_dev / mean) * 100 if mean != 0 else 0  # Avoid division by zero
        stats[column] = {'mean': mean, 'std_dev': std_dev, 'cv': cv}

    # Plotting the results
    plt.figure(figsize=(12, 10))

    # Function to plot bar charts with statistics above the subplot
    def plot_with_stats(ax, x, y, title, color, stats):
        bars = ax.bar(x, y, color=color)
        ax.set_title(title)
        ax.set_xlabel('Set')
        ax.set_ylabel(f'{title.split()[0]} Delay (seconds)')
        ax.set_xticks(x)
        ax.set_xticklabels(x, rotation=0)

        # Display statistics above the subplot
        ax.text(0.5, 1.05, 
                f'Mean: {stats["mean"]:.2f} s\nSD: {stats["std_dev"]:.2f} s\nCV: {stats["cv"]:.2f} %', 
                ha='center', va='bottom', fontsize=10, transform=ax.transAxes)

    # Plot for UT_delay
    ax1 = plt.subplot(2, 2, 1)
    plot_with_stats(ax1, df_time_delays['Set'], df_time_delays['UT_delay'], 'UT Delay after the end of Set', 'blue', stats['UT_delay'])

    # Plot for MVIC_delay
    ax2 = plt.subplot(2, 2, 2)
    plot_with_stats(ax2, df_time_delays['Set'], df_time_delays['MVIC_delay'], 'MVIC Delay after the end of Set', 'orange', stats['MVIC_delay'])

    # Plot for ITT_delay
    ax3 = plt.subplot(2, 2, 3)
    plot_with_stats(ax3, df_time_delays['Set'], df_time_delays['ITT_delay'], 'ITT Delay after the end of Set', 'green', stats['ITT_delay'])

    # Plot for MVDC_delay
    ax4 = plt.subplot(2, 2, 4)
    plot_with_stats(ax4, df_time_delays['Set'], df_time_delays['MVDC_delay'], 'MVDC Delay after the end of Set', 'red', stats['MVDC_delay'])

    # Adjust layout
    plt.tight_layout()

    # Save the figure with a unique name
    plt.savefig(f"{results_delay}/time_delay_QIF_Sets.png")

    plt.show()


    # Analysis complete
    print("\n[OK] QIF NMA analysis complete. Results saved to output directories.")
    return {
    "df_MVIC_results": df_MVIC_results,
    "top_mvic": int(top_mvic),
    "top_mvic_label_for_nirs": top_mvic_label_for_nirs,
    }



# -----------------------------------------------------------------------------
# Main guard - prevents auto-execution on import
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("[*]  This module is designed to be imported, not run directly.")
    print("    Use: from MOSTLY_QIF_NMA import run_qif_nma_analysis")
    print("    Then: run_qif_nma_analysis()")
