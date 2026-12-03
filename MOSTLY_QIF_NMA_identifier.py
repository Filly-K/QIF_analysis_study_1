# MOSTLY_QIF_NMA_identifier.py

import re
from typing import Dict, Any, Optional

import pandas as pd


def build_nma_segments_from_separate(
    nma_data: dict,
    nma_comments: dict | None = None,
    visualize: bool = False,
) -> dict:
    """
    Build NMA 'segments' from separate NMA dataframes (Study 1 style).

    Parameters
    ----------
    nma_data : dict
        Mapping like {"NMA_1": df_1, "NMA_2": df_2, "NMA_3": df_3}.
        Each df must contain 'time_s' and typically 'Torque (Nm)'.
    nma_comments : dict or None
        Optional mapping like {"NMA_1": NMA_1_comments, ...}.
    visualize : bool, default=False
        If True, plot all NMAs overlayed (time re-based to 0 for each).

    Returns
    -------
    result : dict
        {
            "segments": {
                "NMA_1": {
                    "index": 1,
                    "start_time": float,
                    "end_time": float,
                    "duration_s": float
                },
                ...
            },
            "dataframes": nma_data,
            "comments":   nma_comments or {}
        }
    """
    import pandas as pd

    segments: dict = {}
    clean_data: dict = {}
    clean_comments: dict = nma_comments or {}

    for key, df in nma_data.items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if "time_s" not in df.columns:
            raise ValueError(f"{key} dataframe must contain a 'time_s' column.")

        # Make sure it's sorted
        df = df.sort_values("time_s").copy()
        clean_data[key] = df

        idx = None
        try:
            idx = int(key.split("_")[1])
        except Exception:
            pass

        t_start = float(df["time_s"].min())
        t_end = float(df["time_s"].max())
        duration = t_end - t_start

        segments[key] = {
            "index": idx,
            "start_time": t_start,
            "end_time": t_end,
            "duration_s": duration,
        }

    found = ", ".join(sorted(segments.keys())) or "none"
    print(f"✅ Built NMA segments from separate files: {found}")

    if visualize and segments:
        _visualize_nma_separate(clean_data)

    return {
        "segments": segments,
        "dataframes": clean_data,
        "comments": clean_comments,
    }


def _visualize_nma_separate(nma_data: dict) -> None:
    """
    Overlay separate NMA traces, each time axis re-based to 0.
    """

    import importlib
    import warnings

    warnings.filterwarnings("ignore", message="Creating legend with loc")
    plt = importlib.import_module("matplotlib.pyplot")
    import pandas as pd

    plt.figure(figsize=(10, 4))

    colors = ["#00BFC4", "#F8766D", "#7CAE00"]

    for idx, (key, df) in enumerate(sorted(nma_data.items()), start=1):
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if "time_s" not in df.columns or "Torque (Nm)" not in df.columns:
            continue

        t = df["time_s"] - df["time_s"].min()
        color = colors[(idx - 1) % len(colors)]
        plt.plot(t, df["Torque (Nm)"], label=key, lw=1.2, color=color)

    plt.title("Separate NMA Traces (time rebased to 0)", fontsize=11)
    plt.xlabel("Time from start of NMA (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend(loc="upper right", fontsize=8, frameon=False)
    plt.tight_layout()
    plt.show()
    
    
def visualize_nma_separate_original_time(nma_data: dict) -> None:
    """
    Plot each NMA trace in its own subplot using the original time_s axis.
    Automatically handles missing NMAs.
    """

    import importlib
    import warnings
    warnings.filterwarnings("ignore", message="Creating legend with loc")

    plt = importlib.import_module("matplotlib.pyplot")
    import pandas as pd

    # Only keep valid NMAs with torque + time
    valid_items = [
        (key, df) for key, df in sorted(nma_data.items())
        if isinstance(df, pd.DataFrame)
        and not df.empty
        and "time_s" in df.columns
        and "Torque (Nm)" in df.columns
    ]

    if not valid_items:
        print("⚠️ No valid NMA segments to plot.")
        return

    n_plots = len(valid_items)
    colors = ["#00BFC4", "#F8766D", "#7CAE00"]

    fig, axes = plt.subplots(
        n_plots, 1,
        figsize=(10, 3.5 * n_plots),
        sharex=False
    )

    # If there is only one subplot, wrap in a list for consistency
    if n_plots == 1:
        axes = [axes]

    for ax, (idx, (key, df)) in zip(axes, enumerate(valid_items, start=1)):
        color = colors[(idx - 1) % len(colors)]

        ax.plot(
            df["time_s"],
            df["Torque (Nm)"],
            label=key,
            lw=1.2,
            color=color
        )

        ax.set_title(f"{key} (Original Time Axis)", fontsize=11)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Torque (Nm)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8, frameon=False)

    plt.tight_layout()
    plt.show()


def summarize_nma_segments(
    result: dict,
    max_segments: int = 3,
    show_head: int = 5,
    show_tail: int = 5,
    show_comments: int = 10,
) -> None:
    """
    Pretty-print a summary of NMA segments and their comments.

    Parameters
    ----------
    result : dict
        Output of `identify_nma_segments(...)`.
        Expects keys:
            - "dataframes": dict or None
            - "comments": dict or None
    max_segments : int, default=3
        Maximum NMA index to summarise (1..max_segments).
    show_head : int, default=5
        Number of rows to show from the head of each NMA dataframe.
    show_tail : int, default=5
        Number of rows to show from the tail of each NMA dataframe.
    show_comments : int, default=10
        Number of comment rows to display for each NMA.
    """
    if not isinstance(result, dict):
        print("⚠️ summarize_nma_segments: `result` must be a dict returned by identify_nma_segments.")
        return

    df_dict = result.get("dataframes") or {}
    comm_dict = result.get("comments") or {}

    for i in range(1, max_segments + 1):
        key = f"NMA_{i}"
        df_seg = df_dict.get(key, None)
        df_comm = comm_dict.get(key, None)

        print(f"\n{'='*80}")
        print(f"📊 {key} SUMMARY")
        print('='*80)

        # --- Data segment ---
        if isinstance(df_seg, pd.DataFrame) and not df_seg.empty:
            print(f"\nDataFrame shape: {df_seg.shape}")
            print("\n--- Head ---")
            print(df_seg.head(show_head))
            print("\n--- Tail ---")
            print(df_seg.tail(show_tail))
        else:
            print("⚠️ No data extracted for this NMA segment.")

        # --- Comments segment ---
        if isinstance(df_comm, pd.DataFrame) and not df_comm.empty:
            print(f"\n🗒️ Comments ({len(df_comm)} entries):")
            print(df_comm.head(show_comments))
        else:
            print("⚠️ No comments extracted for this NMA segment.")
