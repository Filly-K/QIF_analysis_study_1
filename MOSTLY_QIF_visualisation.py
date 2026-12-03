# MOSTLY_QIF_visualization_study1.py

import warnings
import importlib
import pandas as pd


def _get_plt():
    """Lazy import matplotlib.pyplot (avoids circular imports in notebooks)."""
    return importlib.import_module("matplotlib.pyplot")


def _detect_comment_col(df: pd.DataFrame):
    """Try to find a sensible comment-text column name."""
    if df is None:
        return None
    candidates = ["Text", "Comment", "Comments", "text", "comment", "comments"]
    for c in candidates:
        if c in df.columns:
            return c
    return None

def visualize_qif_trace(
    df_qif: pd.DataFrame,
    df_qif_comments: pd.DataFrame = None,
    title: str = "QIF Torque Trace",
) -> None:
    """
    Simple visualisation of main QIF torque trace.
    No comments on the plot — instead prints the comments dataframe.
    """

    import warnings
    warnings.filterwarnings("ignore", message="Creating legend with loc")
    plt = _get_plt()
    import pandas as pd

    if df_qif is None or df_qif.empty:
        print("⚠️ df_qif is empty or None — nothing to plot.")
        return

    if "time_s" not in df_qif.columns or "Torque (Nm)" not in df_qif.columns:
        print("⚠️ df_qif must contain 'time_s' and 'Torque (Nm)' columns.")
        return

    # --- Force numeric to avoid matplotlib dtype issues ---
    df_plot = df_qif.copy()
    df_plot["time_s"] = pd.to_numeric(df_plot["time_s"], errors="coerce")
    df_plot["Torque (Nm)"] = pd.to_numeric(df_plot["Torque (Nm)"], errors="coerce")
    df_plot = df_plot.dropna(subset=["time_s", "Torque (Nm)"])

    if df_plot.empty:
        print("⚠️ QIF data has no valid numeric rows after coercion.")
        return

    df_plot = df_plot.sort_values("time_s").reset_index(drop=True)

    # --- Simple torque vs time plot ---
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(
        df_plot["time_s"],
        df_plot["Torque (Nm)"],
        lw=1.0,
        color="black",
    )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.show()

    # --- Print comments dataframe (instead of plotting) ---
    if df_qif_comments is not None and not df_qif_comments.empty:
        print("\n================ QIF COMMENTS ================")
        display(df_qif_comments.reset_index(drop=True))
        print("==============================================\n")
    else:
        print("\n(No QIF comments found)\n")


def visualize_ut_trace(
    df_ut: pd.DataFrame,
    ut_comments: pd.DataFrame = None,
    title: str = "UT_fiber_type Torque Trace",
) -> None:
    """
    Simple visualisation of UT_fiber_type torque trace.
    No comments on the plot — instead prints the comments dataframe.
    """

    import warnings
    warnings.filterwarnings("ignore", message="Creating legend with loc")
    plt = _get_plt()
    import pandas as pd

    if df_ut is None or df_ut.empty:
        print("⚠️ df_ut is empty or None — nothing to plot.")
        return

    # --- numeric coercion to avoid matplotlib dtype errors ---
    df_plot = df_ut.copy()
    df_plot["time_s"] = pd.to_numeric(df_plot["time_s"], errors="coerce")
    df_plot["Torque (Nm)"] = pd.to_numeric(df_plot["Torque (Nm)"], errors="coerce")
    df_plot = df_plot.dropna(subset=["time_s", "Torque (Nm)"])

    if df_plot.empty:
        print("⚠️ UT data has no valid numeric rows after coercion.")
        return

    df_plot = df_plot.sort_values("time_s").reset_index(drop=True)

    # --- simple plot ---
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(
        df_plot["time_s"],
        df_plot["Torque (Nm)"],
        lw=1.0,
        color="tab:green",
    )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.show()

    # --- Print comments dataframe (instead of plotting them) ---
    if ut_comments is not None and not ut_comments.empty:
        print("\n================ UT COMMENTS ================")
        display(ut_comments.reset_index(drop=True))
        print("==============================================\n")
    else:
        print("\n(No UT comments found)\n")



