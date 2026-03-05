"""
utils.py — Shared helpers: timing, logging, result aggregation.
"""

import time
import functools
import numpy as np
import pandas as pd
from tabulate import tabulate

from src.config import TABLES_DIR
import os


# ──────────────────────────────────────────────
# Timer decorator / context manager
# ──────────────────────────────────────────────

class Timer:
    """Simple context-manager timer."""
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start


def timed(func):
    """Decorator that prints elapsed time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        print(f"    ⏱  {func.__name__} finished in {elapsed:.2f}s")
        return result
    return wrapper


# ──────────────────────────────────────────────
# Result aggregation
# ──────────────────────────────────────────────

def results_to_dataframe(results_list: list[dict]) -> pd.DataFrame:
    """Convert a list of model-result dicts into a tidy DataFrame."""
    cols_order = [
        "Model", "Category", "Accuracy", "Precision", "Recall",
        "Specificity", "F1", "MCC", "AUC_ROC", "AUC_PR",
        "TP", "TN", "FP", "FN",
        "Train_Time_s", "Inference_Time_s",
    ]
    df = pd.DataFrame(results_list)
    # reorder columns (keep extras at the end)
    present = [c for c in cols_order if c in df.columns]
    extra = [c for c in df.columns if c not in cols_order]
    df = df[present + extra]
    return df


def print_summary(df: pd.DataFrame):
    """Pretty-print the summary table to console."""
    display_cols = [
        "Model", "Category", "Accuracy", "Precision", "Recall",
        "F1", "MCC", "AUC_ROC", "AUC_PR", "Train_Time_s",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    print("\n" + "=" * 100)
    print("  FINAL COMPARISON TABLE")
    print("=" * 100)
    print(tabulate(df[display_cols], headers="keys", tablefmt="fancy_grid",
                   floatfmt=".4f", showindex=False))


def save_results(df: pd.DataFrame):
    """Save comparison table as CSV and LaTeX."""
    csv_path = os.path.join(TABLES_DIR, "comparison_table.csv")
    tex_path = os.path.join(TABLES_DIR, "comparison_table.tex")

    df.to_csv(csv_path, index=False)
    print(f"\n  [SAVED] CSV  → {csv_path}")

    # LaTeX export
    display_cols = [
        "Model", "Category", "Accuracy", "Precision", "Recall",
        "F1", "MCC", "AUC_ROC", "AUC_PR", "Train_Time_s",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    latex_str = df[display_cols].to_latex(
        index=False, float_format="%.4f", caption="Model Comparison — Credit Card Fraud Detection",
        label="tab:model_comparison", escape=True,
    )
    with open(tex_path, "w") as f:
        f.write(latex_str)
    print(f"  [SAVED] LaTeX → {tex_path}")
