"""
data_loader.py — Load the credit-card fraud dataset and perform EDA.

Returns stratified train/test splits ready for downstream processing.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import DATASET_PATH, TEST_SIZE, RANDOM_SEED


def load_dataset(path: str = DATASET_PATH, verbose: bool = True) -> pd.DataFrame:
    """Load CSV into a DataFrame and print basic stats."""
    print("\n" + "=" * 60)
    print("  LOADING DATASET")
    print("=" * 60)

    df = pd.read_csv(path)

    if verbose:
        print(f"  Shape          : {df.shape[0]:,} rows × {df.shape[1]} cols")
        print(f"  Missing values : {df.isnull().sum().sum()}")
        print(f"  Duplicates     : {df.duplicated().sum():,}")
        print(f"\n  Class distribution:")
        counts = df["Class"].value_counts()
        for cls, cnt in counts.items():
            pct = cnt / len(df) * 100
            print(f"    Class {cls}: {cnt:>7,}  ({pct:.4f}%)")
        print(f"\n  Amount stats:")
        print(f"    Mean   : ${df['Amount'].mean():.2f}")
        print(f"    Median : ${df['Amount'].median():.2f}")
        print(f"    Max    : ${df['Amount'].max():.2f}")
        print(f"    Min    : ${df['Amount'].min():.2f}")
    return df


def get_features_target(df: pd.DataFrame):
    """Split DataFrame into feature matrix X and target vector y."""
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED):
    """Stratified train/test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"\n  Train set : {X_train.shape[0]:,} samples  "
          f"(fraud: {y_train.sum():,}  |  legit: {(y_train == 0).sum():,})")
    print(f"  Test  set : {X_test.shape[0]:,} samples  "
          f"(fraud: {y_test.sum():,}  |  legit: {(y_test == 0).sum():,})")
    return X_train, X_test, y_train, y_test


def load_and_split(verbose: bool = True):
    """Convenience: load → features/target → split.  Returns (X_train, X_test, y_train, y_test, df)."""
    df = load_dataset(verbose=verbose)
    X, y = get_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return X_train, X_test, y_train, y_test, df
