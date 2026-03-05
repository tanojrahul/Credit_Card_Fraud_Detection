"""
preprocessing.py — Feature scaling & class-imbalance handling strategies.

Provides a factory function `get_resampled_data(strategy, X, y)` that returns
resampled (X, y) for a given imbalance-handling strategy.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler

from src.config import RANDOM_SEED


# ──────────────────────────────────────────────
# Scaling
# ──────────────────────────────────────────────

def scale_features(X_train, X_test):
    """
    Standardise 'Time' and 'Amount' columns (V1–V28 are already PCA-scaled).
    Returns scaled copies + the fitted scaler.
    """
    scaler = StandardScaler()
    cols_to_scale = ["Time", "Amount"]

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return X_train, X_test, scaler


# ──────────────────────────────────────────────
# Imbalance-handling strategies
# ──────────────────────────────────────────────

def apply_smote(X, y):
    sm = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = sm.fit_resample(X, y)
    print(f"    SMOTE  →  {X_res.shape[0]:,} samples "
          f"(fraud: {(y_res == 1).sum():,}  |  legit: {(y_res == 0).sum():,})")
    return X_res, y_res


def apply_adasyn(X, y):
    ada = ADASYN(random_state=RANDOM_SEED)
    X_res, y_res = ada.fit_resample(X, y)
    print(f"    ADASYN →  {X_res.shape[0]:,} samples "
          f"(fraud: {(y_res == 1).sum():,}  |  legit: {(y_res == 0).sum():,})")
    return X_res, y_res


def apply_undersampling(X, y):
    rus = RandomUnderSampler(random_state=RANDOM_SEED)
    X_res, y_res = rus.fit_resample(X, y)
    print(f"    UnderSample →  {X_res.shape[0]:,} samples "
          f"(fraud: {(y_res == 1).sum():,}  |  legit: {(y_res == 0).sum():,})")
    return X_res, y_res


def get_class_weights(y):
    """Compute balanced class weights as a dict {0: w0, 1: w1}."""
    n_samples = len(y)
    n_classes = 2
    counts = np.bincount(y.astype(int))
    weights = {i: n_samples / (n_classes * c) for i, c in enumerate(counts)}
    return weights


def get_sample_weights(y):
    """Per-sample weight array (higher weight for minority class)."""
    cw = get_class_weights(y)
    return np.array([cw[int(label)] for label in y])


# Factory ------------------------------------------------------------------

STRATEGIES = {
    "smote": apply_smote,
    "adasyn": apply_adasyn,
    "undersample": apply_undersampling,
    "none": lambda X, y: (X, y),
}


def get_resampled_data(strategy: str, X, y):
    """
    Return resampled (X, y) according to the named strategy.
    Supported: 'smote', 'adasyn', 'undersample', 'none'.
    """
    strategy = strategy.lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. "
                         f"Choose from {list(STRATEGIES.keys())}")
    return STRATEGIES[strategy](X, y)
