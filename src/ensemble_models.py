"""
ensemble_models.py — Train & evaluate 6 ensemble / boosting models.

Models:
  1. XGBoost             (scale_pos_weight)
  2. LightGBM            (is_unbalance)
  3. CatBoost             (auto_class_weights)
  4. AdaBoost             (SMOTE + DT base)
  5. Gradient Boosting    (SMOTE)
  6. Stacking Classifier  (meta-learner LR over top bases)
"""

import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED
from src.preprocessing import apply_smote, get_class_weights
from src.evaluation import evaluate_model


CATEGORY = "Ensemble / Boosting"


def _compute_scale_pos_weight(y):
    counts = np.bincount(y.astype(int))
    return counts[0] / counts[1]


def _build_models(y_train):
    spw = _compute_scale_pos_weight(y_train)

    return [
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=spw,
                eval_metric="aucpr",
                use_label_encoder=False,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                tree_method="hist",
            ),
            False,
        ),
        (
            "LightGBM",
            LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                is_unbalance=True,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.1,
                auto_class_weights="Balanced",
                random_seed=RANDOM_SEED,
                verbose=0,
            ),
            False,
        ),
        (
            "AdaBoost",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED),
                n_estimators=200,
                learning_rate=0.1,
                random_state=RANDOM_SEED,
            ),
            True,
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                random_state=RANDOM_SEED,
            ),
            True,
        ),
    ]


def _build_stacking(y_train):
    spw = _compute_scale_pos_weight(y_train)
    base_estimators = [
        ("xgb", XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            scale_pos_weight=spw, eval_metric="aucpr",
            use_label_encoder=False, random_state=RANDOM_SEED,
            n_jobs=-1, tree_method="hist",
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            is_unbalance=True, random_state=RANDOM_SEED,
            n_jobs=-1, verbose=-1,
        )),
        ("rf", RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1,
        )),
    ]
    return StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED,
        ),
        cv=3,
        n_jobs=-1,
        passthrough=False,
    )


def run_ensemble_models(X_train, X_test, y_train, y_test):
    """Train all ensemble models and return a list of result dicts."""
    print("\n" + "=" * 60)
    print("  ENSEMBLE / BOOSTING MODELS")
    print("=" * 60)

    results = []
    models = _build_models(y_train)

    # Pre-compute SMOTE for models that need it
    print("\n  Preparing SMOTE-resampled data for AdaBoost & GradientBoosting...")
    X_smote, y_smote = apply_smote(X_train, y_train)

    for name, model, needs_smote in models:
        print(f"\n  ── {name} {'(SMOTE)' if needs_smote else ''} ──")
        Xtr = X_smote if needs_smote else X_train
        ytr = y_smote if needs_smote else y_train
        result = evaluate_model(model, name, CATEGORY, Xtr, ytr, X_test, y_test)
        results.append(result)

    # Stacking Classifier (no SMOTE — base estimators handle imbalance internally)
    print(f"\n  ── Stacking Classifier ──")
    stacking = _build_stacking(y_train)
    result = evaluate_model(stacking, "Stacking Classifier", CATEGORY,
                            X_train, y_train, X_test, y_test)
    results.append(result)

    return results
