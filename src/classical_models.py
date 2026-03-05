"""
classical_models.py — Train & evaluate 6 classical ML models.

Models:
  1. Logistic Regression   (class_weight='balanced')
  2. Linear SVM            (class_weight='balanced')
  3. Decision Tree         (class_weight='balanced')
  4. Random Forest         (class_weight='balanced')
  5. K-Nearest Neighbors   (SMOTE resampled)
  6. Gaussian Naive Bayes  (SMOTE resampled)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV

from src.config import RANDOM_SEED
from src.preprocessing import apply_smote
from src.evaluation import evaluate_model


CATEGORY = "Classical ML"


def _build_models():
    """Return list of (name, model, needs_smote) tuples."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "Linear SVM",
            CalibratedClassifierCV(
                LinearSVC(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                    dual=True,
                ),
                cv=3,
            ),
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "K-Nearest Neighbors",
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            True,
        ),
        (
            "Gaussian Naive Bayes",
            GaussianNB(),
            True,
        ),
    ]


def run_classical_models(X_train, X_test, y_train, y_test):
    """
    Train all classical models and return a list of result dicts.
    """
    print("\n" + "=" * 60)
    print("  CLASSICAL ML MODELS")
    print("=" * 60)

    results = []
    # Pre-compute SMOTE data once for models that need it
    print("\n  Preparing SMOTE-resampled data for KNN & NB...")
    X_smote, y_smote = apply_smote(X_train, y_train)

    for name, model, needs_smote in _build_models():
        print(f"\n  ── {name} {'(SMOTE)' if needs_smote else '(balanced weights)'} ──")
        Xtr = X_smote if needs_smote else X_train
        ytr = y_smote if needs_smote else y_train
        result = evaluate_model(model, name, CATEGORY, Xtr, ytr, X_test, y_test)
        results.append(result)

    return results
