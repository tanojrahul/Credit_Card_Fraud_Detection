"""
anomaly_models.py — 3 unsupervised anomaly-detection models.

Models:
  1. Isolation Forest
  2. One-Class SVM
  3. Local Outlier Factor (novelty mode)

Trained on legitimate (non-fraud) transactions only, evaluated on the full test set.
"""

import time
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix,
)

from src.config import RANDOM_SEED, CONTAMINATION_RATE


CATEGORY = "Anomaly Detection"


def _evaluate_anomaly(name, y_true, y_pred, anomaly_scores, train_time, inference_time):
    """Build a standard result dict for an anomaly detector."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    result = {
        "Model": name,
        "Category": CATEGORY,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC_ROC": roc_auc_score(y_true, anomaly_scores),
        "AUC_PR": average_precision_score(y_true, anomaly_scores),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Train_Time_s": round(train_time, 2),
        "Inference_Time_s": round(inference_time, 4),
        "y_pred": y_pred,
        "y_prob": anomaly_scores,
    }
    return result


def run_anomaly_models(X_train, X_test, y_train, y_test):
    """
    Train anomaly detectors on the legitimate subset of X_train,
    evaluate on the full test set.
    Returns a list of result dicts.
    """
    print("\n" + "=" * 60)
    print("  ANOMALY DETECTION MODELS")
    print("=" * 60)

    X_tr_np = X_train.values if hasattr(X_train, "values") else np.array(X_train)
    X_te_np = X_test.values if hasattr(X_test, "values") else np.array(X_test)
    y_tr_np = y_train.values if hasattr(y_train, "values") else np.array(y_train)
    y_te_np = y_test.values if hasattr(y_test, "values") else np.array(y_test)

    # Train only on legitimate transactions
    X_legit = X_tr_np[y_tr_np == 0]
    print(f"\n  Training on {X_legit.shape[0]:,} legitimate transactions")

    results = []

    # ── 1. Isolation Forest ──
    print(f"\n  ── Isolation Forest ──")
    iso = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION_RATE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    iso.fit(X_legit)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    raw_scores = iso.decision_function(X_te_np)   # lower = more anomalous
    inference_time = time.perf_counter() - t0
    anomaly_scores = -raw_scores                   # flip so higher = more anomalous
    preds = iso.predict(X_te_np)                   # +1 normal, -1 anomaly
    y_pred = (preds == -1).astype(int)

    r = _evaluate_anomaly("Isolation Forest", y_te_np, y_pred, anomaly_scores,
                          train_time, inference_time)
    results.append(r)
    print(f"    F1={r['F1']:.4f}  AUC-PR={r['AUC_PR']:.4f}  AUC-ROC={r['AUC_ROC']:.4f}")

    # ── 2. One-Class SVM ──
    # Use a subsample for speed (OC-SVM is O(n^2))
    print(f"\n  ── One-Class SVM (subsample 10 000 for speed) ──")
    rng = np.random.RandomState(RANDOM_SEED)
    idx = rng.choice(len(X_legit), size=min(10_000, len(X_legit)), replace=False)
    X_legit_sub = X_legit[idx]

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=CONTAMINATION_RATE)
    t0 = time.perf_counter()
    ocsvm.fit(X_legit_sub)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    raw_scores = ocsvm.decision_function(X_te_np)
    inference_time = time.perf_counter() - t0
    anomaly_scores = -raw_scores
    preds = ocsvm.predict(X_te_np)
    y_pred = (preds == -1).astype(int)

    r = _evaluate_anomaly("One-Class SVM", y_te_np, y_pred, anomaly_scores,
                          train_time, inference_time)
    results.append(r)
    print(f"    F1={r['F1']:.4f}  AUC-PR={r['AUC_PR']:.4f}  AUC-ROC={r['AUC_ROC']:.4f}")

    # ── 3. Local Outlier Factor (novelty) ──
    print(f"\n  ── Local Outlier Factor (novelty mode) ──")
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=CONTAMINATION_RATE,
        novelty=True,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    lof.fit(X_legit_sub)  # also use subsample for speed
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    raw_scores = lof.decision_function(X_te_np)
    inference_time = time.perf_counter() - t0
    anomaly_scores = -raw_scores
    preds = lof.predict(X_te_np)
    y_pred = (preds == -1).astype(int)

    r = _evaluate_anomaly("Local Outlier Factor", y_te_np, y_pred, anomaly_scores,
                          train_time, inference_time)
    results.append(r)
    print(f"    F1={r['F1']:.4f}  AUC-PR={r['AUC_PR']:.4f}  AUC-ROC={r['AUC_ROC']:.4f}")

    return results
