"""
evaluation.py — Unified model evaluation engine.

Provides `evaluate_model()` which trains a sklearn-compatible estimator,
records training + inference time, and computes all standard metrics.
"""

import time
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def evaluate_model(model, name: str, category: str,
                   X_train, y_train, X_test, y_test) -> dict:
    """
    Fit `model` on (X_train, y_train), predict on (X_test, y_test),
    and return a standardised result dict with all metrics.

    Works with any sklearn-compatible estimator that has .fit() and
    .predict() / .predict_proba() / .decision_function().
    """
    # Convert to numpy if needed
    X_tr = X_train.values if hasattr(X_train, "values") else np.array(X_train)
    X_te = X_test.values if hasattr(X_test, "values") else np.array(X_test)
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else np.array(y_train).ravel()
    y_te = y_test.values.ravel() if hasattr(y_test, "values") else np.array(y_test).ravel()

    # ── Train ──
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0

    # ── Predict ──
    t0 = time.perf_counter()
    y_pred = model.predict(X_te)
    inference_time = time.perf_counter() - t0

    # ── Probability scores (for AUC) ──
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_te)
    else:
        y_prob = y_pred.astype(float)

    # ── Metrics ──
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    result = {
        "Model": name,
        "Category": category,
        "Accuracy": accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, zero_division=0),
        "Recall": recall_score(y_te, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1": f1_score(y_te, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_te, y_pred),
        "AUC_ROC": roc_auc_score(y_te, y_prob),
        "AUC_PR": average_precision_score(y_te, y_prob),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Train_Time_s": round(train_time, 2),
        "Inference_Time_s": round(inference_time, 4),
        # Keep raw predictions for plotting
        "y_pred": y_pred,
        "y_prob": y_prob,
    }

    print(f"    Accuracy={result['Accuracy']:.4f}  Precision={result['Precision']:.4f}  "
          f"Recall={result['Recall']:.4f}  F1={result['F1']:.4f}")
    print(f"    MCC={result['MCC']:.4f}  AUC-ROC={result['AUC_ROC']:.4f}  "
          f"AUC-PR={result['AUC_PR']:.4f}  Time={train_time:.1f}s")

    return result
