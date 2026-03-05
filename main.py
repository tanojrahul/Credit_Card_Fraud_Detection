"""
main.py — Orchestrator for the Credit Card Fraud Detection benchmark.

Usage:
    python main.py                  # run everything
    python main.py --skip-dl        # skip deep learning
    python main.py --skip-anomaly   # skip anomaly detection
    python main.py --skip-cv        # skip cross-validation box plots
"""

import sys
import os
import argparse
import warnings
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")

# ── Ensure project root is on sys.path ──
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    RANDOM_SEED, RUN_CLASSICAL, RUN_ENSEMBLE, RUN_DEEP_LEARNING, RUN_ANOMALY,
    CV_FOLDS, CV_SAMPLE_SIZE,
)
from src.data_loader import load_and_split
from src.preprocessing import scale_features
from src.utils import results_to_dataframe, print_summary, save_results
from src.visualization import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection Benchmark")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--skip-dl", action="store_true")
    parser.add_argument("--skip-anomaly", action="store_true")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip cross-validation (faster)")
    parser.add_argument("--skip-tsne", action="store_true",
                        help="Skip t-SNE plot (saves ~2min)")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip all plot generation")
    return parser.parse_args()


def run_cross_validation(X_train, y_train, feature_names):
    """Run 5-fold stratified CV for key models, return {name: [f1_scores]}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION (5-fold, F1)")
    print("=" * 60)

    # Sub-sample for speed
    X_cv = X_train.values if hasattr(X_train, "values") else np.array(X_train)
    y_cv = y_train.values if hasattr(y_train, "values") else np.array(y_train)

    if len(X_cv) > CV_SAMPLE_SIZE:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_cv), CV_SAMPLE_SIZE, replace=False)
        X_cv, y_cv = X_cv[idx], y_cv[idx]
        print(f"  Using {CV_SAMPLE_SIZE:,} samples for CV")

    n_neg = (y_cv == 0).sum()
    n_pos = (y_cv == 1).sum()
    spw = n_neg / n_pos if n_pos > 0 else 1.0

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, solver="lbfgs",
            random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, scale_pos_weight=spw,
            eval_metric="aucpr", use_label_encoder=False,
            random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist"
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100, is_unbalance=True,
            random_state=RANDOM_SEED, n_jobs=-1, verbose=-1
        ),
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    cv_results = {}

    for name, model in models.items():
        print(f"  {name} ... ", end="", flush=True)
        scores = cross_val_score(model, X_cv, y_cv, cv=skf, scoring="f1",
                                 n_jobs=-1, error_score="raise")
        cv_results[name] = scores.tolist()
        print(f"F1 = {scores.mean():.4f} ± {scores.std():.4f}")

    return cv_results


def main():
    args = parse_args()
    total_t0 = time.perf_counter()

    print("\n" + "#" * 60)
    print("#  CREDIT CARD FRAUD DETECTION — BENCHMARK SUITE")
    print("#  Comprehensive Classical + Ensemble + DL + Anomaly Models")
    print("#" * 60)

    # ── 1. Load & split ──
    X_train, X_test, y_train, y_test, df = load_and_split()

    # ── 2. Scale ──
    print("\n  Scaling features (Time, Amount)...")
    X_train, X_test, scaler = scale_features(X_train, X_test)
    feature_names = X_train.columns.tolist()

    all_results = []
    training_curves = {}
    feature_models = []

    # ── 3. Classical ML ──
    if RUN_CLASSICAL and not args.skip_classical:
        from src.classical_models import run_classical_models
        results = run_classical_models(X_train, X_test, y_train, y_test)
        all_results.extend(results)

        # Save Random Forest for feature importance
        for r in results:
            if r["Model"] == "Random Forest":
                # re-extract the fitted model — need to re-import
                from sklearn.ensemble import RandomForestClassifier
                # The model was already trained inside evaluate_model; let's train a quick one
                rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                            random_state=RANDOM_SEED, n_jobs=-1)
                rf.fit(X_train, y_train)
                feature_models.append((rf, "Random Forest"))
                break

    # ── 4. Ensemble / Boosting ──
    if RUN_ENSEMBLE and not args.skip_ensemble:
        from src.ensemble_models import run_ensemble_models
        results = run_ensemble_models(X_train, X_test, y_train, y_test)
        all_results.extend(results)

        # Save XGBoost for feature importance
        from xgboost import XGBClassifier
        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        spw = n_neg / n_pos
        xgb_fi = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            scale_pos_weight=spw, eval_metric="aucpr",
            use_label_encoder=False, random_state=RANDOM_SEED,
            n_jobs=-1, tree_method="hist"
        )
        xgb_fi.fit(X_train, y_train)
        feature_models.append((xgb_fi, "XGBoost"))

    # ── 5. Deep Learning ──
    if RUN_DEEP_LEARNING and not args.skip_dl:
        from src.deep_learning_models import run_deep_learning_models
        dl_results, dl_curves = run_deep_learning_models(X_train, X_test, y_train, y_test)
        all_results.extend(dl_results)
        training_curves.update(dl_curves)

    # ── 6. Anomaly Detection ──
    if RUN_ANOMALY and not args.skip_anomaly:
        from src.anomaly_models import run_anomaly_models
        anom_results = run_anomaly_models(X_train, X_test, y_train, y_test)
        all_results.extend(anom_results)

    # ── 7. Build comparison table ──
    # Strip y_pred/y_prob from the summary DataFrame (keep them in results_list)
    results_for_table = []
    for r in all_results:
        row = {k: v for k, v in r.items() if k not in ("y_pred", "y_prob")}
        results_for_table.append(row)
    results_df = results_to_dataframe(results_for_table)
    print_summary(results_df)
    save_results(results_df)

    # ── 8. Cross-validation ──
    cv_results = None
    if not args.skip_cv:
        cv_results = run_cross_validation(X_train, y_train, feature_names)

    # ── 9. Plots ──
    if not args.skip_plots:
        generate_all_plots(
            df=df,
            results_list=all_results,
            results_df=results_df,
            y_test=y_test,
            training_curves=training_curves if training_curves else None,
            cv_results=cv_results,
            feature_models=feature_models if feature_models else None,
            feature_names=feature_names,
        )

    total_time = time.perf_counter() - total_t0
    print("\n" + "#" * 60)
    print(f"#  BENCHMARK COMPLETE — Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"#  Models evaluated: {len(all_results)}")
    print(f"#  Results: results/tables/  |  Plots: results/plots/")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    main()
