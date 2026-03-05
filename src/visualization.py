"""
visualization.py — Publication-quality plots for the fraud-detection benchmark.

All figures are saved to results/plots/ in both PNG (300 DPI) and PDF.
Designed for direct inclusion in a research paper.

Plot catalogue:
  1.  Class distribution bar chart
  2.  Correlation heatmap (top features)
  3.  t-SNE 2D projection
  4.  ROC curves (all models overlay)
  5.  Precision-Recall curves (all models overlay)
  6.  Confusion-matrix grid
  7.  Metrics comparison grouped bar chart
  8.  Metrics comparison heatmap
  9.  Training time bar chart
  10. Inference time bar chart
  11. DL training curves (loss + AUPR per epoch)
  12. Feature importance (RF / XGBoost)
  13. Box plot of cross-val F1 scores
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.manifold import TSNE

from src.config import (
    PLOTS_DIR, PLOT_DPI, PLOT_FORMAT, FIGSIZE_WIDE, FIGSIZE_SQUARE,
    COLOR_PALETTE, TSNE_SAMPLE_SIZE, RANDOM_SEED,
)

# ── Global style ──
sns.set_theme(style="whitegrid", palette=COLOR_PALETTE, font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": PLOT_DPI,
    "savefig.dpi": PLOT_DPI,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
})


def _save(fig, name):
    """Save figure in all configured formats."""
    for fmt in PLOT_FORMAT:
        path = os.path.join(PLOTS_DIR, f"{name}.{fmt}")
        fig.savefig(path, format=fmt, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] {name}")


# ═══════════════════════════════════════════════
# 1. Class distribution
# ═══════════════════════════════════════════════

def plot_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = df["Class"].value_counts().sort_index()

    # Bar chart
    bars = axes[0].bar(["Legitimate (0)", "Fraud (1)"], counts.values,
                       color=[sns.color_palette(COLOR_PALETTE)[0],
                              sns.color_palette(COLOR_PALETTE)[1]])
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                     f"{val:,}", ha="center", fontweight="bold")
    axes[0].set_title("Transaction Class Distribution")
    axes[0].set_ylabel("Count")

    # Pie chart
    axes[1].pie(counts.values, labels=["Legitimate", "Fraud"],
                autopct="%1.3f%%", colors=sns.color_palette(COLOR_PALETTE)[:2],
                startangle=90, explode=(0, 0.1))
    axes[1].set_title("Class Proportion")

    fig.suptitle("Credit Card Fraud — Class Imbalance", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "01_class_distribution")


# ═══════════════════════════════════════════════
# 2. Correlation heatmap
# ═══════════════════════════════════════════════

def plot_correlation_heatmap(df):
    corr = df.corr()
    # Top features most correlated with Class
    top_features = corr["Class"].abs().sort_values(ascending=False).head(16).index.tolist()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr.loc[top_features, top_features], annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title("Correlation Heatmap — Top 15 Features vs Class", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "02_correlation_heatmap")


# ═══════════════════════════════════════════════
# 3. t-SNE visualisation
# ═══════════════════════════════════════════════

def plot_tsne(df, sample_size=TSNE_SAMPLE_SIZE):
    print("    Computing t-SNE (this may take a minute)...")
    # Balanced sample: all fraud + random legitimate
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0].sample(n=min(sample_size, len(df[df["Class"] == 0])),
                                         random_state=RANDOM_SEED)
    subset = pd.concat([fraud, legit]).sample(frac=1, random_state=RANDOM_SEED)

    X_sub = subset.drop(columns=["Class"]).values
    y_sub = subset["Class"].values

    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, n_iter=1000)
    emb = tsne.fit_transform(X_sub)

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    scatter = ax.scatter(emb[:, 0], emb[:, 1], c=y_sub, cmap="coolwarm",
                         alpha=0.6, s=8, edgecolors="none")
    legend = ax.legend(*scatter.legend_elements(), title="Class", labels=["Legit", "Fraud"])
    ax.add_artist(legend)
    ax.set_title("t-SNE Projection of Transactions", fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    _save(fig, "03_tsne_projection")


# ═══════════════════════════════════════════════
# 4. ROC curves (overlay)
# ═══════════════════════════════════════════════

def plot_roc_curves(results_list, y_test):
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    y_te = y_test.values if hasattr(y_test, "values") else np.array(y_test)

    colors = plt.cm.tab20(np.linspace(0, 1, len(results_list)))
    for i, r in enumerate(results_list):
        fpr, tpr, _ = roc_curve(y_te, r["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], lw=1.5,
                label=f"{r['Model']} (AUC={roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, "04_roc_curves")


# ═══════════════════════════════════════════════
# 5. Precision-Recall curves (overlay)
# ═══════════════════════════════════════════════

def plot_pr_curves(results_list, y_test):
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    y_te = y_test.values if hasattr(y_test, "values") else np.array(y_test)

    colors = plt.cm.tab20(np.linspace(0, 1, len(results_list)))
    for i, r in enumerate(results_list):
        prec, rec, _ = precision_recall_curve(y_te, r["y_prob"])
        ap = average_precision_score(y_te, r["y_prob"])
        ax.plot(rec, prec, color=colors[i], lw=1.5,
                label=f"{r['Model']} (AP={ap:.4f})")

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — All Models (Primary Metric for Imbalanced Data)",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, "05_precision_recall_curves")


# ═══════════════════════════════════════════════
# 6. Confusion matrix grid
# ═══════════════════════════════════════════════

def plot_confusion_matrices(results_list, y_test):
    y_te = y_test.values if hasattr(y_test, "values") else np.array(y_test)
    n = len(results_list)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, r in enumerate(results_list):
        cm = confusion_matrix(y_te, r["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"],
                    ax=axes[i], cbar=False)
        axes[i].set_title(r["Model"], fontsize=10, fontweight="bold")
        axes[i].set_ylabel("True")
        axes[i].set_xlabel("Predicted")

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "06_confusion_matrices")


# ═══════════════════════════════════════════════
# 7. Metrics comparison bar chart
# ═══════════════════════════════════════════════

def plot_metrics_comparison_bars(results_df):
    metrics = ["F1", "AUC_ROC", "AUC_PR", "MCC"]
    df_melt = results_df.melt(id_vars=["Model", "Category"], value_vars=metrics,
                               var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(18, 8))
    sns.barplot(data=df_melt, x="Model", y="Score", hue="Metric", ax=ax,
                palette="viridis")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_title("Model Comparison — Key Metrics", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "07_metrics_comparison_bars")


# ═══════════════════════════════════════════════
# 8. Metrics comparison heatmap
# ═══════════════════════════════════════════════

def plot_metrics_heatmap(results_df):
    metrics = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "MCC", "AUC_ROC", "AUC_PR"]
    heat_data = results_df.set_index("Model")[metrics].astype(float)

    fig, ax = plt.subplots(figsize=(14, max(6, 0.5 * len(heat_data))))
    sns.heatmap(heat_data, annot=True, fmt=".4f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, vmin=0, vmax=1)
    ax.set_title("Metrics Heatmap — All Models", fontsize=13, fontweight="bold")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    _save(fig, "08_metrics_heatmap")


# ═══════════════════════════════════════════════
# 9. Training time bar chart
# ═══════════════════════════════════════════════

def plot_training_time(results_df):
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = sns.color_palette("Set2", n_colors=len(results_df))
    bars = ax.barh(results_df["Model"], results_df["Train_Time_s"], color=colors)
    for bar, val in zip(bars, results_df["Train_Time_s"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}s", va="center", fontsize=9)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "09_training_time")


# ═══════════════════════════════════════════════
# 10. Inference time bar chart
# ═══════════════════════════════════════════════

def plot_inference_time(results_df):
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = sns.color_palette("Set3", n_colors=len(results_df))
    bars = ax.barh(results_df["Model"], results_df["Inference_Time_s"], color=colors)
    for bar, val in zip(bars, results_df["Inference_Time_s"]):
        ax.text(bar.get_width() + max(results_df["Inference_Time_s"]) * 0.02,
                bar.get_y() + bar.get_height()/2,
                f"{val:.4f}s", va="center", fontsize=9)
    ax.set_xlabel("Inference Time (seconds)")
    ax.set_title("Inference Time Comparison (Full Test Set)", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "10_inference_time")


# ═══════════════════════════════════════════════
# 11. DL training curves
# ═══════════════════════════════════════════════

def plot_dl_training_curves(training_curves: dict):
    """training_curves: {model_name: {"train_losses": [...], "val_aupr": [...]}}"""
    if not training_curves:
        return

    n = len(training_curves)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n), squeeze=False)

    for i, (name, data) in enumerate(training_curves.items()):
        epochs = range(1, len(data["train_losses"]) + 1)
        # Loss
        axes[i, 0].plot(epochs, data["train_losses"], "b-", lw=1.5)
        axes[i, 0].set_title(f"{name} — Training Loss", fontweight="bold")
        axes[i, 0].set_xlabel("Epoch")
        axes[i, 0].set_ylabel("Loss")
        axes[i, 0].grid(True, alpha=0.3)

        # Val AUPR
        axes[i, 1].plot(epochs, data["val_aupr"], "r-", lw=1.5)
        axes[i, 1].set_title(f"{name} — Validation AUC-PR", fontweight="bold")
        axes[i, 1].set_xlabel("Epoch")
        axes[i, 1].set_ylabel("AUC-PR")
        axes[i, 1].grid(True, alpha=0.3)

    fig.suptitle("Deep Learning Training Curves", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "11_dl_training_curves")


# ═══════════════════════════════════════════════
# 12. Feature importance
# ═══════════════════════════════════════════════

def plot_feature_importance(model, feature_names, model_name="Model", top_n=20):
    """Plot feature importance from a tree-based model."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        print(f"    [SKIP] {model_name} has no feature_importances_")
        return

    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), importances[indices],
            color=sns.color_palette("viridis", len(indices)))
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Features — {model_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save(fig, f"12_feature_importance_{safe_name}")


# ═══════════════════════════════════════════════
# 13. Cross-validation box plots
# ═══════════════════════════════════════════════

def plot_cv_boxplot(cv_results: dict):
    """
    cv_results: {model_name: [f1_fold1, f1_fold2, ...]}
    """
    if not cv_results:
        return
    data = []
    for name, scores in cv_results.items():
        for s in scores:
            data.append({"Model": name, "F1": s})
    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(data=df, x="Model", y="F1", ax=ax, palette=COLOR_PALETTE)
    sns.stripplot(data=df, x="Model", y="F1", ax=ax, color="black",
                  size=4, alpha=0.6, jitter=True)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_title("5-Fold Cross-Validation F1 Scores", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    _save(fig, "13_cv_f1_boxplot")


# ═══════════════════════════════════════════════
# 14. Category-wise radar/spider chart
# ═══════════════════════════════════════════════

def plot_category_radar(results_df):
    """Radar chart comparing average metrics per model category."""
    metrics = ["Precision", "Recall", "F1", "MCC", "AUC_ROC", "AUC_PR"]
    categories = results_df["Category"].unique()
    avg = results_df.groupby("Category")[metrics].mean()

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = sns.color_palette(COLOR_PALETTE, len(categories))

    for i, cat in enumerate(categories):
        values = avg.loc[cat].tolist()
        values += values[:1]
        ax.plot(angles, values, "o-", lw=2, label=cat, color=colors[i])
        ax.fill(angles, values, alpha=0.15, color=colors[i])

    ax.set_thetagrids(np.degrees(angles[:-1]), metrics)
    ax.set_ylim(0, 1)
    ax.set_title("Average Metrics by Model Category", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="lower right", bbox_to_anchor=(1.3, 0))
    fig.tight_layout()
    _save(fig, "14_category_radar")


# ═══════════════════════════════════════════════
# Master runner
# ═══════════════════════════════════════════════

def generate_all_plots(df, results_list, results_df, y_test,
                       training_curves=None, cv_results=None,
                       feature_models=None, feature_names=None):
    """
    Generate all visualisations.

    Parameters
    ----------
    df              : original DataFrame
    results_list    : list of result dicts (with y_pred, y_prob)
    results_df      : summary DataFrame (no y_pred/y_prob columns)
    y_test          : true test labels
    training_curves : dict from deep_learning_models (optional)
    cv_results      : dict {model_name: [cv_f1_scores]} (optional)
    feature_models  : list of (model, model_name) for feature importance (optional)
    feature_names   : list of feature column names (optional)
    """
    print("\n" + "=" * 60)
    print("  GENERATING PLOTS")
    print("=" * 60)

    # EDA plots
    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_tsne(df)

    # Model comparison plots
    plot_roc_curves(results_list, y_test)
    plot_pr_curves(results_list, y_test)
    plot_confusion_matrices(results_list, y_test)
    plot_metrics_comparison_bars(results_df)
    plot_metrics_heatmap(results_df)
    plot_training_time(results_df)
    plot_inference_time(results_df)
    plot_category_radar(results_df)

    # Optional plots
    if training_curves:
        plot_dl_training_curves(training_curves)

    if cv_results:
        plot_cv_boxplot(cv_results)

    if feature_models and feature_names:
        for model, name in feature_models:
            plot_feature_importance(model, feature_names, model_name=name)

    print(f"\n  All plots saved to {PLOTS_DIR}")
