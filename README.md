# Credit Card Fraud Detection — Classical & Deep ML Benchmark Suite

A research-grade, comprehensive benchmark of **19 machine learning models** across four categories applied to the highly-imbalanced Credit Card Fraud Detection dataset. Designed for direct comparison with quantum ML approaches in a research paper.

---

## Table of Contents

1. [Dataset](#1-dataset)
2. [Project Structure](#2-project-structure)
3. [Quick Start](#3-quick-start)
4. [Model Inventory](#4-model-inventory)
   - [4.1 Classical ML (6 models)](#41-classical-ml)
   - [4.2 Ensemble & Boosting (6 models)](#42-ensemble--boosting)
   - [4.3 Deep Learning (4 architectures)](#43-deep-learning)
   - [4.4 Anomaly Detection (3 models)](#44-anomaly-detection)
5. [Architecture Diagrams](#5-architecture-diagrams)
   - [MLP](#mlp)
   - [1D-CNN](#1d-cnn)
   - [Bidirectional LSTM](#bidirectional-lstm)
   - [Autoencoder](#autoencoder)
6. [Imbalance Handling Strategies](#6-imbalance-handling-strategies)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Outputs & Visualisations](#8-outputs--visualisations)
9. [Configuration Reference](#9-configuration-reference)
10. [CLI Usage](#10-cli-usage)
11. [Dependencies](#11-dependencies)
12. [Reproducibility](#12-reproducibility)
13. [Results Directory Layout](#13-results-directory-layout)
14. [Notes for Quantum ML Comparison](#14-notes-for-quantum-ml-comparison)

---

## 1. Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **File** | `Dataset/creditcard.csv` |
| **Rows** | 284,807 transactions |
| **Features** | 30 input features + 1 label |
| **Fraud rate** | ~0.173 % (492 fraud / 284,315 legitimate) |
| **Imbalance ratio** | ≈ 577 : 1 |

### Feature Description

| Feature | Description |
|---|---|
| `Time` | Seconds elapsed since first transaction in dataset |
| `V1` – `V28` | 28 PCA-transformed, anonymised features (mean=0, unit variance) |
| `Amount` | Transaction amount in USD |
| `Class` | **Target** — `0` = Legitimate, `1` = Fraudulent |

> `Time` and `Amount` are the only raw (non-PCA) features and receive `StandardScaler` normalisation during preprocessing. `V1`–`V28` are already scaled.

---

## 2. Project Structure

```
Credit_Card_Fraud_Detection/
│
├── Dataset/
│   └── creditcard.csv              ← raw dataset (not included in repo)
│
├── src/
│   ├── __init__.py
│   ├── config.py                   ← centralised hyperparams, paths, device detection
│   ├── data_loader.py              ← load CSV, EDA stats, stratified train/test split
│   ├── preprocessing.py            ← scaling, SMOTE, ADASYN, undersampling, class weights
│   ├── classical_models.py         ← 6 classical ML models
│   ├── ensemble_models.py          ← 6 ensemble / boosting models
│   ├── deep_learning_models.py     ← 4 PyTorch deep learning architectures
│   ├── anomaly_models.py           ← 3 unsupervised anomaly detectors
│   ├── evaluation.py               ← unified metrics engine for all models
│   ├── visualization.py            ← 13+ publication-quality plots
│   └── utils.py                    ← logging, timing, result aggregation
│
├── main.py                         ← end-to-end orchestrator with CLI flags
├── requirements.txt
├── README.md
│
└── results/                        ← auto-created at runtime
    ├── plots/                      ← PNG (300 DPI) + PDF for every figure
    ├── tables/                     ← CSV and LaTeX comparison tables
    └── models/                     ← saved model checkpoints
```

---

## 3. Quick Start

```bash
# 1. Clone / enter project
cd Credit_Card_Fraud_Detection

# 2. Create virtual environment
python -m venv venv
.\venv\Scripts\activate          # Windows
# source venv/bin/activate       # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full benchmark (all 19 models)
python main.py

# 5. (Faster) Skip slow components during development
python main.py --skip-dl --skip-tsne
```

Results are written to `results/tables/` and `results/plots/` automatically.

---

## 4. Model Inventory

### 4.1 Classical ML

| # | Model | Imbalance Strategy | Key Hyperparameters |
|---|---|---|---|
| 1 | **Logistic Regression** | `class_weight='balanced'` | `solver=lbfgs`, `max_iter=1000`, `n_jobs=-1` |
| 2 | **Linear SVM** | `class_weight='balanced'` | Wrapped in `CalibratedClassifierCV(cv=3)` for probability output; `max_iter=2000` |
| 3 | **Decision Tree** | `class_weight='balanced'` | Default depth (unpruned), `random_state=42` |
| 4 | **Random Forest** | `class_weight='balanced'` | `n_estimators=200`, `n_jobs=-1`, `random_state=42` |
| 5 | **K-Nearest Neighbors** | SMOTE resampled | `n_neighbors=5`, Euclidean distance, `n_jobs=-1` |
| 6 | **Gaussian Naive Bayes** | SMOTE resampled | Default Gaussian likelihood |

> **Note:** Linear SVM does not natively output calibrated probabilities, so it is wrapped with `CalibratedClassifierCV` to enable AUC computation.

---

### 4.2 Ensemble & Boosting

| # | Model | Imbalance Strategy | Key Hyperparameters |
|---|---|---|---|
| 1 | **XGBoost** | `scale_pos_weight = neg/pos ≈ 577` | `n_estimators=300`, `max_depth=6`, `lr=0.1`, `tree_method=hist`, `eval_metric=aucpr` |
| 2 | **LightGBM** | `is_unbalance=True` | `n_estimators=300`, `max_depth=6`, `lr=0.1`, `verbose=-1` |
| 3 | **CatBoost** | `auto_class_weights='Balanced'` | `iterations=300`, `depth=6`, `lr=0.1`, `verbose=0` |
| 4 | **AdaBoost** | SMOTE resampled | `n_estimators=200`, `lr=0.1`, base: `DecisionTree(max_depth=3)`, `algorithm=SAMME` |
| 5 | **Gradient Boosting** | SMOTE resampled | `n_estimators=200`, `max_depth=5`, `lr=0.1` |
| 6 | **Stacking Classifier** | Class weights on base learners | Meta-learner: `LogisticRegression`; base: Random Forest + XGBoost + LightGBM; `cv=5` |

---

### 4.3 Deep Learning

All deep learning models are implemented in **PyTorch** and:
- Auto-detect GPU via `torch.cuda.is_available()` — fall back to CPU transparently
- Use `BCEWithLogitsLoss` with `pos_weight` (≈ 577) for class imbalance (except Autoencoder)
- Are trained for up to **50 epochs** with **early stopping** (patience = 7, monitored on validation AUC-PR)
- Use **Adam optimiser** (`lr = 1e-3`)
- Use a **batch size of 512**
- Reserve **15% of training data** as a validation set for early stopping
- Save training loss curves for per-epoch visualisation

| # | Architecture | Input Shape | Output | Imbalance Handling |
|---|---|---|---|---|
| 1 | **MLP** | `(N, 30)` | Binary | `pos_weight` in loss |
| 2 | **1D-CNN** | `(N, 1, 30)` | Binary | `pos_weight` in loss |
| 3 | **Bidirectional LSTM** | `(N, 30, 1)` | Binary | `pos_weight` in loss |
| 4 | **Autoencoder** | `(N, 30)` — trained on legitmate only | Reconstruction score | Threshold on MSE |

---

### 4.4 Anomaly Detection

| # | Model | Training Data | Anomaly Score | Key Parameters |
|---|---|---|---|---|
| 1 | **Isolation Forest** | Legitimate transactions only | Negative anomaly score → normalised to [0,1] | `n_estimators=200`, `contamination=0.00173` |
| 2 | **One-Class SVM** | Legitimate transactions only | Signed distance to decision boundary | `kernel=rbf`, `nu=0.00173` |
| 3 | **Local Outlier Factor** | Legitimate transactions only | Negative LOF score → normalised | `novelty=True`, `contamination=0.00173`, `n_jobs=-1` |

> Anomaly detectors are **unsupervised** — they see no fraud labels during training. Fraud labels are only used at evaluation time. `contamination=0.00173` matches the true dataset fraud rate.

---

## 5. Architecture Diagrams

### MLP

```
Input (30 features)
       │
  ┌────▼────┐
  │ Linear  │  → 128 units
  │ BN + ReLU + Dropout(0.3)
  └────┬────┘
       │
  ┌────▼────┐
  │ Linear  │  → 64 units
  │ BN + ReLU + Dropout(0.3)
  └────┬────┘
       │
  ┌────▼────┐
  │ Linear  │  → 32 units
  │ BN + ReLU + Dropout(0.2)
  └────┬────┘
       │
  ┌────▼────┐
  │ Linear  │  → 1 (logit)
  └────┬────┘
       │
  Sigmoid → P(fraud)

Total parameters: ~12,577
```

**Design rationale:** Progressive width reduction (128→64→32→1) combined with BatchNorm + Dropout at each layer provides strong regularisation against the heavily imbalanced training signal.

---

### 1D-CNN

```
Input (30 features)
       │   reshape
(batch, 1, 30)  ← treat features as a 1D "sequence"
       │
  ┌────▼────────────────────┐
  │ Conv1d(1→32, k=3, p=1)  │
  │ BatchNorm1d(32) + ReLU  │
  └────┬────────────────────┘
       │
  ┌────▼────────────────────┐
  │ Conv1d(32→64, k=3, p=1) │
  │ BatchNorm1d(64) + ReLU  │
  └────┬────────────────────┘
       │
  AdaptiveAvgPool1d(1)  ← Global Average Pooling
  (batch, 64, 1)  →  squeeze  →  (batch, 64)
       │
  ┌────▼────┐
  │ Linear  │  → 32 units + ReLU + Dropout(0.3)
  └────┬────┘
       │
  ┌────▼────┐
  │ Linear  │  → 1 (logit)
  └────┬────┘
       │
  Sigmoid → P(fraud)

Total parameters: ~8,897
```

**Design rationale:** 1D convolutions learn local correlations between adjacent PCA features. Global Average Pooling provides spatial invariance and acts as a strong regulariser.

---

### Bidirectional LSTM

```
Input (30 features)
       │   reshape
(batch, 30, 1)  ← 30 time-steps, 1 feature each
       │
  ┌────▼──────────────────────────────────────┐
  │  BiLSTM: input_size=1, hidden=64,         │
  │          num_layers=2, bidirectional=True  │
  │          dropout=0.3 (between layers)      │
  │  Output: (batch, 30, 128)  [64 × 2 dirs]  │
  └────┬──────────────────────────────────────┘
       │  take last time-step
  (batch, 128)
       │
  ┌────▼────┐
  │ Linear  │  → 32 units + ReLU + Dropout(0.3)
  └────┬────┘
       │
  ┌────▼────┐
  │ Linear  │  → 1 (logit)
  └────┬────┘
       │
  Sigmoid → P(fraud)

Total parameters: ~100,001  (dominates due to LSTM gates)
```

**Design rationale:** Each PCA component is treated as a time-step. Bidirectional processing lets the model see both forward and backward context across the feature sequence. Two stacked LSTM layers capture higher-order dependencies.

---

### Autoencoder

```
  ┌── ENCODER ───────────────────┐
  │  Input (30 features)         │
  │  Linear(30→16) + ReLU        │
  │  Linear(16→8)  + ReLU        │
  │  Bottleneck representation   │
  └──────────────────────────────┘
            │  (8-dim)
  ┌── DECODER ───────────────────┐
  │  Linear(8→16)  + ReLU        │
  │  Linear(16→30)               │
  │  Reconstructed features      │
  └──────────────────────────────┘

Training:  MSELoss on legitimate transactions only
Inference: Reconstruction error = Σ(x̂ - x)²  per sample
Threshold: Optimised on validation set; scores used as anomaly scores for AUC
```

**Design rationale:** The autoencoder is trained exclusively on non-fraud data, so it learns a compact representation of *normal* behaviour. At inference, fraudulent transactions produce higher reconstruction errors because they fall outside the learned manifold. This mimics the quantum anomaly detection paradigm, making it a natural baseline.

---

## 6. Imbalance Handling Strategies

The dataset has an extreme imbalance (~577:1). Four complementary strategies are applied:

| Strategy | Models Using It | How It Works |
|---|---|---|
| **Class Weights** (`balanced`) | Logistic Regression, Linear SVM, Decision Tree, Random Forest | Inversely weights each sample by class frequency: `w_i = N / (K × N_k)`. No resampling. |
| **`scale_pos_weight` / `pos_weight`** | XGBoost, LightGBM, CatBoost, all DL models | Scales gradient contributions from the minority class up by `neg_count / pos_count ≈ 577`. |
| **SMOTE** (Synthetic Minority Over-sampling Technique) | KNN, Naive Bayes, AdaBoost, Gradient Boosting | Generates synthetic fraud samples by interpolating between existing fraud samples in feature space using k-NN (k=5). Resamples only training data; test set never touched. |
| **Contamination Rate** | Isolation Forest, One-Class SVM, LOF | Sets the decision threshold matching the true fraud rate (0.173%), so the model flags approximately the correct proportion of samples as anomalous. |

---

## 7. Evaluation Metrics

Every model is evaluated on the held-out 20% test set using the following metrics:

| Metric | Formula | Why It Matters for Fraud |
|---|---|---|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Baseline, but misleading for imbalanced data |
| **Precision** | TP/(TP+FP) | Cost of false alarms |
| **Recall (Sensitivity)** | TP/(TP+FN) | Cost of missed fraud — usually most critical |
| **Specificity** | TN/(TN+FP) | Proportion of legitimate transactions correctly cleared |
| **F1-Score** | 2×Precision×Recall/(Precision+Recall) | Harmonic mean balancing precision and recall |
| **MCC** | (TP×TN−FP×FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN)) | Most reliable single metric for imbalanced binary classification |
| **AUC-ROC** | Area under ROC curve | Discrimination ability across all thresholds |
| **AUC-PR** | Area under Precision-Recall curve | ★ **Primary metric** — most informative for highly imbalanced data |
| **Training Time (s)** | Wall-clock time | Computational cost |
| **Inference Time (s)** | Wall-clock time on full test set | Deployment latency |

> **Why AUC-PR is the primary metric:** With 577:1 imbalance, a trivial model that predicts all-negative achieves >99.8% accuracy and AUC-ROC ~0.5. AUC-PR is sensitive to the minority class performance and cannot be gamed this way.

---

## 8. Outputs & Visualisations

All outputs are written to `results/` at runtime. Every plot is saved as both **PNG (300 DPI)** and **PDF** (for direct LaTeX paper inclusion).

### Tables (`results/tables/`)

| File | Content |
|---|---|
| `comparison_table.csv` | Master table: all 19 models × all metrics |
| `comparison_table.tex` | LaTeX-ready `\begin{table}` for paper insertion |
| `cv_scores.csv` | Cross-validation F1 scores (5-fold) per model |

### Figures (`results/plots/`)

| # | Filename | Description |
|---|---|---|
| 1 | `01_class_distribution.*` | Bar chart: fraud vs. legitimate counts with percentage annotation |
| 2 | `02_correlation_heatmap.*` | Pearson correlation of all features with `Class` |
| 3 | `03_tsne.*` | t-SNE 2D projection (5,000 samples), coloured by class |
| 4 | `04_roc_curves.*` | Overlay ROC curves for all 19 models with AUC in legend |
| 5 | `05_pr_curves.*` | Overlay Precision-Recall curves with AP score in legend |
| 6 | `06_confusion_matrices.*` | Grid of normalised confusion matrix heatmaps |
| 7 | `07_metrics_comparison_bar.*` | Grouped bar chart: F1, AUC-ROC, AUC-PR, MCC per model |
| 8 | `08_metrics_heatmap.*` | Models × Metrics colour-coded table (best = darkest) |
| 9 | `09_training_time.*` | Horizontal bar chart: wall-clock training time |
| 10 | `10_inference_time.*` | Horizontal bar chart: prediction latency |
| 11 | `11_dl_training_curves.*` | Loss + AUC-PR vs. epoch for each DL model |
| 12 | `12_feature_importance.*` | Top-20 features from Random Forest and XGBoost |
| 13 | `13_cv_boxplot.*` | Box plots of 5-fold CV F1 distributions (classical + ensemble) |

---

## 9. Configuration Reference

All settings are centralised in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `RANDOM_SEED` | `42` | Global seed for NumPy, PyTorch, and all sklearn models |
| `TEST_SIZE` | `0.2` | Stratified test set fraction (80/20 split) |
| `CV_FOLDS` | `5` | Number of stratified k-folds for cross-validation |
| `CV_SAMPLE_SIZE` | `50,000` | Subsample size for CV (speed; stratified) |
| `DEVICE` | Auto | `cuda` if GPU available, else `cpu` |
| `DL_EPOCHS` | `50` | Maximum training epochs for DL models |
| `DL_BATCH_SIZE` | `512` | Mini-batch size |
| `DL_LEARNING_RATE` | `1e-3` | Adam optimiser learning rate |
| `DL_EARLY_STOP_PATIENCE` | `7` | Epochs without AUC-PR improvement before early stop |
| `DL_VALIDATION_SPLIT` | `0.15` | Fraction of training data held for validation / early stopping |
| `CONTAMINATION_RATE` | `0.00173` | True fraud rate; used by unsupervised anomaly detectors |
| `TSNE_SAMPLE_SIZE` | `5,000` | Samples used for t-SNE (full dataset too slow) |
| `PLOT_DPI` | `300` | PNG resolution |
| `PLOT_FORMAT` | `["png", "pdf"]` | Export formats for every figure |
| `RUN_CLASSICAL` | `True` | Toggle to skip classical models |
| `RUN_ENSEMBLE` | `True` | Toggle to skip ensemble models |
| `RUN_DEEP_LEARNING` | `True` | Toggle to skip DL models |
| `RUN_ANOMALY` | `True` | Toggle to skip anomaly detection models |

---

## 10. CLI Usage

```bash
# Run everything (all 19 models, all plots)
python main.py

# Skip deep learning (much faster for quick tests)
python main.py --skip-dl

# Skip anomaly detection
python main.py --skip-anomaly

# Skip cross-validation box plots (saves time)
python main.py --skip-cv

# Skip t-SNE plot (saves ~2 min)
python main.py --skip-tsne

# Skip all plots (tables only)
python main.py --skip-plots

# Combine flags — classical + ensemble only, no plots
python main.py --skip-dl --skip-anomaly --skip-plots

# Full benchmark without t-SNE (balanced speed / completeness)
python main.py --skip-tsne
```

---

## 11. Dependencies

```
pandas >= 1.5.0           # data manipulation
numpy >= 1.23.0           # numerical operations
scikit-learn >= 1.2.0     # classical ML, metrics, preprocessing
imbalanced-learn >= 0.10.0 # SMOTE, ADASYN, RandomUnderSampler
xgboost >= 1.7.0          # XGBoost
lightgbm >= 3.3.0         # LightGBM
catboost >= 1.1.0         # CatBoost
torch >= 2.0.0            # PyTorch (MLP, 1D-CNN, LSTM, Autoencoder)
seaborn >= 0.12.0         # statistical plots
matplotlib >= 3.6.0       # all visualisations
tqdm >= 4.64.0            # progress bars for DL training
tabulate >= 0.9.0         # console summary tables
```

Install all at once:

```bash
pip install -r requirements.txt
```

> **PyTorch with CUDA:** The `requirements.txt` installs CPU PyTorch. For GPU (CUDA 11.8+), use:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu118
> ```

---

## 12. Reproducibility

All sources of randomness are fixed with `RANDOM_SEED = 42`:

| Component | Seeded via |
|---|---|
| NumPy | `np.random.seed(42)` |
| PyTorch CPU | `torch.manual_seed(42)` |
| PyTorch GPU | `torch.cuda.manual_seed_all(42)` |
| All sklearn models | `random_state=42` parameter |
| XGBoost | `random_state=42` |
| LightGBM | `random_state=42` |
| CatBoost | `random_seed=42` |
| Data split | `StratifiedShuffleSplit(random_state=42)` |
| SMOTE / ADASYN | `random_state=42` |

Running `python main.py` twice on the same machine should produce **identical numerical results**.

---

## 13. Results Directory Layout

```
results/
├── plots/
│   ├── 01_class_distribution.png / .pdf
│   ├── 02_correlation_heatmap.png / .pdf
│   ├── 03_tsne.png / .pdf
│   ├── 04_roc_curves.png / .pdf
│   ├── 05_pr_curves.png / .pdf
│   ├── 06_confusion_matrices.png / .pdf
│   ├── 07_metrics_comparison_bar.png / .pdf
│   ├── 08_metrics_heatmap.png / .pdf
│   ├── 09_training_time.png / .pdf
│   ├── 10_inference_time.png / .pdf
│   ├── 11_dl_training_curves.png / .pdf
│   ├── 12_feature_importance.png / .pdf
│   └── 13_cv_boxplot.png / .pdf
│
├── tables/
│   ├── comparison_table.csv    ← master metrics table (all models)
│   ├── comparison_table.tex    ← LaTeX-ready table
│   └── cv_scores.csv           ← cross-validation F1 distributions
│
└── models/
    ├── mlp.pt                  ← saved PyTorch state dict
    ├── cnn1d.pt
    ├── bilstm.pt
    └── autoencoder.pt
```

---

## 14. Notes for Quantum ML Comparison

This benchmark is structured to serve as the **classical baseline** in a research paper comparing classical vs. quantum machine learning for credit card fraud detection. Recommended comparison strategy:

### Primary Comparison Axis

Use **AUC-PR** as the headline metric. It is the most informative metric for severely imbalanced fraud detection and cannot be trivially gamed. AUC-ROC should be reported as secondary.

### Key Baselines for QML Comparison

| Classical Model | Why It's a Strong Baseline |
|---|---|
| **XGBoost** | Best-in-class for tabular data; industry standard for fraud detection |
| **Random Forest** | Strong, interpretable ensemble; widely cited in literature |
| **MLP** | Closest classical analogue to quantum neural networks (QNNs) |
| **Autoencoder** | Closest classical analogue to quantum anomaly detection (QSVM, QOCC) |
| **One-Class SVM** | Classical equivalent of Quantum SVM (QSVM) — same kernel trick formulation |

### Suggested Quantum Architectures to Compare Against

- **QSVM** (Quantum Support Vector Machine) → compare vs. One-Class SVM + Linear SVM
- **QNN / VQC** (Variational Quantum Classifier) → compare vs. MLP architecture
- **Quantum Autoencoder** → compare vs. classical Autoencoder above
- **QKNN** (Quantum k-NN) → compare vs. K-Nearest Neighbors

### Statistical Significance

When reporting results, include:
- Mean ± std from 5-fold cross-validation (available in `results/tables/cv_scores.csv`)
- McNemar's test or DeLong's test for AUC comparison between best classical and best quantum model
- Effect size (Cohen's d or similar)

### Computational Cost Comparison

The benchmark records **training time** and **inference time** for every model. This should be directly compared against quantum circuit execution time (including circuit compilation and shot counts) for a fair resource analysis.

---

## License

This project is for academic / research use. The dataset is subject to the [Kaggle dataset terms](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
