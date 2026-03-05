"""
config.py — Central configuration for Credit Card Fraud Detection benchmark.

All hyperparameters, paths, device settings, and toggle flags live here.
"""

import os
import torch
import numpy as np

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(PROJECT_ROOT, "Dataset", "creditcard.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

# Create output directories
for d in [RESULTS_DIR, PLOTS_DIR, TABLES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ──────────────────────────────────────────────
# Device (auto-detect GPU)
# ──────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.cuda.manual_seed_all(RANDOM_SEED)
    print(f"[CONFIG] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("[CONFIG] Using CPU (no CUDA GPU detected)")

# ──────────────────────────────────────────────
# Data split & CV
# ──────────────────────────────────────────────
TEST_SIZE = 0.2
CV_FOLDS = 5

# ──────────────────────────────────────────────
# Toggle flags — set False to skip a category
# ──────────────────────────────────────────────
RUN_CLASSICAL = True
RUN_ENSEMBLE = True
RUN_DEEP_LEARNING = True
RUN_ANOMALY = True

# ──────────────────────────────────────────────
# Deep-learning hyperparameters
# ──────────────────────────────────────────────
DL_EPOCHS = 50
DL_BATCH_SIZE = 512
DL_LEARNING_RATE = 1e-3
DL_EARLY_STOP_PATIENCE = 7
DL_VALIDATION_SPLIT = 0.15   # carved from training set

# ──────────────────────────────────────────────
# Anomaly detection contamination (true fraud rate ≈ 0.173 %)
# ──────────────────────────────────────────────
CONTAMINATION_RATE = 0.00173

# ──────────────────────────────────────────────
# Visualisation
# ──────────────────────────────────────────────
PLOT_DPI = 300
PLOT_FORMAT = ["png", "pdf"]       # export both for LaTeX + quick view
FIGSIZE_WIDE = (14, 7)
FIGSIZE_SQUARE = (8, 8)
COLOR_PALETTE = "Set2"

# ──────────────────────────────────────────────
# t-SNE sample size (full dataset is too large)
# ──────────────────────────────────────────────
TSNE_SAMPLE_SIZE = 5000

# ──────────────────────────────────────────────
# Cross-validation sample size (speed vs rigour)
# ──────────────────────────────────────────────
CV_SAMPLE_SIZE = 50000   # use a random subset for CV to keep runtime reasonable
