"""
deep_learning_models.py — 4 PyTorch deep-learning architectures for fraud detection.

Architectures:
  1. MLP         (3 hidden layers, BatchNorm, Dropout)
  2. CNN-1D      (Conv1d → GlobalAvgPool → FC)
  3. BiLSTM      (Bidirectional LSTM → FC)
  4. Autoencoder (trained on non-fraud; reconstruction error as anomaly score)

All models auto-detect GPU/CPU via config.DEVICE.
"""

import numpy as np
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix,
)
from tqdm import tqdm

from src.config import (
    DEVICE, RANDOM_SEED, DL_EPOCHS, DL_BATCH_SIZE,
    DL_LEARNING_RATE, DL_EARLY_STOP_PATIENCE, DL_VALIDATION_SPLIT,
)

torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

CATEGORY = "Deep Learning"


# ═══════════════════════════════════════════════
# 1.  MLP
# ═══════════════════════════════════════════════
class MLPNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════
# 2.  1D-CNN
# ═══════════════════════════════════════════════
class CNN1DNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),      # global average pooling
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: (batch, features) → (batch, 1, features)
        x = x.unsqueeze(1)
        x = self.conv(x)                  # (batch, 64, 1)
        x = x.squeeze(-1)                  # (batch, 64)
        return self.fc(x)


# ═══════════════════════════════════════════════
# 3.  Bidirectional LSTM
# ═══════════════════════════════════════════════
class BiLSTMNet(nn.Module):
    def __init__(self, input_dim, hidden=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 32),     # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: (batch, features) → (batch, features, 1)
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)              # (batch, seq, hidden*2)
        out = out[:, -1, :]                # last time step
        return self.fc(out)


# ═══════════════════════════════════════════════
# 4.  Autoencoder (anomaly detection)
# ═══════════════════════════════════════════════
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


# ═══════════════════════════════════════════════
# Training helpers
# ═══════════════════════════════════════════════

def _make_loaders(X_train, y_train, X_val, y_val, batch_size=DL_BATCH_SIZE):
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    train_loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xv, yv), batch_size=batch_size)
    return train_loader, val_loader


def _compute_pos_weight(y):
    """BCEWithLogitsLoss pos_weight for class imbalance."""
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return torch.tensor([neg / pos], dtype=torch.float32).to(DEVICE)


def train_classifier(model, train_loader, val_loader, y_train_np,
                     epochs=DL_EPOCHS, lr=DL_LEARNING_RATE,
                     patience=DL_EARLY_STOP_PATIENCE):
    """
    Train a binary classifier (MLP / CNN / LSTM) with BCEWithLogitsLoss + pos_weight.
    Returns: (model, train_losses, val_aupr_list, train_time).
    """
    model = model.to(DEVICE)
    pos_weight = _compute_pos_weight(y_train_np)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max",
                                                           factor=0.5, patience=3)

    best_aupr = 0.0
    best_state = None
    wait = 0
    train_losses, val_aupr_list = [], []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        epoch_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            optimiser.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * Xb.size(0)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # ---- validate ----
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(DEVICE)
                probs = torch.sigmoid(model(Xb)).cpu().numpy()
                all_probs.append(probs)
                all_labels.append(yb.numpy())
        all_probs = np.concatenate(all_probs).ravel()
        all_labels = np.concatenate(all_labels).ravel()
        aupr = average_precision_score(all_labels, all_probs)
        val_aupr_list.append(aupr)
        scheduler.step(aupr)

        if epoch % 5 == 0 or epoch == 1:
            print(f"      Epoch {epoch:3d}/{epochs}  loss={epoch_loss:.5f}  val_AUPR={aupr:.4f}")

        # early stopping
        if aupr > best_aupr:
            best_aupr = aupr
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"      Early stopping at epoch {epoch} (best val_AUPR={best_aupr:.4f})")
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, train_losses, val_aupr_list, train_time


def predict_classifier(model, X_test_np):
    """Return (y_pred, y_prob, inference_time) from a trained classifier."""
    model.eval()
    Xt = torch.tensor(X_test_np, dtype=torch.float32).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(Xt).cpu().numpy().ravel()
    inference_time = time.perf_counter() - t0
    y_prob = 1 / (1 + np.exp(-logits))        # sigmoid
    y_pred = (y_prob >= 0.5).astype(int)
    return y_pred, y_prob, inference_time


# ═══════════════════════════════════════════════
# Autoencoder training (non-fraud only)
# ═══════════════════════════════════════════════

def train_autoencoder(X_train_legit, X_val, y_val, input_dim,
                      epochs=DL_EPOCHS, lr=DL_LEARNING_RATE,
                      patience=DL_EARLY_STOP_PATIENCE, batch_size=DL_BATCH_SIZE):
    """
    Train autoencoder on legitimate transactions only.
    Returns: (model, train_losses, val_aupr_list, train_time, threshold).
    """
    model = Autoencoder(input_dim).to(DEVICE)
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    Xt = torch.tensor(X_train_legit, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(Xt, Xt), batch_size=batch_size, shuffle=True)

    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv = y_val

    best_aupr, best_state, wait = 0.0, None, 0
    train_losses, val_aupr_list = [], []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for Xb, _ in train_loader:
            Xb = Xb.to(DEVICE)
            optimiser.zero_grad()
            recon = model(Xb)
            loss = criterion(recon, Xb)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * Xb.size(0)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # validate: use reconstruction error as anomaly score
        model.eval()
        with torch.no_grad():
            recon_val = model(Xv.to(DEVICE)).cpu()
        mse_scores = ((Xv - recon_val) ** 2).mean(dim=1).numpy()
        aupr = average_precision_score(yv, mse_scores)
        val_aupr_list.append(aupr)

        if epoch % 5 == 0 or epoch == 1:
            print(f"      Epoch {epoch:3d}/{epochs}  loss={epoch_loss:.6f}  val_AUPR={aupr:.4f}")

        if aupr > best_aupr:
            best_aupr = aupr
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"      Early stopping at epoch {epoch} (best val_AUPR={best_aupr:.4f})")
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)

    # Determine threshold on validation set (maximise F1)
    model.eval()
    with torch.no_grad():
        recon_val = model(Xv.to(DEVICE)).cpu()
    mse_scores = ((Xv - recon_val) ** 2).mean(dim=1).numpy()
    thresholds = np.percentile(mse_scores, np.arange(90, 100, 0.5))
    best_f1, best_thr = 0.0, thresholds[-1]
    for thr in thresholds:
        preds = (mse_scores >= thr).astype(int)
        f1 = f1_score(yv, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    print(f"      Autoencoder threshold = {best_thr:.6f}  (val F1={best_f1:.4f})")

    return model, train_losses, val_aupr_list, train_time, best_thr


def predict_autoencoder(model, X_test_np, threshold):
    """Return (y_pred, anomaly_scores, inference_time)."""
    model.eval()
    Xt = torch.tensor(X_test_np, dtype=torch.float32).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        recon = model(Xt).cpu()
    inference_time = time.perf_counter() - t0
    Xt_cpu = torch.tensor(X_test_np, dtype=torch.float32)
    mse_scores = ((Xt_cpu - recon) ** 2).mean(dim=1).numpy()
    y_pred = (mse_scores >= threshold).astype(int)
    return y_pred, mse_scores, inference_time


# ═══════════════════════════════════════════════
# Unified metrics helper (matches evaluation.py format)
# ═══════════════════════════════════════════════

def _metrics_dict(name, y_true, y_pred, y_prob, train_time, inference_time):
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
        "AUC_ROC": roc_auc_score(y_true, y_prob),
        "AUC_PR": average_precision_score(y_true, y_prob),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Train_Time_s": round(train_time, 2),
        "Inference_Time_s": round(inference_time, 4),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    return result


# ═══════════════════════════════════════════════
# Public runner
# ═══════════════════════════════════════════════

def run_deep_learning_models(X_train, X_test, y_train, y_test):
    """
    Train all 4 DL architectures and return (results_list, training_curves_dict).

    training_curves_dict[model_name] = {
        "train_losses": [...], "val_aupr": [...]
    }
    """
    from sklearn.model_selection import train_test_split

    print("\n" + "=" * 60)
    print(f"  DEEP LEARNING MODELS  (device={DEVICE})")
    print("=" * 60)

    X_tr_np = X_train.values if hasattr(X_train, "values") else np.array(X_train)
    X_te_np = X_test.values if hasattr(X_test, "values") else np.array(X_test)
    y_tr_np = y_train.values if hasattr(y_train, "values") else np.array(y_train)
    y_te_np = y_test.values if hasattr(y_test, "values") else np.array(y_test)

    input_dim = X_tr_np.shape[1]

    # Split off a validation set from training data (for early stopping)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_np, y_tr_np, test_size=DL_VALIDATION_SPLIT,
        random_state=RANDOM_SEED, stratify=y_tr_np,
    )

    results = []
    curves = {}

    # --- Supervised classifiers ---
    classifiers = [
        ("MLP", MLPNet(input_dim)),
        ("1D-CNN", CNN1DNet(input_dim)),
        ("BiLSTM", BiLSTMNet(input_dim)),
    ]

    train_loader, val_loader = _make_loaders(X_tr, y_tr, X_val, y_val)

    for name, net in classifiers:
        print(f"\n  ── {name} ──")
        trained, tl, va, tt = train_classifier(
            net, train_loader, val_loader, y_tr,
        )
        y_pred, y_prob, inft = predict_classifier(trained, X_te_np)
        r = _metrics_dict(name, y_te_np, y_pred, y_prob, tt, inft)
        results.append(r)
        curves[name] = {"train_losses": tl, "val_aupr": va}
        print(f"    F1={r['F1']:.4f}  AUC-PR={r['AUC_PR']:.4f}  AUC-ROC={r['AUC_ROC']:.4f}")

    # --- Autoencoder (anomaly detection) ---
    print(f"\n  ── Autoencoder ──")
    X_legit = X_tr[y_tr == 0]
    ae_model, ae_tl, ae_va, ae_tt, ae_thr = train_autoencoder(
        X_legit, X_val, y_val, input_dim,
    )
    y_pred_ae, y_scores_ae, inft_ae = predict_autoencoder(ae_model, X_te_np, ae_thr)
    r_ae = _metrics_dict("Autoencoder", y_te_np, y_pred_ae, y_scores_ae, ae_tt, inft_ae)
    results.append(r_ae)
    curves["Autoencoder"] = {"train_losses": ae_tl, "val_aupr": ae_va}
    print(f"    F1={r_ae['F1']:.4f}  AUC-PR={r_ae['AUC_PR']:.4f}  AUC-ROC={r_ae['AUC_ROC']:.4f}")

    return results, curves
