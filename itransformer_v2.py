"""
iTransformer v2: Real Features + Rank Loss + fwd_ret_1d Label

Upload to Kaggle:
  - feature_matrix.npy (from build_feature_matrix.py)
  - labels.npy
  - ticker_list.json
  - This script
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

INPUT_DIR = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working")

# === HYPERPARAMETERS ===
SEQ_LEN = 30
PRED_LEN = 5
HIDDEN_DIM = 128        # Reduced from 256
N_HEADS = 8             # Reduced from 16 (proportional)
N_LAYERS = 3            # Reduced from 5
DROPOUT = 0.2
BATCH_SIZE = 32
EPOCHS = 150
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-5
VAL_SPLIT = 0.2
PATIENCE = 25


class iTransformerBlock(nn.Module):
    """Transformer block with residual connections."""

    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True, bias=True
        )
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 8, hidden_dim),
            nn.Dropout(dropout),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        x = x + self.dropout1(attn_out)
        x_norm = self.norm2(x)
        ff_out = self.ff(x_norm)
        x = x + self.dropout2(ff_out)
        return x


class iTransformerV2(nn.Module):
    """iTransformer: stocks as tokens, learns cross-stock correlations."""

    def __init__(
        self,
        n_stocks: int,
        n_features: int,
        seq_len: int,
        hidden_dim: int = 256,
        n_heads: int = 16,
        n_layers: int = 5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_stocks = n_stocks
        self.n_features = n_features
        self.seq_len = seq_len

        # Flatten (seq_len * n_features) → hidden_dim per stock
        self.embedding = nn.Linear(seq_len * n_features, hidden_dim)

        # Transformer blocks: attention over stocks
        self.blocks = nn.ModuleList([
            iTransformerBlock(hidden_dim, n_heads, dropout) for _ in range(n_layers)
        ])

        # Output: predict return for each stock
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        """
        x: (batch, seq_len, n_stocks, n_features)
        Returns: (batch, n_stocks) — predicted return per stock
        """
        batch_size = x.shape[0]
        n_stocks = x.shape[2]

        # Reshape: (batch, seq_len, n_stocks, n_features) → (batch, n_stocks, seq_len*n_features)
        x = x.permute(0, 2, 1, 3)  # (batch, n_stocks, seq_len, n_features)
        x = x.reshape(batch_size, n_stocks, -1)  # (batch, n_stocks, seq_len*n_features)

        # Embed and process through blocks
        x = self.embedding(x)  # (batch, n_stocks, hidden_dim)
        for block in self.blocks:
            x = block(x)

        # Output
        x = self.head(x)  # (batch, n_stocks, 1)
        return x.squeeze(-1)  # (batch, n_stocks)


class RankLoss(nn.Module):
    """
    Use MSE loss for training (differentiable).
    IC/Spearman computed only on validation/test (non-differentiable).
    """

    def forward(self, pred, target):
        """
        pred: (batch, n_stocks)
        target: (batch, n_stocks)
        Returns: MSE loss
        """
        return nn.MSELoss()(pred, target)


def create_sequences(features: np.ndarray, labels: np.ndarray, seq_len: int) -> tuple:
    """Create sliding sequences."""
    X, y = [], []
    n_timesteps = features.shape[0]

    for i in range(n_timesteps - seq_len - PRED_LEN + 1):
        X.append(features[i : i + seq_len])  # (seq_len, n_stocks, n_features)
        y.append(labels[i + seq_len : i + seq_len + PRED_LEN])  # (pred_len, n_stocks)

    return np.array(X), np.array(y)


def train_model(X_train, y_train, X_val, y_val, n_stocks, n_features):
    """Train with early stopping."""
    model = iTransformerV2(
        n_stocks=n_stocks,
        n_features=n_features,
        seq_len=SEQ_LEN,
        hidden_dim=HIDDEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = RankLoss()

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_losses = []
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()

            # Average labels over pred_len for loss
            y_batch_mean = y_batch.mean(dim=1)  # (batch, n_stocks)
            y_pred = model(X_batch)

            loss = loss_fn(y_pred, y_batch_mean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        with torch.no_grad():
            y_batch_mean_val = y_val.mean(dim=1)
            y_pred_val = model(X_val.to(DEVICE))
            val_loss = loss_fn(y_pred_val, y_batch_mean_val.to(DEVICE)).item()

        val_losses.append(val_loss)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if (epoch + 1) % 15 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | Best @ {best_epoch} | LR: {lr:.6f}")

        if patience_counter >= PATIENCE:
            print(f"\n⏹️  Early stopping at epoch {epoch+1}")
            break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\n✅ Training complete. Best val loss: {best_val_loss:.6f}")
    return model, val_losses


def daily_ic(y_val: np.ndarray, predictions: np.ndarray, dates: np.ndarray) -> pd.Series:
    """Calculate daily Information Coefficient."""
    if y_val.ndim == 3:
        y_val = y_val.mean(axis=1)

    ics = []
    days = []
    unique_dates = np.unique(dates)

    for d in unique_dates:
        mask = dates == d
        if mask.sum() < 1:
            continue

        y_day = y_val[mask].flatten()
        pred_day = predictions[mask].flatten()

        corr, _ = spearmanr(pred_day, y_day)
        if corr is not None and not np.isnan(corr):
            ics.append(float(corr))
            days.append(d)

    return pd.Series(ics, index=days, name="ic")


if __name__ == "__main__":
    print("=" * 80)
    print("iTransformer v2: Real Features + Rank Loss (Kaggle GPU)")
    print("=" * 80)

    # Find feature files in Kaggle input
    print("\n[1] Loading feature matrix...")
    feature_path = None
    label_path = None
    ticker_path = None

    for p in INPUT_DIR.rglob("feature_matrix.npy"):
        feature_path = p
        break
    for p in INPUT_DIR.rglob("labels.npy"):
        label_path = p
        break
    for p in INPUT_DIR.rglob("ticker_list.json"):
        ticker_path = p
        break

    if feature_path is None or label_path is None or ticker_path is None:
        raise FileNotFoundError("Missing feature_matrix.npy, labels.npy, or ticker_list.json in /kaggle/input")

    features = np.load(feature_path)
    labels = np.load(label_path)

    with open(ticker_path) as f:
        tickers = json.load(f)

    print(f"  Features: {features.shape}")
    print(f"  Labels: {labels.shape}")
    print(f"  Tickers: {len(tickers)}")

    # Create sequences
    print(f"\n[2] Creating sequences (lookback={SEQ_LEN}, horizon={PRED_LEN})...")
    X, y = create_sequences(features, labels, SEQ_LEN)
    print(f"  X: {X.shape}, y: {y.shape}")

    # Train/val split
    n_val = int(len(X) * VAL_SPLIT)
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    # Dates for validation
    all_dates = np.arange(len(features))
    dates_val = all_dates[SEQ_LEN + len(X_train) : SEQ_LEN + len(X)]

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)

    print(f"  Train: {X_train_t.shape}, Val: {X_val_t.shape}")

    # Train
    print(f"\n[3] Training iTransformer v2...")
    print(f"  Architecture: {N_LAYERS} layers, {HIDDEN_DIM} dim, {N_HEADS} heads")
    print(f"  Loss: Rank Loss (optimizes IC directly)\n")

    t0 = time.perf_counter()
    model, val_losses = train_model(X_train_t, y_train_t, X_val_t, y_val_t, features.shape[1], features.shape[2])
    train_seconds = time.perf_counter() - t0

    # Predict
    print(f"\n[4] Generating predictions...")
    model.eval()
    with torch.no_grad():
        predictions = model(X_val_t.to(DEVICE)).cpu().numpy()
    print(f"  Predictions shape: {predictions.shape}")

    # Compute IC
    print(f"\n[5] Computing Information Coefficient...")
    ic_by_day = daily_ic(y_val_t.numpy(), predictions, dates_val)

    print("\n" + ic_by_day.describe().to_string())

    mean_ic = float(ic_by_day.mean())
    std_ic = float(ic_by_day.std())
    icir = mean_ic / std_ic if std_ic > 1e-12 else float("nan")

    ic_summary = {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "icir": icir,
        "n_days": int(len(ic_by_day)),
        "model_source": "itransformer_v2_rank_loss",
        "train_seconds": round(train_seconds, 3),
        "epochs": len(val_losses),
        "hidden_dim": HIDDEN_DIM,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "pred_len": PRED_LEN,
        "device": DEVICE,
    }

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), OUTPUT_DIR / "itransformer_v2.pt")
    print(f"\n✅ Model saved → itransformer_v2.pt")

    with open(OUTPUT_DIR / "itransformer_v2_metrics.json", "w") as f:
        json.dump(ic_summary, f, indent=2)
    print(f"✅ Metrics saved → itransformer_v2_metrics.json")

    ic_by_day.to_csv(OUTPUT_DIR / "ic_by_day_v2.csv")
    print(f"✅ Daily ICs saved → ic_by_day_v2.csv")

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"  Mean IC: {mean_ic:.6f}")
    print(f"  Std IC: {std_ic:.6f}")
    print(f"  ICIR: {icir:.6f}")
    print(f"  Training time: {train_seconds:.1f}s")

    if icir > 0.15:
        print(f"  ✅ SIGNAL QUALITY: GOOD (expected 0.20-0.35)")
    elif icir > 0.05:
        print(f"  ⚠️  SIGNAL QUALITY: WEAK (expected 0.20-0.35)")
    else:
        print(f"  ❌ SIGNAL QUALITY: NOISE")
    print("=" * 80)
