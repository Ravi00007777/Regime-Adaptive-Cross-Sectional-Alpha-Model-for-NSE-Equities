"""
iTransformer for multivariate returns prediction.

Idea: Nifty 50 returns move together. Learn temporal + cross-sectional patterns.
Input:  (batch, seq_len, n_stocks) — historical returns for each stock
Output: (batch, n_stocks) — 1-day forward return per stock

Paper: iTransformer (Nie et al. 2022): independent dimension tokens, not time tokens.
  → Each stock gets its own token, attends across time.
  → Better for cross-sectional (many stocks, moderate history).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Paths
RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
MODEL_PATH = RESULTS_DIR / "itransformer_model.pt"
SCALER_PATH = RESULTS_DIR / "itransformer_scaler.pkl"

# Hyperparameters
SEQ_LEN = 30  # Lookback window
PRED_LEN = 1  # Predict 1-day ahead
HIDDEN_DIM = 64
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.1
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class iTransformerBlock(nn.Module):
    """Dimension-wise Transformer: each stock attends independently across time."""

    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Self-attention across time (for each stock dimension independently)
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """x: (batch, seq_len, hidden_dim)"""
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        x = x + attn_out

        # Feed-forward
        x_norm = self.norm2(x)
        ff_out = self.ff(x_norm)
        x = x + ff_out

        return x


class iTransformer(nn.Module):
    """
    iTransformer: independent dimension tokens.
    - Project each stock's time series to hidden_dim
    - Stack transformer blocks
    - Project back to predict next return
    """

    def __init__(
        self,
        n_stocks: int,
        seq_len: int,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_stocks = n_stocks
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # Embedding: project each stock's seq to hidden_dim
        self.embedding = nn.Linear(seq_len, hidden_dim)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [iTransformerBlock(hidden_dim, n_heads, dropout) for _ in range(n_layers)]
        )

        # Output projection: hidden_dim → 1 (next return for each stock)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        x: (batch, seq_len, n_stocks)
        Returns: (batch, n_stocks)
        """
        batch_size = x.shape[0]

        # Transpose to (batch, n_stocks, seq_len) for embedding
        x = x.transpose(1, 2)  # (batch, n_stocks, seq_len)

        # Project each stock independently: (batch, n_stocks, seq_len) → (batch, n_stocks, hidden_dim)
        x = self.embedding(x)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)  # (batch, n_stocks, hidden_dim)

        # Project to output: (batch, n_stocks, hidden_dim) → (batch, n_stocks, 1)
        x = self.head(x)  # (batch, n_stocks, 1)
        x = x.squeeze(-1)  # (batch, n_stocks)

        return x


def load_returns_matrix() -> pd.DataFrame:
    """Load aligned returns matrix."""
    path = PROCESSED_DIR / "returns_matrix.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run data_pipeline.py first.")
    df = pd.read_parquet(path)
    return df


def create_sequences(data: np.ndarray, seq_len: int, pred_len: int = 1):
    """
    Slide window: X = [t, t+1, ..., t+seq_len-1], y = [t+seq_len, ..., t+seq_len+pred_len-1]
    data: (n_timesteps, n_stocks)
    Returns: X (n_samples, seq_len, n_stocks), y (n_samples, pred_len, n_stocks)
    """
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len : i + seq_len + pred_len])
    return np.array(X), np.array(y)


def train_itransformer(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    n_stocks: int,
) -> tuple[iTransformer, list[float]]:
    """Train iTransformer model."""
    model = iTransformer(
        n_stocks=n_stocks,
        seq_len=SEQ_LEN,
        hidden_dim=HIDDEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_losses = []

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            y_pred = model(X_batch)  # (batch, n_stocks)
            y_batch_squeezed = y_batch.squeeze(1)  # (batch, n_stocks)
            loss = loss_fn(y_pred, y_batch_squeezed)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        with torch.no_grad():
            y_pred_val = model(X_val.to(DEVICE))
            y_val_squeezed = y_val.squeeze(1)
            val_loss = loss_fn(y_pred_val, y_val_squeezed.to(DEVICE)).item()

        val_losses.append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    print(f"\nBest val loss: {min(val_losses):.6f} at epoch {val_losses.index(min(val_losses)) + 1}")
    return model, val_losses


def predict(model: iTransformer, X: torch.Tensor) -> np.ndarray:
    """Generate predictions."""
    model.eval()
    with torch.no_grad():
        preds = model(X.to(DEVICE))
    return preds.cpu().numpy()


def daily_ic(y_val: np.ndarray, predictions: np.ndarray, dates: np.ndarray) -> pd.Series:
    """
    Compute Spearman IC per day.
    y_val: (n_samples, pred_len, n_stocks) or (n_samples, n_stocks)
    predictions: (n_samples, n_stocks)
    dates: (n_samples,) array of dates
    """
    if y_val.ndim == 3:
        y_val = y_val.squeeze(1)

    ics = []
    days = []

    unique_dates = np.unique(dates)
    for d in unique_dates:
        mask = dates == d
        if mask.sum() < 10:
            continue

        y_day = y_val[mask].flatten()
        pred_day = predictions[mask].flatten()

        corr, _ = spearmanr(pred_day, y_day)
        if corr is not None and not np.isnan(corr):
            ics.append(float(corr))
            days.append(d)

    return pd.Series(ics, index=days, name="ic")


def summarize_ic(ic_by_day: pd.Series) -> dict:
    """Summarize IC metrics."""
    if ic_by_day.empty:
        return {
            "mean_ic": float("nan"),
            "std_ic": float("nan"),
            "icir": float("nan"),
            "n_days": 0,
        }
    mean_ic = float(ic_by_day.mean())
    std_ic = float(ic_by_day.std(ddof=1)) if len(ic_by_day) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-12 else float("nan")
    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "icir": icir,
        "n_days": int(len(ic_by_day)),
    }


if __name__ == "__main__":
    print("=" * 70)
    print("iTransformer: Multivariate Returns Prediction (Nifty 50)")
    print("=" * 70)

    # Load and normalize
    print(f"\n[1/5] Loading returns matrix...")
    returns_df = load_returns_matrix()
    print(f"  Shape: {returns_df.shape} ({returns_df.index[0]} to {returns_df.index[-1]})")

    # Standardize
    scaler = StandardScaler()
    returns_scaled = scaler.fit_transform(returns_df.values)
    print(f"  Scaled shape: {returns_scaled.shape}")

    # Create sequences
    print(f"\n[2/5] Creating sequences (lookback={SEQ_LEN}, horizon={PRED_LEN})...")
    X, y = create_sequences(returns_scaled, SEQ_LEN, PRED_LEN)
    print(f"  X: {X.shape}, y: {y.shape}")

    # Train/val split
    n_val = int(len(X) * VAL_SPLIT)
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]
    dates_val = returns_df.index[SEQ_LEN + len(X_train) : SEQ_LEN + len(X)].values

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)

    print(f"  Train: {X_train_t.shape}, Val: {X_val_t.shape}")
    print(f"  Val dates: {dates_val[0]} to {dates_val[-1]} ({len(dates_val)} samples)")

    # Train
    print(f"\n[3/5] Training iTransformer ({EPOCHS} epochs, device={DEVICE})...")
    t0 = time.perf_counter()
    model, val_losses = train_itransformer(X_train_t, y_train_t, X_val_t, y_val_t, returns_df.shape[1])
    train_seconds = time.perf_counter() - t0

    # Predict
    print(f"\n[4/5] Generating predictions...")
    predictions = predict(model, X_val_t)
    print(f"  Predictions shape: {predictions.shape}")

    # Evaluate IC
    print(f"\n[5/5] Computing Information Coefficient...")
    ic_by_day = daily_ic(y_val, predictions, dates_val)
    print(ic_by_day.describe())

    ic_summary = summarize_ic(ic_by_day)
    ic_summary["model_source"] = "trained"
    ic_summary["model_path"] = str(MODEL_PATH)
    ic_summary["train_seconds"] = round(train_seconds, 3)
    ic_summary["val_loss_final"] = float(val_losses[-1])
    ic_summary["val_loss_best"] = float(min(val_losses))
    ic_summary["epochs"] = EPOCHS

    # Save model
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\n✅ Model saved → {MODEL_PATH}")

    # Save metrics
    with open(RESULTS_DIR / "itransformer_metrics.json", "w") as f:
        json.dump(ic_summary, f, indent=2)
    print(f"✅ Metrics saved → {RESULTS_DIR / 'itransformer_metrics.json'}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for k, v in ic_summary.items():
        print(f"  {k:20s}: {v}")
