"""
Build 3D feature tensor from raw parquets.
Output: (2371 dates, 295 stocks, 11 features) + (2371 dates, 295 stocks) labels
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"

FEATURES = ["ret_1d", "ret_5d", "ret_20d", "rsi", "bb_pct_b", "bb_width", "macd", "macd_signal", "macd_hist", "vol_ratio", "atr_pct"]
LABEL = "fwd_ret_1d"


def load_stock_data() -> dict[str, pd.DataFrame]:
    """Load all raw parquets that have all required features."""
    stock_data = {}
    count = 0
    for path in RAW_DIR.glob("*.parquet"):
        try:
            df = pd.read_parquet(path)
            ticker = path.stem.replace("_", ".")

            # Check if all features + label exist
            if all(col in df.columns for col in FEATURES + [LABEL]):
                stock_data[ticker] = df
                count += 1
        except Exception as e:
            print(f"  [SKIP] {path.name}: {e}")

    print(f"  Loaded {count} stocks with all features")
    return stock_data


def align_stocks(stock_data: dict, date_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """
    Align all stocks to common date index.
    Returns: feature_array (n_dates, n_stocks, n_features), labels (n_dates, n_stocks)
    """
    print(f"\n[Aligning {len(stock_data)} stocks to {len(date_index)} common dates...]")

    n_dates = len(date_index)
    n_stocks = len(stock_data)
    n_features = len(FEATURES)

    feature_array = np.zeros((n_dates, n_stocks, n_features), dtype=np.float32)
    labels = np.zeros((n_dates, n_stocks), dtype=np.float32)

    tickers = sorted(stock_data.keys())

    for j, ticker in enumerate(tickers):
        df = stock_data[ticker]

        # Reindex to common dates
        df_aligned = df.reindex(date_index)

        # Forward-fill missing values
        df_aligned.fillna(method='ffill', inplace=True)
        df_aligned.fillna(method='bfill', inplace=True)

        # Features
        for i, feat in enumerate(FEATURES):
            feature_array[:, j, i] = df_aligned[feat].values

        # Labels
        labels[:, j] = df_aligned[LABEL].values

        if j % 50 == 0:
            print(f"    {j}/{n_stocks} stocks aligned...")

    print(f"  Feature array shape: {feature_array.shape}")
    print(f"  Labels shape: {labels.shape}")

    return feature_array, labels, tickers


def normalize_features(feature_array: np.ndarray) -> tuple[np.ndarray, dict]:
    """Normalize each feature independently. Returns normalized array + scaler params."""
    print(f"\n[Normalizing features...]")

    n_dates, n_stocks, n_features = feature_array.shape
    feature_array_norm = np.zeros_like(feature_array)
    scaler_params = {}

    for i in range(n_features):
        feat_name = FEATURES[i]
        feat_data = feature_array[:, :, i].reshape(-1)  # Flatten

        scaler = StandardScaler()
        feat_scaled = scaler.fit_transform(feat_data.reshape(-1, 1)).reshape(n_dates, n_stocks)

        feature_array_norm[:, :, i] = feat_scaled
        scaler_params[feat_name] = {"mean": float(scaler.mean_[0]), "std": float(scaler.scale_[0])}

    return feature_array_norm, scaler_params


def main():
    print("=" * 80)
    print("Building Feature Matrix from Raw Parquets")
    print("=" * 80)

    # Load returns_matrix for date index
    print("\n[1] Loading date index from returns_matrix.parquet...")
    returns_matrix = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")
    date_index = returns_matrix.index
    tickers_to_use = returns_matrix.columns.tolist()
    print(f"  Date range: {date_index[0]} to {date_index[-1]} ({len(date_index)} dates)")
    print(f"  Stocks to align: {len(tickers_to_use)}")

    # Load raw parquets
    print("\n[2] Loading raw parquets...")
    stock_data = load_stock_data()

    # Filter to match returns_matrix stocks
    stock_data = {k: v for k, v in stock_data.items() if k in tickers_to_use}
    print(f"  Filtered to {len(stock_data)} stocks in returns_matrix")

    # Align stocks
    print("\n[3] Aligning stocks...")
    feature_array, labels, tickers = align_stocks(stock_data, date_index)

    # Normalize
    print("\n[4] Normalizing features...")
    feature_array_norm, scaler_params = normalize_features(feature_array)

    # Save
    print("\n[5] Saving outputs...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    np.save(PROCESSED_DIR / "feature_matrix.npy", feature_array_norm)
    np.save(PROCESSED_DIR / "labels.npy", labels)

    with open(PROCESSED_DIR / "feature_scaler.json", "w") as f:
        json.dump(scaler_params, f, indent=2)

    with open(PROCESSED_DIR / "ticker_list.json", "w") as f:
        json.dump(tickers, f)

    print(f"  ✅ feature_matrix.npy: {feature_array_norm.shape}")
    print(f"  ✅ labels.npy: {labels.shape}")
    print(f"  ✅ feature_scaler.json")
    print(f"  ✅ ticker_list.json ({len(tickers)} stocks)")

    print("\n" + "=" * 80)
    print("Ready to upload to Kaggle:")
    print("  - data/processed/feature_matrix.npy")
    print("  - data/processed/labels.npy")
    print("  - data/processed/ticker_list.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
