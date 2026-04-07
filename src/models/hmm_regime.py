"""
3-State HMM for Regime Detection on ^NSEI Index.
States: Bull (state 0), Sideways (state 1), Bear (state 2)
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

MODEL_PATH = RESULTS_DIR / "regime_model.pkl"
REGIME_LABELS_PATH = RESULTS_DIR / "regime_labels.parquet"

# Features for HMM (already in nifty_index.parquet)
HMM_FEATURES = ["log_ret", "volatility", "rsi"]


def train_hmm():
    """Train 3-state HMM on Nifty index."""
    print("=" * 80)
    print("Training HMM Regime Detector")
    print("=" * 80)

    # Load nifty index
    print("\n[1] Loading nifty_index.parquet...")
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")
    print(f"  Shape: {nifty_df.shape}")
    print(f"  Features: {HMM_FEATURES}")

    # Extract features
    print("\n[2] Extracting HMM features...")
    X = nifty_df[HMM_FEATURES].values
    X = np.nan_to_num(X, 0.0)  # Handle any NaNs
    print(f"  Feature matrix: {X.shape}")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/val split
    train_size = int(0.8 * len(X_scaled))
    X_train = X_scaled[:train_size]

    # Train HMM
    print("\n[3] Training GaussianHMM (n_states=3)...")
    model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(X_train)

    print(f"  Converged: {model.monitor_.converged}")
    print(f"  Log-likelihood: {model.score(X_train):.2f}")

    # Identify bull state (highest mean return)
    print("\n[4] Identifying regime states...")
    means = model.means_
    returns_by_state = {i: means[i, 0] for i in range(3)}  # log_ret is first feature
    print(f"  State mean returns: {returns_by_state}")

    bull_state = max(returns_by_state, key=returns_by_state.get)
    bear_state = min(returns_by_state, key=returns_by_state.get)
    sideways_state = 3 - bull_state - bear_state

    state_names = {bull_state: "bull", sideways_state: "sideways", bear_state: "bear"}
    print(f"  Bull state: {bull_state}")
    print(f"  Sideways state: {sideways_state}")
    print(f"  Bear state: {bear_state}")

    # Print transition matrix
    print(f"\n[5] Regime Transition Matrix:")
    print(f"  {model.transmat_}")

    # Predict regimes for full history
    print(f"\n[6] Predicting regimes for all dates...")
    states = model.predict(X_scaled)
    regimes = pd.Series([state_names[s] for s in states], index=nifty_df.index, name="regime")

    # Statistics
    print(f"\n[7] Regime Statistics:")
    print(f"  Bull days: {(regimes == 'bull').sum()} ({100*(regimes == 'bull').sum()/len(regimes):.1f}%)")
    print(f"  Sideways days: {(regimes == 'sideways').sum()} ({100*(regimes == 'sideways').sum()/len(regimes):.1f}%)")
    print(f"  Bear days: {(regimes == 'bear').sum()} ({100*(regimes == 'bear').sum()/len(regimes):.1f}%)")

    # Save
    print(f"\n[8] Saving outputs...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "state_names": state_names, "scaler": scaler}, f)
    print(f"  ✅ Model saved → {MODEL_PATH}")

    regimes.to_frame().to_parquet(REGIME_LABELS_PATH)
    print(f"  ✅ Regime labels saved → {REGIME_LABELS_PATH}")

    print("\n" + "=" * 80)


def predict_regime_today() -> str:
    """
    Load saved model and predict today's regime using last 30 days.
    Returns: "bull" | "sideways" | "bear"
    """
    # Load model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train_hmm() first.")

    with open(MODEL_PATH, "rb") as f:
        params = pickle.load(f)
        model = params["model"]
        state_names = params["state_names"]
        scaler = params["scaler"]

    # Load latest nifty data
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")
    X = nifty_df[HMM_FEATURES].tail(30).values
    X = np.nan_to_num(X, 0.0)
    X_scaled = scaler.transform(X)

    # Predict
    states = model.predict(X_scaled)
    current_state = states[-1]
    regime = state_names[current_state]

    return regime


if __name__ == "__main__":
    train_hmm()

    # Test prediction
    print("\n[TEST] Predicting today's regime...")
    regime = predict_regime_today()
    print(f"  Today's regime: {regime}")
