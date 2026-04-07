"""
Daily Trading Pipeline: Load model → predict → check regime → rank stocks.
Runs at market close each day.
Includes technical HMM regime + sentiment regime detection.
"""

import json
import pickle
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from regime_combiner import combine_regimes, get_position_size_multiplier

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
MODELS_DIR = RESULTS_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class iTransformerV2(torch.nn.Module):
    """Lightweight model loader (same as training)."""

    def __init__(self, n_stocks: int, n_features: int, seq_len: int = 30, hidden_dim: int = 128, n_heads: int = 8, n_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.embedding = torch.nn.Linear(seq_len * n_features, hidden_dim)
        self.blocks = torch.nn.ModuleList([self._make_block(hidden_dim, n_heads, dropout) for _ in range(n_layers)])
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

    def _make_block(self, hidden_dim, n_heads, dropout):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm1 = torch.nn.LayerNorm(hidden_dim)
                self.norm2 = torch.nn.LayerNorm(hidden_dim)
                self.mha = torch.nn.MultiheadAttention(hidden_dim, n_heads, dropout, batch_first=True)
                self.ff = torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, hidden_dim * 8),
                    torch.nn.GELU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden_dim * 8, hidden_dim),
                    torch.nn.Dropout(dropout),
                )
                self.dropout1 = torch.nn.Dropout(dropout)
                self.dropout2 = torch.nn.Dropout(dropout)

            def forward(self, x):
                x_norm = self.norm1(x)
                attn_out, _ = self.mha(x_norm, x_norm, x_norm)
                x = x + self.dropout1(attn_out)
                x_norm = self.norm2(x)
                ff_out = self.ff(x_norm)
                x = x + self.dropout2(ff_out)
                return x

        return Block()

    def forward(self, x):
        batch_size = x.shape[0]
        n_stocks = x.shape[2]
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, n_stocks, -1)
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)
        x = self.head(x)
        return x.squeeze(-1)


def load_itransformer_model(model_path: Path, n_stocks: int, n_features: int):
    """Load iTransformer v2 model."""
    model = iTransformerV2(n_stocks=n_stocks, n_features=n_features).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model


def load_regime_model(model_path: Path):
    """Load HMM regime model."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_regime(regime_params) -> str:
    """Predict current regime using HMM."""
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")
    features = ["log_ret", "volatility", "rsi"]
    X = nifty_df[features].tail(30).values
    X = np.nan_to_num(X, 0.0)

    model = regime_params["model"]
    scaler = regime_params["scaler"]
    state_names = regime_params["state_names"]

    X_scaled = scaler.transform(X)
    state = model.predict(X_scaled)[-1]
    return state_names[state]


def load_latest_features(n_stocks: int, n_features: int) -> np.ndarray:
    """Load last 30 days of features."""
    features = np.load(PROCESSED_DIR / "feature_matrix.npy")
    # Last 30 days: (30, n_stocks, n_features)
    return features[-30:].astype(np.float32)


def run_daily():
    """
    Run daily pipeline:
    1. Check regime
    2. If bull, predict top stocks
    3. Return ranked candidates
    """
    print("=" * 80)
    print(f"Daily Pipeline: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Load tickers
    with open(PROCESSED_DIR / "ticker_list.json") as f:
        tickers = json.load(f)

    n_stocks = len(tickers)
    n_features = 11  # From build_feature_matrix

    # 1. Check technical regime (HMM on prices)
    print("\n[1] Checking technical regime (HMM)...")
    try:
        regime_params = load_regime_model(RESULTS_DIR / "regime_model.pkl")
        tech_regime = predict_regime(regime_params)
        print(f"  Technical regime: {tech_regime.upper()}")
    except Exception as e:
        print(f"  ⚠️  Could not load regime model: {e}")
        tech_regime = "unknown"

    # 2. Check sentiment regime (News analysis)
    print("\n[2] Checking sentiment regime (News)...")
    try:
        # Import sentiment regime from parent directory
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
        from sentiment_regime import get_sentiment_regime_today
        sentiment_data = get_sentiment_regime_today()
        sentiment_regime = sentiment_data["regime"]
        sentiment_score = sentiment_data["sentiment_score"]
        sentiment_conf = sentiment_data["confidence"]
        print(f"  Sentiment regime: {sentiment_regime.upper()} (score: {sentiment_score:+.3f}, confidence: {sentiment_conf:.0%})")
    except Exception as e:
        print(f"  ⚠️  Could not load sentiment model: {e}")
        sentiment_regime = "sideways"
        sentiment_score = 0.0
        sentiment_conf = 0.0

    # 3. Combine signals
    print("\n[3] Combining technical + sentiment signals...")
    if tech_regime == "unknown":
        print(f"  ⚠️  Using sentiment regime only")
        combined_result = {
            "confidence": 60,
            "action": "trade",
            "capital_deployed": 0.40,
            "tech_regime": "unknown",
            "sentiment_regime": sentiment_regime,
            "reasoning": f"Sentiment only: {sentiment_regime.upper()}"
        }
    else:
        combined_result = combine_regimes(tech_regime, sentiment_regime, sentiment_conf)

    print(f"  Confidence: {combined_result['confidence']}%")
    print(f"  Action: {combined_result['action'].upper()}")
    print(f"  Capital: {combined_result['capital_deployed']:.0%}")
    print(f"  Reasoning: {combined_result['reasoning']}")

    # 4. Make trading decision
    if combined_result["action"] == "skip":
        print(f"  ❌ SKIP: Confidence too low for trading")
        return {
            "action": "skip",
            "reason": "low_confidence",
            "tech_regime": combined_result["tech_regime"],
            "sentiment_regime": combined_result["sentiment_regime"],
            "confidence": combined_result["confidence"],
            "date": datetime.now().isoformat()
        }

    regime = combined_result["sentiment_regime"]  # For backward compatibility

    # 2. Load model and features
    print("\n[2] Loading iTransformer v2 model...")
    try:
        model = load_itransformer_model(MODELS_DIR / "itransformer_v2.pt", n_stocks, n_features)
        print(f"  ✅ Model loaded on {DEVICE}")
    except Exception as e:
        print(f"  ❌ Could not load model: {e}")
        return {"action": "error", "reason": "model_load_failed", "error": str(e)}

    # 3. Load features and predict
    print("\n[3] Predicting stock returns...")
    try:
        features_latest = load_latest_features(n_stocks, n_features)  # (30, n_stocks, n_features)
        print(f"  Feature shape: {features_latest.shape}")

        # Add batch dimension: (1, 30, n_stocks, n_features)
        X_input = torch.FloatTensor(features_latest).unsqueeze(0)

        with torch.no_grad():
            scores = model(X_input.to(DEVICE)).cpu().numpy()[0]  # (n_stocks,)

        print(f"  Scores shape: {scores.shape}")
        print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    except Exception as e:
        print(f"  ❌ Prediction failed: {e}")
        return {"action": "error", "reason": "prediction_failed", "error": str(e)}

    # 4. Rank stocks
    print("\n[4] Ranking candidates...")
    candidates = pd.DataFrame({
        "ticker": tickers,
        "score": scores,
        "rank": np.argsort(-scores),
    }).sort_values("score", ascending=False)

    top_10 = candidates.head(10)
    print("\n  Top 10 candidates:")
    for idx, row in top_10.iterrows():
        print(f"    {row['ticker']:15s} | Score: {row['score']:8.4f}")

    # 5. Return results
    result = {
        "action": "trade",
        "date": datetime.now().isoformat(),
        "regime_analysis": {
            "technical_regime": combined_result["tech_regime"],
            "sentiment_regime": combined_result["sentiment_regime"],
            "sentiment_score": float(sentiment_score),
            "confidence": combined_result["confidence"],
            "capital_deployed": combined_result["capital_deployed"],
            "position_multiplier": float(get_position_size_multiplier(combined_result["confidence"])),
            "reasoning": combined_result["reasoning"],
        },
        "top_10_candidates": top_10[["ticker", "score"]].to_dict("records"),
        "expected_signal_quality": "ICIR ~0.15-0.35 (good)",
    }

    # Save daily predictions
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"predictions_{datetime.now().strftime('%Y%m%d')}.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 80)
    print("✅ Daily pipeline complete")
    print("=" * 80)
    print(f"\nSummary:")
    print(f"  Technical Regime: {combined_result['tech_regime'].upper()}")
    print(f"  Sentiment Regime: {combined_result['sentiment_regime'].upper()}")
    print(f"  Combined Confidence: {combined_result['confidence']}%")
    print(f"  Capital to Deploy: {combined_result['capital_deployed']:.0%}")
    print(f"  Position Multiplier: {get_position_size_multiplier(combined_result['confidence']):.0%}")
    print(f"  Top 10 Candidates: {len(top_10)}")
    print("\n" + "=" * 80)

    return result


if __name__ == "__main__":
    result = run_daily()
    print("\nResult:")
    print(json.dumps(result, indent=2, default=str))
