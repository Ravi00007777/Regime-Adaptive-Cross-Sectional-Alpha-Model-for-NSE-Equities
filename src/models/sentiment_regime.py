"""
Sentiment-based regime detection.
Determines regime from daily news sentiment scores.
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"

def get_sentiment_regime_today():
    """
    Load today's sentiment from parquet and return regime.

    Returns:
        {
            "regime": "bull" | "sideways" | "bear",
            "sentiment_score": float (-1 to +1),
            "confidence": float (0 to 1),
            "n_articles": int
        }
    """
    try:
        # Load daily sentiment file
        df = pd.read_parquet(PROCESSED_DIR / "daily_sentiment.parquet")

        # Get today's row (last row)
        today_row = df.iloc[-1]

        sentiment_score = today_row["news_sentiment"]
        confidence = today_row["confidence"]

        # Convert to regime
        if sentiment_score > 0.3:
            regime = "bull"
        elif sentiment_score < -0.3:
            regime = "bear"
        else:
            regime = "sideways"

        return {
            "regime": regime,
            "sentiment_score": float(sentiment_score),
            "confidence": float(confidence),
            "n_articles": int(today_row.get("n_articles", 0)),
            "date": str(today_row["date"]),
        }

    except FileNotFoundError:
        print("⚠️  daily_sentiment.parquet not found. Using neutral sentiment.")
        return {
            "regime": "sideways",
            "sentiment_score": 0.0,
            "confidence": 0.0,
            "n_articles": 0,
            "date": "unknown",
        }

def sentiment_to_regime(sentiment_score):
    """
    Convert sentiment score to regime label.

    Args:
        sentiment_score: float from -1.0 to +1.0

    Returns:
        "bull" | "sideways" | "bear"
    """
    if sentiment_score > 0.3:
        return "bull"
    elif sentiment_score < -0.3:
        return "bear"
    else:
        return "sideways"

if __name__ == "__main__":
    result = get_sentiment_regime_today()
    print("=" * 80)
    print("Sentiment Regime Detection")
    print("=" * 80)
    print(f"\nDate: {result['date']}")
    print(f"Sentiment Score: {result['sentiment_score']:+.3f}")
    print(f"Regime: {result['regime'].upper()}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Articles Found: {result['n_articles']}")
    print("\n" + "=" * 80)
