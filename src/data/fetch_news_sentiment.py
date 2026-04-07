"""
Fetch daily news sentiment from Finnhub and convert to sentiment scores.
Sentiment scale: -1.0 (very bearish) to +1.0 (very bullish)
"""

import pandas as pd
import numpy as np
import finnhub
from datetime import datetime, timedelta
from pathlib import Path

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"

def convert_finnhub_to_sentiment_scale(finnhub_score):
    """
    Finnhub sentiment: 0.0 (very bearish) to 1.0 (very bullish)
    Convert to: -1.0 (very bearish) to +1.0 (very bullish)

    Formula: score = (raw * 2) - 1
    """
    if finnhub_score is None:
        return 0.0

    score = (float(finnhub_score) * 2) - 1
    return np.clip(score, -1.0, 1.0)

def compute_daily_sentiment(articles):
    """
    Given list of news articles from Finnhub, compute daily sentiment.

    Returns:
        daily_sentiment: float from -1.0 to +1.0
        confidence: float from 0.0 to 1.0
    """
    if not articles:
        return 0.0, 0.0

    sentiments = [
        convert_finnhub_to_sentiment_scale(article.get("sentiment", 0.5))
        for article in articles
    ]

    daily_sentiment = np.mean(sentiments)
    confidence = abs(daily_sentiment)

    return daily_sentiment, confidence

def fetch_news_for_date(date_str, api_key):
    """
    Fetch news from Finnhub for a specific date.

    Args:
        date_str: "2024-01-15"
        api_key: Finnhub API key

    Returns:
        List of news articles with sentiment
    """
    client = finnhub.Client(api_key=api_key)

    try:
        news = client.company_news(
            symbol="^NSEI",
            _from=date_str,
            to=date_str
        )
        return news if news else []
    except Exception as e:
        print(f"  ⚠️  Error fetching news for {date_str}: {e}")
        return []

def fetch_sentiment_historical(start_date, end_date, api_key):
    """
    Fetch sentiment for date range and save to parquet.

    Args:
        start_date: "2023-01-01"
        end_date: "2024-12-31"
        api_key: Finnhub API key

    Returns:
        DataFrame with columns: [date, news_sentiment, confidence, n_articles]
    """
    print("=" * 80)
    print(f"Fetching News Sentiment: {start_date} to {end_date}")
    print("=" * 80)

    results = []

    current_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_datetime = datetime.strptime(end_date, "%Y-%m-%d")

    count = 0
    while current_date <= end_datetime:
        date_str = current_date.strftime("%Y-%m-%d")

        # Skip weekends
        if current_date.weekday() >= 5:
            current_date += timedelta(days=1)
            continue

        # Fetch news
        articles = fetch_news_for_date(date_str, api_key)

        # Compute sentiment
        daily_sentiment, confidence = compute_daily_sentiment(articles)

        results.append({
            "date": date_str,
            "news_sentiment": daily_sentiment,
            "confidence": confidence,
            "n_articles": len(articles),
        })

        count += 1
        if count % 50 == 0:
            print(f"  Processed {count} dates... (date: {date_str})")

        current_date += timedelta(days=1)

    # Create DataFrame
    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "daily_sentiment.parquet"
    df.to_parquet(output_path)

    print(f"\n✅ Saved: {output_path}")
    print(f"   Dates: {df['date'].min()} to {df['date'].max()}")
    print(f"   Avg sentiment: {df['news_sentiment'].mean():.3f}")
    print(f"   Avg articles per day: {df['n_articles'].mean():.1f}")

    return df

def fetch_sentiment_today(api_key):
    """
    Fetch today's news and compute sentiment immediately.

    Returns:
        {
            "date": "2024-01-15",
            "sentiment": 0.35,
            "confidence": 0.35,
            "regime": "sideways",
            "n_articles": 5
        }
    """
    today = datetime.now().strftime("%Y-%m-%d")

    articles = fetch_news_for_date(today, api_key)
    daily_sentiment, confidence = compute_daily_sentiment(articles)

    # Convert sentiment to regime
    if daily_sentiment > 0.3:
        regime = "bull"
    elif daily_sentiment < -0.3:
        regime = "bear"
    else:
        regime = "sideways"

    return {
        "date": today,
        "sentiment": float(daily_sentiment),
        "confidence": float(confidence),
        "regime": regime,
        "n_articles": len(articles),
    }

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python3 fetch_news_sentiment.py <START_DATE> <END_DATE> <API_KEY>")
        print("Example: python3 fetch_news_sentiment.py 2023-01-01 2024-12-31 abc123xyz")
        sys.exit(1)

    start = sys.argv[1]
    end = sys.argv[2]
    api_key = sys.argv[3]

    df = fetch_sentiment_historical(start, end, api_key)
    print("\nFirst 10 rows:")
    print(df.head(10))
