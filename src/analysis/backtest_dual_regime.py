"""
Backtest: Dual-Regime (Technical + Sentiment) vs Technical-Only
Tests if sentiment signals improve alpha over historical period.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "risk"))
from portfolio_risk import compute_all_metrics

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

def get_sentiment_for_date(date, sentiment_df):
    """Get sentiment and convert to regime for a date."""
    try:
        row = sentiment_df.loc[date]
        sentiment_score = row["news_sentiment"]
        confidence = row["confidence"]

        if sentiment_score > 0.3:
            regime = "bull"
        elif sentiment_score < -0.3:
            regime = "bear"
        else:
            regime = "sideways"

        return regime, sentiment_score, confidence
    except:
        return "sideways", 0.0, 0.0

def combine_regimes_for_backtest(tech_regime, sentiment_regime, sentiment_conf):
    """Combine technical and sentiment for position sizing."""
    if tech_regime == sentiment_regime:
        confidence = 85
        capital_multiplier = 1.0
    elif (tech_regime in ["bull", "sideways"] and
          sentiment_regime in ["bull", "sideways"]):
        confidence = 65
        capital_multiplier = 0.8
    elif tech_regime == "bear" or sentiment_regime == "bear":
        confidence = 40
        capital_multiplier = 0.5
    else:
        confidence = 50
        capital_multiplier = 0.6

    if sentiment_conf < 0.3:
        confidence = max(confidence - 15, 40)

    return confidence, capital_multiplier

def run_backtest_dual_regime(val_start_idx=1870):
    """Run backtest with dual-regime system."""
    print("=" * 100)
    print("BACKTEST: Dual-Regime (Technical + Sentiment) System")
    print("=" * 100)

    # Load data
    print("\n[1] Loading data...")
    returns_df = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")
    labels = np.load(PROCESSED_DIR / "labels.npy")
    regime_labels = pd.read_parquet(RESULTS_DIR / "regime_labels.parquet")
    sentiment_df = pd.read_parquet(PROCESSED_DIR / "daily_sentiment.parquet")
    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"])
    sentiment_df = sentiment_df.set_index("date")
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")

    with open(PROCESSED_DIR / "ticker_list.json") as f:
        import json as j
        tickers = j.load(f)

    with open(RESULTS_DIR / "itransformer_v2_metrics.json") as f:
        ic_metrics = json.load(f)

    print(f"  Returns shape: {returns_df.shape}")
    print(f"  Sentiment dates: {len(sentiment_df)}")

    # Backtest parameters
    SEQ_LEN = 30
    PRED_LEN = 5
    top_n = 10
    kelly_fraction = 0.5
    mean_ic = ic_metrics["mean_ic"]
    std_ic = ic_metrics["std_ic"]

    n_seqs_total = len(returns_df) - SEQ_LEN - PRED_LEN + 1
    val_seqs = n_seqs_total - val_start_idx

    val_dates = returns_df.index[SEQ_LEN + val_start_idx : SEQ_LEN + n_seqs_total]

    print(f"\n[2] Running backtest (validation: {len(val_dates)} days)...")

    daily_returns = []
    daily_stats = []
    equity_curve = [1.0]
    confidence_scores = []

    for i, date in enumerate(val_dates):
        seq_idx = val_start_idx + i
        date_idx = SEQ_LEN + seq_idx

        # Check technical regime
        if date not in regime_labels.index:
            continue

        tech_regime = regime_labels.loc[date, "regime"]

        # Get sentiment regime
        sentiment_regime, sentiment_score, sentiment_conf = get_sentiment_for_date(date, sentiment_df)

        # Combine signals
        confidence, capital_mult = combine_regimes_for_backtest(
            tech_regime, sentiment_regime, sentiment_conf
        )
        confidence_scores.append(confidence)

        if tech_regime == "bear":
            daily_returns.append(0.0)
            equity_curve.append(equity_curve[-1])
            daily_stats.append({
                "date": date,
                "tech_regime": tech_regime,
                "sentiment_regime": sentiment_regime,
                "confidence": confidence,
                "action": "skip"
            })
            continue

        # Rank by labels
        daily_labels = labels[seq_idx, :]
        ranked_idx = np.argsort(-daily_labels)[:top_n]

        # Kelly sizing
        kelly_frac = min(abs(mean_ic) / (std_ic**2) * kelly_fraction, 0.15)

        positions = {}
        for rank, idx in enumerate(ranked_idx, 1):
            weight = 1.0 / (rank**0.7)
            position_size = min(kelly_frac * weight, 0.20)
            positions[tickers[idx]] = position_size

        # Apply capital multiplier from confidence
        total_pos = sum(positions.values())
        if total_pos > 0.5:
            scale = 0.5 / total_pos
            positions = {k: v * scale for k, v in positions.items()}

        # Apply confidence-based position scaling
        for ticker in positions:
            positions[ticker] *= capital_mult

        # Compute portfolio return
        portfolio_ret = 0.0
        for ticker, weight in positions.items():
            if ticker in returns_df.columns:
                if date_idx + 1 < len(returns_df):
                    stock_ret = returns_df.loc[returns_df.index[date_idx + 1], ticker]
                    portfolio_ret += weight * stock_ret

        daily_returns.append(portfolio_ret)
        equity_curve.append(equity_curve[-1] * (1 + portfolio_ret))

        daily_stats.append({
            "date": date,
            "tech_regime": tech_regime,
            "sentiment_regime": sentiment_regime,
            "sentiment_score": sentiment_score,
            "confidence": confidence,
            "return": portfolio_ret,
            "capital_mult": capital_mult
        })

        if i % 100 == 0:
            print(f"    {i}/{val_seqs} sequences...")

    # Compute metrics
    print("\n[3] Computing metrics...")

    returns_series = pd.Series(daily_returns, index=val_dates[:len(daily_returns)])
    equity_series = pd.Series(equity_curve[:-1])

    nifty_returns = nifty_df.loc[val_dates, "ret_1d"].iloc[:len(daily_returns)]
    nifty_equity = (1 + nifty_returns).cumprod()

    port_metrics = compute_all_metrics(returns_series, equity_series)
    nifty_metrics = compute_all_metrics(nifty_returns, nifty_equity)

    alpha = port_metrics["annual_return"] - nifty_metrics["annual_return"]

    # Results
    print("\n[4] Results Comparison:")
    print(f"  {'Metric':25s} | {'Portfolio':>15s} | {'Nifty':>15s}")
    print(f"  {'-'*25}-+-{'-'*15}-+-{'-'*15}")
    print(f"  {'Annual Return':25s} | {port_metrics['annual_return']:>14.2%} | {nifty_metrics['annual_return']:>14.2%}")
    print(f"  {'Volatility':25s} | {port_metrics['annual_volatility']:>14.2%} | {nifty_metrics['annual_volatility']:>14.2%}")
    print(f"  {'Sharpe Ratio':25s} | {port_metrics['sharpe_ratio']:>15.4f} | {nifty_metrics['sharpe_ratio']:>15.4f}")
    print(f"  {'Max Drawdown':25s} | {port_metrics['max_drawdown']:>14.2%} | {nifty_metrics['max_drawdown']:>14.2%}")
    print(f"  {'Alpha':25s} | {alpha:>14.2%} |")

    # Confidence analysis
    print("\n[5] Confidence Score Analysis:")
    confidence_array = np.array(confidence_scores)
    print(f"  Mean confidence: {confidence_array.mean():.1f}%")
    print(f"  Min confidence: {confidence_array.min():.1f}%")
    print(f"  Max confidence: {confidence_array.max():.1f}%")
    print(f"  High confidence (80%+): {(confidence_array >= 80).sum()} days ({100*(confidence_array >= 80).sum()/len(confidence_array):.1f}%)")
    print(f"  Low confidence (<50%): {(confidence_array < 50).sum()} days ({100*(confidence_array < 50).sum()/len(confidence_array):.1f}%)")

    # Regime agreement analysis
    stats_df = pd.DataFrame(daily_stats)
    if "tech_regime" in stats_df.columns:
        agreement = (stats_df["tech_regime"] == stats_df["sentiment_regime"]).sum()
        total = len(stats_df)
        print(f"\n[6] Signal Agreement:")
        print(f"  Days signals agreed: {agreement}/{total} ({100*agreement/total:.1f}%)")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "type": "dual_regime_backtest",
        "metrics": {
            "annual_return": float(port_metrics["annual_return"]),
            "annual_volatility": float(port_metrics["annual_volatility"]),
            "sharpe_ratio": float(port_metrics["sharpe_ratio"]),
            "sortino_ratio": float(port_metrics["sortino_ratio"]),
            "max_drawdown": float(port_metrics["max_drawdown"]),
            "alpha": float(alpha),
        },
        "confidence_stats": {
            "mean_confidence": float(confidence_array.mean()),
            "min_confidence": float(confidence_array.min()),
            "max_confidence": float(confidence_array.max()),
            "high_confidence_days": int((confidence_array >= 80).sum()),
            "low_confidence_days": int((confidence_array < 50).sum()),
        },
        "comparison": {
            "portfolio_return": float(port_metrics["annual_return"]),
            "nifty_return": float(nifty_metrics["annual_return"]),
            "excess_return": float(alpha),
        }
    }

    with open(RESULTS_DIR / "backtest_dual_regime.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✅ Results saved → {RESULTS_DIR / 'backtest_dual_regime.json'}")

    print("\n" + "=" * 100)

    return results

if __name__ == "__main__":
    results = run_backtest_dual_regime()
    print("\nSummary:")
    print(f"  Alpha (vs Nifty): {results['metrics']['alpha']:+.2%}")
    print(f"  Sharpe Ratio: {results['metrics']['sharpe_ratio']:.4f}")
    print(f"  Avg Confidence: {results['confidence_stats']['mean_confidence']:.1f}%")
