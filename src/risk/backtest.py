"""
Walk-forward backtest using actual historical returns.

Simulates: Perfect predictions (labels as returns) + regime filtering + kelly sizing.
Gives: upper bound on achievable performance.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from portfolio_risk import compute_all_metrics

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"


def run_backtest(
    top_n: int = 5,
    kelly_fraction: float = 0.5,
    max_per_stock: float = 0.20,
    val_start_idx: int = 1870,  # 80% of 2341 sequences = 1873, use 1870
):
    """
    Walk-forward backtest on validation period.

    Args:
        top_n: Number of top stocks per day
        kelly_fraction: Kelly fraction (0.5 = half-Kelly)
        max_per_stock: Max position per stock
        val_start_idx: Start index in sequences (approximately 80% split)

    Returns:
        Dict with backtest results
    """
    print("=" * 80)
    print("Backtest: iTransformer + HMM + Kelly (Validation Period)")
    print("=" * 80)

    # [1] Load data
    print("\n[1] Loading data...")
    returns_df = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")
    labels = np.load(PROCESSED_DIR / "labels.npy")
    regime_labels = pd.read_parquet(RESULTS_DIR / "regime_labels.parquet")
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")

    with open(PROCESSED_DIR / "ticker_list.json") as f:
        import json as j
        tickers = j.load(f)

    print(f"  Returns shape: {returns_df.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Tickers: {len(tickers)}")

    # [2] Compute IC metrics
    print("\n[2] Loading IC metrics...")
    with open(RESULTS_DIR / "itransformer_v2_metrics.json") as f:
        ic_metrics = json.load(f)

    mean_ic = ic_metrics["mean_ic"]
    std_ic = ic_metrics["std_ic"]
    print(f"  Mean IC: {mean_ic:.6f}")
    print(f"  Std IC: {std_ic:.6f}")

    # [3] Backtest loop
    print("\n[3] Running backtest (validation period)...")

    # Sequences: (SEQ_LEN=30) means dates start at index 30
    # labels are 1-day forward returns from the "feature date"
    SEQ_LEN = 30
    PRED_LEN = 5

    # Validation sequences: starting at val_start_idx
    # These correspond to dates in returns_df at indices [SEQ_LEN + val_start_idx : SEQ_LEN + total_seqs]
    n_seqs_total = len(returns_df) - SEQ_LEN - PRED_LEN + 1
    val_seqs = n_seqs_total - val_start_idx

    print(f"  Total sequences: {n_seqs_total}")
    print(f"  Validation sequences: {val_seqs}")
    print(f"  Validation dates: {returns_df.index[SEQ_LEN + val_start_idx]} to {returns_df.index[-1]}")

    # Dates corresponding to validation sequences
    val_dates = returns_df.index[SEQ_LEN + val_start_idx : SEQ_LEN + n_seqs_total]

    daily_returns = []
    daily_stats = []
    equity_curve = [1.0]

    for i, date in enumerate(val_dates):
        seq_idx = val_start_idx + i
        date_idx = SEQ_LEN + seq_idx

        # [1] Check regime
        if date not in regime_labels.index:
            continue

        regime = regime_labels.loc[date, "regime"]
        if regime == "bear":
            daily_returns.append(0.0)
            daily_stats.append({"date": date, "regime": regime, "return": 0.0, "n_stocks": 0, "action": "skip"})
            equity_curve.append(equity_curve[-1])
            continue

        # [2] Get true forward returns for this date (labels)
        true_returns = labels[seq_idx, :].mean()  # Average over pred_len

        # [3] Rank by actual labels (simulates perfect prediction)
        daily_labels = labels[seq_idx, :]
        ranked_idx = np.argsort(-daily_labels)[:top_n]

        # [4] Kelly sizing
        kelly_frac = min(abs(mean_ic) / (std_ic**2) * kelly_fraction, 0.15)

        positions = {}
        for rank, idx in enumerate(ranked_idx, 1):
            weight = 1.0 / (rank**0.7)
            position_size = min(kelly_frac * weight, max_per_stock)
            positions[tickers[idx]] = position_size

        # Normalize to 30% allocation
        total_pos = sum(positions.values())
        if total_pos > 0.3:
            scale = 0.3 / total_pos
            positions = {k: v * scale for k, v in positions.items()}

        # [5] Compute portfolio return
        portfolio_ret = 0.0
        for ticker, weight in positions.items():
            if ticker in returns_df.columns:
                # Return on next trading day
                if date_idx + 1 < len(returns_df):
                    stock_ret = returns_df.loc[returns_df.index[date_idx + 1], ticker]
                    portfolio_ret += weight * stock_ret

        daily_returns.append(portfolio_ret)
        equity_curve.append(equity_curve[-1] * (1 + portfolio_ret))

        daily_stats.append({
            "date": date,
            "regime": regime,
            "return": portfolio_ret,
            "n_stocks": top_n,
            "action": "trade",
            "positions_count": len(positions),
        })

        if i % 100 == 0:
            print(f"    {i}/{val_seqs} sequences...")

    # [4] Compute metrics
    print("\n[4] Computing backtest metrics...")

    returns_series = pd.Series(daily_returns, index=val_dates[:len(daily_returns)])
    equity_series = pd.Series(equity_curve, index=[val_dates[0]] + list(val_dates[: len(daily_returns) - 1]) + [val_dates[len(daily_returns) - 1]])

    # Benchmark: buy-and-hold Nifty
    nifty_returns = nifty_df.loc[val_dates, "ret_1d"]
    nifty_equity = (1 + nifty_returns).cumprod()

    # Portfolio metrics
    port_metrics = compute_all_metrics(returns_series, equity_series)

    # Nifty metrics
    nifty_metrics = compute_all_metrics(nifty_returns, nifty_equity)

    # Comparison
    print("\n[5] Results Comparison:")
    print(f"  {'Metric':25s} | {'Portfolio':>15s} | {'Nifty':>15s}")
    print(f"  {'-'*25}-+-{'-'*15}-+-{'-'*15}")
    print(f"  {'Annual Return':25s} | {port_metrics['annual_return']:>14.2%} | {nifty_metrics['annual_return']:>14.2%}")
    print(f"  {'Volatility':25s} | {port_metrics['annual_volatility']:>14.2%} | {nifty_metrics['annual_volatility']:>14.2%}")
    print(f"  {'Sharpe Ratio':25s} | {port_metrics['sharpe_ratio']:>15.4f} | {nifty_metrics['sharpe_ratio']:>15.4f}")
    print(f"  {'Sortino Ratio':25s} | {port_metrics['sortino_ratio']:>15.4f} | {nifty_metrics['sortino_ratio']:>15.4f}")
    print(f"  {'Max Drawdown':25s} | {port_metrics['max_drawdown']:>14.2%} | {nifty_metrics['max_drawdown']:>14.2%}")
    print(f"  {'VaR 95%':25s} | {port_metrics['var_95']:>14.2%} | {nifty_metrics['var_95']:>14.2%}")
    print(f"  {'CVaR 95%':25s} | {port_metrics['cvar_95']:>14.2%} | {nifty_metrics['cvar_95']:>14.2%}")
    print(f"  {'Win Rate':25s} | {port_metrics['win_rate']:>14.2%} | {nifty_metrics['win_rate']:>14.2%}")

    # Save results
    print("\n[6] Saving backtest results...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    backtest_summary = {
        "portfolio": port_metrics,
        "benchmark_nifty": nifty_metrics,
        "comparison": {
            "excess_return": port_metrics["annual_return"] - nifty_metrics["annual_return"],
            "sharpe_diff": port_metrics["sharpe_ratio"] - nifty_metrics["sharpe_ratio"],
            "sortino_diff": port_metrics["sortino_ratio"] - nifty_metrics["sortino_ratio"],
        },
        "validation_period": f"{val_dates[0]} to {val_dates[-1]}",
        "n_trading_days": len(returns_series),
        "backtest_config": {
            "top_n": top_n,
            "kelly_fraction": kelly_fraction,
            "max_per_stock": max_per_stock,
        },
    }

    with open(RESULTS_DIR / "backtest_results.json", "w") as f:
        json.dump(backtest_summary, f, indent=2, default=str)
    print(f"  ✅ Backtest results → {RESULTS_DIR / 'backtest_results.json'}")

    # Save equity curve
    equity_df = pd.DataFrame({
        "date": val_dates[:len(daily_returns)],
        "portfolio": equity_curve[1:],
        "nifty": nifty_equity.values,
    })
    equity_df.to_csv(RESULTS_DIR / "equity_curve.csv", index=False)
    print(f"  ✅ Equity curve → {RESULTS_DIR / 'equity_curve.csv'}")

    print("\n" + "=" * 80)
    print("✅ BACKTEST COMPLETE")
    print("=" * 80)

    return backtest_summary


if __name__ == "__main__":
    results = run_backtest(top_n=5, kelly_fraction=0.5)
