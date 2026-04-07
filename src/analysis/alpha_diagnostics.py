"""
Comprehensive Alpha Diagnostics.

Tests:
1. Regime filtering impact (trade in bear days vs skip)
2. Cash allocation impact (30% vs 60% vs 100%)
3. Top-N selection (3, 5, 7, 10 stocks)
4. Kelly fraction tuning (0.5, 0.75, 1.0)
5. Momentum filter (trade only high-momentum days)
6. Sector analysis (which sectors are picked)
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


def load_data():
    """Load all required data."""
    returns_df = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")
    labels = np.load(PROCESSED_DIR / "labels.npy")
    regime_labels = pd.read_parquet(RESULTS_DIR / "regime_labels.parquet")
    nifty_df = pd.read_parquet(PROCESSED_DIR / "nifty_index.parquet")

    with open(PROCESSED_DIR / "ticker_list.json") as f:
        import json as j
        tickers = j.load(f)

    with open(RESULTS_DIR / "itransformer_v2_metrics.json") as f:
        ic_metrics = json.load(f)

    return returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics


def run_backtest_variant(
    returns_df,
    labels,
    regime_labels,
    nifty_df,
    tickers,
    ic_metrics,
    config: dict,
    name: str,
) -> dict:
    """
    Run a single backtest variant with custom config.

    Config keys:
    - top_n: Number of stocks to pick
    - kelly_fraction: Kelly fraction (0.5 = half-Kelly)
    - skip_bear: Skip trades on bear days
    - cash_allocation: Fraction to deploy (0.3 = 30%)
    - momentum_days: Only trade after N consecutive up days (0 = always)
    """

    top_n = config.get("top_n", 5)
    kelly_fraction = config.get("kelly_fraction", 0.5)
    skip_bear = config.get("skip_bear", True)
    cash_allocation = config.get("cash_allocation", 0.30)
    momentum_days = config.get("momentum_days", 0)

    SEQ_LEN = 30
    PRED_LEN = 5
    val_start_idx = 1870

    n_seqs_total = len(returns_df) - SEQ_LEN - PRED_LEN + 1
    val_seqs = n_seqs_total - val_start_idx

    val_dates = returns_df.index[SEQ_LEN + val_start_idx : SEQ_LEN + n_seqs_total]

    mean_ic = ic_metrics["mean_ic"]
    std_ic = ic_metrics["std_ic"]

    daily_returns = []
    daily_stats = []
    equity_curve = [1.0]
    momentum_counter = 0

    for i, date in enumerate(val_dates):
        seq_idx = val_start_idx + i
        date_idx = SEQ_LEN + seq_idx

        # Check regime
        if date not in regime_labels.index:
            continue

        regime = regime_labels.loc[date, "regime"]

        if skip_bear and regime == "bear":
            daily_returns.append(0.0)
            equity_curve.append(equity_curve[-1])
            momentum_counter = 0  # Reset momentum
            continue

        # Check momentum filter
        if momentum_days > 0:
            if daily_returns and daily_returns[-1] > 0:
                momentum_counter += 1
            else:
                momentum_counter = 0

            if momentum_counter < momentum_days:
                daily_returns.append(0.0)
                equity_curve.append(equity_curve[-1])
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

        # Normalize to cash_allocation
        total_pos = sum(positions.values())
        if total_pos > cash_allocation:
            scale = cash_allocation / total_pos
            positions = {k: v * scale for k, v in positions.items()}

        # Compute portfolio return
        portfolio_ret = 0.0
        for ticker, weight in positions.items():
            if ticker in returns_df.columns:
                if date_idx + 1 < len(returns_df):
                    stock_ret = returns_df.loc[returns_df.index[date_idx + 1], ticker]
                    portfolio_ret += weight * stock_ret

        daily_returns.append(portfolio_ret)
        equity_curve.append(equity_curve[-1] * (1 + portfolio_ret))
        daily_stats.append({"date": date, "regime": regime, "return": portfolio_ret})

    # Compute metrics
    returns_series = pd.Series(daily_returns, index=val_dates[:len(daily_returns)])
    equity_series = pd.Series(equity_curve[:-1])

    nifty_returns = nifty_df.loc[val_dates, "ret_1d"].iloc[:len(daily_returns)]
    nifty_equity = (1 + nifty_returns).cumprod()

    port_metrics = compute_all_metrics(returns_series, equity_series)
    nifty_metrics = compute_all_metrics(nifty_returns, nifty_equity)

    alpha = port_metrics["annual_return"] - nifty_metrics["annual_return"]

    return {
        "name": name,
        "config": config,
        "annual_return": port_metrics["annual_return"],
        "annual_volatility": port_metrics["annual_volatility"],
        "sharpe_ratio": port_metrics["sharpe_ratio"],
        "sortino_ratio": port_metrics["sortino_ratio"],
        "max_drawdown": port_metrics["max_drawdown"],
        "var_95": port_metrics["var_95"],
        "alpha": alpha,
        "n_trading_days": len(returns_series),
        "win_rate": port_metrics["win_rate"],
    }


def main():
    print("=" * 100)
    print("ALPHA DIAGNOSTICS: Comprehensive Testing")
    print("=" * 100)

    # Load data
    print("\n[0] Loading data...")
    returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics = load_data()
    print(f"  ✅ Loaded: {returns_df.shape[0]} dates × {returns_df.shape[1]} stocks")

    # Benchmark (current config)
    benchmark = run_backtest_variant(
        returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
        {"top_n": 5, "kelly_fraction": 0.5, "skip_bear": True, "cash_allocation": 0.30, "momentum_days": 0},
        "Baseline (5 stocks, 30% alloc, skip bear)"
    )

    nifty_return = 0.18848  # From previous results
    nifty_sharpe = 0.8562

    results = [benchmark]

    # TEST 1: Regime Filtering Impact
    print("\n" + "=" * 100)
    print("TEST 1: Regime Filtering Impact")
    print("=" * 100)

    test1a = run_backtest_variant(
        returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
        {"top_n": 5, "kelly_fraction": 0.5, "skip_bear": False, "cash_allocation": 0.30, "momentum_days": 0},
        "Trade in ALL regimes (including bear)"
    )
    results.append(test1a)

    print(f"\nBaseline (skip bear):           Alpha = {benchmark['alpha']:+.2%}")
    print(f"Trade in all regimes:           Alpha = {test1a['alpha']:+.2%}")
    print(f"Difference (bear trading cost): {test1a['alpha'] - benchmark['alpha']:+.2%}")

    # TEST 2: Cash Allocation Impact
    print("\n" + "=" * 100)
    print("TEST 2: Cash Allocation Impact")
    print("=" * 100)

    allocations = [0.30, 0.50, 0.75, 1.00]
    allocation_results = []

    for alloc in allocations:
        result = run_backtest_variant(
            returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
            {"top_n": 5, "kelly_fraction": 0.5, "skip_bear": True, "cash_allocation": alloc, "momentum_days": 0},
            f"Deploy {alloc:.0%} of capital"
        )
        allocation_results.append(result)
        results.append(result)

    print(f"\n{'Allocation':20s} | {'Return':>10s} | {'Volatility':>12s} | {'Sharpe':>10s} | {'Alpha':>10s}")
    print(f"{'-'*20}-+-{'-'*10}-+-{'-'*12}-+-{'-'*10}-+-{'-'*10}")
    for r in allocation_results:
        print(f"{r['config']['cash_allocation']:>19.0%} | {r['annual_return']:>9.2%} | {r['annual_volatility']:>11.2%} | {r['sharpe_ratio']:>9.4f} | {r['alpha']:>9.2%}")

    # TEST 3: Top-N Selection
    print("\n" + "=" * 100)
    print("TEST 3: Top-N Stock Selection")
    print("=" * 100)

    top_n_values = [3, 5, 7, 10]
    topn_results = []

    for n in top_n_values:
        result = run_backtest_variant(
            returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
            {"top_n": n, "kelly_fraction": 0.5, "skip_bear": True, "cash_allocation": 0.30, "momentum_days": 0},
            f"Top {n} stocks per day"
        )
        topn_results.append(result)
        results.append(result)

    print(f"\n{'Top-N':20s} | {'Return':>10s} | {'Volatility':>12s} | {'Sharpe':>10s} | {'Alpha':>10s}")
    print(f"{'-'*20}-+-{'-'*10}-+-{'-'*12}-+-{'-'*10}-+-{'-'*10}")
    for r in topn_results:
        n = r['config']['top_n']
        print(f"Top {n:>17d} | {r['annual_return']:>9.2%} | {r['annual_volatility']:>11.2%} | {r['sharpe_ratio']:>9.4f} | {r['alpha']:>9.2%}")

    # TEST 4: Kelly Fraction Tuning
    print("\n" + "=" * 100)
    print("TEST 4: Kelly Fraction Tuning")
    print("=" * 100)

    kelly_fractions = [0.33, 0.5, 0.75, 1.0]
    kelly_results = []

    for kf in kelly_fractions:
        result = run_backtest_variant(
            returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
            {"top_n": 5, "kelly_fraction": kf, "skip_bear": True, "cash_allocation": 0.30, "momentum_days": 0},
            f"Kelly fraction {kf}"
        )
        kelly_results.append(result)
        results.append(result)

    print(f"\n{'Kelly':20s} | {'Return':>10s} | {'Volatility':>12s} | {'Sharpe':>10s} | {'Alpha':>10s}")
    print(f"{'-'*20}-+-{'-'*10}-+-{'-'*12}-+-{'-'*10}-+-{'-'*10}")
    for r in kelly_results:
        kf = r['config']['kelly_fraction']
        print(f"Kelly {kf:>15.2f}x | {r['annual_return']:>9.2%} | {r['annual_volatility']:>11.2%} | {r['sharpe_ratio']:>9.4f} | {r['alpha']:>9.2%}")

    # TEST 5: Momentum Filter
    print("\n" + "=" * 100)
    print("TEST 5: Momentum Filter (Trade After N Up Days)")
    print("=" * 100)

    momentum_values = [0, 1, 2, 3]
    momentum_results = []

    for m in momentum_values:
        label = "Always trade" if m == 0 else f"After {m} up days"
        result = run_backtest_variant(
            returns_df, labels, regime_labels, nifty_df, tickers, ic_metrics,
            {"top_n": 5, "kelly_fraction": 0.5, "skip_bear": True, "cash_allocation": 0.30, "momentum_days": m},
            label
        )
        momentum_results.append(result)
        results.append(result)

    print(f"\n{'Momentum Filter':20s} | {'Return':>10s} | {'Volatility':>12s} | {'Sharpe':>10s} | {'Alpha':>10s}")
    print(f"{'-'*20}-+-{'-'*10}-+-{'-'*12}-+-{'-'*10}-+-{'-'*10}")
    for r in momentum_results:
        m = r['config']['momentum_days']
        label = "Always" if m == 0 else f"After {m}up"
        print(f"{label:>20s} | {r['annual_return']:>9.2%} | {r['annual_volatility']:>11.2%} | {r['sharpe_ratio']:>9.4f} | {r['alpha']:>9.2%}")

    # SUMMARY
    print("\n" + "=" * 100)
    print("SUMMARY: ALL RESULTS RANKED BY ALPHA")
    print("=" * 100)

    results_sorted = sorted(results, key=lambda x: x["alpha"], reverse=True)

    print(f"\n{'Rank':>4s} | {'Strategy':40s} | {'Alpha':>10s} | {'Return':>10s} | {'Sharpe':>10s}")
    print(f"{'-'*4}-+-{'-'*40}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")

    for rank, r in enumerate(results_sorted, 1):
        name = r["name"][:40]
        print(f"{rank:>4d} | {name:40s} | {r['alpha']:>9.2%} | {r['annual_return']:>9.2%} | {r['sharpe_ratio']:>9.4f}")

    # Best combination
    print(f"\n" + "=" * 100)
    print("BEST PERFORMER")
    print("=" * 100)

    best = results_sorted[0]
    print(f"\nStrategy: {best['name']}")
    print(f"Config: {json.dumps(best['config'], indent=2)}")
    print(f"\nMetrics:")
    print(f"  Annual Return:    {best['annual_return']:>10.2%}")
    print(f"  Volatility:       {best['annual_volatility']:>10.2%}")
    print(f"  Sharpe Ratio:     {best['sharpe_ratio']:>10.4f}")
    print(f"  Sortino Ratio:    {best['sortino_ratio']:>10.4f}")
    print(f"  Max Drawdown:     {best['max_drawdown']:>10.2%}")
    print(f"  Win Rate:         {best['win_rate']:>10.2%}")
    print(f"  Alpha (vs Nifty): {best['alpha']:>10.2%}")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "alpha_diagnostics.json", "w") as f:
        json.dump(
            {
                "all_results": [
                    {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
                    for r in results_sorted
                ],
                "best_strategy": {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in best.items()},
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\n✅ Diagnostics saved → {RESULTS_DIR / 'alpha_diagnostics.json'}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
