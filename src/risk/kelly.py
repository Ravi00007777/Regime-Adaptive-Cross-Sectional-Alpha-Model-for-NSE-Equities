"""
Kelly Criterion position sizing for top-N stocks.
Uses historical IC and volatility to determine position sizes.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"


def compute_kelly_positions(
    candidates: list[dict],  # [{"ticker": "ABC.NS", "score": 0.15}, ...]
    mean_ic: float,  # From iTransformer validation
    std_ic: float,  # From iTransformer validation
    portfolio_value: float = 1.0,
    kelly_fraction: float = 0.5,  # Use half-Kelly for safety
    max_per_stock: float = 0.20,  # Max 20% per stock
) -> list[dict]:
    """
    Compute Kelly-based position sizes.

    Formula (simplified):
    - Win rate = P(IC > 0)
    - Loss rate = 1 - win_rate
    - Kelly fraction = mean_ic / std_ic^2
    - Position size = kelly_fraction * kelly_fraction * portfolio_value
    - Applied as: position_size = kelly_fraction * position_weight
    """

    # Compute win rate from historical IC
    n_days_estimate = 600  # Approx from val set
    win_rate = 0.5  # Assume ~50% if mean_ic is small
    if mean_ic > 0:
        win_rate = min(0.65, 0.5 + abs(mean_ic) * 10)  # Empirical scaling

    # Kelly formula
    if std_ic > 1e-6:
        kelly_frac = abs(mean_ic) / (std_ic**2)
    else:
        kelly_frac = 0.0

    # Half-Kelly for safety
    kelly_frac = kelly_frac * kelly_fraction

    # Capped Kelly
    kelly_frac = min(kelly_frac, 0.15)  # Never exceed 15% per stock

    positions = []

    for i, candidate in enumerate(candidates, 1):
        # Position weight: top stock gets more
        weight = 1.0 / (i**0.7)  # Exponential decay

        # Position size
        position_size = min(kelly_frac * weight, max_per_stock)

        positions.append({
            "rank": i,
            "ticker": candidate["ticker"],
            "score": candidate["score"],
            "weight": round(weight, 4),
            "position_size": round(position_size, 4),
            "position_value": round(position_size * portfolio_value, 2),
        })

    # Normalize to sum to 50% of portfolio
    total_size = sum(p["position_size"] for p in positions)
    if total_size > 0.5:
        scale = 0.5 / total_size  # Scale down to 50% total
        for p in positions:
            p["position_size"] = round(p["position_size"] * scale, 4)
            p["position_value"] = round(p["position_size"] * portfolio_value, 2)

    return positions


def load_ic_metrics() -> tuple[float, float]:
    """Load mean_ic and std_ic from iTransformer v2 validation."""
    try:
        with open(RESULTS_DIR / "itransformer_v2_metrics.json") as f:
            metrics = json.load(f)
        return metrics["mean_ic"], metrics["std_ic"]
    except Exception as e:
        print(f"⚠️  Could not load IC metrics: {e}")
        print(f"  Using default: mean_ic=0.10, std_ic=0.08")
        return 0.10, 0.08


def compute_stock_volatility(ticker: str, lookback: int = 20) -> float:
    """Compute rolling volatility for a stock from feature matrix."""
    try:
        features = np.load(PROCESSED_DIR / "feature_matrix.npy")  # (dates, stocks, features)
        with open(PROCESSED_DIR / "ticker_list.json") as f:
            import json as j
            tickers = j.load(f)

        idx = tickers.index(ticker)
        returns = features[-lookback:, idx, 0]  # ret_1d is first feature
        vol = np.std(returns)
        return max(vol, 0.005)  # Min 0.5% vol
    except Exception as e:
        print(f"  ⚠️  Could not compute vol for {ticker}: {e}, using 0.01")
        return 0.01


if __name__ == "__main__":
    print("=" * 80)
    print("Kelly Criterion Position Sizing")
    print("=" * 80)

    # Load IC metrics
    print("\n[1] Loading IC metrics from iTransformer v2...")
    mean_ic, std_ic = load_ic_metrics()
    print(f"  Mean IC: {mean_ic:.6f}")
    print(f"  Std IC: {std_ic:.6f}")
    print(f"  ICIR: {mean_ic/std_ic:.4f}")

    # Example candidates (from daily_pipeline)
    candidates = [
        {"ticker": "NCC.NS", "score": 0.286},
        {"ticker": "TVSMOTOR.NS", "score": 0.276},
        {"ticker": "GODFRYPHLP.NS", "score": 0.267},
    ]

    # Compute positions
    print(f"\n[2] Computing Kelly positions (portfolio_value=1M)...")
    portfolio_value = 1_000_000

    positions = compute_kelly_positions(
        candidates=candidates,
        mean_ic=mean_ic,
        std_ic=std_ic,
        portfolio_value=portfolio_value,
        kelly_fraction=0.5,  # Half-Kelly
        max_per_stock=0.20,
    )

    # Display
    print(f"\n[3] Position Allocation:")
    print(f"{'Rank':^6} | {'Ticker':^15} | {'Score':^8} | {'Weight':^8} | {'Position %':^10} | {'Value (₹)':^12}")
    print(f"{'-'*6}-+-{'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}-+-{'-'*12}")

    total_allocated = 0
    for p in positions:
        pct = p["position_size"] * 100
        total_allocated += pct
        print(
            f"{p['rank']:^6} | {p['ticker']:^15} | {p['score']:^8.4f} | {p['weight']:^8.4f} | {pct:^9.2f}% | ₹{p['position_value']:^11,.0f}"
        )

    print(f"{'-'*6}-+-{'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}-+-{'-'*12}")
    print(f"{'TOTAL':^6} | {' ':^15} | {' ':^8} | {' ':^8} | {total_allocated:^9.2f}% | ₹{sum(p['position_value'] for p in positions):^11,.0f}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "kelly_positions.json", "w") as f:
        json.dump(positions, f, indent=2)

    print(f"\n✅ Positions saved → {RESULTS_DIR / 'kelly_positions.json'}")

    print("\n" + "=" * 80)
    print("Position Sizing Notes:")
    print("  - Rank 1 stock gets highest allocation")
    print("  - Half-Kelly used for conservative sizing")
    print("  - Max 20% per stock enforced")
    print("  - Total allocation capped at 50% of portfolio")
    print("  - Remaining 50% held in cash/bonds for drawdown protection")
    print("=" * 80)
