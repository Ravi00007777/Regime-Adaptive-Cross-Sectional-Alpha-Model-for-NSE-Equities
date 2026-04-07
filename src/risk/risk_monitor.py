"""
Daily pre-trade risk check.
Validates portfolio against VaR, CVaR, drawdown, and regime constraints.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from portfolio_risk import historical_var, cvar, max_drawdown, sharpe_ratio

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"


def check_daily_risk(lookback: int = 60, hard_stop_dd: float = 0.10, soft_limit_var: float = 0.03) -> dict:
    """
    Daily risk check before executing trades.

    Args:
        lookback: Days of history to use (default 60 = ~3 months)
        hard_stop_dd: Halt trading if rolling drawdown > this (default 10%)
        soft_limit_var: Reduce positions if VaR > this (default 3%)

    Returns:
        {
            "action": "trade" | "reduce" | "halt",
            "var_95": float,
            "cvar_95": float,
            "max_drawdown_rolling": float,
            "sharpe_rolling": float,
            "warnings": list[str],
            "position_scale": float,  # Multiply positions by this
            "timestamp": str,
        }
    """
    print("=" * 80)
    print("Daily Risk Monitor")
    print("=" * 80)

    # [1] Load returns matrix
    print("\n[1] Loading returns matrix...")
    returns_df = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")
    print(f"  Shape: {returns_df.shape}")
    print(f"  Latest date: {returns_df.index[-1]}")

    # [2] Get rolling returns
    print(f"\n[2] Computing rolling {lookback}-day returns...")
    rolling_returns = returns_df.iloc[-lookback:, :].mean(axis=1)  # Average across stocks

    if len(rolling_returns) < lookback:
        print(f"  ⚠️  Only {len(rolling_returns)} days available, using all available")

    # [3] Compute risk metrics
    print(f"\n[3] Computing risk metrics...")

    var_95 = historical_var(rolling_returns, confidence=0.95)
    cvar_95 = cvar(rolling_returns, confidence=0.95)
    sharpe_rolling = sharpe_ratio(rolling_returns, risk_free=0.065)

    # Rolling equity curve
    equity_curve = (1 + rolling_returns).cumprod()
    dd_dict = max_drawdown(equity_curve)
    max_dd = dd_dict["max_dd"]

    print(f"  VaR 95%: {var_95:.4f} ({var_95*100:.2f}%)")
    print(f"  CVaR 95%: {cvar_95:.4f} ({cvar_95*100:.2f}%)")
    print(f"  Max Drawdown (rolling): {max_dd:.4f} ({max_dd*100:.2f}%)")
    print(f"  Sharpe (rolling): {sharpe_rolling:.4f}")

    # [4] Determine action
    print(f"\n[4] Checking risk limits...")
    action = "trade"
    position_scale = 1.0
    warnings = []

    if max_dd > hard_stop_dd:
        action = "halt"
        warnings.append(f"Max drawdown {max_dd:.2%} > hard stop {hard_stop_dd:.2%}")
        print(f"  ❌ HALT: Max drawdown {max_dd:.2%} exceeds limit")

    elif var_95 > soft_limit_var:
        action = "reduce"
        # Scale positions down proportionally
        position_scale = (1 - (var_95 - soft_limit_var)) / (1 - soft_limit_var)
        position_scale = max(position_scale, 0.5)  # Don't go below 50%
        warnings.append(f"VaR {var_95:.2%} > soft limit {soft_limit_var:.2%}, reducing to {position_scale:.0%}")
        print(f"  ⚠️  REDUCE: VaR {var_95:.2%} exceeds soft limit, scaling to {position_scale:.0%}")

    else:
        print(f"  ✅ PROCEED: All checks pass")

    # [5] Load regime for agreement check
    print(f"\n[5] Checking regime agreement...")
    try:
        regime_labels = pd.read_parquet(RESULTS_DIR / "regime_labels.parquet")
        today_regime = regime_labels.iloc[-1]["regime"]
        print(f"  Current regime: {today_regime.upper()}")

        if today_regime == "bear":
            warnings.append(f"Current regime is {today_regime.upper()} — consider skipping")
    except Exception as e:
        print(f"  ⚠️  Could not load regime: {e}")

    # [6] Check concentration
    print(f"\n[6] Checking position concentration...")
    try:
        with open(RESULTS_DIR / "kelly_positions.json") as f:
            positions = json.load(f)

        max_pos = max([p["position_size"] for p in positions])
        if max_pos > 0.20:
            warnings.append(f"Max position {max_pos:.1%} > 20% limit")
            print(f"  ⚠️  Max position {max_pos:.1%} > 20%")
        else:
            print(f"  ✅ Concentration OK (max {max_pos:.1%})")
    except Exception as e:
        print(f"  ⚠️  Could not load positions: {e}")

    # [7] Summary
    print(f"\n[7] Risk Monitor Summary:")
    print(f"  Action: {action.upper()}")
    print(f"  Position Scale: {position_scale:.0%}")
    if warnings:
        print(f"  Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")

    result = {
        "action": action,
        "var_95": float(var_95),
        "cvar_95": float(cvar_95),
        "max_drawdown_rolling": float(max_dd),
        "sharpe_rolling": float(sharpe_rolling),
        "position_scale": float(position_scale),
        "warnings": warnings,
        "lookback_days": lookback,
        "latest_date": str(returns_df.index[-1]),
    }

    print("\n" + "=" * 80)
    return result


def apply_risk_scaling(positions: list[dict], position_scale: float) -> list[dict]:
    """
    Scale positions down if risk check recommends it.

    Args:
        positions: List of {rank, ticker, score, position_size, ...}
        position_scale: Scale factor (e.g., 0.8 = reduce to 80%)

    Returns:
        Scaled positions list
    """
    scaled_positions = []

    for p in positions:
        scaled_p = p.copy()
        scaled_p["position_size"] = p["position_size"] * position_scale
        scaled_p["position_value"] = p["position_value"] * position_scale
        scaled_positions.append(scaled_p)

    return scaled_positions


if __name__ == "__main__":
    # Run daily check
    risk = check_daily_risk(lookback=60)

    print(f"\nFull result:")
    for key, val in risk.items():
        if key != "warnings":
            print(f"  {key}: {val}")
