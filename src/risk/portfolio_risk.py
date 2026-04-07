"""
Portfolio Risk Metrics: VaR, CVaR, Sharpe, Sortino, Drawdown, Calmar.
Pure functions — no I/O dependencies.
"""

import numpy as np
import pandas as pd


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical Value at Risk (daily).

    Args:
        returns: Daily returns (decimal, e.g., 0.01 = 1%)
        confidence: Confidence level (0.95 = 95% VaR)

    Returns:
        Daily VaR as positive number. Interpretation: "you can lose this much on a bad day"
    """
    percentile = (1 - confidence) * 100
    var = np.percentile(returns, percentile)
    return -float(var)  # Return as positive loss


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional Value at Risk (Expected Shortfall).
    Mean of returns below VaR threshold — tail risk.

    Args:
        returns: Daily returns
        confidence: Confidence level

    Returns:
        CVaR as positive number (expected loss on worst-case days)
    """
    var_thresh = np.percentile(returns, (1 - confidence) * 100)
    tail_returns = returns[returns <= var_thresh]

    if len(tail_returns) == 0:
        return -float(returns.min())

    cvar_val = tail_returns.mean()
    return -float(cvar_val)  # Return as positive loss


def max_drawdown(equity_curve: pd.Series) -> dict:
    """
    Maximum Drawdown analysis.

    Args:
        equity_curve: Cumulative return series (e.g., 1.0 = 100% returns)

    Returns:
        {
            "max_dd": float (e.g., 0.15 = 15% max drawdown),
            "peak_date": date when peak occurred,
            "trough_date": date when trough occurred,
            "recovery_date": date when recovered to peak (or None if not recovered),
        }
    """
    running_max = equity_curve.expanding().max()
    drawdown_pct = (equity_curve - running_max) / running_max

    max_dd_idx = drawdown_pct.idxmin()
    max_dd_value = -float(drawdown_pct.loc[max_dd_idx])

    # Peak date (last time before max drawdown)
    peak_dates_before = equity_curve[:max_dd_idx]
    if len(peak_dates_before) > 0:
        peak_date = peak_dates_before.idxmax()
    else:
        peak_date = equity_curve.index[0]

    trough_date = max_dd_idx

    # Recovery date (when returns reach peak again)
    recovery_date = None
    peak_level = equity_curve[peak_date]
    after_trough = equity_curve[trough_date:]
    recovered = after_trough[after_trough >= peak_level]
    if len(recovered) > 0:
        recovery_date = recovered.index[0]

    return {
        "max_dd": max_dd_value,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
    }


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.065) -> float:
    """
    Sharpe Ratio (annualised).

    Args:
        returns: Daily returns
        risk_free: Annual risk-free rate (default 6.5% for India 10Y G-Sec)

    Returns:
        Annualised Sharpe ratio
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0

    daily_rf = risk_free / 252
    excess_return = returns.mean() - daily_rf
    daily_sharpe = excess_return / returns.std()

    return float(daily_sharpe * np.sqrt(252))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.065) -> float:
    """
    Sortino Ratio (annualised).
    Like Sharpe but only penalises downside volatility.

    Args:
        returns: Daily returns
        risk_free: Annual risk-free rate

    Returns:
        Annualised Sortino ratio
    """
    if len(returns) == 0:
        return 0.0

    daily_rf = risk_free / 252
    excess_return = returns.mean() - daily_rf

    # Downside deviation: volatility of returns < daily_rf
    downside = returns[returns < daily_rf]
    if len(downside) == 0:
        downside_std = returns.std()
    else:
        downside_std = downside.std()

    if downside_std == 0:
        return 0.0

    daily_sortino = excess_return / downside_std
    return float(daily_sortino * np.sqrt(252))


def calmar_ratio(returns: pd.Series) -> float:
    """
    Calmar Ratio (return / max_drawdown).

    Args:
        returns: Daily returns

    Returns:
        Calmar ratio (annualised)
    """
    equity_curve = (1 + returns).cumprod()
    dd_dict = max_drawdown(equity_curve)
    max_dd = dd_dict["max_dd"]

    if max_dd == 0:
        return 0.0

    annual_return = (equity_curve.iloc[-1] - 1) * 252 / len(returns)
    return float(annual_return / max_dd)


def portfolio_return_series(positions: dict, returns_df: pd.DataFrame) -> pd.Series:
    """
    Compute daily portfolio returns from position weights.

    Args:
        positions: {ticker: weight, ...} where weights sum to <= 1.0
        returns_df: DataFrame with tickers as columns, dates as index

    Returns:
        Daily portfolio return series
    """
    # Align positions to returns_df columns
    portfolio_returns = pd.Series(0.0, index=returns_df.index)

    for ticker, weight in positions.items():
        if ticker in returns_df.columns:
            portfolio_returns += weight * returns_df[ticker]

    return portfolio_returns


def compute_all_metrics(returns: pd.Series, equity_curve: pd.Series = None, risk_free: float = 0.065) -> dict:
    """
    Compute all risk metrics in one call.

    Args:
        returns: Daily returns
        equity_curve: Cumulative equity curve (optional, will be computed if not provided)
        risk_free: Annual risk-free rate

    Returns:
        Dict with all metrics
    """
    if equity_curve is None:
        equity_curve = (1 + returns).cumprod()

    sharpe = sharpe_ratio(returns, risk_free)
    sortino = sortino_ratio(returns, risk_free)
    var_95 = historical_var(returns, 0.95)
    var_99 = historical_var(returns, 0.99)
    cvar_95 = cvar(returns, 0.95)
    cvar_99 = cvar(returns, 0.99)
    dd_dict = max_drawdown(equity_curve)
    calmar = calmar_ratio(returns)

    # Annualised return and volatility
    annual_return = (equity_curve.iloc[-1] - 1) * 252 / len(returns)
    annual_vol = returns.std() * np.sqrt(252)

    return {
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_vol),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "var_95": var_95,
        "var_99": var_99,
        "cvar_95": cvar_95,
        "cvar_99": cvar_99,
        "max_drawdown": dd_dict["max_dd"],
        "peak_date": str(dd_dict["peak_date"]),
        "trough_date": str(dd_dict["trough_date"]),
        "recovery_date": str(dd_dict["recovery_date"]) if dd_dict["recovery_date"] else None,
        "n_days": len(returns),
        "win_rate": float((returns > 0).sum() / len(returns)),
        "avg_win": float(returns[returns > 0].mean()) if (returns > 0).any() else 0.0,
        "avg_loss": float(returns[returns < 0].mean()) if (returns < 0).any() else 0.0,
    }


if __name__ == "__main__":
    # Quick test
    import pandas as pd

    print("Testing portfolio_risk.py functions...")

    # Generate sample returns
    np.random.seed(42)
    test_returns = pd.Series(np.random.normal(0.0005, 0.01, 252))
    test_equity = (1 + test_returns).cumprod()

    print(f"\nSample metrics (252 days of returns):")
    print(f"  VaR 95%: {historical_var(test_returns, 0.95):.4f}")
    print(f"  CVaR 95%: {cvar(test_returns, 0.95):.4f}")
    print(f"  Sharpe: {sharpe_ratio(test_returns):.4f}")
    print(f"  Sortino: {sortino_ratio(test_returns):.4f}")
    print(f"  Max Drawdown: {max_drawdown(test_equity)['max_dd']:.4f}")

    all_metrics = compute_all_metrics(test_returns, test_equity)
    print(f"\nAll metrics:")
    for key, val in all_metrics.items():
        if not isinstance(val, str) or val not in ["None", "None"]:
            print(f"  {key}: {val}")

    print("\n✅ portfolio_risk.py OK")
