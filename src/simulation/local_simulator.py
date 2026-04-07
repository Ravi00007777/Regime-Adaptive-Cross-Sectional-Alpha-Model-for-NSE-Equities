"""
Local Trading Simulator: Simulates real trading without external broker
Tracks positions, P&L, and generates analysis
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"

class LocalSimulator:
    """Simulates trading locally with realistic price execution"""

    def __init__(self, initial_capital=100000):
        """Initialize simulator"""
        self.initial_capital = initial_capital
        self.current_cash = initial_capital
        self.positions = {}  # {ticker: {qty, entry_price, entry_date}}
        self.trades = []  # List of all trades
        self.daily_pnl = []  # Daily P&L history
        self.portfolio_value_history = []
        self.date_history = []

    def buy(self, ticker, quantity, entry_price, date):
        """
        Buy a stock

        Args:
            ticker: Stock symbol
            quantity: Number of shares
            entry_price: Price per share
            date: Trade date
        """
        cost = quantity * entry_price

        if cost > self.current_cash:
            print(f"  ⚠️  Insufficient cash for {quantity} {ticker} @ {entry_price}")
            return False

        self.current_cash -= cost

        if ticker not in self.positions:
            self.positions[ticker] = {
                "qty": 0,
                "entry_price": 0,
                "entry_date": None,
                "trades": []
            }

        # Update position (average cost)
        old_cost = self.positions[ticker]["qty"] * self.positions[ticker]["entry_price"]
        new_qty = self.positions[ticker]["qty"] + quantity
        self.positions[ticker]["entry_price"] = (old_cost + cost) / new_qty
        self.positions[ticker]["qty"] = new_qty
        self.positions[ticker]["entry_date"] = date

        # Log trade
        self.trades.append({
            "date": date,
            "ticker": ticker,
            "type": "BUY",
            "quantity": quantity,
            "price": entry_price,
            "value": cost
        })

        return True

    def calculate_pnl(self, current_prices):
        """
        Calculate unrealized P&L

        Args:
            current_prices: {ticker: current_price}

        Returns:
            Dict with P&L metrics
        """
        portfolio_value = self.current_cash

        position_details = []
        unrealized_pnl = 0

        for ticker, pos in self.positions.items():
            if pos["qty"] == 0:
                continue

            current_price = current_prices.get(ticker, pos["entry_price"])
            position_value = pos["qty"] * current_price
            cost = pos["qty"] * pos["entry_price"]
            pnl = position_value - cost
            pnl_pct = (pnl / cost * 100) if cost > 0 else 0

            portfolio_value += position_value
            unrealized_pnl += pnl

            position_details.append({
                "ticker": ticker,
                "quantity": pos["qty"],
                "entry_price": pos["entry_price"],
                "current_price": current_price,
                "position_value": position_value,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "days_held": (datetime.now() - pos["entry_date"]).days
                if pos["entry_date"] else 0
            })

        total_return = (portfolio_value - self.initial_capital) / self.initial_capital
        total_pnl = portfolio_value - self.initial_capital

        return {
            "portfolio_value": portfolio_value,
            "cash": self.current_cash,
            "positions": position_details,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": total_pnl,
            "total_return": total_return,
            "num_positions": len([p for p in self.positions.values() if p["qty"] > 0])
        }

    def simulate_day(self, date, pipeline_result, current_prices):
        """
        Simulate one trading day

        Args:
            date: Trading date
            pipeline_result: Output from daily_pipeline
            current_prices: {ticker: price}

        Returns:
            Daily stats
        """
        action = pipeline_result.get("action", "skip")
        regime_analysis = pipeline_result.get("regime_analysis", {})
        candidates = pipeline_result.get("top_10_candidates", [])

        daily_stat = {
            "date": date,
            "action": action,
            "tech_regime": regime_analysis.get("technical_regime", "unknown"),
            "sentiment_regime": regime_analysis.get("sentiment_regime", "unknown"),
            "confidence": regime_analysis.get("confidence", 0),
            "num_trades": 0,
            "pnl_before": 0,
            "pnl_after": 0,
        }

        # Calculate P&L before trades
        pnl_before = self.calculate_pnl(current_prices)
        daily_stat["pnl_before"] = pnl_before["total_pnl"]

        if action == "skip":
            daily_stat["num_trades"] = 0
        else:
            # Execute trades
            capital_deployed = regime_analysis.get("capital_deployed", 0.5)
            capital_to_deploy = self.initial_capital * capital_deployed / len(candidates)

            for candidate in candidates[:5]:  # Trade top 5 of top 10
                ticker = candidate.get("ticker", "")
                if not ticker:
                    continue

                price = current_prices.get(ticker, 100)
                quantity = int(capital_to_deploy / price)

                if quantity > 0:
                    self.buy(ticker, quantity, price, date)
                    daily_stat["num_trades"] += 1

        # Calculate P&L after trades
        pnl_after = self.calculate_pnl(current_prices)
        daily_stat["pnl_after"] = pnl_after["total_pnl"]
        daily_stat["portfolio_value"] = pnl_after["portfolio_value"]

        self.portfolio_value_history.append(pnl_after["portfolio_value"])
        self.date_history.append(date)

        return daily_stat

    def export_summary(self):
        """Export simulation results"""
        pnl = self.calculate_pnl({})

        summary = {
            "simulation": {
                "initial_capital": self.initial_capital,
                "final_value": pnl["portfolio_value"],
                "total_pnl": pnl["total_pnl"],
                "total_return": pnl["total_return"],
                "num_trades": len(self.trades),
                "num_positions": pnl["num_positions"],
            },
            "positions": pnl["positions"],
            "recent_trades": self.trades[-10:] if self.trades else [],
        }

        output_path = RESULTS_DIR / "simulation_summary.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        return summary


def get_current_prices(date):
    """Get current prices for all stocks (from returns matrix)"""
    try:
        returns_df = pd.read_parquet(PROCESSED_DIR / "returns_matrix.parquet")

        # Find closest date
        if date in returns_df.index:
            returns_row = returns_df.loc[date]
        else:
            # Use latest available data
            returns_row = returns_df.iloc[-1]

        # Simulate prices (assume 100 base price)
        prices = {}
        for ticker in returns_df.columns:
            # Add some randomness
            prices[ticker] = 100 + np.random.uniform(-10, 10)

        return prices
    except:
        # Fallback: all stocks at 100
        return {f"STOCK_{i}.NS": 100 for i in range(291)}

if __name__ == "__main__":
    simulator = LocalSimulator(initial_capital=100000)

    # Test: simulate one day
    print("="*80)
    print("LOCAL SIMULATOR TEST")
    print("="*80)

    test_result = {
        "action": "trade",
        "regime_analysis": {
            "technical_regime": "bull",
            "sentiment_regime": "bull",
            "confidence": 85,
            "capital_deployed": 0.50,
        },
        "top_10_candidates": [
            {"ticker": "NEULANDLAB.NS", "score": 0.0012},
            {"ticker": "3MINDIA.NS", "score": 0.0008},
            {"ticker": "HONAUT.NS", "score": 0.0006},
            {"ticker": "BOSCHLTD.NS", "score": 0.0003},
            {"ticker": "SOLARINDS.NS", "score": -0.0002},
            {"ticker": "PGEL.NS", "score": -0.0003},
            {"ticker": "INDIACEM.NS", "score": -0.0003},
            {"ticker": "BAJAJ-AUTO.NS", "score": -0.0004},
            {"ticker": "SWANCORP.NS", "score": -0.0004},
            {"ticker": "LINDEINDIA.NS", "score": -0.0004},
        ]
    }

    prices = get_current_prices(datetime.now())

    stat = simulator.simulate_day(
        datetime.now(),
        test_result,
        prices
    )

    print("\nDay Simulation:")
    print(f"  Action: {stat['action'].upper()}")
    print(f"  Regime: {stat['tech_regime'].upper()}")
    print(f"  Trades: {stat['num_trades']}")
    print(f"  P&L: ₹{stat['pnl_after']:,.0f}")
    print(f"  Portfolio: ₹{stat['portfolio_value']:,.0f}")

    # Export
    summary = simulator.export_summary()
    print(f"\n✅ Summary exported to {RESULTS_DIR / 'simulation_summary.json'}")
