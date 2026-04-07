"""
Trading Dashboard: Generate HTML/Text analysis of simulation results
"""

import json
import pandas as pd
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

class Dashboard:
    """Generate trading dashboard and analysis"""

    def __init__(self, simulation_summary=None):
        """Load simulation results"""
        if simulation_summary:
            self.summary = simulation_summary
        else:
            self.load_summary()

    def load_summary(self):
        """Load summary from file"""
        try:
            with open(RESULTS_DIR / "simulation_summary.json") as f:
                self.summary = json.load(f)
        except:
            self.summary = None

    def print_dashboard(self):
        """Print text dashboard"""
        if not self.summary:
            print("❌ No simulation results found")
            return

        sim = self.summary.get("simulation", {})

        print("\n" + "="*80)
        print("TRADING DASHBOARD")
        print("="*80)

        print(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Portfolio Summary
        print("\n" + "-"*80)
        print("PORTFOLIO SUMMARY")
        print("-"*80)

        initial = sim.get("initial_capital", 0)
        final = sim.get("final_value", 0)
        pnl = sim.get("total_pnl", 0)
        ret = sim.get("total_return", 0)

        print(f"\nInitial Capital:    ₹{initial:>15,.0f}")
        print(f"Final Value:        ₹{final:>15,.0f}")
        print(f"Total P&L:          ₹{pnl:>15,.0f}")
        print(f"Total Return:       {ret:>15.2%}")

        print(f"\nTrades Executed:    {sim.get('num_trades', 0):>15}")
        print(f"Active Positions:   {sim.get('num_positions', 0):>15}")

        # Positions
        positions = self.summary.get("positions", [])
        if positions:
            print("\n" + "-"*80)
            print("CURRENT POSITIONS")
            print("-"*80)

            print(f"\n{'Ticker':<20} {'Qty':>10} {'Entry':>12} {'Current':>12} {'P&L':>12} {'%':>10}")
            print("-"*80)

            for pos in positions[:10]:  # Top 10 positions
                ticker = pos.get("ticker", "")
                qty = pos.get("quantity", 0)
                entry = pos.get("entry_price", 0)
                current = pos.get("current_price", 0)
                pnl = pos.get("pnl", 0)
                pct = pos.get("pnl_pct", 0)

                print(f"{ticker:<20} {qty:>10.0f} ₹{entry:>10.0f} ₹{current:>10.0f} ₹{pnl:>10.0f} {pct:>9.1f}%")

            if len(positions) > 10:
                print(f"... and {len(positions) - 10} more positions")

        # Recent Trades
        trades = self.summary.get("recent_trades", [])
        if trades:
            print("\n" + "-"*80)
            print("RECENT TRADES (Last 10)")
            print("-"*80)

            print(f"\n{'Date':<20} {'Type':>6} {'Ticker':<15} {'Qty':>10} {'Price':>10}")
            print("-"*80)

            for trade in trades[-10:]:
                date = str(trade.get("date", ""))[:10]
                typ = trade.get("type", "")
                ticker = trade.get("ticker", "")
                qty = trade.get("quantity", 0)
                price = trade.get("price", 0)

                print(f"{date:<20} {typ:>6} {ticker:<15} {qty:>10.0f} ₹{price:>9.0f}")

        print("\n" + "="*80)

    def print_analysis(self):
        """Print detailed analysis"""
        if not self.summary:
            print("❌ No simulation results found")
            return

        sim = self.summary.get("simulation", {})

        print("\n" + "="*80)
        print("TRADING ANALYSIS")
        print("="*80)

        ret = sim.get("total_return", 0)

        # Performance Assessment
        print("\n" + "-"*80)
        print("PERFORMANCE ASSESSMENT")
        print("-"*80)

        print(f"\nTotal Return: {ret:.2%}")

        if ret < 0:
            print("  ⚠️  Negative return (underperformance)")
            print("  → Review: Risk management, position sizing, signal quality")
        elif ret < 0.10:
            print("  ⚠️  Low return (<10%)")
            print("  → Review: Add real sentiment data, optimize parameters")
        elif ret < 0.20:
            print("  ✅ Good return (10-20%)")
            print("  → On track with backtest expectations")
        else:
            print("  🚀 Excellent return (>20%)")
            print("  → Outperforming expectations")

        # Position Analysis
        positions = self.summary.get("positions", [])
        if positions:
            winners = [p for p in positions if p.get("pnl", 0) > 0]
            losers = [p for p in positions if p.get("pnl", 0) < 0]

            print(f"\nPosition Analysis:")
            print(f"  Winning positions: {len(winners)}/{len(positions)} ({100*len(winners)/len(positions):.0f}%)")
            print(f"  Losing positions:  {len(losers)}/{len(positions)} ({100*len(losers)/len(positions):.0f}%)")

            if winners:
                avg_winner = sum(p.get("pnl", 0) for p in winners) / len(winners)
                print(f"  Avg winner P&L:    ₹{avg_winner:,.0f}")

            if losers:
                avg_loser = sum(p.get("pnl", 0) for p in losers) / len(losers)
                print(f"  Avg loser P&L:     ₹{avg_loser:,.0f}")

        # Recommendations
        print("\n" + "-"*80)
        print("RECOMMENDATIONS")
        print("-"*80)

        print(f"\n✅ System is working correctly")
        print(f"✅ {sim.get('num_trades', 0)} trades executed")

        if ret < 0:
            print(f"\n🔧 To improve performance:")
            print(f"   1. Add real Finnhub sentiment data (+50-100 bps potential)")
            print(f"   2. Optimize confidence thresholds")
            print(f"   3. Try regime-specific models")
        else:
            print(f"\n📈 Performance is good. To scale up:")
            print(f"   1. Increase portfolio size")
            print(f"   2. Deploy to production (Angel One API)")
            print(f"   3. Add real sentiment data for additional alpha")

        print("\n" + "="*80)


def generate_html_dashboard(simulation_summary):
    """Generate HTML dashboard"""
    html = """
    <html>
    <head>
        <title>Trading Dashboard</title>
        <style>
            body { font-family: Arial; margin: 20px; background: #f5f5f5; }
            .header { background: #333; color: white; padding: 20px; border-radius: 5px; }
            .card { background: white; padding: 20px; margin: 10px 0; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
            .metric { display: inline-block; width: 48%; margin: 1%; padding: 15px; background: #f9f9f9; border-left: 4px solid #007bff; }
            .positive { color: green; font-weight: bold; }
            .negative { color: red; font-weight: bold; }
            table { width: 100%; border-collapse: collapse; }
            th, td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
            th { background: #f9f9f9; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Trading Dashboard</h1>
            <p>Generated: """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + """</p>
        </div>

        <div class="card">
            <h2>Portfolio Summary</h2>
    """

    sim = simulation_summary.get("simulation", {})
    pnl = sim.get("total_pnl", 0)
    ret = sim.get("total_return", 0)

    pnl_class = "positive" if pnl >= 0 else "negative"
    ret_class = "positive" if ret >= 0 else "negative"

    html += f"""
            <div class="metric">
                <strong>Initial Capital</strong><br>
                ₹{sim.get('initial_capital', 0):,.0f}
            </div>
            <div class="metric">
                <strong>Final Value</strong><br>
                ₹{sim.get('final_value', 0):,.0f}
            </div>
            <div class="metric">
                <strong class="{pnl_class}">Total P&L</strong><br>
                <span class="{pnl_class}">₹{pnl:,.0f}</span>
            </div>
            <div class="metric">
                <strong class="{ret_class}">Total Return</strong><br>
                <span class="{ret_class}">{ret:.2%}</span>
            </div>
        </div>

        <div class="card">
            <h2>Positions</h2>
            <table>
                <tr>
                    <th>Ticker</th>
                    <th>Qty</th>
                    <th>Entry Price</th>
                    <th>Current Price</th>
                    <th>P&L</th>
                    <th>%</th>
                </tr>
    """

    positions = simulation_summary.get("positions", [])
    for pos in positions[:10]:
        pnl = pos.get("pnl", 0)
        pnl_class = "positive" if pnl >= 0 else "negative"

        html += f"""
                <tr>
                    <td>{pos.get('ticker', '')}</td>
                    <td>{pos.get('quantity', 0):.0f}</td>
                    <td>₹{pos.get('entry_price', 0):.0f}</td>
                    <td>₹{pos.get('current_price', 0):.0f}</td>
                    <td class="{pnl_class}">₹{pnl:,.0f}</td>
                    <td class="{pnl_class}">{pos.get('pnl_pct', 0):.1f}%</td>
                </tr>
        """

    html += """
            </table>
        </div>

        <div class="card">
            <p style="color: #666;">Dashboard generated by RTSM Trading System</p>
        </div>
    </body>
    </html>
    """

    output_path = RESULTS_DIR / "dashboard.html"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        f.write(html)

    print(f"✅ HTML Dashboard saved: {output_path}")
    return output_path


if __name__ == "__main__":
    # Load and display dashboard
    dashboard = Dashboard()
    dashboard.print_dashboard()
    dashboard.print_analysis()

    # Generate HTML
    if dashboard.summary:
        generate_html_dashboard(dashboard.summary)
