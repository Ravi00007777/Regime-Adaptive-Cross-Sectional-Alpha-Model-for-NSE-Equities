"""
Angel One Paper Trading Connector
Executes trades on Angel One demo/paper trading account
"""

import json
import requests
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

class AngelOneConnector:
    """Interface to Angel One paper trading API"""

    def __init__(self, auth_token=None, client_code=None):
        """
        Initialize Angel One connector

        Args:
            auth_token: Angel One API auth token
            client_code: Your Angel One client code
        """
        self.auth_token = auth_token
        self.client_code = client_code
        self.base_url = "https://api-demo.angelbroking.com"  # Demo/Paper trading URL
        self.positions = {}
        self.trades = []

    def authenticate(self, user_id, password, api_key):
        """
        Get authentication token from Angel One

        Args:
            user_id: Angel One user ID
            password: Angel One password
            api_key: Angel One API key (from dashboard)

        Returns:
            auth_token if successful
        """
        try:
            url = f"{self.base_url}/rest/secure/angelbroking/user/v1/logincheck/"

            payload = {
                "mode": "LTP",
                "exchangeTokens": {
                    "NSE": ["99926000"],  # Nifty 50 token for testing
                },
                "uid": user_id,
                "password": password,
                "apikey": api_key,
            }

            response = requests.post(url, json=payload, timeout=10)
            data = response.json()

            if data.get("status") == 1:
                self.auth_token = data.get("data", {}).get("jwtToken")
                self.client_code = data.get("data", {}).get("clientcode")
                print(f"✅ Authentication successful")
                print(f"   Client Code: {self.client_code}")
                return self.auth_token
            else:
                print(f"❌ Authentication failed: {data.get('message')}")
                return None

        except Exception as e:
            print(f"❌ Error authenticating: {e}")
            return None

    def place_order(self, ticker, quantity, order_type="BUY", price=0):
        """
        Place an order on Angel One paper trading

        Args:
            ticker: Stock symbol (e.g., "NEULANDLAB-EQ")
            quantity: Number of shares
            order_type: "BUY" or "SELL"
            price: Limit price (0 = market order)

        Returns:
            Order ID if successful
        """
        if not self.auth_token:
            print("❌ Not authenticated. Call authenticate() first")
            return None

        try:
            url = f"{self.base_url}/rest/secure/angelbroking/order/v1/placetrade/"

            headers = {
                "Authorization": f"Bearer {self.auth_token}",
                "Content-Type": "application/json",
            }

            payload = {
                "mode": "FULL",
                "exchangeTokens": {"NSE": [self._get_token(ticker)]},
                "clientcode": self.client_code,
                "ordertype": order_type,
                "tradingsymbol": ticker,
                "symboltoken": self._get_token(ticker),
                "exchange": "NSE",
                "ordersize": str(quantity),
                "orderprice": str(price),
                "producttype": "MIS",  # Intraday
                "pricetype": "MARKET" if price == 0 else "LIMIT",
            }

            response = requests.post(url, json=payload, headers=headers, timeout=10)
            data = response.json()

            if data.get("status") == 1:
                order_id = data.get("data", {}).get("orderid")
                print(f"✅ Order placed: {order_type} {quantity} {ticker}")
                print(f"   Order ID: {order_id}")

                # Track order locally
                self.trades.append({
                    "timestamp": datetime.now().isoformat(),
                    "order_id": order_id,
                    "ticker": ticker,
                    "quantity": quantity,
                    "type": order_type,
                    "status": "PENDING",
                })

                return order_id
            else:
                print(f"❌ Order failed: {data.get('message')}")
                return None

        except Exception as e:
            print(f"❌ Error placing order: {e}")
            return None

    def get_positions(self):
        """Get current positions from Angel One"""
        if not self.auth_token:
            print("❌ Not authenticated")
            return {}

        try:
            url = f"{self.base_url}/rest/secure/angelbroking/portfolio/v1/getposition/"

            headers = {"Authorization": f"Bearer {self.auth_token}"}
            params = {"mode": "FULL"}

            response = requests.get(
                url, headers=headers, params=params, timeout=10
            )
            data = response.json()

            if data.get("status") == 1:
                positions = data.get("data", {}).get("net", [])
                print(f"✅ Positions fetched: {len(positions)} positions")
                return positions
            else:
                print(f"⚠️  Could not fetch positions: {data.get('message')}")
                return {}

        except Exception as e:
            print(f"❌ Error fetching positions: {e}")
            return {}

    def get_pnl(self):
        """Get portfolio P&L"""
        try:
            positions = self.get_positions()
            total_pnl = 0
            for pos in positions:
                pnl = float(pos.get("pnl", 0))
                total_pnl += pnl
            return total_pnl
        except:
            return 0.0

    def place_pipeline_orders(self, pipeline_result, portfolio_value=100000):
        """
        Execute all orders from daily pipeline

        Args:
            pipeline_result: Output from daily_pipeline.py
            portfolio_value: Total portfolio value (for position sizing)

        Returns:
            List of order IDs
        """
        order_ids = []

        # Extract candidates
        candidates = pipeline_result.get("top_10_candidates", [])
        if not candidates:
            print("⚠️  No candidates to trade")
            return []

        # Get confidence-based capital
        regime_analysis = pipeline_result.get("regime_analysis", {})
        capital_deployed = regime_analysis.get("capital_deployed", 0.5)

        print(f"\n{'='*80}")
        print(f"Executing Pipeline Orders (Capital: {capital_deployed:.0%})")
        print(f"{'='*80}")

        # Position size: equal-weight across top 10
        per_stock_value = (portfolio_value * capital_deployed) / len(candidates)

        for i, candidate in enumerate(candidates[:10], 1):
            ticker = candidate.get("ticker", "")
            score = candidate.get("score", 0)

            if not ticker:
                continue

            # Get current price (would fetch from market data in production)
            current_price = 100  # Placeholder

            quantity = int(per_stock_value / current_price)

            if quantity > 0:
                print(f"\n[{i}/10] {ticker}")
                print(f"  Score: {score:.4f}")
                print(f"  Quantity: {quantity}")

                order_id = self.place_order(ticker, quantity, "BUY")
                if order_id:
                    order_ids.append(order_id)

        print(f"\n{'='*80}")
        print(f"Orders placed: {len(order_ids)}/10")
        print(f"{'='*80}\n")

        return order_ids

    def _get_token(self, ticker):
        """Map ticker to Angel One token (simplified)"""
        # This is a simplified mapping. In production, fetch from Angel One
        token_map = {
            "NEULANDLAB.NS": "99926003",
            "3MINDIA.NS": "99926008",
            "HONAUT.NS": "99926010",
            # ... etc
        }
        return token_map.get(ticker, "99926000")

    def export_trades_log(self):
        """Export trade log to JSON"""
        output_path = RESULTS_DIR / "angel_one_trades.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(self.trades, f, indent=2)

        print(f"✅ Trades exported to {output_path}")


# Example usage functions
def setup_angel_one():
    """Setup Angel One connection"""
    print("="*80)
    print("Angel One Paper Trading Setup")
    print("="*80)

    print("\nTo get your credentials:")
    print("1. Go to: https://www.angelbroking.com/")
    print("2. Login to your account")
    print("3. Go to: Settings → API → Generate API Key")
    print("4. Note: User ID, Password, API Key")
    print("\nThen:")
    connector = AngelOneConnector()

    # These would come from environment or user input
    user_id = input("Enter Angel One User ID: ").strip()
    password = input("Enter Angel One Password: ").strip()
    api_key = input("Enter Angel One API Key: ").strip()

    auth_token = connector.authenticate(user_id, password, api_key)

    if auth_token:
        print("\n✅ Ready to trade!")
        return connector
    else:
        print("\n❌ Failed to authenticate")
        return None


if __name__ == "__main__":
    # Test setup
    connector = setup_angel_one()

    if connector:
        # Fetch positions
        print("\nFetching current positions...")
        positions = connector.get_positions()

        # Get P&L
        print("\nFetching P&L...")
        pnl = connector.get_pnl()
        print(f"Total P&L: ₹{pnl:,.2f}")

        # Export trades
        connector.export_trades_log()
