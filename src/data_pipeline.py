"""
Phase 1: Data Pipeline
Fetches Nifty 50 OHLCV data, computes features, saves to parquet.

Outputs:
  data/raw/<TICKER>.parquet     — per-stock OHLCV + features
  data/processed/returns_matrix.parquet — (n_days × 50) aligned returns for iTransformer
  data/processed/nifty_index.parquet    — ^NSEI daily data for HMM
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

_constituents = pd.read_csv("nifty500_constituents.csv")                                      
NIFTY_500 = [s + ".NS" for s in _constituents["Symbol"].tolist()]  

# ── Directories ────────────────────────────────────────────────────────────────
RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


MARKET_INDEX  = "^NSEI"
START_DATE    = "2010-01-01"
END_DATE      = "2024-12-31"


# ── Feature Engineering ────────────────────────────────────────────────────────

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename("rsi")


def compute_bollinger(close: pd.Series, period: int = 20, std: float = 2.0):
    sma   = close.rolling(period).mean()
    sigma = close.rolling(period).std()
    upper = sma + std * sigma
    lower = sma - std * sigma
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    bb_width = (upper - lower) / sma.replace(0, np.nan)
    return (
        upper.rename("bb_upper"),
        lower.rename("bb_lower"),
        pct_b.rename("bb_pct_b"),
        bb_width.rename("bb_width"),
    )


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast   = close.ewm(span=fast, adjust=False).mean()
    ema_slow   = close.ewm(span=slow, adjust=False).mean()
    macd_line  = (ema_fast - ema_slow).rename("macd")
    signal_line = macd_line.ewm(span=signal, adjust=False).mean().rename("macd_signal")
    histogram  = (macd_line - signal_line).rename("macd_hist")
    return macd_line, signal_line, histogram


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close  = df["Close"]
    volume = df["Volume"]

    # Returns
    df["ret_1d"]  = close.pct_change(1)
    df["ret_5d"]  = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)

    # Forward return — this is what the iTransformer predicts
    df["fwd_ret_1d"] = close.pct_change(1).shift(-1)

    # RSI
    df["rsi"] = compute_rsi(close)

    # Bollinger Bands
    bb_upper, bb_lower, bb_pct_b, bb_width = compute_bollinger(close)
    df["bb_upper"]  = bb_upper
    df["bb_lower"]  = bb_lower
    df["bb_pct_b"]  = bb_pct_b
    df["bb_width"]  = bb_width

    # MACD
    macd, macd_sig, macd_hist = compute_macd(close)
    df["macd"]        = macd
    df["macd_signal"] = macd_sig
    df["macd_hist"]   = macd_hist

    # Volume ratio (vs 20-day average)
    df["vol_ratio"] = volume / volume.rolling(20).mean()

    # ATR proxy — daily range / close
    df["atr_pct"] = (df["High"] - df["Low"]) / close

    return df


# ── Per-stock pipeline ─────────────────────────────────────────────────────────

def fetch_and_process(ticker: str) -> pd.DataFrame | None:
    try:
        raw = yf.download(ticker, start=START_DATE, end=END_DATE,
                          auto_adjust=True, progress=False)
        if raw.empty or len(raw) < 100:
            print(f"  [SKIP] {ticker} — insufficient data ({len(raw)} rows)")
            return None

        # yfinance sometimes returns MultiIndex columns — flatten
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        raw.index = pd.to_datetime(raw.index)
        raw.sort_index(inplace=True)

        df = add_features(raw)

        # Drop rows where features are not yet available (warmup period)
        df.dropna(subset=["rsi", "macd", "vol_ratio"], inplace=True)

        out_path = RAW_DIR / f"{ticker.replace('&', '_')}.parquet"
        df.to_parquet(out_path)
        print(f"  [OK]   {ticker} — {len(df)} rows → {out_path.name}")
        return df

    except Exception as e:
        print(f"  [ERR]  {ticker} — {e}")
        return None


# ── Combined returns matrix ────────────────────────────────────────────────────

def build_returns_matrix(stock_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Aligns stocks on the same date index.
    Filters out recently listed stocks (< 3000 rows) to maximise history.
    Returns a (n_days × n_stocks) DataFrame of daily returns.
    Used as the primary input to iTransformer.
    """
    MIN_ROWS = 3000  # ~12 years — filters out recently listed stocks
    returns = {}
    for ticker, df in stock_data.items():
        if len(df) >= MIN_ROWS:
            returns[ticker] = df["ret_1d"]

    print(f"  Stocks passing min_rows filter: {len(returns)} / {len(stock_data)}")

    matrix = pd.DataFrame(returns)
    matrix.dropna(axis=0, how="any", inplace=True)
    matrix.sort_index(inplace=True)

    out_path = PROCESSED_DIR / "returns_matrix.parquet"
    matrix.to_parquet(out_path)
    print(f"\n[MATRIX] Returns matrix: {matrix.shape} → {out_path}")
    return matrix


# ── Nifty index for HMM ────────────────────────────────────────────────────────

def fetch_nifty_index() -> pd.DataFrame:
    print(f"\nFetching market index {MARKET_INDEX} ...")
    raw = yf.download(MARKET_INDEX, start=START_DATE, end=END_DATE,
                      auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    raw.index = pd.to_datetime(raw.index)
    raw.sort_index(inplace=True)

    raw["ret_1d"]    = raw["Close"].pct_change(1)
    raw["ret_5d"]    = raw["Close"].pct_change(5)
    raw["log_ret"]   = np.log(raw["Close"] / raw["Close"].shift(1))
    raw["volatility"] = raw["log_ret"].rolling(20).std() * np.sqrt(252)
    raw["rsi"]       = compute_rsi(raw["Close"])
    raw.dropna(inplace=True)

    out_path = PROCESSED_DIR / "nifty_index.parquet"
    raw.to_parquet(out_path)
    print(f"[INDEX]  Nifty index: {len(raw)} rows → {out_path.name}")
    return raw


# ── Main ───────────────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("Phase 1: Data Pipeline — Nifty 50")
    print(f"Universe : {len(NIFTY_500)} stocks")
    print(f"Period   : {START_DATE} → {END_DATE}")
    print("=" * 60)

    stock_data: dict[str, pd.DataFrame] = {}

    for ticker in NIFTY_500:
        df = fetch_and_process(ticker)
        if df is not None:
            stock_data[ticker] = df

    print(f"\nSuccessfully processed: {len(stock_data)} / {len(NIFTY_500)} stocks")

    if len(stock_data) >= 10:
        build_returns_matrix(stock_data)
    else:
        print("[WARN] Too few stocks fetched — skipping returns matrix")

    fetch_nifty_index()

    print("\nPipeline complete.")
    print(f"  Raw parquets  : {RAW_DIR}")
    print(f"  Processed     : {PROCESSED_DIR}")


if __name__ == "__main__":
    run()
