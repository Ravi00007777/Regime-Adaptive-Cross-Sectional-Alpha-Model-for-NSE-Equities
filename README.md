# Regime-Adaptive Cross-Sectional Alpha Model for NSE Equities

A systematic equity alpha generation system for NSE 500 stocks.
Combines regime detection (HMM), cross-sectional return forecasting (LightGBM), and risk-managed execution (CVaR-adjusted Kelly).

---

## Project Structure

```
.
├── src/
│   ├── data_pipeline.py        # Phase 1: Fetch NSE 500 data, compute features, save parquets
│   ├── models/
│   │   ├── arima_baseline.py   # ARIMA / SARIMA baseline models (TODO)
│   │   ├── var_model.py        # VAR — Granger causality, IRF, FEVD (TODO)
│   │   └── lgbm_alpha.py       # LightGBM cross-sectional alpha model (TODO)
│   └── risk/
│       ├── hmm_regime.py       # HMM regime detection on Nifty index (TODO)
│       ├── cvar_sizing.py      # CVaR-adjusted position sizing (TODO)
│       └── metrics.py          # Sharpe, MDD, Calmar, Sortino, CVaR (TODO)
│
├── data/
│   ├── raw/                    # Per-stock parquets — NOT in git (224MB)
│   │                           # Regenerate: python3 src/data_pipeline.py
│   └── processed/
│       ├── returns_matrix.parquet   # (2371 × 295) aligned daily returns → model input
│       └── nifty_index.parquet      # Nifty 500 index daily data → HMM input
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis (TODO)
│   ├── 02_stationarity.ipynb    # ADF tests, ACF/PACF plots (TODO)
│   ├── 03_arima_sarima.ipynb    # Baseline model analysis (TODO)
│   ├── 04_var.ipynb             # VAR / Granger causality (TODO)
│   ├── 05_hmm_regimes.ipynb     # Regime detection + visualization (TODO)
│   ├── 06_lgbm_alpha.ipynb      # Cross-sectional model + IC analysis (TODO)
│   └── 07_backtest.ipynb        # Walk-forward backtest + risk metrics (TODO)
│
├── nifty500_constituents.csv    # NSE 500 stock symbols (fetched from NSE)
├── PROJECT_KNOWLEDGE_BASE.txt   # In-depth math and theory for every component
├── system_readme.md             # Original project architecture overview
├── requirements.txt
└── README.md
```

---

## Work Split

| Module | Owner | Status |
|--------|-------|--------|
| Data pipeline (`src/data_pipeline.py`) | Shubham | Done |
| ARIMA / SARIMA baseline | Shubham | TODO |
| VAR model | Shubham | TODO |
| LightGBM cross-sectional model | Shubham | TODO |
| Walk-forward validation + IC | Shubham | TODO |
| HMM regime detection | Friend | TODO |
| CVaR position sizing | Friend | TODO |
| Risk metrics module | Friend | TODO |
| Backtest integration | Both | TODO |
| Streamlit dashboard | Both | TODO |

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/shubham21-ai/Regime-Adaptive-Cross-Sectional-Alpha-Model-for-NSE-Equities.git
cd Regime-Adaptive-Cross-Sectional-Alpha-Model-for-NSE-Equities

# 2. Install dependencies
pip install -r requirements.txt

# 3. Regenerate raw data (takes ~15 minutes)
python3 src/data_pipeline.py

# Outputs:
#   data/raw/<TICKER>.parquet       — 448 individual stock files
#   data/processed/returns_matrix.parquet  — (2371, 295) aligned returns
#   data/processed/nifty_index.parquet     — Nifty index for HMM
```

---

## Pipeline Overview

```
NSE 500 (295 stocks with 10+ years history)
        ↓
data_pipeline.py — OHLCV → RSI, BB, MACD, Volume, Returns
        ↓
┌─────────────────────┐    ┌──────────────────────────┐
│   MODELS (Shubham)  │    │   RISK MODULE (Friend)   │
│                     │    │                          │
│  ARIMA/SARIMA/VAR   │    │  HMM → Market Regime     │
│  (baselines)        │    │  CVaR Position Sizing    │
│                     │    │  Circuit Breakers        │
│  LightGBM           │    │  Risk Metrics            │
│  → ranked signals   │───▶│  → final position sizes  │
└─────────────────────┘    └──────────────────────────┘
                                      ↓
                            Backtest + Paper Trading
                            Sharpe | MDD | CVaR | IC
```

---

## Key Concepts

See `PROJECT_KNOWLEDGE_1BASE.txt` for in-depth mathematical derivations of:
- RSI, Bollinger Bands, MACD
- ARIMA / SARIMA / VAR
- Hidden Markov Models (Viterbi, Baum-Welch)
- LightGBM gradient boosting
- Information Coefficient (IC, ICIR)
- Walk-forward validation with purging/embargo
- Kelly Criterion + CVaR sizing
- Sharpe, MDD, Calmar, Sortino, CVaR

---

## Evaluation Metrics

| Metric | Target |
|--------|--------|
| IC (Information Coefficient) | > 0.04 |
| ICIR | > 0.5 |
| Sharpe Ratio | > 1.0 |
| Max Drawdown | < 20% |
| 95% CVaR | < 2.5% daily |
| Calmar Ratio | > 1.0 |
