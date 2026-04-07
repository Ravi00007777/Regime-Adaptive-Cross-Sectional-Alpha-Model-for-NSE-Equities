# Project Aegis — NSE Quantitative Alpha System

> **Regime-Adaptive Cross-Sectional Alpha Model for NSE Equities**  
> Time Series & Regression | RTSM Course Project

A production-grade systematic equity alpha generation system for **NSE 500 stocks** built for the RTSM course.  
Combines **HMM Regime Detection**, **iTransformer Deep-Sequence Alpha**, **VAR/ARIMA Statistical Baselines**, and **CVaR-adjusted Kelly position sizing** — all visualized through a real-time Streamlit simulation dashboard.

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/shubham21-ai/Regime-Adaptive-Cross-Sectional-Alpha-Model-for-NSE-Equities.git
cd Regime-Adaptive-Cross-Sectional-Alpha-Model-for-NSE-Equities

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Statistical Simulation Dashboard
streamlit run src/simulation/statistical_simulator.py
```

Open browser at **http://localhost:8501** → adjust the sidebar settings → click **▶ Start Simulation**.

---

## 📊 Live Dashboard Features

- **Walk-Forward Simulation** — ticks every 5 seconds through out-of-sample test data
- **Per-trade Portfolio tracking** — Portfolio Value · Cash in Purse · Amount Invested · P&L  
- **Full Risk Matrix** — VaR 95% · CVaR 95% · Sharpe · Sortino · Calmar · Max Drawdown · Win Rate  
- **Counterfactual equity curve** — shows what returns would be WITHOUT the HMM regime filter  
- **Regime Timeline** — color-coded Bull / Sideways / Bear day sequence  
- **10+ Statistical Plots** — Return distribution + Normal fit · Q-Q Normality test · Drawdown · Rolling Sharpe · Rolling VaR · IC distribution · Granger Causality heatmap  
- **Baseline vs Alpha Comparison** — ARIMA · SARIMA · VAR · LightGBM vs iTransformer IC  

---

## 🏗️ System Architecture

```
NSE 500 (291 stocks · 2010–2024 · 11 features)
        ↓
data/processed/feature_matrix.npy   (2371 × 291 × 11)
data/processed/labels.npy           (2371 × 291)
        ↓
┌──────────────────────────┐    ┌──────────────────────────┐
│  STATISTICAL BASELINES   │    │   ALPHA MODEL (Test Set)  │
│  ARIMA / SARIMA          │    │   iTransformer v2         │
│  VAR + Granger causality │    │   ICIR = 0.228 ✅ (>0.15) │
└──────────────────────────┘    └──────────┬───────────────┘
                                           │
                                ┌──────────▼───────────────┐
                                │  REGIME FILTER (HMM)      │
                                │  Bull → Trade             │
                                │  Sideways → Trade         │
                                │  Bear → SKIP              │
                                └──────────┬───────────────┘
                                           │
                                ┌──────────▼───────────────┐
                                │  RISK & SIZING            │
                                │  Half-Kelly · CVaR        │
                                │  VaR 95/99% · Drawdown   │
                                └──────────┬───────────────┘
                                           │
                                Streamlit Dashboard
                                Sharpe · MDD · IC · ICIR
```

---

## 📁 Project Structure

```
.
├── src/
│   ├── data_pipeline.py               # Fetch NSE 500 OHLCV → features → parquets
│   ├── models/
│   │   ├── arima_baseline.py          # ARIMA / SARIMA baseline
│   │   ├── sarima_var.py              # VAR + Granger causality
│   │   ├── lgbm_alpha.py              # LightGBM cross-sectional alpha
│   │   ├── hmm_regime.py              # 3-state HMM on Nifty
│   │   └── itransformer.py            # iTransformer architecture
│   ├── risk/
│   │   ├── portfolio_risk.py          # VaR, CVaR, Sharpe, Sortino, Calmar, MDD
│   │   ├── kelly.py                   # Half-Kelly position sizing
│   │   ├── backtest.py                # Walk-forward backtest engine
│   │   └── risk_monitor.py            # Runtime circuit breakers
│   ├── pipeline/
│   │   └── daily_pipeline.py          # Daily orchestrator: regime → predict → rank
│   ├── analysis/
│   │   └── alpha_diagnostics.py       # Signal quality diagnostics
│   └── simulation/
│       └── statistical_simulator.py   # ⭐ Streamlit Dashboard (main entry point)
│
├── data/
│   ├── raw/                           # Per-stock parquets (NOT in git — 224MB)
│   │                                  # Regenerate: python3 src/data_pipeline.py
│   └── processed/
│       ├── feature_matrix.npy         # (2371 × 291 × 11) — 11 features per stock
│       ├── labels.npy                 # (2371 × 291) — forward returns (labels)
│       ├── returns_matrix.parquet     # (2371 × 295) — aligned daily returns
│       ├── nifty_index.parquet        # Nifty 500 index for HMM
│       ├── ticker_list.json           # 291 stock symbols
│       └── feature_scaler.json        # Normalization parameters
│
├── results/
│   ├── itransformer_v2.pt             # Trained iTransformer weights (4MB)
│   ├── regime_model.pkl               # Fitted HMM model
│   ├── regime_labels.parquet          # Daily regime labels (2010–2024)
│   ├── baseline_results.json          # ARIMA / SARIMA / VAR IC results
│   ├── lgbm_alpha_metrics.json        # LightGBM IC metrics
│   ├── itransformer_v2_metrics.json   # iTransformer IC / ICIR
│   ├── ic_by_day_v2.csv               # Daily IC for 467-day validation period
│   ├── backtest_results.json          # Full backtest metrics vs Nifty
│   └── equity_curve.csv               # Portfolio vs Nifty equity curve (467 days)
│
├── itransformer_v2.py                 # Kaggle training script
├── nifty500_constituents.csv          # NSE 500 source symbols
├── requirements.txt
└── README.md
```

---

## 📈 Model Performance

| Metric | Portfolio | Nifty 500 |
|--------|-----------|-----------|
| Annual Return | 15.65% | 18.85% |
| Volatility | 10.61% | 12.16% |
| Sharpe Ratio | 0.74 | 0.856 |
| Max Drawdown | 10.82% | 15.80% |
| VaR 95% (daily) | 0.69% | 1.14% |

**Alpha Model (iTransformer v2)**

| Signal Metric | Value | Interpretation |
|--------------|-------|----------------|
| Mean IC | 0.0223 | Positive predictive skill |
| Std IC | 0.0981 | Expected volatility |
| **ICIR** | **0.228** | **Good (>0.15)** |
| Validation Days | 467 | 2023–2024 |

**Baseline Comparison (Mean IC)**

| Model | IC | Notes |
|-------|-----|-------|
| ARIMA(0,0,0) | -0.074 | Daily returns are near-iid noise |
| SARIMA | +0.012 | Slight seasonal structure |
| VAR | +0.027 | Banking sector Granger links |
| LightGBM | +0.006 | Cross-sectional shallow model |
| **iTransformer** | **+0.022** | **Deep cross-stock attention** |

---

## 🧪 Key Statistical Concepts Used

| Concept | Implementation |
|---------|---------------|
| **ARIMA / SARIMA** | Stationarity tests, ADF, ACF/PACF, baseline forecasting |
| **VAR** | Vector Autoregression, Granger causality, lag-order selection |
| **HMM** | Baum-Welch training, Viterbi decoding, 3-state market regimes |
| **Information Coefficient** | Spearman rank correlation between predictions and returns |
| **Value at Risk (VaR)** | Historical 95th/99th percentile daily loss |
| **CVaR / Expected Shortfall** | Tail risk beyond VaR |
| **Kelly Criterion** | Optimal position sizing: f = |IC| / σ²(IC) × ½ |
| **Sharpe / Sortino / Calmar** | Risk-adjusted return metrics |
| **Walk-Forward Validation** | Time-series cross-validation with purging/embargo |

---

## 🔧 Regenerating Data From Scratch

```bash
# 1. Fetch OHLCV + compute features (takes ~15 min, downloads from yfinance)
python3 src/data_pipeline.py

# 2. Build feature matrix for iTransformer
python3 src/data/build_feature_matrix.py

# 3. Train HMM regime model
python3 src/models/hmm_regime.py

# 4. Run baselines
python3 src/models/arima_baseline.py
python3 src/models/sarima_var.py

# 5. Train LightGBM alpha (cross-sectional)
python3 src/models/lgbm_alpha.py

# 6. Run backtest
python3 src/risk/backtest.py

# 7. Launch dashboard
streamlit run src/simulation/statistical_simulator.py
```

---

## 📦 Dependencies

```bash
pip install -r requirements.txt
```

Key libraries: `torch`, `streamlit`, `lightgbm`, `hmmlearn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `yfinance`, `pyarrow`

---

*Project Aegis · RTSM Course · NSE Equities · 2024–2026*
