# Project Aegis System Readme

Comprehensive technical documentation for the RTSM pipeline: data ingestion, feature engineering, baseline models, cross-sectional alpha, deep sequence modeling, risk controls, simulation, and deployment.

---

## 1) Objective and Scope

Project Aegis is a regime-aware quantitative trading system for NSE equities. The main goal is to rank stocks by expected forward return and size positions under strict risk constraints.

Primary objectives:
- Build a reproducible data pipeline for NSE universe features and labels.
- Establish statistical baselines (ARIMA/SARIMA/VAR) before advanced models.
- Train cross-sectional alpha models (LightGBM first, iTransformer track in parallel).
- Evaluate using finance-native metrics (daily IC, ICIR, drawdown-aware metrics).
- Enforce risk via position sizing and circuit breakers.

---

## 2) End-to-End Pipeline (High Level)

```text
Universe -> Data Ingestion -> Feature Engineering ->
Train/Validation Split -> Baselines -> Alpha Model(s) ->
Regime + Risk Layer -> Backtest/Simulation -> Dashboard/Deployment
```

### Pipeline stages
1. Universe construction from NSE constituents.
2. OHLCV retrieval and feature generation.
3. Dataset assembly for model-specific training format.
4. Time-aware split and validation (no leakage).
5. Alpha generation (LightGBM and iTransformer tracks).
6. Risk filtering + sizing + safeguards.
7. Performance reporting and operational monitoring.

---

## 3) Repository Components and Roles

### Core data and docs
- `nifty500_constituents.csv` : source symbols for universe construction.
- `PROJECT_KNOWLEDGE_BASE.txt` : concept and math reference.
- `README.md` : project overview and quickstart.
- `system_readme.md` : this system-level technical document.

### Data engineering
- `src/data_pipeline.py`
  - Downloads OHLCV (`yfinance`)
  - Computes features and labels
  - Saves raw and processed parquet outputs

### Baseline models
- `src/models/arima_baseline.py` : stationarity and ARIMA baseline checks.
- `src/models/sarima_var.py` : SARIMA comparisons + VAR/Granger analysis.

### Cross-sectional alpha
- `src/models/lgbm_alpha.py`
  - Builds pooled `(date, ticker)` panel
  - Time-based split
  - Trains/loads LightGBM model
  - Computes daily IC, ICIR
  - Saves model and metrics artifacts

### Deep sequence track
- `itransformer_v2.py` and `results/itransformer_v2.pt`
  - transformer-based multivariate forecasting pipeline

### Risk and simulation
- `src/risk/kelly.py` : position sizing logic.
- `src/risk/risk_monitor.py` : runtime risk checks.
- `src/risk/backtest.py` : strategy-level historical simulation.
- `simulate.py` : orchestration simulation entry.
- `results/dashboard.html` : visual monitoring output.

---

## 4) Data Contracts

### 4.1 Raw per-stock parquet (`data/raw/<TICKER>.parquet`)
Expected columns include:
- OHLCV: `Open`, `High`, `Low`, `Close`, `Volume`
- Returns: `ret_1d`, `ret_5d`, `ret_20d`
- Indicators: `rsi`, `bb_pct_b`, `bb_width`, `macd`, `macd_signal`, `macd_hist`
- Vol/range: `vol_ratio`, `atr_pct`
- Label: `fwd_ret_1d` (next-day return)

### 4.2 Cross-sectional panel contract (`lgbm_alpha.py`)
Each row is one `(date, ticker)` observation with:
- Feature columns: technical + return features
- Calendar columns: `day_of_week`, `month`, `quarter`
- Label: `fwd_ret_1d`
- Important rule: never leak `fwd_ret_1d` into features.

### 4.3 Processed matrix (`data/processed/returns_matrix.parquet`)
- Matrix shape conceptually: `(time, stocks)`
- Used for sequence models like iTransformer.

---

## 5) Feature Engineering Concepts

### Returns
- `ret_1d`, `ret_5d`, `ret_20d` capture short/medium momentum and reversal structure.

### RSI
- Momentum oscillator indicating overbought/oversold pressure.

### Bollinger features
- `%B` and band width capture relative position and volatility regime.

### MACD family
- `macd`, signal, and histogram capture momentum trend and acceleration/deceleration.

### Volume and range proxies
- `vol_ratio` measures abnormal participation.
- `atr_pct` approximates daily risk via intraday range scaled by close.

### Label
- `fwd_ret_1d` is a one-step-ahead target for supervised prediction.

---

## 6) Validation Philosophy (Leakage Prevention)

- Use time-ordered splits only; never random shuffle for time series.
- Train on earlier dates, validate/test on later dates.
- Keep label horizon alignment strict (`t` features -> `t+1` target).
- For advanced workflows, add walk-forward and purging/embargo.

---

## 7) Baseline Layer: Why It Matters

### ARIMA/SARIMA
- Confirms behavior of individual stock return series.
- Often weak on daily returns, providing realistic baseline expectations.

### VAR + Granger
- Evaluates sectoral co-movement and predictive cross-dependencies.
- Useful for diagnostics and structural understanding.

Artifacts are saved under `results/baseline_results.json`.

---

## 8) Cross-Sectional Alpha Layer (LightGBM)

Current `lgbm_alpha.py` workflow:
1. Build pooled panel from all eligible stock parquets.
2. Add ticker identity and calendar context.
3. Time-split into train/validation blocks.
4. Train LightGBM regressor with early stopping.
5. Compute per-day Spearman IC on validation cross-section.
6. Summarize with mean IC, std(IC), and ICIR.
7. Persist model and metrics.

Saved artifacts:
- `results/lgbm_alpha_model.txt`
- `results/lgbm_alpha_metrics.json`

### Model persistence behavior
- If model file exists: load and predict (`model_source = loaded`).
- If missing or forced retrain: train and save (`model_source = trained`).

---

## 9) iTransformer Track

The iTransformer path is intended for multivariate sequence modeling:
- Input: rolling windows over time of many variables (stocks/features).
- Target: future return(s) horizon.
- Best run environment: cloud GPU (e.g., Kaggle T4), then export artifacts.

When to prefer iTransformer:
- Larger sequence context and nonlinear cross-series dynamics matter.
- You can afford longer experimentation cycles.

When to prefer LightGBM baseline:
- Fast iteration, lower ops overhead, easier interpretability.

---

## 10) Risk and Execution Concepts

### Position sizing
- Fractional Kelly and volatility-aware sizing in `src/risk/kelly.py`.

### Runtime risk checks
- Drawdown/latency/volatility checks in `src/risk/risk_monitor.py`.

### Backtesting
- Portfolio simulation and metric computation in `src/risk/backtest.py`.

### Circuit breakers
- Strategy should stop/reduce exposure under:
  - abnormal latency,
  - max daily drawdown breach,
  - unfavorable regime/risk state.

---

## 11) Monitoring and Reporting

Outputs and diagnostics:
- `results/*.json` for model metrics
- saved model artifacts (`.txt`, `.pt`)
- `results/dashboard.html` for visual summary
- operational checklist in `DEPLOYMENT_CHECKLIST.md`

Key tracked metrics:
- Alpha quality: daily IC, ICIR
- Portfolio risk-adjusted return: Sharpe, Calmar, Sortino
- Tail/risk: max drawdown, CVaR
- Operational: inference latency, model load/train time

---

## 12) Recommended Runbook

### Initial setup
```bash
pip install -r requirements.txt
```

### Data pipeline
```bash
python3 src/data_pipeline.py
```

### Baselines
```bash
python3 src/models/arima_baseline.py
python3 src/models/sarima_var.py
```

### LightGBM alpha
```bash
# default: load existing model if present
python3 src/models/lgbm_alpha.py

# force fresh training
python3 src/models/lgbm_alpha.py --retrain
```

### Risk and simulation
```bash
python3 simulate.py
```

---

## 13) Known Environment Notes

### macOS LightGBM OpenMP issue
If LightGBM fails with `libomp.dylib` missing:
```bash
sudo chown -R $(whoami) /opt/homebrew/var/homebrew
brew install libomp
```

Then re-run training command.

---

## 14) Next Improvements (Recommended)

- Add walk-forward validation and fold-level IC distributions.
- Add model versioning metadata in metrics JSON.
- Add feature importance and drift checks.
- Add optional regime filter before order generation.
- Add a single orchestrator script (`run_pipeline.py`).

---

## 15) Concept Summary

This system is intentionally layered:
- **Data layer** makes reliable, leakage-safe training inputs.
- **Model layer** generates ranked expected returns.
- **Risk layer** converts signals to survivable exposure.
- **Execution/monitoring layer** enforces operational discipline.

The project is successful when predictive power (IC/ICIR) and risk discipline (drawdown-aware performance) improve together, not independently.
