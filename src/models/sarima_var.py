"""
SARIMA and VAR models for NSE stocks.
Baseline comparison against ARIMA(0,0,0).
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.tsa.statespace.sarimax import SARIMAX

from statsmodels.tsa.api import VAR                       
from statsmodels.tsa.stattools import grangercausalitytests  

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"

STOCKS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
BANKING = ["HDFCBANK.NS", "ICICIBANK.NS", "AXISBANK.NS", "KOTAKBANK.NS", "SBIN.NS"]  



def load_stock(ticker: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker.replace('&', '_')}.parquet"
    return pd.read_parquet(path)


def compute_ic(predicted: pd.Series, actual: pd.Series) -> float:
    ic, _ = spearmanr(predicted, actual)
    return ic



def sarima_forecast(ticker: str,
                    order: tuple = (0, 0, 0),
                    seasonal_order: tuple = (1, 0, 0, 5)) -> pd.Series:
    """
    Fits SARIMAX on training data (80%), forecasts test period.
    order          : (p, d, q)        non-seasonal component
    seasonal_order : (P, D, Q, s)     seasonal component
    Returns predicted returns for the test period.
    """
    df         = load_stock(ticker)
    returns    = df["ret_1d"].dropna()
    train_size = int(len(returns) * 0.8)
    train      = returns.iloc[:train_size]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = SARIMAX(train,
                         order=order,
                         seasonal_order=seasonal_order,
                         enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)

        fc    = fitted.get_forecast(steps=len(returns) - train_size)
        preds = fc.predicted_mean
        preds.index = returns.index[train_size:]

    return preds

def load_sector(tickers: list) -> pd.DataFrame:
    series = {}
    for ticker in tickers:
        df = load_stock(ticker)
        series[ticker] = df["ret_1d"]
    df_combined = pd.DataFrame(series)
    df_combined.dropna(inplace=True)
    df_combined.sort_index(inplace=True)
    return df_combined


def var_lag_selection(df: pd.DataFrame) -> None:
    model = VAR(df)
    results = model.fit(maxlags=10, ic='aic')
    lag_order = results.k_ar
    return lag_order



def var_granger_causality(df: pd.DataFrame , max_lag: int=3) -> None:

    variables = df.columns
    for cause in variables:
        for effect in variables:
            if cause == effect:
                continue
            data_pair = df[[effect, cause]]
            result = grangercausalitytests(data_pair, maxlag=max_lag, verbose=False)
            pvalue = result[max_lag][0]['ssr_ftest'][1]
            conclusion = "SIGNIFICANT" if pvalue < 0.05 else "not significant"
            print(f"{cause} → {effect} : p={pvalue:.4f}  {conclusion}")


def var_forecast(df: pd.DataFrame, lag_order: int = 3) -> pd.DataFrame:
    train_size = int(len(df) * 0.8)
    train      = df.iloc[:train_size]
    model      = VAR(train)
    results    = model.fit(lag_order)


    seed     = train.values[-lag_order:]
    steps    = len(df) - train_size
    fc_array = results.forecast(seed, steps=steps)

    preds = pd.DataFrame(fc_array,
                         index=df.index[train_size:],
                         columns=df.columns)
    return preds


    

def compare_models(ticker: str) -> None:
    df     = load_stock(ticker)
    returns = df["ret_1d"].dropna()
    train_size = int(len(returns) * 0.8)
    actual = returns.iloc[train_size:]

    # ARIMA(0,0,0) — expanding mean, no seasonality
    arima_preds = returns.expanding(min_periods=1).mean().shift(1).iloc[train_size:]
    ic_arima    = compute_ic(arima_preds, actual)

    # SARIMA(0,0,0)(1,0,0)[5] — weekly seasonal AR
    sarima_preds_w = sarima_forecast(ticker, order=(0,0,0), seasonal_order=(1,0,0,5))
    ic_sarima_w    = compute_ic(sarima_preds_w, actual)

    # SARIMA(0,0,0)(1,0,0)[21] — monthly seasonal AR
    sarima_preds_m = sarima_forecast(ticker, order=(0,0,0), seasonal_order=(1,0,0,21))
    ic_sarima_m    = compute_ic(sarima_preds_m, actual)

    print(f"\n{'='*50}")
    print(f"  {ticker}")
    print(f"{'='*50}")
    print(f"  ARIMA(0,0,0)              IC = {ic_arima:.4f}")
    print(f"  SARIMA(0,0,0)(1,0,0)[5]   IC = {ic_sarima_w:.4f}  (weekly)")
    print(f"  SARIMA(0,0,0)(1,0,0)[21]  IC = {ic_sarima_m:.4f}  (monthly)")

    # Plot predicted vs actual
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(actual.values,       label="Actual",          alpha=0.6)
    ax.plot(arima_preds.values,  label="ARIMA(0,0,0)",    alpha=0.8)
    ax.plot(sarima_preds_w.values, label="SARIMA[s=5]",   alpha=0.8)
    ax.set_title(f"{ticker} — Forecast vs Actual (test period)")
    ax.legend()
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    import json
    from pathlib import Path
    RESULTS_DIR = Path(__file__).parent.parent.parent / "results"
    RESULTS_DIR.mkdir(exist_ok=True)

    results = {"arima_sarima": {}, "var": {}}

    # ── SARIMA comparison ──────────────────────────────────────────
    for ticker in STOCKS:
        compare_models(ticker)

        df         = load_stock(ticker)
        returns    = df["ret_1d"].dropna()
        train_size = int(len(returns) * 0.8)
        actual     = returns.iloc[train_size:]

        arima_preds    = returns.expanding(min_periods=1).mean().shift(1).iloc[train_size:]
        sarima_w_preds = sarima_forecast(ticker, order=(0,0,0), seasonal_order=(1,0,0,5))
        sarima_m_preds = sarima_forecast(ticker, order=(0,0,0), seasonal_order=(1,0,0,21))

        results["arima_sarima"][ticker] = {
            "ARIMA(0,0,0)":            round(compute_ic(arima_preds,    actual), 4),
            "SARIMA(0,0,0)(1,0,0)[5]": round(compute_ic(sarima_w_preds, actual), 4),
            "SARIMA(0,0,0)(1,0,0)[21]":round(compute_ic(sarima_m_preds, actual), 4),
        }

    # ── VAR on banking sector ──────────────────────────────────────
    banking_data = load_sector(BANKING)
    lag_order    = var_lag_selection(banking_data)

    # Granger causality
    granger = {}
    for cause in banking_data.columns:
        for effect in banking_data.columns:
            if cause == effect:
                continue
            res    = grangercausalitytests(banking_data[[effect, cause]],
                                           maxlag=lag_order, verbose=False)
            pvalue = res[lag_order][0]['ssr_ftest'][1]
            granger[f"{cause} → {effect}"] = {
                "p_value": round(pvalue, 4),
                "significant": bool(pvalue < 0.05)
            }

    # VAR forecast IC
    preds      = var_forecast(banking_data, lag_order=lag_order)
    train_size = int(len(banking_data) * 0.8)
    actual     = banking_data.iloc[train_size:]
    var_ic     = {t: round(compute_ic(preds[t], actual[t]), 4) for t in BANKING}

    results["var"] = {
        "lag_order":         lag_order,
        "granger_causality": granger,
        "forecast_ic":       var_ic,
    }

    # ── Save ──────────────────────────────────────────────────────
    out_path = RESULTS_DIR / "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")
    
    
