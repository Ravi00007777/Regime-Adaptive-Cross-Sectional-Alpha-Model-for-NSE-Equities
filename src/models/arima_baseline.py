import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import norm
from scipy.stats import spearmanr  
from statsmodels.tsa.seasonal import seasonal_decompose


RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw" 


def load_stock(ticker: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker.replace('&', '_')}.parquet"
    return pd.read_parquet(path)

def run_adf(series: pd.Series , label:str) -> None:
    result =adfuller(series.dropna())
    p_value =result[1]
    conclusion= "Stationary" if p_value <0.05 else "Non-Stationary"
    print(f"{label}: {conclusion} (p-value: {p_value:.4f})")
    return p_value

def check_stationarity(ticker: str) -> None:                                                  
      df = load_stock(ticker)                                                                   
                                                                                                
      print(f"\n{'='*40}")                                                                      
      print(f"  {ticker}")                                                                      
      print(f"{'='*40}")                                                                        
      run_adf(df["Close"],  f"{ticker} | Price")                                                
      run_adf(df["ret_1d"], f"{ticker} | Return")                                               
                                                                                                
      fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))                                     
      ax1.plot(df["Close"])                                                                     
      ax1.set_title(f"{ticker} — Price")                                                        
      ax2.plot(df["ret_1d"], color="orange")                                                    
      ax2.set_title(f"{ticker} — Daily Return")                                                 
      plt.suptitle(ticker)                                                                      
      plt.tight_layout()                                                                        
      plt.show()                                                                                
                  
def plot_acf_pacf(ticker: str) -> None:                   
      df = load_stock(ticker)                                                                   
      returns = df["ret_1d"].dropna()                                                           
                                                                                                
      fig, axes = plt.subplots(1, 2, figsize=(14, 4))                                           
      plot_acf(returns,  lags=40, ax=axes[0], title=f"{ticker} — ACF")                          
      plot_pacf(returns, lags=40, ax=axes[1], title=f"{ticker} — PACF")                         
      plt.tight_layout()                                                                        
      plt.show()  

def arima_rolling_forecast(ticker: str, order: tuple = (0, 0, 0)) -> pd.Series:
    df      = load_stock(ticker)
    returns = df["ret_1d"].dropna()
    train_size = int(len(returns) * 0.8)

    if order == (0, 0, 0):
        # ARIMA(0,0,0) forecast = expanding mean of past returns
        # No optimization needed — vectorized and instant
        preds = returns.expanding(min_periods=1).mean().shift(1)
        return preds.iloc[train_size:]

    # For non-trivial orders: fit ONCE on training data, forecast test set
    # This is standard practice for a baseline model
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train  = returns.iloc[:train_size]
        fitted = ARIMA(train, order=order).fit()
        fc     = fitted.get_forecast(steps=len(returns) - train_size)
        preds  = fc.predicted_mean
        preds.index = returns.index[train_size:]
    return preds

def compute_ic(predicted: pd.Series, actual: pd.Series) -> float:                             
    ic, _ = spearmanr(predicted, actual)                                                      
    return ic


def plot_seasonal_decomposition(ticker: str, period: int = 5) -> None:
    df      = load_stock(ticker)
    returns = df["ret_1d"].dropna()
    decomp  = seasonal_decompose(returns, model='additive', period=period)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(decomp.observed);  axes[0].set_ylabel("Observed")
    axes[1].plot(decomp.trend);     axes[1].set_ylabel("Trend")
    axes[2].plot(decomp.seasonal);  axes[2].set_ylabel("Seasonal")
    axes[3].plot(decomp.resid);     axes[3].set_ylabel("Residual")
    plt.suptitle(f"{ticker} — Seasonal Decomposition (period={period})")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":                                                                    
      for ticker in ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]:                                   
          check_stationarity(ticker)                                                            
          plot_acf_pacf(ticker)                                                                 
                                                                                                
          preds  = arima_rolling_forecast(ticker, order=(0, 0, 0))                              
          df     = load_stock(ticker)                                                           
          actual = df["ret_1d"].dropna().loc[preds.index]                                       
          ic     = compute_ic(preds, actual)                                                    
          print(f"{ticker} | ARIMA(0,0,0) IC = {ic:.4f}")
          plot_seasonal_decomposition(ticker, period=5)



        
        # 🔹 ACF (left plot)
        #     •	Apart from lag 0 (which is always 1), all other spikes are very close to 0
        #     •	All spikes lie within the blue confidence bands
        #     •	No visible pattern (no gradual decay, no significant peaks)

        # 🔹 PACF (right plot)
        #     •	Same story here:
        #     •	Except lag 0, all spikes remain inside the confidence interval
        #     •	No sharp cutoff or standout lag
        
        # ACF:  all lags inside confidence bands → q = 0  (no MA component)                             
        # PACF: all lags inside confidence bands → p = 0  (no AR component)                             
                                                                                                        
        # This means stock returns are white noise — past returns carry zero information about future   
        # returns. This is the Efficient Market Hypothesis (Weak Form) confirmed empirically on NSE     
        # data.       


                                                                                                        
#   Stationarity analysis → returns are stationary (d=0)
#   ACF/PACF analysis     → no autocorrelation (p=0, q=0)                                         
#   Conclusion            → ARIMA(0,0,0) is the correct baseline                                  
#                           Linear time-series models have no edge here                           
#                           This motivates the cross-sectional LightGBM model 