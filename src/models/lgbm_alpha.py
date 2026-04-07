"""
Cross-sectional LightGBM alpha (you implement the steps).

Idea in one line:
  Pool every stock-day into one table; features known at close; label = next-day return.

Read data_pipeline.py: label column is fwd_ret_1d — never put it in FEATURES.

Suggested order (do these in sequence, test after each):
  1) build_cross_sectional_data — load parquets, add ticker + calendar + date, concat, dropna
  2) time_based_split — split by calendar date (not random rows)
  3) train a model — X = features + calendar + ticker; y = LABEL; ticker categorical for LightGBM
  4) daily_ic — for each validation date, Spearman(pred, actual) across stocks that day
  5) summarize — mean IC, std(IC), ICIR = mean/std

Imports: scipy.stats.spearmanr below. LightGBM — import only when training (see import_lightgbm).

macOS: if LightGBM fails with libomp.dylib / OpenMP, install OpenMP then retry:
  brew install libomp
If brew complains about locks/permissions:
  sudo chown -R $(whoami) /opt/homebrew/var/homebrew
"""

import json
from pathlib import Path
import time
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def import_lightgbm():
    """Lazy import so data/IC code runs without LightGBM; training code calls this."""
    try:
        import lightgbm as lgb

        return lgb
    except OSError as e:
        raise ImportError(
            "LightGBM could not load OpenMP (libomp). On Apple Silicon / Homebrew run:\n"
            "  brew install libomp\n"
            f"Original error: {e}"
        ) from e

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
MODEL_PATH = RESULTS_DIR / "lgbm_alpha_model.txt"

# Inputs (known at end of day t). Do NOT add fwd_ret_1d here.
FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "rsi",
    "bb_pct_b",
    "bb_width",
    "macd",
    "macd_signal",
    "macd_hist",
    "vol_ratio",
    "atr_pct",
]

CALENDAR_FEATURES = ["day_of_week", "month", "quarter"]
LABEL = "fwd_ret_1d"


def build_cross_sectional_data() -> pd.DataFrame:
    """
    Return one long DataFrame: each row is one (date, ticker).

    Hints:
      - For each path in RAW_DIR.glob("*.parquet"), read the parquet.
      - Ticker string: path.stem with '_' replaced by '.' (same convention as arima_baseline).
      - Skip a file if any column in FEATURES + [LABEL] is missing.
      - From the DataFrame index (DatetimeIndex), set:
          day_of_week, month, quarter, and a column 'date' (normalize to midnight).
      - reset_index(drop=True) per stock before concat so you do not rely on the index for identity.
      - pd.concat(..., ignore_index=True).
      - dropna on FEATURES + [LABEL].
      - Optional: astype('category') on ticker for later LightGBM.

    If no files qualify, raise FileNotFoundError with a message that says to run data_pipeline.
    """

    all_dfs = []
    expected_cols = FEATURES + [LABEL]
    for path in RAW_DIR.glob("*.parquet"):
        df = pd.read_parquet(path)

        if not all(col in df.columns for col in expected_cols):
            continue

        df["ticker"] = path.stem.replace("_", ".")
        df["day_of_week"] = df.index.dayofweek
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["date"] = df.index.normalize()
        df.reset_index(drop=True, inplace=True)

        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError("No eligible parquet files found. Please run data_pipeline to generate raw data.")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.dropna(subset=expected_cols)
    combined["ticker"] = combined["ticker"].astype("category")
    combined.reset_index(drop=True, inplace=True)
    return combined



def time_based_split(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Train on earlier dates, validate on later dates — never shuffle.

    Hints:
      - Unique dates: df['date'].unique(), sorted.
      - cut = int(len(dates) * (1 - val_fraction)) — first cut dates train, rest val.
      - Filter df with .isin(...) on those date sets.
    """

    dates = np.sort(df["date"].unique())
    cut = int(len(dates) * (1 - val_fraction))
    train_dates = dates[:cut]
    val_dates = dates[cut:]
    train_df = df[df['date'].isin(train_dates)]
    val_df = df[df['date'].isin(val_dates)]
    return train_df, val_df

def feature_columns() -> list[str]:
    """Column names you pass to the model as numeric + calendar (not LABEL)."""
    return FEATURES + CALENDAR_FEATURES


# --- After the above works, add the pieces below (new functions or inline in __main__). ---


def daily_ic(val_df: pd.DataFrame, predictions) -> pd.Series:
    """
    One IC per day: Spearman rank correlation between predictions and LABEL within that day.

    Returns:
        pd.Series: Spearman IC per date, indexed by date.
    """
    preds = np.asarray(predictions, dtype=float)
    if preds.shape[0] != len(val_df):
        raise ValueError(
            f"predictions length ({preds.shape[0]}) must equal val_df rows ({len(val_df)}). "
            "After training, pass model.predict(X_val) in the same row order as val_df."
        )
    merged = val_df.assign(_pred=preds)

    ics: list[float] = []
    days: list = []
    for d, g in merged.groupby("date", sort=True):
        if len(g) < 10:
            continue
        corr, _ = spearmanr(g["_pred"], g[LABEL])
        if corr is not None and not np.isnan(corr):
            ics.append(float(corr))
            days.append(d)

    return pd.Series(ics, index=days, name="ic")



def summarize_ic(ic_by_day: pd.Series) -> dict:
    """mean_ic, std_ic, icir = mean/std, n_days. Handle empty series."""
    if ic_by_day.empty:
        return {"mean_ic": float("nan"), "std_ic": float("nan"), "icir": float("nan"), "n_days": 0}
    mean_ic = float(ic_by_day.mean())
    std_ic = float(ic_by_day.std(ddof=1)) if len(ic_by_day) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-12 else float("nan")
    return {"mean_ic": mean_ic, "std_ic": std_ic, "icir": icir, "n_days": int(len(ic_by_day))}


def train_lgbm(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train LightGBM on train_df and return (model, val_predictions)."""
    lgb = import_lightgbm()
    t0 = time.perf_counter()
    cols = feature_columns() + ["ticker"]

    X_train = train_df[cols].copy()
    X_val = val_df[cols].copy()
    y_train = train_df[LABEL]
    y_val = val_df[LABEL]

    all_tickers = pd.Categorical(pd.concat([train_df["ticker"], val_df["ticker"]])).categories
    X_train["ticker"] = pd.Categorical(X_train["ticker"], categories=all_tickers)
    X_val["ticker"] = pd.Categorical(X_val["ticker"], categories=all_tickers)

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="l2",
        categorical_feature=["ticker"],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    preds = model.predict(X_val)
    train_seconds = time.perf_counter() - t0
    best_iter = getattr(model, "best_iteration_", None)
    return model, preds, train_seconds, best_iter


def predict_with_saved_or_new_model(train_df: pd.DataFrame, val_df: pd.DataFrame, force_retrain: bool = False):
    """
    Reuse saved model if present; otherwise train and save it.
    Returns (model, predictions, source) where source is 'loaded' or 'trained'.
    """
    lgb = import_lightgbm()
    cols = feature_columns() + ["ticker"]
    X_val = val_df[cols].copy()

    all_tickers = pd.Categorical(pd.concat([train_df["ticker"], val_df["ticker"]])).categories
    X_val["ticker"] = pd.Categorical(X_val["ticker"], categories=all_tickers)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not force_retrain:
        t0 = time.perf_counter()
        booster = lgb.Booster(model_file=str(MODEL_PATH))
        preds = booster.predict(X_val)
        load_seconds = time.perf_counter() - t0
        return booster, preds, "loaded", load_seconds, None

    model, preds, train_seconds, best_iter = train_lgbm(train_df, val_df)
    model.booster_.save_model(str(MODEL_PATH))
    return model, preds, "trained", train_seconds, best_iter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/load LightGBM cross-sectional alpha model.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining even if a saved model exists.",
    )
    args = parser.parse_args()

    df = build_cross_sectional_data()
    print(df.shape, df["ticker"].nunique(), df["date"].min(), df["date"].max())
    train_df, val_df = time_based_split(df)
    print(train_df.shape, val_df.shape)
    model, predictions, model_source, model_seconds, best_iter = predict_with_saved_or_new_model(
        train_df,
        val_df,
        force_retrain=args.retrain,
    )
    ic_by_day = daily_ic(val_df, predictions)
    print(ic_by_day)
    ic_summary = summarize_ic(ic_by_day)
    ic_summary["model_source"] = model_source
    ic_summary["model_path"] = str(MODEL_PATH)
    ic_summary["model_seconds"] = round(model_seconds, 3)
    ic_summary["best_iteration"] = int(best_iter) if best_iter is not None else None
    print(ic_summary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "lgbm_alpha_metrics.json", "w") as f:
        json.dump(ic_summary, f, indent=2)
    print(f"Saved metrics -> {RESULTS_DIR / 'lgbm_alpha_metrics.json'}")
    print(f"Model {model_source} -> {MODEL_PATH}")
    if model_source == "trained":
        print(f"Training time: {model_seconds:.2f}s | best_iteration: {best_iter}")
    else:
        print(f"Load+predict time: {model_seconds:.2f}s")
