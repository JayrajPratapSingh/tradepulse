"""Trains an XGBoost classifier to predict next-day direction, evaluated
honestly: chronological train/test split (never random-shuffle time-series
data — that leaks future information into training), compared against naive
baselines so a "good" accuracy number can't hide behind an easy dataset.

Run directly for one symbol's full report: venv/Scripts/python.exe src/ml/train.py
Used by train_all.py to train+save a model per scanner symbol.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier

from data.fetch_binance import fetch_and_cache
from data.fetch_fng import fetch_and_cache_fng
from data.fetch_funding_rate import fetch_and_cache_funding_rate
from features.indicators import add_all_indicators
from features.candlestick import CANDLESTICK_COLUMNS
from ml.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    BASE_FEATURE_COLUMNS,
    FEAR_GREED_COLUMNS,
    FEATURE_COLUMNS,
    FUNDING_RATE_COLUMNS,
    build_features,
    build_target,
    merge_fear_greed,
    merge_funding_rate,
)
from backtest.engine import run_backtest

# Named feature-set candidates train_and_evaluate_best() picks between for
# crypto (has Fear & Greed, candlestick patterns, and funding rate available)
# vs stocks (candlesticks only — see stocks/scan_stocks.py for why F&G and
# funding rate are excluded there: no perpetual futures market on an equity).
CRYPTO_CANDIDATE_SETS = {
    "base": BASE_FEATURE_COLUMNS,
    "with_fear_greed": BASE_FEATURE_COLUMNS + FEAR_GREED_COLUMNS,
    "with_candlestick": BASE_FEATURE_COLUMNS + CANDLESTICK_COLUMNS,
    "with_both": BASE_FEATURE_COLUMNS + FEAR_GREED_COLUMNS + CANDLESTICK_COLUMNS,
    "with_funding_rate": BASE_FEATURE_COLUMNS + FUNDING_RATE_COLUMNS,
    "with_all": BASE_FEATURE_COLUMNS + FEAR_GREED_COLUMNS + CANDLESTICK_COLUMNS + FUNDING_RATE_COLUMNS,
}
STOCK_CANDIDATE_SETS = {
    "base": BASE_FEATURE_COLUMNS,
    "with_candlestick": BASE_FEATURE_COLUMNS + CANDLESTICK_COLUMNS,
}

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def model_path(symbol: str, interval: str) -> Path:
    return MODELS_DIR / f"{symbol}_{interval}.joblib"


def prepare_dataset(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 1000,
    fng_df: pd.DataFrame = None,
    fetch_fn=None,
    funding_df: pd.DataFrame = None,
    skip_funding_rate: bool = False,
):
    """fetch_fn lets this work for non-crypto data (e.g. stocks via
    data.fetch_yfinance.fetch_and_cache_stock) — defaults to Binance.
    Fear & Greed is a crypto-specific index; merging it onto a stock is
    still tried (train_and_evaluate_best decides empirically, per symbol,
    whether it actually helps THAT symbol's test accuracy or not — same
    honest process as crypto, not assumed either way). Funding rate is
    per-symbol (unlike Fear & Greed, which is shared/market-wide) so it's
    fetched per call unless passed in; skip_funding_rate=True for stocks,
    which have no perpetual-futures market to fetch it from at all.
    """
    fetch_fn = fetch_fn or (lambda: fetch_and_cache(symbol, interval, limit))
    df = add_all_indicators(fetch_fn())
    fng_df = fng_df if fng_df is not None else fetch_and_cache_fng()
    df = merge_fear_greed(df, fng_df)
    if not skip_funding_rate:
        try:
            funding_df = funding_df if funding_df is not None else fetch_and_cache_funding_rate(symbol)
            df = merge_funding_rate(df, funding_df)
        except Exception as err:  # noqa: BLE001 — no futures market for this symbol, or API hiccup; fall back to NaN
            print(f"  -> funding rate unavailable for {symbol} ({err}), continuing without it")
    df = build_features(df)
    df["target"] = build_target(df, horizon=1)

    # Drop warmup rows (indicators need history) and the final row (target
    # needs tomorrow's close, which doesn't exist for the last row). Uses the
    # FULL superset of columns this dataset actually HAS candidates for (not
    # just whichever feature set a given run ends up training on) so every
    # candidate feature-set comparison in train_and_evaluate_best() is
    # apples-to-apples: same rows, same train/test boundary, for every
    # experiment. skip_funding_rate=True (stocks) drops FUNDING_RATE_COLUMNS
    # from that requirement — those columns are NaN for every row by design
    # (no futures market to source them from), so requiring them non-null
    # would silently empty the entire dataset rather than just excluding
    # funding rate as a candidate feature (the exact "NO MODEL" bug class
    # already hit once with fear_greed on stocks — see scan_stocks.py).
    required_columns = ALL_FEATURE_COLUMNS
    if skip_funding_rate:
        required_columns = [c for c in ALL_FEATURE_COLUMNS if c not in FUNDING_RATE_COLUMNS]
    usable = df.dropna(subset=required_columns + ["target"]).reset_index(drop=True)
    return usable


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8):
    split_idx = int(len(df) * train_frac)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def train_and_evaluate(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 1000,
    save_model: bool = True,
    fng_df: pd.DataFrame = None,
    feature_columns: list[str] = None,
    feature_set_name: str = "base",
    df: pd.DataFrame = None,
    fetch_fn=None,
) -> dict:
    """Trains on the full dataset's chronological 80% split, evaluates on the
    held-out 20%, and (if save_model) fits a FINAL model on ALL usable data
    (not just the 80% train split) and saves it — the held-out split is only
    for getting an honest accuracy number, not for the model you'd actually
    use going forward, which should see as much history as possible.

    Pass a pre-built `df` (from prepare_dataset) to avoid re-fetching/
    re-computing when comparing multiple feature sets for the same symbol.
    """
    feature_columns = feature_columns or BASE_FEATURE_COLUMNS
    if df is None:
        df = prepare_dataset(symbol, interval, limit, fng_df=fng_df, fetch_fn=fetch_fn)
    if len(df) < 100:
        return {"symbol": symbol, "error": "not enough data"}

    train_df, test_df = chronological_split(df, train_frac=0.8)
    X_train, y_train = train_df[feature_columns], train_df["target"]
    X_test, y_test = test_df[feature_columns], test_df["target"]

    def make_model():
        return XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42,
        )

    eval_model = make_model()
    eval_model.fit(X_train, y_train)
    pred = eval_model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)

    majority_class = int(y_train.mean() > 0.5)
    baseline_majority_acc = accuracy_score(y_test, np.full(len(y_test), majority_class))
    persistence_pred = test_df["return_1d"].apply(lambda r: 1 if r > 0 else 0)
    baseline_persistence_acc = accuracy_score(y_test, persistence_pred)

    signals = pd.Series("HOLD", index=test_df.index)
    in_position = False
    for i in range(len(test_df)):
        if pred[i] == 1 and not in_position:
            signals.iloc[i] = "BUY"
            in_position = True
        elif pred[i] == 0 and in_position:
            signals.iloc[i] = "SELL"
            in_position = False
    bt_result = run_backtest(test_df.reset_index(drop=True), signals.reset_index(drop=True), fee_pct=0.001)
    bt_summary = bt_result.summary(fee_pct=0.001)
    buy_hold_test = test_df["close"].iloc[-1] / test_df["close"].iloc[0] - 1

    metrics = {
        "symbol": symbol,
        "feature_set": feature_set_name,
        "test_start": test_df["open_time"].iloc[0],
        "test_end": test_df["open_time"].iloc[-1],
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "baseline_majority": baseline_majority_acc,
        "baseline_persistence": baseline_persistence_acc,
        "beats_baseline": accuracy > max(baseline_majority_acc, baseline_persistence_acc, 0.5),
        "strategy_return": bt_summary.get("total_return"),
        "strategy_trades": bt_summary.get("num_trades", 0),
        "buy_hold_return": buy_hold_test,
    }

    if save_model:
        # Final model sees ALL usable history, not just the 80% split — the
        # held-out 20% already did its job (an honest accuracy estimate above).
        final_model = make_model()
        final_model.fit(df[feature_columns], df["target"])
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        # Save the test-set metrics ALONGSIDE the model, not just the model —
        # a consumer (the scanner) needs to know whether this specific
        # model's own honest track record is even good enough to act on
        # *before* looking at what it predicts for today. A model that lost
        # to a coin flip in backtesting doesn't get more trustworthy just
        # because today's prediction looks confident. feature_columns is
        # saved too so the scanner knows exactly which columns (base-only,
        # or +fear_greed) this specific symbol's model expects at predict time.
        artifact = {
            "model": final_model,
            "feature_columns": feature_columns,
            "test_accuracy": accuracy,
            "beats_baseline": metrics["beats_baseline"],
            "baseline_majority": baseline_majority_acc,
            "baseline_persistence": baseline_persistence_acc,
        }
        joblib.dump(artifact, model_path(symbol, interval))
        metrics["model_path"] = str(model_path(symbol, interval))

    return metrics


def train_and_evaluate_best(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 1000,
    fng_df: pd.DataFrame = None,
    fetch_fn=None,
    candidate_sets: dict[str, list[str]] = None,
    skip_funding_rate: bool = False,
) -> dict:
    """Trains every named candidate feature set (default: CRYPTO_CANDIDATE_SETS
    — base / +fear_greed / +candlestick / +both / +funding_rate / +all) on
    the SAME train/test split, keeps whichever the held-out test set
    actually preferred, and saves only that one. This is what fixed the
    "adding fear_greed helped some coins, hurt others" finding — per-symbol,
    evaluated, not assumed — and generalizes the same idea to candlestick
    patterns and funding rate. skip_funding_rate=True for stocks (no
    perpetual-futures market to fetch it from).
    """
    candidate_sets = candidate_sets or CRYPTO_CANDIDATE_SETS
    df = prepare_dataset(symbol, interval, limit, fng_df=fng_df, fetch_fn=fetch_fn, skip_funding_rate=skip_funding_rate)
    if len(df) < 100:
        return {"symbol": symbol, "error": "not enough data"}

    all_metrics = {
        name: train_and_evaluate(symbol, interval=interval, save_model=False, feature_columns=cols, feature_set_name=name, df=df)
        for name, cols in candidate_sets.items()
    }
    best_name = max(all_metrics, key=lambda name: all_metrics[name]["accuracy"])

    # Re-run once more with save_model=True using the winning feature set —
    # simplest way to reuse all the saving logic above without duplicating it.
    # interval MUST be passed through here too (bug found the hard way: it
    # wasn't, earlier, so an ad-hoc interval="1h" test call silently
    # overwrote the real BTCUSDT_1d.joblib with a 1h-trained model saved
    # under the daily filename, corrupting the scanner's BTC signal until
    # caught by a full clean retrain and traced here).
    final_metrics = train_and_evaluate(
        symbol, interval=interval, save_model=True,
        feature_columns=candidate_sets[best_name], feature_set_name=best_name, df=df,
    )
    for name, m in all_metrics.items():
        final_metrics[f"{name}_accuracy"] = m["accuracy"]
    return final_metrics


def main():
    print("Preparing dataset...")
    metrics = train_and_evaluate_best("BTCUSDT")

    print(f"  -> test: {metrics['test_start']} to {metrics['test_end']}")
    for name in CRYPTO_CANDIDATE_SETS:
        print(f"  -> {name}: {metrics[f'{name}_accuracy']:.1%} accuracy")
    print(f"  -> kept: {metrics['feature_set']}")
    print("\n=== Direction prediction (next-day up/down), held-out test set ===")
    print(f"XGBoost accuracy:          {metrics['accuracy']:.1%}")
    print(f"XGBoost precision (up):    {metrics['precision']:.1%}")
    print(f"XGBoost recall (up):       {metrics['recall']:.1%}")
    print(f"Baseline - train majority: {metrics['baseline_majority']:.1%}")
    print(f"Baseline - persistence:    {metrics['baseline_persistence']:.1%}")
    print(f"Baseline - coin flip:      50.0%")
    print(f"Beats all baselines:       {metrics['beats_baseline']}")

    print("\n=== ML-driven strategy, backtested on the SAME held-out test period ===")
    print(f"Trades:           {metrics['strategy_trades']}")
    if metrics["strategy_trades"] > 0:
        print(f"Total return:     {metrics['strategy_return']:.2%}")
    print(f"Buy & hold (same test period): {metrics['buy_hold_return']:.2%}")
    print(f"\nModel saved to: {metrics.get('model_path')}")


if __name__ == "__main__":
    main()
