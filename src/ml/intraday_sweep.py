"""Sweeps intraday intervals x confidence-thresholds for one symbol to see
whether ANY combination survives real trading costs — not just whether the
model's accuracy beats a coin flip.

Why this exists: the first 15-minute BTCUSDT test found 53.4% accuracy
(genuinely beat baseline) but LOST -25.65% once backtested with fees,
because the strategy traded on every predicted flip — 213 trades in the
test window, each paying 0.1%/side. Accuracy alone didn't capture that.

The fix this tests: only trade when the model is confident ENOUGH (above a
threshold, not just above 50/50), which cuts trade frequency — across a few
intraday intervals. Trains ONE model per interval, then sweeps thresholds
cheaply against that same held-out test set (thresholding only changes
which bars trigger a BUY/SELL, not the model itself, so no need to retrain
per threshold). Reports NET-of-fee return vs buy-hold honestly for every
combination — including if none of them work, which is itself the useful,
reportable finding (don't quietly discard a sweep that doesn't confirm what
you hoped it would).

Run: venv/Scripts/python.exe src/ml/intraday_sweep.py [SYMBOL]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from data.fetch_binance import fetch_and_cache
from features.indicators import add_all_indicators
from ml.feature_engineering import BASE_FEATURE_COLUMNS, build_features, build_target
from backtest.engine import run_backtest

INTERVALS_AND_LIMITS = {"15m": 8000, "1h": 4000, "4h": 2000}
# 0.50 reproduces the original "trade every flip" finding as a baseline row;
# higher values require more conviction before opening/closing a position.
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]
FEE_PCT = 0.001


def prepare_intraday_dataset(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Price/technical features only. Fear & Greed and funding rate are
    daily/8-hourly granularity — forward-filling them onto 15-minute bars
    needs careful "only what was actually known at that bar" handling to
    avoid a subtle lookahead bug, so intraday intentionally sticks to
    BASE_FEATURE_COLUMNS (pure price/volume-derived) rather than rush that.
    """
    df = add_all_indicators(fetch_and_cache(symbol, interval, limit))
    df = build_features(df)
    df["target"] = build_target(df, horizon=1)
    return df.dropna(subset=BASE_FEATURE_COLUMNS + ["target"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8):
    split_idx = int(len(df) * train_frac)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def threshold_signals(proba_up: pd.Series, threshold: float) -> pd.Series:
    """Only enters/exits when confidence clears the threshold; stays put in
    the mid-range instead of flipping on every prediction — the
    trade-frequency fix the original finding called for."""
    signals = pd.Series("HOLD", index=proba_up.index)
    in_position = False
    for i in range(len(proba_up)):
        if proba_up.iloc[i] >= threshold and not in_position:
            signals.iloc[i] = "BUY"
            in_position = True
        elif proba_up.iloc[i] <= (1 - threshold) and in_position:
            signals.iloc[i] = "SELL"
            in_position = False
    return signals


def make_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )


def main(symbol: str = "BTCUSDT"):
    rows = []
    for interval, limit in INTERVALS_AND_LIMITS.items():
        print(f"Preparing + training {symbol} {interval} (up to {limit} bars)...")
        df = prepare_intraday_dataset(symbol, interval, limit)
        if len(df) < 200:
            print(f"  -> not enough usable data ({len(df)} bars), skipping")
            continue

        train_df, test_df = chronological_split(df)
        model = make_model()
        model.fit(train_df[BASE_FEATURE_COLUMNS], train_df["target"])
        proba_up = pd.Series(
            model.predict_proba(test_df[BASE_FEATURE_COLUMNS])[:, 1], index=test_df.index
        )
        accuracy = accuracy_score(test_df["target"], (proba_up > 0.5).astype(int))
        buy_hold = test_df["close"].iloc[-1] / test_df["close"].iloc[0] - 1

        for threshold in THRESHOLDS:
            signals = threshold_signals(proba_up.reset_index(drop=True), threshold)
            bt = run_backtest(test_df.reset_index(drop=True), signals, fee_pct=FEE_PCT)
            summary = bt.summary(fee_pct=FEE_PCT)
            net_return = summary.get("total_return")
            rows.append({
                "symbol": symbol,
                "interval": interval,
                "threshold": threshold,
                "accuracy": accuracy,
                "trades": summary.get("num_trades", 0),
                "net_return": net_return,
                "buy_hold_return": buy_hold,
                "beats_buy_hold": net_return is not None and net_return > buy_hold,
            })

    result_df = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(f"\n=== Intraday sweep for {symbol}: interval x confidence-threshold, net of {FEE_PCT:.1%}/side fees ===")
    print(result_df.to_string(index=False))

    winners = result_df[result_df["beats_buy_hold"]]
    print(f"\n{len(winners)}/{len(result_df)} combinations beat buy-and-hold net of fees.")
    if len(winners) > 0:
        print("Worth a closer look:")
        print(winners.sort_values("net_return", ascending=False).to_string(index=False))
    else:
        print("None did — a real finding, not a bug: at these intervals/thresholds, trading costs and")
        print("noise still overwhelm whatever directional edge exists. Daily bars remain what this")
        print("system actually recommends acting on (see scanner/scan.py + Top Picks).")

    return result_df


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    main(sym)
