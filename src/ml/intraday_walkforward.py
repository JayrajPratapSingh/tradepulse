"""Walk-forward validation for the one intraday combination that looked
promising in intraday_sweep.py (1h interval, 0.70 confidence threshold,
BTCUSDT) — that result was a SINGLE train/test split with only 6 trades,
nowhere near enough evidence to trust with real money. A real edge should
show up consistently across several independent, non-overlapping test
windows and across more than one symbol; a fluke won't.

Walk-forward, concretely: the data is cut into N+1 sequential chunks. Fold k
trains on everything up through chunk k and tests ONLY on chunk k+1 (never
on data the model could have seen) — repeated N times, each on a completely
different, never-before-tested-on period. This is stricter than the single
80/20 split used everywhere else in this project.

Run: venv/Scripts/python.exe src/ml/intraday_walkforward.py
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
from ml.intraday_sweep import prepare_intraday_dataset, threshold_signals, make_model
from backtest.engine import run_backtest

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
INTERVAL = "1h"
LIMIT = 4000
THRESHOLDS = [0.60, 0.65, 0.70]
N_FOLDS = 4
FEE_PCT = 0.001


def walk_forward_folds(df: pd.DataFrame, n_folds: int = N_FOLDS):
    """Yields (train_df, test_df) pairs: fold k trains on chunks[0:k+1] and
    tests on chunk[k+1] — each fold's test window is a period the model
    never saw during that fold's training, and every fold tests a DIFFERENT
    period than every other fold."""
    chunk_size = len(df) // (n_folds + 1)
    if chunk_size < 50:
        return
    for k in range(n_folds):
        train_end = (k + 1) * chunk_size
        test_end = train_end + chunk_size
        yield df.iloc[:train_end].copy(), df.iloc[train_end:test_end].copy()


def run_symbol(symbol: str) -> list[dict]:
    print(f"Preparing {symbol} {INTERVAL}...")
    df = prepare_intraday_dataset(symbol, INTERVAL, LIMIT)
    if len(df) < 300:
        print(f"  -> not enough data ({len(df)} bars), skipping")
        return []

    rows = []
    for fold_idx, (train_df, test_df) in enumerate(walk_forward_folds(df)):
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
                "fold": fold_idx + 1,
                "test_start": test_df["open_time"].iloc[0],
                "test_end": test_df["open_time"].iloc[-1],
                "threshold": threshold,
                "accuracy": accuracy,
                "trades": summary.get("num_trades", 0),
                "net_return": net_return,
                "buy_hold_return": buy_hold,
                "beats_buy_hold": net_return is not None and net_return > buy_hold,
            })
    return rows


def main():
    all_rows = []
    for symbol in SYMBOLS:
        all_rows.extend(run_symbol(symbol))

    df = pd.DataFrame(all_rows)
    pd.set_option("display.width", 160)
    print(f"\n=== Walk-forward: {INTERVAL} interval, {N_FOLDS} folds x {len(SYMBOLS)} symbols x {len(THRESHOLDS)} thresholds ===")
    print(df[["symbol", "fold", "test_start", "threshold", "trades", "net_return", "buy_hold_return", "beats_buy_hold"]]
          .to_string(index=False))

    print(f"\n=== Per (symbol, threshold): how many of {N_FOLDS} folds beat buy-and-hold ===")
    win_rate = df.groupby(["symbol", "threshold"])["beats_buy_hold"].agg(["sum", "count"])
    win_rate["win_rate"] = win_rate["sum"] / win_rate["count"]
    print(win_rate.to_string())

    total_wins = df["beats_buy_hold"].sum()
    total = len(df)
    print(f"\n{total_wins}/{total} fold-symbol-threshold combinations beat buy-and-hold net of fees overall.")

    consistent = win_rate[win_rate["win_rate"] >= 0.75]
    if len(consistent) > 0:
        print("\nCombinations that beat buy-and-hold in >=75% of folds (worth further scrutiny):")
        print(consistent.to_string())
    else:
        print("\nNo (symbol, threshold) combination beat buy-and-hold consistently across folds.")
        print("The single 1h/0.70/BTCUSDT win from intraday_sweep.py does not replicate across other")
        print("time periods or other symbols — real evidence it was noise, not a genuine edge. Intraday")
        print("stays off the actionable list; daily-bar signals remain what this system recommends.")


if __name__ == "__main__":
    main()
