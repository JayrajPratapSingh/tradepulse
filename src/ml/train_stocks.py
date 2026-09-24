"""Trains + saves one model per NSE stock in stocks/scan_stocks.py's basket.
Tries base vs +candlestick per stock (STOCK_CANDIDATE_SETS — no Fear & Greed,
see scan_stocks.py's module docstring for why) and keeps whichever the
held-out test set actually preferred, same honest process as crypto.

Run: venv/Scripts/python.exe src/ml/train_stocks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from data.fetch_yfinance import fetch_and_cache_stock
from ml.train import train_and_evaluate_best, STOCK_CANDIDATE_SETS
from stocks.scan_stocks import DEFAULT_STOCKS, INTERVAL


def main():
    rows = []
    for symbol in DEFAULT_STOCKS:
        print(f"Training {symbol}...")
        fetch_fn = lambda s=symbol: fetch_and_cache_stock(s, period="2y", interval=INTERVAL)
        metrics = train_and_evaluate_best(
            symbol,
            interval=INTERVAL,
            fetch_fn=fetch_fn,
            candidate_sets=STOCK_CANDIDATE_SETS,
            skip_funding_rate=True,  # no perpetual-futures market for an equity
        )
        if "error" in metrics:
            print(f"  -> skipped: {metrics['error']}")
            continue
        rows.append(metrics)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 140)

    print("\n=== Per-stock model quality (honest, held-out test set) ===")
    print(df[["symbol", "feature_set", "base_accuracy", "with_candlestick_accuracy", "accuracy", "baseline_majority", "beats_baseline"]]
          .sort_values("accuracy", ascending=False).to_string(index=False))

    usable = df[df["beats_baseline"]]
    print(f"\n{len(usable)}/{len(df)} stocks' models actually beat their own baseline.")
    if len(usable) > 0:
        print("Usable:", ", ".join(usable["symbol"]))


if __name__ == "__main__":
    main()
