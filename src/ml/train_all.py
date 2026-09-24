"""Trains + saves one model per scanner symbol. Reports every symbol's
honest test accuracy — including the ones that don't beat baseline, which is
expected and exactly the information the scanner needs to decide which
symbols' ML signals are even trustworthy enough to show.

Run: venv/Scripts/python.exe src/ml/train_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from data.fetch_fng import fetch_and_cache_fng
from ml.train import train_and_evaluate_best
from scanner.scan import DEFAULT_SYMBOLS


def main():
    print("Fetching Fear & Greed history (once, shared across all symbols)...")
    fng_df = fetch_and_cache_fng()

    rows = []
    for symbol in DEFAULT_SYMBOLS:
        print(f"Training {symbol}...")
        metrics = train_and_evaluate_best(symbol, fng_df=fng_df)
        if "error" in metrics:
            print(f"  -> skipped: {metrics['error']}")
            continue
        rows.append(metrics)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 140)

    print("\n=== Per-symbol model quality (honest, held-out test set) ===")
    print(df[[
        "symbol", "feature_set", "base_accuracy", "with_fear_greed_accuracy",
        "with_candlestick_accuracy", "with_both_accuracy", "with_funding_rate_accuracy",
        "with_all_accuracy", "accuracy", "baseline_majority", "beats_baseline",
    ]].sort_values("accuracy", ascending=False).to_string(index=False))

    usable = df[df["beats_baseline"]]
    print(f"\n{len(usable)}/{len(df)} symbols' models actually beat their own baseline.")
    if len(usable) > 0:
        print("Usable:", ", ".join(usable["symbol"]))
    else:
        print("None of today's models beat a coin flip — expected for a first pass with")
        print("only price-derived features. The scanner will mark all of them NO-TRADE.")


if __name__ == "__main__":
    main()
