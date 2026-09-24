"""Retrains every model (crypto + stocks) fresh on the latest available
market data — meant to run on a schedule (weekly; see backend/README.md for
the Windows Task Scheduler setup) so models don't stay frozen on whatever
data existed the day they were first trained. Daily retraining would be
wasteful (market regimes don't shift that fast, and this refetches years of
history each time); weekly is the standard cadence for this kind of model.

Run: venv/Scripts/python.exe src/retrain_all.py
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml import train_all, train_stocks
from notify.telegram import send_telegram_message


def main():
    print(f"=== Weekly retrain started {datetime.now():%Y-%m-%d %H:%M} ===\n")

    print("--- Crypto ---")
    train_all.main()

    print("\n--- Stocks ---")
    train_stocks.main()

    send_telegram_message(
        f"tradepulse: weekly retrain done ({datetime.now():%Y-%m-%d}) — "
        f"models refreshed on the latest data. Run the scanner for today's signals."
    )


if __name__ == "__main__":
    main()
