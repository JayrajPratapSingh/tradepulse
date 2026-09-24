"""The script meant to run on a schedule (see backend/README.md for Windows
Task Scheduler setup): scans crypto (Binance) + NSE stocks (Yahoo Finance),
sends ONE concise Telegram message with only the actionable stuff — not the
full noisy table. If nothing actionable happened today, it says so
explicitly rather than staying silent (so you know the scan actually ran,
not just that nothing fired).

Run: venv/Scripts/python.exe src/daily_run.py
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scanner.scan import scan
from stocks.scan_stocks import scan_stocks
from notify.telegram import send_telegram_message
from news.log_daily_sentiment import log_today
from reporting.top_picks import format_top_picks
from ml import train_all, train_stocks
from ml.prediction_log import log_predictions, resolve_pending
from data.fetch_binance import fetch_and_cache
from data.fetch_yfinance import fetch_and_cache_stock


def build_section(df, label: str) -> list[str]:
    lines = [f"\n*--- {label} ---*"]

    fresh = df[(df["rsi_signal_today"] != "HOLD") | (df["trend_signal_today"] != "HOLD")]
    if not fresh.empty:
        lines.append("*Rule-based signals:*")
        for _, row in fresh.iterrows():
            sig = row["rsi_signal_today"] if row["rsi_signal_today"] != "HOLD" else row["trend_signal_today"]
            lines.append(f"  {row['symbol']}: {sig} (RSI {row['rsi_14']:.0f})")

    actionable_ml = df[df["ml_verdict"].astype(str).str.startswith("ML:")]
    if not actionable_ml.empty:
        lines.append("*ML signals (model beat baseline, confident today):*")
        for _, row in actionable_ml.iterrows():
            lines.append(f"  {row['symbol']}: {row['ml_verdict']}")

    if "news_count" in df.columns:
        has_news = df["news_count"] > 0
        if has_news.any():
            lines.append("*News sentiment (recent headlines):*")
            for _, row in df[has_news].sort_values("news_sentiment", ascending=False).iterrows():
                tone = "+" if row["news_sentiment"] > 0.05 else "-" if row["news_sentiment"] < -0.05 else "neutral"
                lines.append(f"  {row['symbol']}: {tone} ({row['news_count']} headlines, {row['news_sentiment']:+.2f})")

    if fresh.empty and actionable_ml.empty:
        lines.append("No actionable signals today — every symbol is either HOLD, has no")
        lines.append("reliable model, or the model isn't confident enough. Sitting out")
        lines.append("is the correct move on a day like this, not forcing a trade.")

    unreliable_count = df["ml_verdict"].astype(str).str.startswith("UNRELIABLE").sum()
    lines.append(f"_Scanned {len(df)} · {unreliable_count} models flagged unreliable and excluded._")

    return lines


def build_message(crypto_df, stocks_df) -> str:
    lines = [f"*tradepulse daily scan* - {datetime.now():%Y-%m-%d %H:%M}"]

    lines.append("\n*=== TOP PICKS (all markets) ===*")
    if crypto_df is not None and not crypto_df.empty:
        lines.append(format_top_picks(crypto_df, label="Crypto"))
    if stocks_df is not None and not stocks_df.empty:
        lines.append(format_top_picks(stocks_df, label="NSE Stocks"))

    if crypto_df is not None and not crypto_df.empty:
        lines += build_section(crypto_df, "Crypto")
    if stocks_df is not None and not stocks_df.empty:
        lines += build_section(stocks_df, "NSE Stocks")
    return "\n".join(lines)


def maybe_retrain():
    """Weekly retraining piggybacked onto this ALREADY-WORKING daily 9AM
    task, rather than a separate weekly Windows Scheduled Task — that
    approach was tried first but the second task reproducibly got stuck in
    Task Scheduler's "Queued" state and never actually ran (even after
    recreating it clean, adjusting instance policy, and force-ending the
    stuck instance) while this daily task has run reliably since it was
    set up. Simplest fix: reuse the mechanism that's proven to work.
    """
    if datetime.now().weekday() != 6:  # Monday=0 ... Sunday=6
        return
    print("\n=== Sunday: retraining all models before today's scan ===")
    try:
        train_all.main()
        train_stocks.main()
    except Exception as err:  # noqa: BLE001 — a failed retrain shouldn't block today's scan from running on existing models
        print(f"Retrain failed ({err}), continuing with existing models")


def resolve_past_predictions():
    """Checks yesterday's (and any older still-pending) predictions against
    what actually happened, before today's new predictions get logged —
    this is the "did we get it right" half of the feedback loop; see
    ml/prediction_log.py for the full mechanism and why it exists."""
    try:
        n_crypto = resolve_pending(lambda s: fetch_and_cache(s, "1d", 30), market="Crypto")
        n_stocks = resolve_pending(lambda s: fetch_and_cache_stock(s, period="1mo", interval="1d"), market="NSE Stock")
        if n_crypto or n_stocks:
            print(f"Resolved {n_crypto} crypto + {n_stocks} stock predictions against real outcomes.")
    except Exception as err:  # noqa: BLE001 — resolution is a monitoring layer; never let it block today's scan
        print(f"Resolving past predictions failed ({err}), continuing")


def main():
    maybe_retrain()
    resolve_past_predictions()

    try:
        log_today()  # builds news-sentiment history so it can become a trained ML feature later
    except Exception as err:  # noqa: BLE001 — logging is enrichment, not core; never let it kill the scan
        print(f"News sentiment logging failed ({err}), continuing")

    crypto_df = scan()

    print("\nScanning NSE stocks...")
    try:
        stocks_df = scan_stocks()
    except Exception as err:  # noqa: BLE001 — stocks are a second data source; never let it kill the crypto scan
        print(f"Stock scan failed ({err}), continuing with crypto only")
        stocks_df = None

    if (crypto_df is None or crypto_df.empty) and (stocks_df is None or stocks_df.empty):
        send_telegram_message("tradepulse: scan returned no data today — check the logs.")
        return

    try:
        n1 = log_predictions(crypto_df, market="Crypto")
        n2 = log_predictions(stocks_df, market="NSE Stock") if stocks_df is not None else 0
        print(f"Logged {n1} crypto + {n2} stock predictions for future resolution.")
    except Exception as err:  # noqa: BLE001 — logging is a monitoring layer; never let it block sending the message
        print(f"Logging today's predictions failed ({err}), continuing")

    message = build_message(crypto_df, stocks_df)
    print(message)
    send_telegram_message(message)


if __name__ == "__main__":
    main()
