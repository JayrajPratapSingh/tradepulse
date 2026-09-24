"""Logs today's per-symbol news sentiment to a CSV, once per day. This is
data collection, not a trained ML feature yet — the RSS feed only shows
~1-2 days of headlines at any moment, so there's no historical depth to
train on today (see fetch_news.py). Running this daily (wired into
daily_run.py, which already runs on a schedule) builds that history going
forward: after enough weeks/months accumulate, feature_engineering.py can
merge this log by date the same way it already merges the Fear & Greed
Index, and ml/train.py can test it as a real candidate feature set —
per-symbol, kept only where the held-out test actually prefers it (same
methodology already used for Fear & Greed and candlestick patterns).

Run: venv/Scripts/python.exe src/news/log_daily_sentiment.py
(daily_run.py calls log_today() automatically as part of the scheduled task)
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from news.fetch_news import COIN_ALIASES, fetch_recent_headlines, headlines_for_symbol
from news.sentiment import build_analyzer, score_headline

LOG_PATH = Path(__file__).resolve().parents[2] / "data_cache" / "news_sentiment_log.csv"
COLUMNS = ["date", "symbol", "news_count", "news_sentiment"]


def log_today(symbols: list[str] = None) -> pd.DataFrame:
    """Fetches today's headlines once, scores sentiment per symbol, and
    appends/overwrites today's row per symbol in the CSV log (safe to run
    more than once on the same day — re-running just refreshes today's row
    rather than duplicating it)."""
    symbols = symbols or list(COIN_ALIASES.keys())
    today = date.today().isoformat()

    all_headlines = fetch_recent_headlines()
    analyzer = build_analyzer()

    rows = []
    for symbol in symbols:
        matched = headlines_for_symbol(symbol, all_headlines)
        sentiment = None
        if matched:
            scores = [score_headline(analyzer, h) for h in matched]
            sentiment = sum(scores) / len(scores)
        rows.append({"date": today, "symbol": symbol, "news_count": len(matched), "news_sentiment": sentiment})

    today_df = pd.DataFrame(rows, columns=COLUMNS)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        existing = pd.read_csv(LOG_PATH)
        existing = existing[existing["date"] != today]  # replace today's rows if re-run, never duplicate
        combined = pd.concat([existing, today_df], ignore_index=True)
    else:
        combined = today_df

    combined.to_csv(LOG_PATH, index=False)
    return today_df


if __name__ == "__main__":
    result = log_today()
    print(f"Logged news sentiment for {len(result)} symbols ({date.today().isoformat()}):")
    print(result.to_string(index=False))
