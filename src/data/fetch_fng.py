"""Crypto Fear & Greed Index — alternative.me's free, no-key API. Verified
real daily history back to 2023-09-19 (covers our full BTCUSDT price window,
which starts 2023-12-29), unlike headline RSS which only has ~1-2 days of
depth. This is what actually lets news-adjacent sentiment become an ML
FEATURE (trained on real history), not just a "today" display value.

It's a single market-wide index (not per-coin) combining volatility, volume/
momentum, social media, surveys, dominance, and trends into one 0-100 daily
score — genuine sentiment signal, but market-wide, not asset-specific.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

FNG_URL = "https://api.alternative.me/fng/"
CACHE_PATH = Path(__file__).resolve().parents[2] / "data_cache" / "fear_greed.csv"


def fetch_fear_greed(limit: int = 0) -> pd.DataFrame:
    """limit=0 means "all available history" per the API's own convention."""
    resp = requests.get(FNG_URL, params={"limit": limit, "format": "json"}, timeout=15)
    resp.raise_for_status()
    data = resp.json()["data"]

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.normalize()
    df["fear_greed_value"] = df["value"].astype(int)
    df = df[["date", "fear_greed_value", "value_classification"]].sort_values("date").reset_index(drop=True)
    return df


def fetch_and_cache_fng() -> pd.DataFrame:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_fear_greed(limit=0)
    df.to_csv(CACHE_PATH, index=False)
    return df


if __name__ == "__main__":
    df = fetch_and_cache_fng()
    print(f"Fetched {len(df)} days, {df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")
    print(df.tail())
