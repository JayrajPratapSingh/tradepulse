"""Fetches real historical OHLCV candles from Binance's public REST API.

No API key needed — /api/v3/klines is a public market-data endpoint. Binance
caps each request at 1000 candles, so we page backwards in time until we
have `limit` candles or hit the start of history.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def fetch_klines(symbol: str = "BTCUSDT", interval: str = "1d", limit: int = 1000) -> pd.DataFrame:
    """Fetch up to `limit` most-recent candles for `symbol` at `interval`."""
    frames = []
    end_time = None
    remaining = limit

    while remaining > 0:
        batch_size = min(1000, remaining)
        params = {"symbol": symbol, "interval": interval, "limit": batch_size}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        frames.append(pd.DataFrame(batch, columns=COLUMNS))
        remaining -= len(batch)
        end_time = int(batch[0][0]) - 1  # page backwards: before this batch's first open_time
        if len(batch) < batch_size:
            break  # hit the start of available history
        time.sleep(0.2)  # be polite to the public API

    if not frames:
        raise RuntimeError(f"No klines returned for {symbol} {interval}")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="open_time").sort_values("open_time").reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

    return df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]


def fetch_and_cache(symbol: str = "BTCUSDT", interval: str = "1d", limit: int = 1000) -> pd.DataFrame:
    """Fetch klines and cache them as CSV so repeated runs don't re-hit the API."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{symbol}_{interval}.csv"

    df = fetch_klines(symbol, interval, limit)
    df.to_csv(cache_path, index=False)
    return df


if __name__ == "__main__":
    data = fetch_and_cache("BTCUSDT", "1d", 1000)
    print(f"Fetched {len(data)} candles")
    print(data.head())
    print(data.tail())
