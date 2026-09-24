"""Fetches real historical perpetual-futures funding rate from Binance's
public REST API (no key needed) — a genuine, measurable proxy for crowd
psychology, not price itself. When funding is persistently positive, the
crowd is net long and paying a premium to stay leveraged-long (euphoria/FOMO
positioning); persistently negative means the crowd is leveraged-short
(fear/capitulation positioning). Extremes in either direction are a classic
contrarian signal — the crowd being maximally one-sided is often exactly
when a reversal is due, which price/volume alone don't directly capture.

Binance recalculates funding roughly every 8 hours, so this pages backwards
similarly to fetch_binance.py, just with more records per calendar day.
Funding-rate history for a symbol only goes back to when its perpetual
futures market launched — for newer listings this can be much shorter than
that symbol's spot price history. That's a real, worth-knowing constraint:
merging this onto price data and dropping NaN rows (same pattern as Fear &
Greed) will shrink the usable training window to whichever is shorter.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"


def fetch_funding_rate(symbol: str = "BTCUSDT", limit: int = 3000) -> pd.DataFrame:
    """Fetch up to `limit` most-recent funding-rate records for `symbol`."""
    frames = []
    end_time = None
    remaining = limit

    while remaining > 0:
        # This endpoint's real per-call cap is 500, not the 1000 the docs
        # imply (verified directly — requesting limit=1000 only ever
        # returns 500). Using 1000 as the "did we hit the start of
        # history?" yardstick made every symbol falsely look exhausted
        # after just one call.
        batch_size = min(500, remaining)
        params = {"symbol": symbol, "limit": batch_size}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(BINANCE_FUNDING_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        frames.append(pd.DataFrame(batch))
        remaining -= len(batch)
        end_time = int(batch[0]["fundingTime"]) - 1  # page backwards
        if len(batch) < batch_size:
            break  # hit the start of this symbol's futures-market history
        time.sleep(0.2)  # be polite to the public API

    if not frames:
        raise RuntimeError(f"No funding rate data returned for {symbol}")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="fundingTime").sort_values("fundingTime").reset_index(drop=True)

    df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms")
    df["funding_rate"] = df["fundingRate"].astype(float)
    return df[["funding_time", "funding_rate"]]


def fetch_and_cache_funding_rate(symbol: str = "BTCUSDT", limit: int = 3000) -> pd.DataFrame:
    """Fetch funding rate and cache as CSV so repeated runs don't re-hit the API."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{symbol}_funding_rate.csv"

    df = fetch_funding_rate(symbol, limit)
    df.to_csv(cache_path, index=False)
    return df


if __name__ == "__main__":
    data = fetch_and_cache_funding_rate("BTCUSDT")
    print(f"Fetched {len(data)} funding-rate records")
    print(f"Range: {data['funding_time'].min()} to {data['funding_time'].max()}")
    print(data.tail())
