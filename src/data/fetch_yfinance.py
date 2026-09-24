"""Real, free daily OHLCV for stocks via Yahoo Finance (yfinance) — verified
working for NSE-listed Indian stocks (ticker format "RELIANCE.NS", "TCS.NS",
etc. — the ".NS" suffix is what selects the NSE exchange).

Same output shape as data/fetch_binance.py (open_time, open, high, low,
close, volume, close_time) on purpose — the rest of the pipeline
(indicators, features, ML, backtest, scanner) doesn't care whether a row
came from Binance or Yahoo Finance, only that the columns match.

Daily only. Free intraday data for NSE stocks specifically isn't available
this way — that needs a paid broker API (e.g. Zerodha Kite Connect).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"


def fetch_stock(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    raw = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data returned for {symbol} — check the ticker (NSE stocks need a .NS suffix)")

    # yf.download returns a MultiIndex (Price, Ticker) column header for a
    # single ticker too — flatten it before renaming.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    df = raw.reset_index().rename(columns={
        "Date": "open_time", "Datetime": "open_time",
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    })
    df["open_time"] = pd.to_datetime(df["open_time"]).dt.tz_localize(None)
    df["close_time"] = df["open_time"]  # yfinance gives one timestamp per bar, no separate close time
    return df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]


def fetch_and_cache_stock(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{symbol}_{interval}.csv"
    df = fetch_stock(symbol, period, interval)
    df.to_csv(cache_path, index=False)
    return df


if __name__ == "__main__":
    df = fetch_and_cache_stock("RELIANCE.NS")
    print(f"Fetched {len(df)} candles, {df['open_time'].iloc[0].date()} to {df['open_time'].iloc[-1].date()}")
    print(df.tail())
