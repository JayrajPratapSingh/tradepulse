"""Technical indicators computed directly with pandas (no pandas-ta dependency
— it doesn't install cleanly on Python 3.10, and these formulas are simple
enough to own directly and know exactly what they compute).

All functions take a DataFrame with a `close` column (and `high`/`low` where
needed) and return a Series aligned to the same index.
"""
from __future__ import annotations

import pandas as pd


def sma(close: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average."""
    return close.rolling(window=period).mean()


def ema(close: pd.Series, period: int = 20) -> pd.Series:
    """Exponential moving average.

    min_periods=period matters beyond cosmetics here: it makes the *first*
    non-NaN output land on the same row a downstream .ewm() on this series
    (e.g. MACD's signal line) would treat as its own starting point — without
    it, macd_line has no leading NaN, so the signal-line EWM seeds itself one
    period too early and disagrees with the reference `ta` library for
    dozens of rows before decaying away.
    """
    return close.ewm(span=period, min_periods=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing), 0-100.

    <30 is conventionally "oversold", >70 "overbought" — a rough proxy for
    how stretched a recent move is, not a prediction of direction on its own.
    """
    delta = close.diff()
    # .where(cond, 0.0) (not .clip) so the first NaN from diff() becomes a
    # real 0.0 observation, matching the standard convention (verified
    # against the independent `ta` library) — otherwise the rolling window
    # starts counting one row late.
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    return (100 - (100 / (1 + rs))).where(avg_loss != 0, 100.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line, and histogram (line - signal)."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "histogram": histogram})


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: middle SMA, upper/lower bands at +/- num_std.

    Uses population std (ddof=0) — the standard Bollinger convention (and
    what the reference `ta` library uses); pandas' rolling std defaults to
    the sample variant (ddof=1), which would silently give slightly wrong
    (too-wide) bands.
    """
    middle = sma(close, period)
    std = close.rolling(window=period).std(ddof=0)
    return pd.DataFrame({
        "bb_middle": middle,
        "bb_upper": middle + num_std * std,
        "bb_lower": middle - num_std * std,
    })


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — a volatility measure, used for position sizing /
    stop-loss distance rather than direction prediction.

    Uses Wilder's original convention: seed with a plain SMA of the first
    `period` true-range values, then smooth recursively from there. A plain
    `.ewm(adjust=False)` instead (seeding from just the first value) gives a
    materially different, slower-converging series — verified by diffing
    against the independent `ta` library, whose loop this mirrors exactly.
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    values = pd.Series(index=true_range.index, dtype=float)
    if len(true_range) < period:
        return values

    values.iloc[period - 1] = true_range.iloc[0:period].mean()
    for i in range(period, len(true_range)):
        values.iloc[i] = (values.iloc[i - 1] * (period - 1) + true_range.iloc[i]) / period
    return values


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of `df` (must have open/high/low/close/volume) with all
    indicator columns added."""
    out = df.copy()
    out["sma_20"] = sma(out["close"], 20)
    out["sma_50"] = sma(out["close"], 50)
    out["sma_200"] = sma(out["close"], 200)
    out["ema_12"] = ema(out["close"], 12)
    out["ema_26"] = ema(out["close"], 26)
    out["rsi_14"] = rsi(out["close"], 14)

    macd_df = macd(out["close"])
    out = pd.concat([out, macd_df], axis=1)

    bb_df = bollinger_bands(out["close"])
    out = pd.concat([out, bb_df], axis=1)

    out["atr_14"] = atr(out)
    return out
