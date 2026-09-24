"""RSI mean-reversion, filtered by trend: only buys dips that occur inside an
existing bull regime (price above SMA200), and exits early if that regime
breaks — not just on RSI overbought.

Started with SMA50 as the trend filter — that failed completely (0 trades):
every RSI-oversold-recovery in the data occurred *while price was still
below* SMA50, because a 2-3 week RSI(14) dip is simply too fast to coexist
with being back above a 50-day average. SMA200 is a slower, "which overall
regime are we in" filter that a short RSI dip doesn't invalidate — verified
this actually fires before relying on it (see main.py's side-by-side report).
"""
from __future__ import annotations

import pandas as pd


def generate_rsi_trend_signals(
    df: pd.DataFrame,
    rsi_col: str = "rsi_14",
    trend_col: str = "sma_200",
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> pd.Series:
    rsi = df[rsi_col]
    prev_rsi = rsi.shift(1)
    close = df["close"]
    trend = df[trend_col]

    uptrend = close > trend
    was_uptrend = close.shift(1) > trend.shift(1)

    crossed_up_from_oversold = (prev_rsi < oversold) & (rsi >= oversold)
    crossed_down_from_overbought = (prev_rsi > overbought) & (rsi <= overbought)
    trend_just_broke = was_uptrend & ~uptrend  # price just fell below SMA50

    signal = pd.Series("HOLD", index=df.index)
    signal[crossed_up_from_oversold & uptrend] = "BUY"
    signal[crossed_down_from_overbought | trend_just_broke] = "SELL"
    return signal
