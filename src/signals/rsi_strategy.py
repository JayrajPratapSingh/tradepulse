"""Simplest possible rule-based strategy: RSI mean-reversion.

Idea: RSI < 30 means price fell fast relative to its recent range ("oversold")
— the bet is it's more likely to bounce than keep falling at the same pace.
RSI > 70 is the mirror case ("overbought"). This is one of the most
well-known technical strategies specifically because it's easy to reason
about — not because it reliably beats the market (see backtest results,
which are the actual test of that claim, not this docstring).
"""
from __future__ import annotations

import pandas as pd


def generate_rsi_signals(
    df: pd.DataFrame,
    rsi_col: str = "rsi_14",
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> pd.Series:
    """Returns a Series of "BUY" / "SELL" / "HOLD" for each row.

    BUY: RSI crosses UP through `oversold` (was below, now above — the
         recovery, not the bottom itself, since you can't know the bottom
         until after it's passed).
    SELL: RSI crosses DOWN through `overbought` (was above, now below).
    HOLD: everything else.
    """
    rsi = df[rsi_col]
    prev_rsi = rsi.shift(1)

    crossed_up_from_oversold = (prev_rsi < oversold) & (rsi >= oversold)
    crossed_down_from_overbought = (prev_rsi > overbought) & (rsi <= overbought)

    signal = pd.Series("HOLD", index=df.index)
    signal[crossed_up_from_oversold] = "BUY"
    signal[crossed_down_from_overbought] = "SELL"
    return signal
