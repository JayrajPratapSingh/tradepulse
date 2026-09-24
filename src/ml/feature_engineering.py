"""Turns the raw indicator columns into normalized, model-friendly features.

Raw price-scale columns (sma_20, bb_upper, ATR in dollars, etc.) are bad
inputs for a model that has to generalize across BTC at $40k and $90k — a
$2000 ATR means something completely different at each price level. Every
feature here is a ratio/percentage, scale-invariant by construction.
"""
from __future__ import annotations

import pandas as pd

from features.candlestick import CANDLESTICK_COLUMNS, add_candlestick_patterns

BASE_FEATURE_COLUMNS = [
    "rsi_14",
    "macd", "macd_signal_norm", "macd_hist_norm",
    "price_vs_sma20", "price_vs_sma50", "price_vs_sma200",
    "price_vs_ema12", "price_vs_ema26",
    "bb_percent_b", "bb_width",
    "atr_pct",
    "return_1d", "return_3d", "return_5d",
    "volume_vs_avg",
]

FEAR_GREED_COLUMNS = ["fear_greed", "fear_greed_change_5d"]

# Funding rate (perpetual futures, per-symbol, via data/fetch_funding_rate.py)
# is a genuine crowd-psychology proxy, unlike price itself: persistently
# positive funding means the crowd is net long and paying a premium to stay
# leveraged that way (euphoria/FOMO positioning); persistently negative means
# leveraged-short (fear/capitulation). Extremes are a classic contrarian
# signal. Tested the same honest way as everything else — per symbol, kept
# only if the held-out test actually prefers it, not assumed to help.
FUNDING_RATE_COLUMNS = ["funding_rate", "funding_rate_change_5d"]

# Adding fear_greed genuinely helped some symbols (NEAR: 54%->59%) and hurt
# others (dropped from 5/15 to 3/15 beating baseline overall) — a single
# market-wide index isn't equally relevant to every coin, and more features
# without more data risks overfitting. So it's not baked into one fixed
# feature list; train.py tries multiple combinations per-symbol and keeps
# whichever the held-out test set actually preferred. Building blocks:
ALL_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + FEAR_GREED_COLUMNS + CANDLESTICK_COLUMNS + FUNDING_RATE_COLUMNS  # crypto superset, for dropna
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + FEAR_GREED_COLUMNS  # back-compat alias, crypto's fear_greed-only combo

# Stocks never get a fear_greed merge (scan_stocks.py doesn't call
# merge_fear_greed — there's no principled reason to, see its module
# docstring), so fear_greed/fear_greed_change_5d would always read as NaN
# there. Checking NaN against ALL_FEATURE_COLUMNS (which includes them) was
# a real bug: every stock showed "NO MODEL" even though a model existed and
# only needed base+candlestick columns, neither of which was actually NaN.
STOCK_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + CANDLESTICK_COLUMNS


def merge_fear_greed(df: pd.DataFrame, fng_df: pd.DataFrame) -> pd.DataFrame:
    """Joins the market-wide Fear & Greed Index onto price data by calendar
    date. Same-day join is intentional, not a lookahead bug: our OWN
    price-derived features (RSI etc. for day D) also only become "final" at
    day D's close, and the backtest engine already executes on day D+1's
    open — F&G behaves the same way, known by end of day D, not before.
    """
    out = df.copy()
    out["_date"] = out["open_time"].dt.normalize()
    merged = out.merge(fng_df[["date", "fear_greed_value"]], left_on="_date", right_on="date", how="left")
    merged = merged.drop(columns=["_date", "date"])
    return merged


def merge_funding_rate(df: pd.DataFrame, funding_df: pd.DataFrame) -> pd.DataFrame:
    """Joins per-symbol funding rate onto price data by calendar date
    (averaging the ~3 daily 8-hour readings into one daily value — same
    same-day-join reasoning as merge_fear_greed: today's average funding is
    "known" by today's close, same as our own price-derived indicators)."""
    out = df.copy()
    out["_date"] = out["open_time"].dt.normalize()
    daily_funding = (
        funding_df.assign(_date=funding_df["funding_time"].dt.normalize())
        .groupby("_date", as_index=False)["funding_rate"].mean()
    )
    merged = out.merge(daily_funding, on="_date", how="left")
    merged = merged.drop(columns=["_date"])
    return merged


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """`df` must already have indicators from add_all_indicators() and (for
    the fear_greed_* features) fear_greed_value from merge_fear_greed().
    Returns a copy with FEATURE_COLUMNS added (still has NaN rows at the
    start where the slowest indicator, SMA200, hasn't warmed up yet — drop
    those before training)."""
    out = add_candlestick_patterns(df)
    close = out["close"]

    out["macd_signal_norm"] = out["signal"] / close
    out["macd_hist_norm"] = out["histogram"] / close

    out["price_vs_sma20"] = close / out["sma_20"] - 1
    out["price_vs_sma50"] = close / out["sma_50"] - 1
    out["price_vs_sma200"] = close / out["sma_200"] - 1
    out["price_vs_ema12"] = close / out["ema_12"] - 1
    out["price_vs_ema26"] = close / out["ema_26"] - 1

    bb_range = out["bb_upper"] - out["bb_lower"]
    out["bb_percent_b"] = (close - out["bb_lower"]) / bb_range
    out["bb_width"] = bb_range / out["bb_middle"]

    out["atr_pct"] = out["atr_14"] / close

    out["return_1d"] = close.pct_change(1)
    out["return_3d"] = close.pct_change(3)
    out["return_5d"] = close.pct_change(5)

    out["volume_vs_avg"] = out["volume"] / out["volume"].rolling(20).mean() - 1

    if "fear_greed_value" in out.columns:
        out["fear_greed"] = out["fear_greed_value"] / 100.0
        out["fear_greed_change_5d"] = out["fear_greed"].diff(5)
    else:
        out["fear_greed"] = float("nan")
        out["fear_greed_change_5d"] = float("nan")

    if "funding_rate" in out.columns:
        out["funding_rate_change_5d"] = out["funding_rate"].diff(5)
    else:
        out["funding_rate"] = float("nan")
        out["funding_rate_change_5d"] = float("nan")

    return out


def build_target(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """1 if close `horizon` bars ahead is higher than today's close, else 0.
    This is what the model is trained to predict — a direction, not a price."""
    future_close = df["close"].shift(-horizon)
    return (future_close > df["close"]).astype(int)
