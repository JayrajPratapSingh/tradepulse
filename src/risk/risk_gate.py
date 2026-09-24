"""Volatility-based risk gate: flags when TODAY's volatility (ATR% — already
computed in features/indicators.py) is abnormally high relative to that same
symbol's own recent history. This sits ON TOP of the ML quality gate
(scanner/scan.py's UNRELIABLE MODEL check) as a second, independent layer —
a model can be individually well-validated and still be a bad idea to act on
on a specific day where the market is unusually volatile (wider stop-losses
needed, bigger slippage, higher chance of a violent move either direction).

Percentile-based, not a fixed threshold — "high volatility" means relative
to what's NORMAL for THIS specific symbol (a stock or a stablecoin-adjacent
coin having a normal day would have much smaller absolute ATR% than BTC
having a normal day), which a fixed cutoff can't capture correctly.
"""
from __future__ import annotations

import pandas as pd

HIGH_RISK_PERCENTILE = 0.90  # today's volatility is in the top 10% of the lookback window
LOOKBACK = 90


def assess_risk(df: pd.DataFrame, lookback: int = LOOKBACK, high_pctile: float = HIGH_RISK_PERCENTILE) -> dict:
    """`df` must have an `atr_pct` column already (features/feature_engineering
    computes it) or `atr_14`+`close` to derive it. Returns the risk level for
    the LAST row relative to the preceding `lookback` rows (today isn't
    compared against itself — it's compared against the days before it)."""
    if "atr_pct" in df.columns:
        atr_pct = df["atr_pct"]
    else:
        atr_pct = df["atr_14"] / df["close"]

    recent = atr_pct.tail(lookback + 1)
    if len(recent) < 20:  # not enough history for a meaningful percentile
        return {"risk_level": "UNKNOWN", "risk_percentile": None, "atr_pct_today": float(atr_pct.iloc[-1])}

    today = recent.iloc[-1]
    history = recent.iloc[:-1]  # everything EXCEPT today
    percentile = (history < today).mean()

    if percentile >= high_pctile:
        level = "HIGH"
    elif percentile <= 1 - high_pctile:
        level = "LOW"
    else:
        level = "NORMAL"

    return {
        "risk_level": level,
        "risk_percentile": percentile,
        "atr_pct_today": float(today),
    }


def apply_risk_gate(verdict: str, risk: dict) -> str:
    """Overrides an otherwise-actionable ML verdict with a risk warning when
    volatility is HIGH — the model's own accuracy doesn't account for
    today's specific conditions, so a validated model can still be a bad bet
    on an abnormally volatile day."""
    if risk["risk_level"] == "HIGH" and verdict.startswith("ML:"):
        pct = risk["risk_percentile"]
        return f"HIGH RISK TODAY (volatility top {(1 - pct) * 100:.0f}%) - SKIP, was: {verdict}"
    return verdict
