"""Turns a scan's actionable ML signals into a ranked, plain-language "Top
Picks" summary. The full per-symbol table is comprehensive but requires
comparing rows yourself to find the best opportunity and translate UP/DOWN
into an options bias — this does that once, consistently, for both the
crypto and stock scanners (and the Telegram message they both feed).

Only symbols that already passed BOTH gates (ML quality gate in
get_ml_verdict, risk gate in risk/risk_gate.py) reach here — a HIGH-risk or
UNRELIABLE-model symbol never shows up as a "top pick" no matter how
tempting its raw prediction looked.
"""
from __future__ import annotations

import pandas as pd

DIRECTION_TO_OPTION_BIAS = {"UP": "CALL", "DOWN": "PUT"}


def top_picks(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Ranks actionable (non-risk-gated) ML signals by confidence in the
    CALLED direction, highest first."""
    actionable = df[df["ml_verdict"].astype(str).str.startswith("ML:")].copy()
    if actionable.empty:
        return actionable

    direction = actionable["ml_verdict"].str.extract(r"ML: (UP|DOWN)")[0]
    # ml_confidence holds raw proba_up (probability of UP); recompute
    # confidence-in-the-called-direction so it matches what ml_verdict's own
    # text already says (see scanner/scan.py's confidence-display fix).
    confidence = actionable["ml_confidence"].where(direction == "UP", 1 - actionable["ml_confidence"])

    actionable["direction"] = direction
    actionable["confidence"] = confidence
    actionable["option_bias"] = direction.map(DIRECTION_TO_OPTION_BIAS)
    return actionable.sort_values("confidence", ascending=False).head(n)


def format_top_picks(df: pd.DataFrame, n: int = 3, label: str = "") -> str:
    picks = top_picks(df, n)
    suffix = f" ({label})" if label else ""
    if picks.empty:
        return f"No actionable, risk-safe picks today{suffix}."

    lines = [f"Top {len(picks)} pick(s) today{suffix}:"]
    for _, row in picks.iterrows():
        lines.append(
            f"  {row['symbol']}: {row['direction']} -> options bias {row['option_bias']} "
            f"({row['confidence']:.0%} confidence, risk {row['risk_level']})"
        )
    return "\n".join(lines)
