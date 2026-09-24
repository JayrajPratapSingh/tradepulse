"""Builds the per-pick detail view shown in the dashboard's click-through
dialog: why the pick looks good, what could go wrong, and the timing to act
on it. Every sentence here is derived from data the scanner already
computed (risk percentile, the model's own honest test accuracy, trend
alignment) — nothing new is predicted here, this just explains the pick
that's already on the card in plain language.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd


def _trend_aligned(row: pd.Series) -> bool:
    return (row["direction"] == "UP" and row.get("trend") == "UP") or (
        row["direction"] == "DOWN" and row.get("trend") == "DOWN"
    )


def _rule_signal_aligned(row: pd.Series) -> bool:
    rsi_sig = row.get("rsi_signal_today", "HOLD")
    trend_sig = row.get("trend_signal_today", "HOLD")
    wants_buy = row["direction"] == "UP"
    fired = (rsi_sig != "HOLD") or (trend_sig != "HOLD")
    if not fired:
        return False
    sig = rsi_sig if rsi_sig != "HOLD" else trend_sig
    return (wants_buy and "BUY" in str(sig)) or (not wants_buy and "SELL" in str(sig))


def build_detail(row: pd.Series, lang: str) -> dict:
    """Returns {good: [str], warnings: [str], timing: [str], track_record: str}."""
    is_hi = lang == "hi"
    market = row.get("market", "")
    is_nse = market == "NSE Stock"
    today_is_friday = datetime.now().weekday() == 4

    good = []
    conf_pct = row["confidence"]
    if is_hi:
        good.append(f"Model **{conf_pct:.0%} confident** hai {row['direction']} direction mein — ye is symbol ke model ka apna honest backtested accuracy pass karne ke baad hi dikhaya gaya hai.")
    else:
        good.append(f"Model is **{conf_pct:.0%} confident** in the {row['direction']} direction — only shown because this symbol's model already beat its own honest backtested baseline.")

    if _trend_aligned(row):
        good.append(
            "Longer-term trend (price vs 200-day average) **confirms** this direction — not just a short-term call against the grain."
            if not is_hi else
            "Longer-term trend (price vs 200-day average) is bhi **isi direction mein confirm** kar raha hai — sirf short-term call nahi hai jo trend ke against ho."
        )
    else:
        good.append(
            "Note: this is against the longer-term trend — treat it as a shorter-term call, not a trend-following one."
            if not is_hi else
            "Note: ye longer-term trend ke **against** hai — ise short-term call samjho, trend-following nahi."
        )

    if _rule_signal_aligned(row):
        good.append(
            "A rule-based signal (RSI/trend crossover) fired in the SAME direction today — two independent methods agree."
            if not is_hi else
            "Ek rule-based signal (RSI/trend crossover) bhi aaj **usi direction** mein fire hua hai — do independent methods agree kar rahe hain."
        )

    warnings = []
    risk_level = row.get("risk_level", "UNKNOWN")
    risk_pct = row.get("risk_percentile")
    if risk_level == "HIGH":
        warnings.append("Risk is HIGH — this pick should not even be showing; treat as a bug if you see this." if not is_hi else "Risk HIGH hai — ye pick dikhna hi nahi chahiye tha; agar dikh raha hai to bug hai.")
    elif risk_pct is not None:
        # risk_pct is the fraction of the last 90 days with LOWER volatility than
        # today — report it directly (higher-than-X-percent-of-days), not the
        # "(1-pct) top%" inversion apply_risk_gate uses, which only reads
        # correctly when pct is already close to 1 (the HIGH-risk case above).
        pctile = risk_pct * 100
        if not is_hi:
            warnings.append(
                f"Today's volatility is higher than {pctile:.0f}% of this symbol's last 90 days "
                f"({'on the calmer side' if pctile < 40 else 'on the more active side' if pctile > 60 else 'fairly typical'} for this symbol)."
            )
        else:
            warnings.append(
                f"Aaj ki volatility is symbol ke pichhle 90 din ke {pctile:.0f}% din se zyada hai "
                f"({'thoda shant side pe' if pctile < 40 else 'thoda zyada active side pe' if pctile > 60 else 'fairly typical'} is symbol ke liye)."
            )

    test_acc = row.get("ml_test_accuracy")
    baseline = row.get("ml_baseline")
    if test_acc is not None and baseline is not None:
        edge = test_acc - baseline
        if not is_hi:
            warnings.append(
                f"This model's honest edge over baseline is modest: {test_acc:.0%} accuracy vs {baseline:.0%} baseline "
                f"(+{edge:.0%}). Don't oversize the position on this alone — see README's 'Honest results'."
            )
        else:
            warnings.append(
                f"Is model ka honest edge baseline se modest hai: {test_acc:.0%} accuracy vs {baseline:.0%} baseline "
                f"(+{edge:.0%}). Isi ek signal pe bahut bada position mat lo — README ka 'Honest results' dekho."
            )

    if is_nse and today_is_friday:
        warnings.append(
            "It's Friday — 'tomorrow' for this stock means Monday. That's a 3-day hold with weekend news/gap risk the system doesn't model. Extra caution."
            if not is_hi else
            "Aaj Friday hai — is stock ke liye 'kal' ka matlab Monday hai. Ye 3-din ka hold hai, weekend gap-risk ke saath jo system model nahi karta. Extra caution rakho."
        )

    warnings.append(
        "Direction only — not magnitude or timing. If trading options, treat this as a directional lean, not a ready-made trade (premium decay, strike, and expiry all matter and aren't modeled here)."
        if not is_hi else
        "Sirf DIRECTION hai — magnitude ya timing nahi. Agar options trade karte ho, ise directional lean samjho, ready-made trade nahi (premium decay, strike, expiry sab matter karte hain, ye system unhe model nahi karta)."
    )

    if not is_hi:
        timing = [
            "**Enter**: around now, today — this is when the signal is fresh.",
            "**Hold**: overnight.",
            f"**Exit / review**: {'Monday (market closed over the weekend)' if (is_nse and today_is_friday) else 'tomorrow'}, when the next signal comes in.",
        ]
        track_record = (
            f"Backtested accuracy: **{test_acc:.0%}** vs baseline **{baseline:.0%}** (held-out test set, never seen during training)."
            if test_acc is not None else "No track record data available."
        )
    else:
        timing = [
            "**Enter**: abhi, aaj — signal fresh hai isi waqt.",
            "**Hold**: overnight.",
            f"**Exit / review**: {'Monday ko (market weekend mein band rehta hai)' if (is_nse and today_is_friday) else 'kal'}, jab agla signal aaye.",
        ]
        track_record = (
            f"Backtested accuracy: **{test_acc:.0%}** vs baseline **{baseline:.0%}** (held-out test set, training ke waqt kabhi nahi dekha gaya)."
            if test_acc is not None else "Track record data available nahi hai."
        )

    return {"good": good, "warnings": warnings, "timing": timing, "track_record": track_record}
