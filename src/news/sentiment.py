"""VADER sentiment, extended with crypto/finance vocabulary.

Verified gap in plain VADER: "Bitcoin surges to new all-time high" scored
0.0 (neutral) — VADER's general-purpose lexicon doesn't know finance words
like "surge", "rally", "bullish". Extending its lexicon (a supported,
documented VADER feature) fixes this without a heavy dependency like
FinBERT (torch + transformers) for what's still a fairly simple use case.
This is NOT as accurate as a finance-tuned transformer model — it's VADER's
same rule-based engine with a better word list, worth knowing as a real
tradeoff, not hidden as if it were FinBERT-grade.
"""
from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_FINANCE_LEXICON = {
    # word: sentiment intensity, VADER scale is roughly -4 (most negative) to +4 (most positive)
    "surge": 2.5, "surges": 2.5, "surged": 2.5, "surging": 2.5,
    "rally": 2.3, "rallies": 2.3, "rallied": 2.3, "rallying": 2.3,
    "bullish": 2.5, "soar": 2.7, "soars": 2.7, "soared": 2.7,
    "breakout": 2.0, "adoption": 1.5, "upgrade": 1.8, "upgraded": 1.8,
    "partnership": 1.3, "outperform": 2.0, "record-high": 2.5,
    "inflow": 1.5, "inflows": 1.5, "accumulate": 1.3, "accumulation": 1.3,
    "crash": -3.0, "crashes": -3.0, "crashed": -3.0, "crashing": -3.0,
    "plunge": -2.7, "plunges": -2.7, "plunged": -2.7, "plunging": -2.7,
    "bearish": -2.5, "dump": -2.3, "dumps": -2.3, "dumped": -2.3,
    "hack": -3.0, "hacked": -3.0, "hacker": -2.0, "exploit": -2.5, "exploited": -2.5,
    "ban": -2.5, "banned": -2.5, "crackdown": -2.7, "sell-off": -2.3,
    "selloff": -2.3, "liquidation": -2.0, "liquidated": -2.0,
    "plummet": -2.7, "plummets": -2.7, "plummeted": -2.7,
    "outflow": -1.5, "outflows": -1.5, "fear": -1.8, "panic": -2.5,
    "lawsuit": -1.8, "fraud": -2.7, "scam": -2.7, "delist": -2.0, "delisted": -2.0,
}


def build_analyzer() -> SentimentIntensityAnalyzer:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(_FINANCE_LEXICON)
    return analyzer


def score_headline(analyzer: SentimentIntensityAnalyzer, headline: str) -> float:
    """Returns VADER's compound score: -1 (most negative) to +1 (most positive)."""
    return analyzer.polarity_scores(headline)["compound"]
