"""Fetches recent crypto headlines from Cointelegraph's public RSS feed (no
API key needed — verified live, real-time). Filters headlines relevant to a
specific coin by name/symbol match.

Limitation, stated plainly: RSS only gives *recent* news (whatever's
currently in the feed, roughly the last day or two of articles) — there's no
free way to get 2.7 years of historical crypto news to match our price
history, so this powers "today's sentiment" in the scanner, not a
retrained-on-history ML feature (yet).
"""
from __future__ import annotations

import feedparser

COINTELEGRAPH_RSS = "https://cointelegraph.com/rss"

# Symbol -> names/aliases to match against headline text (case-insensitive).
COIN_ALIASES = {
    "BTCUSDT": ["bitcoin", "btc"],
    "ETHUSDT": ["ethereum", "eth", "ether"],
    "BNBUSDT": ["bnb", "binance coin"],
    "SOLUSDT": ["solana", "sol"],
    "XRPUSDT": ["xrp", "ripple"],
    "ADAUSDT": ["cardano", "ada"],
    "DOGEUSDT": ["dogecoin", "doge"],
    "AVAXUSDT": ["avalanche", "avax"],
    "DOTUSDT": ["polkadot", "dot"],
    "LINKUSDT": ["chainlink", "link"],
    "LTCUSDT": ["litecoin", "ltc"],
    "TRXUSDT": ["tron", "trx"],
    "ATOMUSDT": ["cosmos", "atom"],
    "NEARUSDT": ["near protocol", "nearusdt", " near "],
    "UNIUSDT": ["uniswap", "uni token"],
}


def fetch_recent_headlines() -> list[dict]:
    """Returns all recent entries from the feed as {title, summary, published}."""
    parsed = feedparser.parse(COINTELEGRAPH_RSS)
    return [
        {
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "published": entry.get("published", ""),
        }
        for entry in parsed.entries
    ]


def headlines_for_symbol(symbol: str, all_headlines: list[dict] = None) -> list[str]:
    """Returns title+summary text for headlines mentioning this coin."""
    aliases = COIN_ALIASES.get(symbol, [])
    if not aliases:
        return []

    all_headlines = all_headlines if all_headlines is not None else fetch_recent_headlines()
    matched = []
    for item in all_headlines:
        text = f"{item['title']} {item['summary']}".lower()
        if any(alias in text for alias in aliases):
            matched.append(item["title"])
    return matched
