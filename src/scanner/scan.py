"""Scans multiple coins and reports "today's" state for each — RSI, trend
regime, whether a fresh BUY/SELL crossover just fired, Bollinger Band
position, and (if a trained model exists) an ML verdict.

The ML verdict has a built-in quality gate: a model that didn't beat its own
baseline in honest backtesting (see ml/train_all.py) is marked UNRELIABLE and
never shown as a signal, no matter how confident today's raw prediction looks
— a bad model doesn't become trustworthy just because it sounds sure of
itself. Even a model that IS usable gets marked a WEAK/no-trade day when
today's predicted probability sits too close to 50/50.

Run: venv/Scripts/python.exe src/scanner/scan.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import requests

from data.fetch_binance import fetch_and_cache
from data.fetch_fng import fetch_and_cache_fng
from data.fetch_funding_rate import fetch_and_cache_funding_rate
from features.indicators import add_all_indicators
from signals.rsi_strategy import generate_rsi_signals
from signals.rsi_trend_strategy import generate_rsi_trend_signals
from ml.feature_engineering import ALL_FEATURE_COLUMNS, build_features, merge_fear_greed, merge_funding_rate
from ml.train import model_path
from news.fetch_news import fetch_recent_headlines, headlines_for_symbol
from news.sentiment import build_analyzer, score_headline
from risk.risk_gate import assess_risk, apply_risk_gate
from reporting.top_picks import format_top_picks
from ml.prediction_log import apply_drift_gate

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "LTCUSDT", "TRXUSDT", "ATOMUSDT", "NEARUSDT", "UNIUSDT",
]

# How close to 50/50 counts as "not confident enough to act on".
WEAK_SIGNAL_BAND = 0.05


def get_ml_verdict(symbol: str, interval: str, latest_features: pd.Series) -> dict:
    path = model_path(symbol, interval)
    if not path.exists():
        return {"ml_verdict": "NO MODEL", "ml_confidence": None}

    artifact = joblib.load(path)
    # Exposed beyond the verdict string so the dashboard's per-pick detail
    # view can show the model's own honest track record, not just today's call.
    model_meta = {
        "ml_test_accuracy": artifact["test_accuracy"],
        # Must match train.py's actual beats_baseline bar exactly (max of majority,
        # persistence, AND coin-flip 0.5) — omitting 0.5 here understated the real
        # bar the model had to clear, making its edge look bigger than it is.
        "ml_baseline": max(artifact["baseline_majority"], artifact["baseline_persistence"], 0.5),
        "ml_beats_baseline": artifact["beats_baseline"],
    }
    if not artifact["beats_baseline"]:
        return {
            "ml_verdict": f"UNRELIABLE MODEL (test acc {artifact['test_accuracy']:.0%} < baseline) - NO TRADE",
            "ml_confidence": None,
            **model_meta,
        }

    # Each symbol's model may have been trained on the base feature set or
    # +fear_greed (whichever won on that symbol's held-out test — see
    # ml/train.py train_and_evaluate_best) — use exactly the columns it
    # expects, not always the full superset.
    model_features = latest_features[artifact["feature_columns"]]
    proba_up = artifact["model"].predict_proba(model_features.to_frame().T)[0, 1]
    if abs(proba_up - 0.5) < WEAK_SIGNAL_BAND:
        return {"ml_verdict": f"WEAK SIGNAL ({proba_up:.0%} up) - SKIP TODAY", "ml_confidence": proba_up, **model_meta}

    direction = "UP" if proba_up > 0.5 else "DOWN"
    # Confidence in the CALLED direction, not raw proba_up — proba_up=0.14 means
    # 86% confident DOWN, not "14% confidence" (that read as a weak DOWN call
    # when it's actually one of the stronger ones on the board).
    confidence = proba_up if direction == "UP" else 1 - proba_up
    return {
        "ml_verdict": f"ML: {direction} ({confidence:.0%} confidence)",
        "ml_confidence": proba_up,
        **model_meta,
    }


def get_news_sentiment(symbol: str, all_headlines: list[dict], analyzer) -> dict:
    """Recent-news sentiment for this coin. Real, honest limitations, not
    hidden: (1) RSS only has the last ~1-2 days of articles, no historical
    depth — this is a "today" signal, not something the ML models were
    trained on. (2) Single source, low volume per coin — many coins get zero
    matches on a given scan, which is reported as such, not faked as neutral.
    """
    matched = headlines_for_symbol(symbol, all_headlines)
    if not matched:
        return {"news_count": 0, "news_sentiment": None}
    scores = [score_headline(analyzer, h) for h in matched]
    return {"news_count": len(matched), "news_sentiment": sum(scores) / len(scores)}


def scan_symbol(
    symbol: str,
    interval: str = "1d",
    limit: int = 300,
    all_headlines: list[dict] = None,
    analyzer=None,
    fng_df: pd.DataFrame = None,
) -> dict | None:
    try:
        df = add_all_indicators(fetch_and_cache(symbol, interval, limit))
    except requests.exceptions.HTTPError:
        return None  # symbol not listed / delisted / renamed on Binance — skip, don't crash the scan

    if len(df) < 210:  # not enough history for SMA200 to have warmed up
        return None

    rsi_signal = generate_rsi_signals(df).iloc[-1]
    trend_signal = generate_rsi_trend_signals(df).iloc[-1]

    last = df.iloc[-1]
    uptrend = last["close"] > last["sma_200"]
    bb_range = last["bb_upper"] - last["bb_lower"]
    percent_b = (last["close"] - last["bb_lower"]) / bb_range if bb_range else None

    if fng_df is not None:
        df = merge_fear_greed(df, fng_df)
    try:
        funding_df = fetch_and_cache_funding_rate(symbol)
        df = merge_funding_rate(df, funding_df)
    except Exception:  # noqa: BLE001 — no futures market for this symbol, or API hiccup; feature stays NaN
        pass
    feat_df = build_features(df)
    latest_features = feat_df[ALL_FEATURE_COLUMNS].iloc[-1]
    ml = (
        {"ml_verdict": "NO MODEL", "ml_confidence": None}
        if latest_features.isna().any()
        else get_ml_verdict(symbol, interval, latest_features)
    )

    risk = assess_risk(df)
    ml["ml_verdict"] = apply_risk_gate(ml["ml_verdict"], risk)
    ml["ml_verdict"] = apply_drift_gate(ml["ml_verdict"], symbol, ml.get("ml_test_accuracy"))

    news = (
        get_news_sentiment(symbol, all_headlines, analyzer)
        if all_headlines is not None and analyzer is not None
        else {"news_count": 0, "news_sentiment": None}
    )

    return {
        "symbol": symbol,
        "close": last["close"],
        "rsi_14": last["rsi_14"],
        "trend": "UP" if uptrend else "DOWN",
        "macd_hist": last["histogram"],
        "bb_percent_b": percent_b,
        "rsi_signal_today": rsi_signal,
        "trend_signal_today": trend_signal,
        "risk_level": risk["risk_level"],
        "risk_percentile": risk["risk_percentile"],
        **ml,
        **news,
    }


def scan(symbols: list[str] = None, interval: str = "1d") -> pd.DataFrame:
    symbols = symbols or DEFAULT_SYMBOLS

    print("Fetching recent news (once, shared across all symbols)...")
    try:
        all_headlines = fetch_recent_headlines()
    except Exception as err:  # noqa: BLE001 — news is enrichment, not core; never let it kill the scan
        print(f"  -> news fetch failed ({err}), continuing without sentiment")
        all_headlines = []
    analyzer = build_analyzer()

    print("Fetching Fear & Greed history (once, shared across all symbols)...")
    try:
        fng_df = fetch_and_cache_fng()
    except Exception as err:  # noqa: BLE001 — enrichment, not core; never let it kill the scan
        print(f"  -> Fear & Greed fetch failed ({err}), continuing without it")
        fng_df = None

    rows = []
    for symbol in symbols:
        print(f"Scanning {symbol}...")
        result = scan_symbol(symbol, interval, all_headlines=all_headlines, analyzer=analyzer, fng_df=fng_df)
        if result is not None:
            rows.append(result)
        else:
            print(f"  -> skipped (not enough data or not listed)")

    return pd.DataFrame(rows)


def main():
    df = scan()
    if df.empty:
        print("No results.")
        return

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", None)

    print("\n=== TOP PICKS ===")
    print(format_top_picks(df))

    print("\n=== Full scan (sorted by RSI, most oversold first) ===")
    print(df.sort_values("rsi_14")[
        ["symbol", "close", "rsi_14", "trend", "risk_level", "rsi_signal_today", "trend_signal_today", "ml_verdict", "news_count", "news_sentiment"]
    ].to_string(index=False))

    fresh_signals = df[(df["rsi_signal_today"] != "HOLD") | (df["trend_signal_today"] != "HOLD")]
    print(f"\n=== Fresh rule-based signals TODAY ({len(fresh_signals)}) ===")
    if fresh_signals.empty:
        print("None — no coin had a fresh BUY/SELL crossover on the most recent candle.")
    else:
        print(fresh_signals[["symbol", "rsi_14", "trend", "rsi_signal_today", "trend_signal_today"]].to_string(index=False))

    actionable_ml = df[df["ml_verdict"].str.startswith("ML:", na=False)]
    print(f"\n=== Actionable ML signals TODAY ({len(actionable_ml)}) - model beat baseline AND confident ===")
    if actionable_ml.empty:
        print("None — every model is either unreliable, has no model yet, or is unsure today.")
    else:
        print(actionable_ml[["symbol", "ml_verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
