"""Same idea as scanner/scan.py, but for NSE stocks via Yahoo Finance
instead of crypto via Binance. Differences, deliberate, not oversights:
  - No Fear & Greed candidate: it's a crypto-specific index (verified earlier
    on RELIANCE.NS that it can win the base-vs-+FG comparison by fitting
    noise, not genuine signal, on an asset class it has no causal link to)
    — so stock models only choose between base and +candlestick
    (ml/train.py's STOCK_CANDIDATE_SETS), never +fear_greed.
  - No news sentiment: the Cointelegraph RSS feed (news/fetch_news.py) is
    crypto-only; an Indian-stock news source would be a separate build.
  - Daily only: free intraday NSE data isn't available this way (would need
    a paid broker API, e.g. Zerodha Kite Connect).

Run: venv/Scripts/python.exe src/stocks/scan_stocks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from data.fetch_yfinance import fetch_and_cache_stock
from features.indicators import add_all_indicators
from signals.rsi_strategy import generate_rsi_signals
from signals.rsi_trend_strategy import generate_rsi_trend_signals
from ml.feature_engineering import STOCK_FEATURE_COLUMNS, build_features
from ml.train import model_path
from risk.risk_gate import assess_risk, apply_risk_gate
from reporting.top_picks import format_top_picks
from ml.prediction_log import apply_drift_gate

# A liquid NSE large-cap basket — same role DEFAULT_SYMBOLS plays for crypto.
DEFAULT_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS", "LT.NS",
    "HINDUNILVR.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "ASIANPAINT.NS",
]

WEAK_SIGNAL_BAND = 0.05
INTERVAL = "1d"  # stock models are saved under this interval key too


def get_ml_verdict(symbol: str, latest_features: pd.Series) -> dict:
    path = model_path(symbol, INTERVAL)
    if not path.exists():
        return {"ml_verdict": "NO MODEL", "ml_confidence": None}

    artifact = joblib.load(path)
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

    model_features = latest_features[artifact["feature_columns"]]
    proba_up = artifact["model"].predict_proba(model_features.to_frame().T)[0, 1]
    if abs(proba_up - 0.5) < WEAK_SIGNAL_BAND:
        return {"ml_verdict": f"WEAK SIGNAL ({proba_up:.0%} up) - SKIP TODAY", "ml_confidence": proba_up, **model_meta}

    direction = "UP" if proba_up > 0.5 else "DOWN"
    # Confidence in the CALLED direction, not raw proba_up — see scanner/scan.py
    # for the same fix and why it matters (a low proba_up is a STRONG DOWN call).
    confidence = proba_up if direction == "UP" else 1 - proba_up
    return {
        "ml_verdict": f"ML: {direction} ({confidence:.0%} confidence)",
        "ml_confidence": proba_up,
        **model_meta,
    }


def scan_stock(symbol: str, period: str = "2y") -> dict | None:
    try:
        df = add_all_indicators(fetch_and_cache_stock(symbol, period=period, interval=INTERVAL))
    except (ValueError, Exception) as err:  # noqa: BLE001 — bad ticker, delisted, no data: skip, don't crash the scan
        print(f"  -> {symbol} failed ({err}), skipping")
        return None

    if len(df) < 210:
        return None

    rsi_signal = generate_rsi_signals(df).iloc[-1]
    trend_signal = generate_rsi_trend_signals(df).iloc[-1]

    last = df.iloc[-1]
    uptrend = last["close"] > last["sma_200"]
    bb_range = last["bb_upper"] - last["bb_lower"]
    percent_b = (last["close"] - last["bb_lower"]) / bb_range if bb_range else None

    feat_df = build_features(df)
    latest_features = feat_df[STOCK_FEATURE_COLUMNS].iloc[-1]
    ml = (
        {"ml_verdict": "NO MODEL", "ml_confidence": None}
        if latest_features.isna().any()
        else get_ml_verdict(symbol, latest_features)
    )

    risk = assess_risk(df)
    ml["ml_verdict"] = apply_risk_gate(ml["ml_verdict"], risk)
    ml["ml_verdict"] = apply_drift_gate(ml["ml_verdict"], symbol, ml.get("ml_test_accuracy"))

    return {
        "symbol": symbol,
        "close": last["close"],
        "rsi_14": last["rsi_14"],
        "trend": "UP" if uptrend else "DOWN",
        "bb_percent_b": percent_b,
        "risk_level": risk["risk_level"],
        "risk_percentile": risk["risk_percentile"],
        "rsi_signal_today": rsi_signal,
        "trend_signal_today": trend_signal,
        **ml,
    }


def scan_stocks(symbols: list[str] = None) -> pd.DataFrame:
    symbols = symbols or DEFAULT_STOCKS
    rows = []
    for symbol in symbols:
        print(f"Scanning {symbol}...")
        result = scan_stock(symbol)
        if result is not None:
            rows.append(result)
    return pd.DataFrame(rows)


def main():
    df = scan_stocks()
    if df.empty:
        print("No results.")
        return

    pd.set_option("display.width", 140)

    print("\n=== TOP PICKS ===")
    print(format_top_picks(df))

    print("\n=== NSE stock scan (sorted by RSI, most oversold first) ===")
    print(df.sort_values("rsi_14")[
        ["symbol", "close", "rsi_14", "trend", "risk_level", "rsi_signal_today", "trend_signal_today", "ml_verdict"]
    ].to_string(index=False))

    actionable_ml = df[df["ml_verdict"].astype(str).str.startswith("ML:")]
    print(f"\n=== Actionable ML signals ({len(actionable_ml)}) ===")
    if actionable_ml.empty:
        print("None — every model is either unreliable, missing, or unsure today.")
    else:
        print(actionable_ml[["symbol", "ml_verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
