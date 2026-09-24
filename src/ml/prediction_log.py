"""Logs every actionable prediction the scanners actually made, then later
checks it against what REALLY happened — a genuine feedback loop, not just
a one-time backtest. This is what lets the system catch its own live
mistakes: if a symbol's LIVE resolved accuracy drifts well below what its
backtest promised, live_accuracy() flags it, and the scanners (scan.py /
scan_stocks.py) suppress that symbol's signal until either it recovers or
the next retrain replaces the model — the same mistake doesn't just keep
showing up as if nothing happened.

This does NOT change how models are trained (that's still the weekly
retrain on fresh data, in retrain_all.py) — it's a monitoring/circuit-
breaker layer on top: honest, verifiable, and separate from the model
itself, so a live-accuracy problem can be caught even between retrains.

Two-phase, run daily (wired into daily_run.py):
  1. resolve_pending() — for predictions logged on a PAST date, fetch fresh
     price data and check whether the predicted direction actually happened.
  2. log_predictions() — record TODAY's actionable signals as new pending
     rows, to be resolved on some future day once the outcome is known.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

LOG_PATH = Path(__file__).resolve().parents[2] / "data_cache" / "prediction_log.csv"
COLUMNS = [
    "date", "symbol", "market", "direction", "confidence",
    "close_at_prediction", "resolved", "correct", "actual_close", "resolved_date",
]


def _load_log() -> pd.DataFrame:
    if LOG_PATH.exists():
        df = pd.read_csv(LOG_PATH, parse_dates=["date", "resolved_date"])
        return df
    return pd.DataFrame(columns=COLUMNS)


def _save_log(df: pd.DataFrame) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOG_PATH, index=False)


def log_predictions(scan_df: pd.DataFrame, market: str) -> int:
    """Logs today's actionable ("ML: ...") signals as new pending rows.
    Safe to re-run same-day (replaces today's rows for this market instead
    of duplicating, same idempotency pattern as news/log_daily_sentiment.py)."""
    if scan_df is None or scan_df.empty:
        return 0

    actionable = scan_df[scan_df["ml_verdict"].astype(str).str.startswith("ML:", na=False)]
    if actionable.empty:
        return 0

    today = pd.Timestamp(date.today())
    direction = actionable["ml_verdict"].str.extract(r"ML: (UP|DOWN)")[0]
    confidence = actionable["ml_confidence"].where(direction == "UP", 1 - actionable["ml_confidence"])

    new_rows = pd.DataFrame({
        "date": today,
        "symbol": actionable["symbol"].values,
        "market": market,
        "direction": direction.values,
        "confidence": confidence.values,
        "close_at_prediction": actionable["close"].values,
        "resolved": False,
        "correct": pd.NA,
        "actual_close": pd.NA,
        "resolved_date": pd.NaT,
    })

    log = _load_log()
    if log.empty:
        combined = new_rows
    else:
        log = log[~((log["date"] == today) & (log["market"] == market))]
        combined = pd.concat([log, new_rows], ignore_index=True)
    _save_log(combined)
    return len(new_rows)


def resolve_pending(fetch_fn, market: str | None = None) -> int:
    """For every unresolved row logged on a past date (optionally restricted
    to one `market`, since crypto and NSE stocks need different fetchers —
    see daily_run.py), fetches fresh price history for that symbol and
    checks whether the direction predicted actually happened by the next
    available bar after the prediction date. `fetch_fn(symbol) -> DataFrame`
    must return columns open_time/close (same shape data/fetch_binance.py
    and data/fetch_yfinance.py already share). Returns the number of rows
    newly resolved.
    """
    log = _load_log()
    if log.empty:
        return 0

    pending = log[log["resolved"] == False]  # noqa: E712 — pandas boolean column, `is False` doesn't match
    if market is not None:
        pending = pending[pending["market"] == market]
    if pending.empty:
        return 0

    log["correct"] = log["correct"].astype(object)
    log["resolved"] = log["resolved"].astype(object)

    resolved_count = 0
    for symbol in pending["symbol"].unique():
        try:
            price_df = fetch_fn(symbol)
        except Exception as err:  # noqa: BLE001 — a fetch failure just leaves those rows pending for next run
            print(f"  -> couldn't resolve {symbol} ({err}), will retry next run")
            continue

        price_df = price_df.copy()
        price_df["_date"] = pd.to_datetime(price_df["open_time"]).dt.normalize()
        price_df = price_df.sort_values("_date").reset_index(drop=True)

        symbol_mask = (log["symbol"] == symbol) & (log["resolved"] == False)  # noqa: E712
        if market is not None:
            symbol_mask &= log["market"] == market
        symbol_rows = log[symbol_mask]
        for idx in symbol_rows.index:
            pred_date = pd.Timestamp(log.at[idx, "date"]).normalize()
            after = price_df[price_df["_date"] > pred_date]
            if after.empty:
                continue  # next bar hasn't happened yet — leave pending, try again later
            actual_close = after.iloc[0]["close"]
            predicted_close = log.at[idx, "close_at_prediction"]
            actual_direction = "UP" if actual_close > predicted_close else "DOWN"
            correct = actual_direction == log.at[idx, "direction"]

            log.at[idx, "resolved"] = True
            log.at[idx, "correct"] = correct
            log.at[idx, "actual_close"] = actual_close
            log.at[idx, "resolved_date"] = after.iloc[0]["_date"]
            resolved_count += 1

    if resolved_count:
        _save_log(log)
    return resolved_count


MIN_RESOLVED_SAMPLES = 10  # don't judge live performance on too few data points
DEGRADED_MARGIN = 0.15  # live accuracy this far below the backtested number = suppress


def apply_drift_gate(verdict: str, symbol: str, test_accuracy: float | None) -> str:
    """The self-correction layer this module exists for: a model's backtest
    accuracy is a snapshot from whenever it was last trained. If its LIVE
    resolved predictions since then have drifted well below that number,
    something changed (market regime shift, feature drift) that a stale
    backtest can't see — suppress it now rather than wait for the next
    scheduled retrain to notice. Only acts on "ML: ..." verdicts, and only
    once enough resolved samples exist to mean anything (MIN_RESOLVED_SAMPLES).
    """
    if not verdict.startswith("ML:") or test_accuracy is None:
        return verdict
    stats = live_accuracy(symbol)
    if stats["sample_size"] < MIN_RESOLVED_SAMPLES or stats["accuracy"] is None:
        return verdict
    if stats["accuracy"] < test_accuracy - DEGRADED_MARGIN:
        return (
            f"DEGRADED (live accuracy {stats['accuracy']:.0%} over last {stats['sample_size']} "
            f"predictions, well below backtested {test_accuracy:.0%}) - SUPPRESSED, was: {verdict}"
        )
    return verdict


def live_accuracy(symbol: str, lookback: int = 30) -> dict:
    """Returns {sample_size, accuracy} over the most recent `lookback`
    RESOLVED predictions for this symbol — None accuracy if too few to mean
    anything yet."""
    log = _load_log()
    if log.empty:
        return {"sample_size": 0, "accuracy": None}

    resolved = log[(log["symbol"] == symbol) & (log["resolved"] == True)]  # noqa: E712
    if resolved.empty:
        return {"sample_size": 0, "accuracy": None}

    recent = resolved.sort_values("date").tail(lookback)
    return {"sample_size": len(recent), "accuracy": recent["correct"].mean()}
