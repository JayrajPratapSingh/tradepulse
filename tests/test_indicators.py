"""Regression test: our hand-written indicators (src/features/indicators.py)
must match the independently-maintained `ta` library exactly on real market
data. Requires the `ta` package (dev-only — not a runtime dependency of the
app, see requirements-dev.txt) and cached data from fetch_binance.py.

Run: venv/Scripts/python.exe -m pytest tests/ -v
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
import ta as ta_lib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features.indicators import rsi, macd, sma, ema, bollinger_bands, atr  # noqa: E402

DATA_PATH = Path(__file__).resolve().parents[1] / "data_cache" / "BTCUSDT_1d.csv"
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def df():
    if not DATA_PATH.exists():
        pytest.skip(f"No cached data at {DATA_PATH} — run fetch_binance.py first")
    return pd.read_csv(DATA_PATH)


def max_diff(a: pd.Series, b: pd.Series) -> float:
    return (a - b).abs().dropna().max()


def test_sma_matches_reference(df):
    assert max_diff(sma(df["close"], 20), df["close"].rolling(20).mean()) < TOLERANCE


def test_ema_matches_reference(df):
    theirs = ta_lib.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    assert max_diff(ema(df["close"], 20), theirs) < TOLERANCE


def test_rsi_matches_reference(df):
    theirs = ta_lib.momentum.RSIIndicator(df["close"], window=14).rsi()
    assert max_diff(rsi(df["close"], 14), theirs) < TOLERANCE


def test_macd_matches_reference(df):
    mine = macd(df["close"])
    ref = ta_lib.trend.MACD(df["close"])
    assert max_diff(mine["macd"], ref.macd()) < TOLERANCE
    assert max_diff(mine["signal"], ref.macd_signal()) < TOLERANCE


def test_bollinger_bands_match_reference(df):
    mine = bollinger_bands(df["close"])
    ref = ta_lib.volatility.BollingerBands(df["close"])
    assert max_diff(mine["bb_upper"], ref.bollinger_hband()) < TOLERANCE
    assert max_diff(mine["bb_lower"], ref.bollinger_lband()) < TOLERANCE


def test_atr_matches_reference(df):
    mine = atr(df.rename(columns=str.lower))
    ref = ta_lib.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"], window=14
    ).average_true_range()
    assert max_diff(mine, ref) < TOLERANCE
