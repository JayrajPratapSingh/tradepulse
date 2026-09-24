"""Pipeline entrypoint: fetch real data -> indicators -> RSI signals -> backtest.

Run: venv/Scripts/python.exe src/main.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.fetch_binance import fetch_and_cache
from features.indicators import add_all_indicators
from signals.rsi_strategy import generate_rsi_signals
from signals.rsi_trend_strategy import generate_rsi_trend_signals
from backtest.engine import run_backtest


def report(name: str, df, signals, fee_pct: float = 0.001):
    result = run_backtest(df, signals, fee_pct=fee_pct, initial_capital=10_000.0)
    summary = result.summary(fee_pct=fee_pct)

    print(f"\n=== {name} ===")
    if summary["num_trades"] == 0:
        print("No closed trades in this window.")
        return
    print(f"Trades:              {summary['num_trades']}")
    print(f"Win rate:            {summary['win_rate']:.1%}")
    print(f"Avg return/trade:    {summary['avg_return_per_trade']:.2%}")
    print(f"Total return:        {summary['total_return']:.2%}")
    print(f"Max drawdown:        {summary['max_drawdown']:.2%}")


def main(symbol: str = "BTCUSDT", interval: str = "1d", limit: int = 1000):
    print(f"Fetching {limit} {interval} candles for {symbol}...")
    df = fetch_and_cache(symbol, interval, limit)
    print(f"  -> {len(df)} candles, {df['open_time'].iloc[0]} to {df['open_time'].iloc[-1]}")

    df = add_all_indicators(df)

    report("RSI(14) mean-reversion (v1)", df, generate_rsi_signals(df))
    report("RSI(14) + SMA200 trend filter (v2)", df, generate_rsi_trend_signals(df))

    buy_hold_return = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    print(f"\nBuy & hold (baseline for comparison): {buy_hold_return:.2%}")


if __name__ == "__main__":
    main()
