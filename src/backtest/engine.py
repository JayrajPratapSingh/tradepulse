"""Honest backtest engine for a simple long-only strategy.

Deliberately avoids the two most common beginner backtesting mistakes:
  1. Lookahead bias — a signal computed from bar N's close is executed at
     bar N+1's OPEN, not bar N's own close. You can't actually trade at a
     price the instant it's used to generate the signal.
  2. Ignoring costs — a fee is charged on both entry and exit. A strategy
     that only "wins" before fees isn't actually a strategy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None

    @property
    def is_open(self) -> bool:
        return self.exit_price is None

    def return_pct(self, fee_pct: float) -> float | None:
        if self.exit_price is None:
            return None
        gross = (self.exit_price - self.entry_price) / self.entry_price
        return gross - 2 * fee_pct  # fee charged on both entry and exit


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)

    @property
    def closed_trades(self) -> list[Trade]:
        return [t for t in self.trades if not t.is_open]

    def summary(self, fee_pct: float) -> dict:
        closed = self.closed_trades
        if not closed:
            return {"num_trades": 0}

        returns = [t.return_pct(fee_pct) for t in closed]
        wins = [r for r in returns if r > 0]

        equity = self.equity_curve
        running_max = equity.cummax()
        drawdown = (equity - running_max) / running_max
        max_drawdown = drawdown.min()

        total_return = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) else None

        return {
            "num_trades": len(closed),
            "win_rate": len(wins) / len(closed),
            "avg_return_per_trade": sum(returns) / len(returns),
            "total_return": total_return,
            "max_drawdown": max_drawdown,
        }


def run_backtest(
    df: pd.DataFrame,
    signals: pd.Series,
    fee_pct: float = 0.001,
    initial_capital: float = 10_000.0,
) -> BacktestResult:
    """Long-only: BUY opens a position (if flat), SELL closes it (if open).
    Signal on row i executes at row i+1's open — never at row i's own close.
    """
    trades: list[Trade] = []
    open_trade: Trade | None = None
    equity = initial_capital
    equity_curve = []

    for i in range(len(df) - 1):
        exec_time = df["open_time"].iloc[i + 1]
        exec_price = df["open"].iloc[i + 1]
        signal = signals.iloc[i]

        if signal == "BUY" and open_trade is None:
            open_trade = Trade(entry_time=exec_time, entry_price=exec_price)
            trades.append(open_trade)
        elif signal == "SELL" and open_trade is not None:
            open_trade.exit_time = exec_time
            open_trade.exit_price = exec_price
            trade_return = open_trade.return_pct(fee_pct)
            equity *= 1 + trade_return
            open_trade = None

        # Mark-to-market equity (unrealized P&L on an open position, so the
        # equity curve/drawdown reflect real-time exposure, not just closed trades)
        if open_trade is not None:
            unrealized = (exec_price - open_trade.entry_price) / open_trade.entry_price
            equity_curve.append(equity * (1 + unrealized))
        else:
            equity_curve.append(equity)

    return BacktestResult(
        trades=trades,
        equity_curve=pd.Series(equity_curve, index=df["open_time"].iloc[1 : len(equity_curve) + 1]),
    )
