"""
backtesting/metrics.py
-----------------------
Computes comprehensive performance metrics from a BacktestResult.
"""

import logging
from typing import List

import numpy as np

from backtesting.engine import BacktestResult, BacktestTrade

logger = logging.getLogger(__name__)


class BacktestMetrics:

    def __init__(self, result: BacktestResult):
        self.result = result
        self.trades: List[BacktestTrade] = result.trades
        self.equity  = result.equity_curve
        self.initial = result.initial_equity

    def compute(self) -> dict:
        if not self.trades:
            return {"error": "No trades executed during backtest."}

        pnls = np.array([t.pnl for t in self.trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]

        # ── Basic stats ────────────────────────────────────────────────────────
        total_trades   = len(pnls)
        win_rate       = len(wins) / total_trades
        total_return   = (self.equity[-1] - self.initial) / self.initial
        avg_win        = float(wins.mean())    if len(wins)   else 0.0
        avg_loss       = float(losses.mean())  if len(losses) else 0.0
        profit_factor  = abs(wins.sum() / (losses.sum() + 1e-9))
        expectancy     = float(pnls.mean())

        # ── Drawdown ───────────────────────────────────────────────────────────
        peak       = np.maximum.accumulate(self.equity)
        dd         = (peak - self.equity) / (peak + 1e-9)
        max_dd     = float(dd.max())
        avg_dd     = float(dd[dd > 0].mean()) if (dd > 0).any() else 0.0

        # ── Risk-adjusted returns ──────────────────────────────────────────────
        # Approximate daily returns from candle-level equity curve
        eq = self.equity[~np.isnan(self.equity)]
        rets = np.diff(eq) / (eq[:-1] + 1e-9)
        if rets.std() > 0:
            sharpe  = float(rets.mean() / rets.std()) * np.sqrt(252)
            sortino = float(rets.mean() / (rets[rets < 0].std() + 1e-9)) * np.sqrt(252)
        else:
            sharpe = sortino = 0.0

        calmar  = total_return / (max_dd + 1e-9)

        # ── Exit breakdown ────────────────────────────────────────────────────
        exit_counts = {}
        for t in self.trades:
            exit_counts[t.exit_reason] = exit_counts.get(t.exit_reason, 0) + 1

        # ── Duration ──────────────────────────────────────────────────────────
        durations = [(t.exit_idx - t.entry_idx) for t in self.trades]
        avg_duration = float(np.mean(durations))

        return {
            "total_trades":    total_trades,
            "win_rate":        round(win_rate, 4),
            "total_return_pct":round(total_return * 100, 2),
            "total_pnl":       round(float(pnls.sum()), 2),
            "avg_win":         round(avg_win, 2),
            "avg_loss":        round(avg_loss, 2),
            "profit_factor":   round(profit_factor, 3),
            "expectancy":      round(expectancy, 4),
            "max_drawdown_pct":round(max_dd * 100, 2),
            "avg_drawdown_pct":round(avg_dd * 100, 2),
            "sharpe":          round(sharpe, 3),
            "sortino":         round(sortino, 3),
            "calmar":          round(calmar, 3),
            "avg_trade_duration_candles": round(avg_duration, 1),
            "exit_breakdown":  exit_counts,
            "final_equity":    round(float(self.equity[-1]), 2),
        }

    def print_report(self) -> None:
        m = self.compute()
        lines = [
            "",
            "╔" + "═" * 50 + "╗",
            "║        BACKTEST PERFORMANCE REPORT         ║",
            "╠" + "═" * 50 + "╣",
        ]
        for k, v in m.items():
            if k == "exit_breakdown":
                lines.append(f"║  {'exit_breakdown':<26}              ║")
                for rk, rv in v.items():
                    lines.append(f"║    {rk:<24} {rv:>6}              ║")
            else:
                lines.append(f"║  {k:<30} {str(v):>10}  ║")
        lines.append("╚" + "═" * 50 + "╝")
        print("\n".join(lines))
