"""
backtesting/claude_engine.py
-----------------------------
Backtest engine that uses ClaudeTrader for signal generation.

Because calling Claude on every single candle would be impractical and
expensive, this engine works in two passes:

  Pass 1 — Signal sampling (API calls)
    Claude is called every *sample_every* candles.
    Between sampled points the most-recent signal is held (hold-last).

  Pass 2 — Fast simulation (no API calls)
    Iterates over all candles and applies SL / TP logic exactly like the
    standard BacktestEngine, but uses the pre-computed signals.

Cost estimate (1h candles, 500 rows, sample_every=24):
    ~21 Claude calls × ~$0.015 each ≈ $0.30 per symbol per backtest run.
    Use claude-haiku-4-5 to cut this to ~$0.003 per run.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from backtesting.engine import BacktestResult, BacktestTrade
from config.settings import (
    RISK_PER_TRADE_PCT, DEFAULT_LEVERAGE,
    STOP_LOSS_ATR_MULT, TAKE_PROFIT_ATR_MULT,
    SLIPPAGE_BPS, SIGNAL_THRESHOLD,
)

logger = logging.getLogger(__name__)

_COMMISSION = 0.0004   # 0.04 % per side (Binance Futures taker fee)


class ClaudeBacktestEngine:
    """
    Two-pass backtest using ClaudeTrader for sampled signal generation.

    Parameters
    ----------
    claude_trader   : ClaudeTrader instance (tip: use claude-haiku-4-5 here)
    df              : FeatureEngineer output DataFrame
    symbol          : symbol name (for logging)
    initial_equity  : starting equity in USDT
    sample_every    : call Claude every N candles (default 24 → ~daily on 1h)
    commission      : per-side commission rate
    slippage_bps    : assumed slippage in basis points
    """

    def __init__(
        self,
        claude_trader,
        df: pd.DataFrame,
        symbol: str = "BACKTEST",
        initial_equity: float = 10_000.0,
        sample_every: int = 24,
        commission: float = _COMMISSION,
        slippage_bps: float = SLIPPAGE_BPS,
    ):
        self.trader         = claude_trader
        self.df             = df.reset_index(drop=True)
        self.symbol         = symbol
        self.equity         = initial_equity
        self.initial_equity = initial_equity
        self.sample_every   = sample_every
        self.commission     = commission
        self.slippage       = slippage_bps / 10_000

    def run(self) -> BacktestResult:
        # ── Pass 1: sample Claude signals ─────────────────────────────────────
        logger.info(
            "Pass 1: sampling Claude signals (every %d candles) for %s …",
            self.sample_every, self.symbol,
        )
        sampled = self.trader.predict_batch_sampled(
            self.df, self.symbol, self.sample_every
        )

        # Build a full-length signal array using hold-last interpolation
        n          = len(self.df)
        directions = np.zeros(n, dtype=int)
        confs      = np.zeros(n, dtype=float)

        for idx, direction, confidence in sampled:
            # Fill from this sample point up to the next one
            directions[idx] = direction
            confs[idx]      = confidence

        # Forward-fill (hold-last)
        last_dir  = 0
        last_conf = 0.0
        for i in range(n):
            if directions[i] != 0 or confs[i] != 0:
                last_dir  = directions[i]
                last_conf = confs[i]
            else:
                directions[i] = last_dir
                confs[i]      = last_conf

        # ── Pass 2: fast simulation ────────────────────────────────────────────
        logger.info("Pass 2: running simulation for %s …", self.symbol)
        equity_curve = np.full(n, np.nan)
        trades: List[BacktestTrade] = []
        open_pos: Optional[dict]    = None

        for i in range(n):
            equity_curve[i] = self.equity

            # Check SL / TP on open position
            if open_pos is not None:
                row = self.df.iloc[i]
                pnl, reason = _check_exit(open_pos, row)
                if pnl is not None:
                    self.equity += pnl
                    trades.append(BacktestTrade(
                        symbol=self.symbol,
                        side=open_pos["side"],
                        entry_idx=open_pos["entry_idx"],
                        exit_idx=i,
                        entry_price=open_pos["entry_price"],
                        exit_price=_exit_price(open_pos, row, reason),
                        qty=open_pos["qty"],
                        pnl=round(pnl, 4),
                        exit_reason=reason,
                    ))
                    open_pos = None
                    continue

            # Try to open a new position if none is open
            if open_pos is None and i > 0:
                direction  = directions[i]
                confidence = confs[i]

                if direction == 0 or confidence < SIGNAL_THRESHOLD:
                    continue

                prev = self.df.iloc[i - 1]
                atr  = float(prev.get("atr", 0))
                if atr <= 0:
                    continue

                close_price = float(prev["close"])
                slip_factor = (1 + self.slippage) if direction == 1 \
                              else (1 - self.slippage)
                entry_price = close_price * slip_factor

                risk_usdt = self.equity * RISK_PER_TRADE_PCT
                stop_dist = atr * STOP_LOSS_ATR_MULT
                qty       = risk_usdt / stop_dist
                max_qty   = (self.equity * DEFAULT_LEVERAGE) / entry_price
                qty       = min(qty, max_qty)
                if qty <= 0:
                    continue

                side = "LONG" if direction == 1 else "SHORT"
                sl   = (entry_price - atr * STOP_LOSS_ATR_MULT
                        if side == "LONG"
                        else entry_price + atr * STOP_LOSS_ATR_MULT)
                tp   = (entry_price + atr * TAKE_PROFIT_ATR_MULT
                        if side == "LONG"
                        else entry_price - atr * TAKE_PROFIT_ATR_MULT)

                self.equity -= qty * entry_price * self.commission

                open_pos = {
                    "side":        side,
                    "entry_idx":   i,
                    "entry_price": entry_price,
                    "qty":         qty,
                    "sl":          sl,
                    "tp":          tp,
                }

        # Close any remaining position at end of data
        if open_pos is not None:
            last_price = float(self.df.iloc[-1]["close"])
            sign = 1 if open_pos["side"] == "LONG" else -1
            pnl  = sign * (last_price - open_pos["entry_price"]) * open_pos["qty"]
            pnl -= open_pos["qty"] * last_price * self.commission
            self.equity += pnl
            trades.append(BacktestTrade(
                symbol=self.symbol,
                side=open_pos["side"],
                entry_idx=open_pos["entry_idx"],
                exit_idx=n - 1,
                entry_price=open_pos["entry_price"],
                exit_price=last_price,
                qty=open_pos["qty"],
                pnl=round(pnl, 4),
                exit_reason="EOD",
            ))

        equity_curve[-1] = self.equity
        eq_series = pd.Series(equity_curve).ffill().bfill()

        logger.info(
            "ClaudeBacktest complete: %d trades, final equity=%.2f",
            len(trades), self.equity,
        )
        return BacktestResult(
            equity_curve=eq_series.values,
            trades=trades,
            initial_equity=self.initial_equity,
        )


# ─── Simulation helpers ────────────────────────────────────────────────────────

def _check_exit(pos: dict, row: pd.Series):
    high  = float(row.get("high",  row["close"]))
    low   = float(row.get("low",   row["close"]))

    if pos["side"] == "LONG":
        if low  <= pos["sl"]: return _realise(pos, pos["sl"],  "SL"), "SL"
        if high >= pos["tp"]: return _realise(pos, pos["tp"],  "TP"), "TP"
    else:
        if high >= pos["sl"]: return _realise(pos, pos["sl"],  "SL"), "SL"
        if low  <= pos["tp"]: return _realise(pos, pos["tp"],  "TP"), "TP"
    return None, None


def _realise(pos: dict, exit_price: float, _reason: str) -> float:
    sign = 1 if pos["side"] == "LONG" else -1
    pnl  = sign * (exit_price - pos["entry_price"]) * pos["qty"]
    pnl -= pos["qty"] * exit_price * _COMMISSION
    return pnl


def _exit_price(pos: dict, row: pd.Series, reason: str) -> float:
    if reason == "SL": return pos["sl"]
    if reason == "TP": return pos["tp"]
    return float(row["close"])
