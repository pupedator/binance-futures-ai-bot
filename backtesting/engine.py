"""
backtesting/engine.py
----------------------
Event-driven backtesting engine.

Design
------
* Iterates over a historical feature DataFrame one candle at a time.
* At each step it feeds the previous SEQUENCE_LENGTH candles into the
  model to generate a signal, then simulates order execution.
* Tracks equity, open positions, and trade log.
* Slippage and commission are configurable.

Usage
-----
    engine = BacktestEngine(model, processor, df_features)
    result = engine.run()
    metrics = BacktestMetrics(result).compute()
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from config.settings import (
    SEQUENCE_LENGTH, SIGNAL_THRESHOLD,
    STOP_LOSS_ATR_MULT, TAKE_PROFIT_ATR_MULT,
    RISK_PER_TRADE_PCT, DEFAULT_LEVERAGE, SLIPPAGE_BPS,
    MAX_OPEN_POSITIONS,
)
from models.lstm_model import LSTMModel
from models.ensemble import EnsembleModel
from data.processor import DataProcessor

logger = logging.getLogger(__name__)

_COMMISSION_TAKER = 0.0004   # 0.04 % per side (Binance Futures taker fee)


@dataclass
class BacktestTrade:
    symbol:      str
    side:        str          # "LONG" / "SHORT"
    entry_idx:   int
    exit_idx:    int
    entry_price: float
    exit_price:  float
    qty:         float
    pnl:         float
    exit_reason: str          # "TP" / "SL" / "SIGNAL" / "EOD"


@dataclass
class BacktestResult:
    equity_curve: np.ndarray
    trades:       List[BacktestTrade] = field(default_factory=list)
    initial_equity: float = 10_000.0


class BacktestEngine:

    def __init__(self,
                 model: LSTMModel,
                 processor: DataProcessor,
                 df: pd.DataFrame,
                 symbol: str = "BACKTEST",
                 initial_equity: float = 10_000.0,
                 commission: float = _COMMISSION_TAKER,
                 slippage_bps: float = SLIPPAGE_BPS):
        """
        Parameters
        ----------
        model     : fitted LSTMModel
        processor : fitted DataProcessor (with scaler)
        df        : feature DataFrame from FeatureEngineer (chronological)
        """
        self.model      = model
        self.processor  = processor
        self.df         = df.reset_index(drop=True)
        self.symbol     = symbol
        self.equity     = initial_equity
        self.initial_equity = initial_equity
        self.commission = commission
        self.slippage   = slippage_bps / 10_000
        self.ensemble   = EnsembleModel()

    def run(self) -> BacktestResult:
        scaled = self.processor.transform(self.df)
        n      = len(self.df)
        equity_curve = np.full(n, np.nan)
        trades: List[BacktestTrade] = []

        open_pos: Optional[dict] = None   # tracks the single open position

        for i in range(SEQUENCE_LENGTH, n):
            equity_curve[i] = self.equity

            # ── Check SL / TP on existing position ──────────────────────────
            if open_pos is not None:
                row = self.df.iloc[i]
                pnl, reason = self._check_exit(open_pos, row, i)
                if pnl is not None:
                    self.equity += pnl
                    trades.append(BacktestTrade(
                        symbol=self.symbol,
                        side=open_pos["side"],
                        entry_idx=open_pos["entry_idx"],
                        exit_idx=i,
                        entry_price=open_pos["entry_price"],
                        exit_price=row["close"],
                        qty=open_pos["qty"],
                        pnl=round(pnl, 4),
                        exit_reason=reason,
                    ))
                    open_pos = None
                    continue

            # ── Generate signal ───────────────────────────────────────────────
            if open_pos is None:
                seq        = scaled[i - SEQUENCE_LENGTH: i]
                direction, confidence = self.model.predict_last(
                    seq[np.newaxis])

                last_row   = self.df.iloc[i - 1]
                ens_signal = self.ensemble.aggregate(direction, confidence, last_row)

                if ens_signal.direction == 0:
                    continue
                if ens_signal.confidence < SIGNAL_THRESHOLD:
                    continue

                # ── Simulate entry ─────────────────────────────────────────────
                atr         = float(last_row.get("atr", 0))
                close_price = float(last_row["close"])
                if atr <= 0 or close_price <= 0:
                    continue

                slip_factor = 1 + self.slippage if ens_signal.direction == 1 \
                              else 1 - self.slippage
                entry_price = close_price * slip_factor

                # Size
                risk_usdt   = self.equity * RISK_PER_TRADE_PCT
                stop_dist   = atr * STOP_LOSS_ATR_MULT
                qty         = risk_usdt / stop_dist
                max_qty     = (self.equity * DEFAULT_LEVERAGE) / entry_price
                qty         = min(qty, max_qty)
                if qty <= 0:
                    continue

                side = "LONG" if ens_signal.direction == 1 else "SHORT"
                sl   = (entry_price - atr * STOP_LOSS_ATR_MULT
                        if side == "LONG"
                        else entry_price + atr * STOP_LOSS_ATR_MULT)
                tp   = (entry_price + atr * TAKE_PROFIT_ATR_MULT
                        if side == "LONG"
                        else entry_price - atr * TAKE_PROFIT_ATR_MULT)

                # Commission on entry
                self.equity -= qty * entry_price * self.commission

                open_pos = {
                    "side":        side,
                    "entry_idx":   i,
                    "entry_price": entry_price,
                    "qty":         qty,
                    "sl":          sl,
                    "tp":          tp,
                }

        # Close any remaining position at last candle
        if open_pos is not None:
            last_price = float(self.df.iloc[-1]["close"])
            pnl, _     = self._realise_pnl(open_pos, last_price, "EOD")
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
        # Forward-fill equity curve
        equity_series = pd.Series(equity_curve).ffill().bfill()

        logger.info("Backtest complete: %d trades, final equity=%.2f",
                    len(trades), self.equity)
        return BacktestResult(
            equity_curve=equity_series.values,
            trades=trades,
            initial_equity=self.initial_equity,
        )

    def _check_exit(self, pos: dict, row: pd.Series, idx: int):
        """Returns (pnl, reason) or (None, None)."""
        high  = float(row.get("high", row["close"]))
        low   = float(row.get("low",  row["close"]))
        close = float(row["close"])

        if pos["side"] == "LONG":
            if low  <= pos["sl"]:
                return self._realise_pnl(pos, pos["sl"],  "SL")
            if high >= pos["tp"]:
                return self._realise_pnl(pos, pos["tp"],  "TP")
        else:
            if high >= pos["sl"]:
                return self._realise_pnl(pos, pos["sl"],  "SL")
            if low  <= pos["tp"]:
                return self._realise_pnl(pos, pos["tp"],  "TP")
        return None, None

    def _realise_pnl(self, pos: dict, exit_price: float,
                     reason: str):
        sign = 1 if pos["side"] == "LONG" else -1
        pnl  = sign * (exit_price - pos["entry_price"]) * pos["qty"]
        pnl -= pos["qty"] * exit_price * self.commission   # exit commission
        return pnl, reason
