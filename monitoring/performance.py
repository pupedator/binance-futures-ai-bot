"""
monitoring/performance.py
--------------------------
Records every trade and computes running performance metrics.
Persists trades to a CSV file so they survive restarts.
"""

import csv
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional

import numpy as np

from config.settings import TRADE_LOG_PATH, PERF_LOG_PATH

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    trade_id:    str
    symbol:      str
    side:        str       # "LONG" or "SHORT"
    qty:         float
    entry_price: float
    exit_price:  float
    pnl_usdt:    float
    open_time:   str
    close_time:  str
    duration_min: float
    signal_confidence: float = 0.0
    notes:       str = ""


class PerformanceTracker:
    """
    Appends TradeRecord rows to a CSV and computes live metrics.
    """

    def __init__(self):
        self._trades: List[TradeRecord] = []
        self._pending: dict = {}    # symbol → open trade metadata
        self._load_existing()

    # ──────────────────────────────────────────────────────────────────────────
    # Trade lifecycle
    # ──────────────────────────────────────────────────────────────────────────

    def record_open(self, symbol: str, side: str, qty: float,
                    entry_price: float, confidence: float = 0.0) -> str:
        trade_id = f"{symbol}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        self._pending[symbol] = {
            "trade_id":   trade_id,
            "side":       side,
            "qty":        qty,
            "entry_price":entry_price,
            "open_time":  datetime.utcnow().isoformat(),
            "confidence": confidence,
        }
        logger.debug("Trade opened: %s", trade_id)
        return trade_id

    def record_close(self, symbol: str, exit_price: float,
                     notes: str = "") -> Optional[TradeRecord]:
        pending = self._pending.pop(symbol, None)
        if pending is None:
            logger.warning("record_close: no pending trade for %s", symbol)
            return None

        close_time = datetime.utcnow()
        open_dt    = datetime.fromisoformat(pending["open_time"])
        duration   = (close_time - open_dt).total_seconds() / 60

        sign = 1 if pending["side"] == "LONG" else -1
        pnl  = sign * (exit_price - pending["entry_price"]) * pending["qty"]

        rec = TradeRecord(
            trade_id=pending["trade_id"],
            symbol=symbol,
            side=pending["side"],
            qty=pending["qty"],
            entry_price=pending["entry_price"],
            exit_price=exit_price,
            pnl_usdt=round(pnl, 4),
            open_time=pending["open_time"],
            close_time=close_time.isoformat(),
            duration_min=round(duration, 2),
            signal_confidence=pending["confidence"],
            notes=notes,
        )
        self._trades.append(rec)
        self._append_csv(rec)
        logger.info("Trade closed: %s  PnL=%.2f USDT", rec.trade_id, rec.pnl_usdt)
        return rec

    # ──────────────────────────────────────────────────────────────────────────
    # Metrics
    # ──────────────────────────────────────────────────────────────────────────

    def metrics(self) -> dict:
        if not self._trades:
            return {"total_trades": 0}

        pnls = np.array([t.pnl_usdt for t in self._trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        total  = len(pnls)

        win_rate   = len(wins) / total
        avg_win    = float(wins.mean())    if len(wins)   > 0 else 0.0
        avg_loss   = float(losses.mean())  if len(losses) > 0 else 0.0
        profit_factor = abs(wins.sum() / (losses.sum() + 1e-9))

        # Cumulative equity curve (assume starting equity doesn't matter for returns)
        eq_curve  = np.cumsum(pnls)
        peak      = np.maximum.accumulate(eq_curve)
        drawdowns = (peak - eq_curve) / (np.abs(peak) + 1e-9)
        max_dd    = float(drawdowns.max())

        # Sharpe (daily returns proxy)
        daily_ret = pnls / (np.abs(pnls).mean() + 1e-9)
        sharpe    = float(daily_ret.mean() / (daily_ret.std() + 1e-9)) * np.sqrt(252)

        return {
            "total_trades":    total,
            "win_rate":        round(win_rate, 4),
            "total_pnl":       round(float(pnls.sum()), 2),
            "avg_win":         round(avg_win, 2),
            "avg_loss":        round(avg_loss, 2),
            "profit_factor":   round(profit_factor, 3),
            "max_drawdown":    round(max_dd, 4),
            "sharpe":          round(sharpe, 3),
        }

    def print_summary(self) -> None:
        m = self.metrics()
        lines = [
            "═" * 45,
            "  PERFORMANCE SUMMARY",
            "═" * 45,
        ]
        for k, v in m.items():
            lines.append(f"  {k:<22} {v}")
        lines.append("═" * 45)
        print("\n".join(lines))

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    _FIELDNAMES = [f.name for f in TradeRecord.__dataclass_fields__.values()]

    def _append_csv(self, rec: TradeRecord) -> None:
        exists = os.path.exists(TRADE_LOG_PATH)
        try:
            with open(TRADE_LOG_PATH, "a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._FIELDNAMES)
                if not exists:
                    writer.writeheader()
                writer.writerow(asdict(rec))
        except IOError as exc:
            logger.error("Failed to write trade CSV: %s", exc)

    def _load_existing(self) -> None:
        if not os.path.exists(TRADE_LOG_PATH):
            return
        try:
            with open(TRADE_LOG_PATH, newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    try:
                        rec = TradeRecord(
                            trade_id=row["trade_id"],
                            symbol=row["symbol"],
                            side=row["side"],
                            qty=float(row["qty"]),
                            entry_price=float(row["entry_price"]),
                            exit_price=float(row["exit_price"]),
                            pnl_usdt=float(row["pnl_usdt"]),
                            open_time=row["open_time"],
                            close_time=row["close_time"],
                            duration_min=float(row["duration_min"]),
                            signal_confidence=float(row.get("signal_confidence", 0)),
                            notes=row.get("notes", ""),
                        )
                        self._trades.append(rec)
                    except (KeyError, ValueError):
                        pass
            logger.info("Loaded %d existing trade records", len(self._trades))
        except IOError as exc:
            logger.warning("Could not load trade CSV: %s", exc)
