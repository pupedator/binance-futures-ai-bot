"""
risk/risk_manager.py
---------------------
All risk-management logic lives here.  The RiskManager is consulted
BEFORE every trade and updated AFTER every fill.

Responsibilities
----------------
1. Position sizing    — fixed-risk model (risk X % of equity per trade)
2. Stop-loss / TP     — ATR-based levels
3. Exposure guard     — max simultaneous open positions
4. Daily-loss limit   — pause bot after N % daily loss
5. Drawdown guard     — pause bot if drawdown exceeds threshold
"""

import logging
import math
import os
from datetime import date, datetime, timezone
from typing import Optional, Tuple

from config.settings import (
    RISK_PER_TRADE_PCT, MAX_LEVERAGE, DEFAULT_LEVERAGE,
    STOP_LOSS_ATR_MULT, TAKE_PROFIT_ATR_MULT,
    MAX_OPEN_POSITIONS, MAX_DRAWDOWN_PCT, DAILY_LOSS_LIMIT_PCT,
    DAILY_PROFIT_TARGET_PCT,
)
from risk.position_advisor import PositionAdvisor

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Stateful risk manager.  The bot must call
    ``record_trade_open / record_trade_close`` to keep internal
    accounting in sync.
    """

    def __init__(self, initial_equity: float):
        self.peak_equity       = initial_equity
        self.current_equity    = initial_equity
        self.daily_start_equity: float = initial_equity
        self._last_reset_date: date    = datetime.now(timezone.utc).date()
        self._open_positions: dict     = {}   # symbol → position_info

        # Circuit-breaker flags
        self.daily_limit_hit        = False
        self.drawdown_limit_hit     = False
        self.daily_target_hit       = False
        self._daily_target_just_hit = False   # one-shot flag for alert

        # Adaptive sizing — Claude decides based on equity
        self._advisor = PositionAdvisor(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
        self._max_positions  = MAX_OPEN_POSITIONS
        self._risk_pct       = RISK_PER_TRADE_PCT
        self._active_leverage= DEFAULT_LEVERAGE
        # Get initial recommendation
        self._refresh_advice(initial_equity)

    # ──────────────────────────────────────────────────────────────────────────
    # Adaptive sizing
    # ──────────────────────────────────────────────────────────────────────────

    def _refresh_advice(self, equity: float) -> None:
        """Ask the PositionAdvisor to update sizing parameters."""
        daily_pnl_pct = (equity - self.daily_start_equity) / (self.daily_start_equity + 1e-9)
        drawdown      = (self.peak_equity - equity) / (self.peak_equity + 1e-9)
        advice = self._advisor.get_recommendation(
            equity         = equity,
            daily_pnl_pct  = daily_pnl_pct,
            drawdown_pct   = drawdown,
            open_positions = len(self._open_positions),
        )
        self._max_positions   = advice["max_positions"]
        self._risk_pct        = advice["risk_pct"]
        self._active_leverage = advice["leverage"]

    # ──────────────────────────────────────────────────────────────────────────
    # Equity tracking
    # ──────────────────────────────────────────────────────────────────────────

    def update_equity(self, equity: float) -> None:
        """Call this at the start of every main-loop iteration."""
        today = datetime.now(timezone.utc).date()

        # Reset daily counter at UTC midnight
        if today != self._last_reset_date:
            self.daily_start_equity     = equity
            self._last_reset_date       = today
            self.daily_limit_hit        = False
            self.daily_target_hit       = False
            self._daily_target_just_hit = False
            logger.info("New trading day — daily counters reset.")

        self.current_equity = equity
        if equity > self.peak_equity:
            self.peak_equity = equity

        # Check daily-loss limit
        daily_pnl_pct = (equity - self.daily_start_equity) / (self.daily_start_equity + 1e-9)
        if daily_pnl_pct <= -DAILY_LOSS_LIMIT_PCT:
            if not self.daily_limit_hit:
                logger.warning("Daily loss limit hit (%.2f%%). "
                               "No new trades today.", daily_pnl_pct * 100)
            self.daily_limit_hit = True

        # Check daily profit target
        if daily_pnl_pct >= DAILY_PROFIT_TARGET_PCT and not self.daily_target_hit:
            logger.info("Daily profit target hit (%.2f%%). "
                        "Locking in gains — no new trades today.", daily_pnl_pct * 100)
            self.daily_target_hit       = True
            self._daily_target_just_hit = True

        # Check max drawdown
        drawdown = (self.peak_equity - equity) / (self.peak_equity + 1e-9)
        if drawdown >= MAX_DRAWDOWN_PCT:
            if not self.drawdown_limit_hit:
                logger.warning("Max drawdown hit (%.2f%%). Bot paused.",
                               drawdown * 100)
            self.drawdown_limit_hit = True
        else:
            self.drawdown_limit_hit = False

        # Let Claude re-evaluate sizing whenever equity shifts ≥ 10 %
        self._refresh_advice(equity)

    @property
    def can_trade(self) -> bool:
        if self.daily_limit_hit:
            return False
        if self.drawdown_limit_hit:
            return False
        if self.daily_target_hit:
            return False
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # Position sizing
    # ──────────────────────────────────────────────────────────────────────────

    def position_size(self, entry_price: float, atr: float,
                      leverage: int = 0) -> Tuple[float, float, float]:
        """
        Volatility-targeted position sizing.

        Based on: Hurst, Ooi & Pedersen (2012) "Two Centuries of Momentum".
        Core idea: target a constant portfolio volatility (40% annual) by
        scaling position size inversely with realized market volatility.
        This automatically shrinks size in violent markets and grows it in
        calm ones — the biggest single edge in systematic strategies.

        Risk per trade  = equity × risk_pct × vol_scalar
        Stop distance   = ATR × STOP_LOSS_ATR_MULT
        Qty             = risk / stop_distance
        """
        if leverage == 0:
            leverage = self._active_leverage

        if atr <= 0 or entry_price <= 0:
            return 0.0, 0.0, 0.0

        # ── Volatility targeting ───────────────────────────────────────────────
        # ATR / price ≈ per-bar vol; 4H candles → 6 bars/day × 365 = 2190/year
        TARGET_ANNUAL_VOL = 0.40          # 40% annual vol target (crypto-appropriate)
        BARS_PER_YEAR     = 6 * 365       # for 4H candles
        atr_pct           = atr / entry_price
        realized_annual   = atr_pct * math.sqrt(BARS_PER_YEAR)

        # Scalar: < 1 when volatile (shrink), > 1 when calm (grow, capped at 1.5)
        vol_scalar = min(TARGET_ANNUAL_VOL / max(realized_annual, 0.10), 1.5)

        risk_usdt = self.current_equity * self._risk_pct * vol_scalar
        stop_dist = atr * STOP_LOSS_ATR_MULT
        tp_dist   = atr * TAKE_PROFIT_ATR_MULT

        logger.debug(
            "Vol targeting: atr_pct=%.3f%% realized_annual=%.1f%% scalar=%.2f risk=$%.2f",
            atr_pct * 100, realized_annual * 100, vol_scalar, risk_usdt,
        )

        qty = (risk_usdt * leverage) / stop_dist
        max_qty = (self.current_equity * leverage) / entry_price
        qty = min(qty, max_qty)

        return round(qty, 6), round(stop_dist, 8), round(tp_dist, 8)

    def get_leverage(self, symbol: str) -> int:
        """Return the advisor-recommended leverage, capped at MAX_LEVERAGE."""
        return min(self._active_leverage, MAX_LEVERAGE)

    # ──────────────────────────────────────────────────────────────────────────
    # Exposure guard
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def open_count(self) -> int:
        return len(self._open_positions)

    @property
    def at_capacity(self) -> bool:
        return self.open_count >= self._max_positions

    def is_open(self, symbol: str) -> bool:
        return symbol in self._open_positions

    def record_trade_open(self, symbol: str, side: str,
                          qty: float, entry_price: float,
                          stop_loss: float, take_profit: float,
                          confidence: float = 0.5,
                          atr: float = 0.0) -> None:
        self._open_positions[symbol] = {
            "side":          side,
            "qty":           qty,
            "entry_price":   entry_price,
            "stop_loss":     stop_loss,
            "take_profit":   take_profit,
            "opened_at":     datetime.now(timezone.utc),
            "confidence":    confidence,
            "atr":           atr,
            "breakeven_set": False,
        }
        logger.info("Position opened: %s %s qty=%.6f @ %.4f  SL=%.4f  TP=%.4f",
                    side, symbol, qty, entry_price, stop_loss, take_profit)

    def record_trade_close(self, symbol: str,
                           exit_price: Optional[float] = None) -> Optional[float]:
        """
        Remove from internal tracking.  Returns realised PnL if calculable.
        """
        pos = self._open_positions.pop(symbol, None)
        if pos is None:
            return None
        if exit_price:
            sign = 1 if pos["side"] == "LONG" else -1
            pnl  = sign * (exit_price - pos["entry_price"]) * pos["qty"]
            logger.info("Position closed: %s %s @ %.4f  PnL=%.2f USDT",
                        symbol, pos["side"], exit_price, pnl)
            return pnl
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # SL / TP price levels
    # ──────────────────────────────────────────────────────────────────────────

    def sl_price(self, entry: float, atr: float, side: str) -> float:
        dist = atr * STOP_LOSS_ATR_MULT
        return entry - dist if side == "LONG" else entry + dist

    def tp_price(self, entry: float, atr: float, side: str) -> float:
        dist = atr * TAKE_PROFIT_ATR_MULT
        return entry + dist if side == "LONG" else entry - dist

    # ──────────────────────────────────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        dd = (self.peak_equity - self.current_equity) / (self.peak_equity + 1e-9)
        return {
            "equity":          self.current_equity,
            "peak_equity":     self.peak_equity,
            "drawdown_pct":    dd * 100,
            "open_positions":  self.open_count,
            "can_trade":       self.can_trade,
            "daily_limit_hit": self.daily_limit_hit,
            # AI-recommended sizing
            "max_positions":   self._max_positions,
            "risk_pct":        self._risk_pct,
            "leverage":        self._active_leverage,
        }
