"""
tests/test_risk.py
-------------------
Unit tests for RiskManager.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from risk.risk_manager import RiskManager
from config.settings import (
    RISK_PER_TRADE_PCT, STOP_LOSS_ATR_MULT, TAKE_PROFIT_ATR_MULT,
    MAX_OPEN_POSITIONS,
)


@pytest.fixture
def rm() -> RiskManager:
    return RiskManager(initial_equity=10_000.0)


class TestPositionSizing:
    def test_qty_positive(self, rm):
        qty, sl, tp = rm.position_size(entry_price=30_000, atr=500)
        assert qty > 0

    def test_risk_not_exceeded(self, rm):
        entry, atr = 30_000.0, 500.0
        qty, sl_dist, _ = rm.position_size(entry, atr)
        risk = qty * sl_dist
        max_risk = rm.current_equity * RISK_PER_TRADE_PCT
        assert risk <= max_risk * 1.01   # 1 % tolerance for rounding

    def test_zero_atr_returns_zero(self, rm):
        qty, _, _ = rm.position_size(entry_price=30_000, atr=0)
        assert qty == 0

    def test_sl_tp_prices(self, rm):
        entry, atr = 30_000.0, 500.0
        sl = rm.sl_price(entry, atr, "LONG")
        tp = rm.tp_price(entry, atr, "LONG")
        assert sl < entry < tp
        assert abs(tp - entry) > abs(entry - sl)   # TP dist > SL dist


class TestExposureGuard:
    def test_at_capacity_after_max_positions(self, rm):
        for i in range(MAX_OPEN_POSITIONS):
            sym = f"SYM{i}USDT"
            rm.record_trade_open(sym, "LONG", 0.1, 100, 90, 120)
        assert rm.at_capacity

    def test_not_at_capacity_after_close(self, rm):
        rm.record_trade_open("BTCUSDT", "LONG", 0.1, 30000, 29000, 31500)
        rm.record_trade_close("BTCUSDT", exit_price=31000)
        assert not rm.at_capacity


class TestDailyLossLimit:
    def test_daily_limit_flags_correctly(self, rm):
        # Simulate 6 % daily loss (limit is 5 %)
        rm.daily_start_equity = 10_000
        rm.update_equity(9_400)
        assert rm.daily_limit_hit
        assert not rm.can_trade

    def test_no_flag_below_limit(self, rm):
        rm.daily_start_equity = 10_000
        rm.update_equity(9_600)    # only 4 % loss
        assert not rm.daily_limit_hit


class TestDrawdownGuard:
    def test_drawdown_pauses_trading(self, rm):
        rm.peak_equity  = 10_000
        rm.update_equity(8_900)    # 11 % drawdown (limit is 10 %)
        assert rm.drawdown_limit_hit
        assert not rm.can_trade

    def test_drawdown_recovers(self, rm):
        rm.peak_equity = 10_000
        rm.update_equity(8_900)
        assert rm.drawdown_limit_hit
        # Peak doesn't change here since equity < peak
        rm.update_equity(9_500)    # 5 % drawdown — below limit
        assert not rm.drawdown_limit_hit
