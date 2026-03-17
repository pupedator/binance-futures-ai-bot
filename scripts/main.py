#!/usr/bin/env python3
"""
scripts/main.py
----------------
Main bot entry point — Claude-powered edition.

Architecture
------------
  MainLoop (every LOOP_INTERVAL_SEC seconds)
    ├─ Update equity + risk guard
    ├─ Sync open positions with exchange
    ├─ Generate Claude signals for all symbols
    ├─ Rank by confidence
    └─ Open / skip trades based on risk rules

No model training required. Claude analyses fresh market data
on every iteration via the Anthropic API.

Usage
-----
    # Testnet / paper trading (default, safe)
    python scripts/main.py

    # Live mode — ONLY after thorough testnet validation
    python scripts/main.py --live
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import LOOP_INTERVAL_SEC
from data.fetcher import DataFetcher
from execution.binance_client import BinanceFuturesClient
from execution.order_manager import OrderManager
from models.claude_trader import ClaudeTrader
from monitoring.alerts import AlertManager
from monitoring.telegram_bot import TelegramBot
from monitoring.logger import setup_logging
from monitoring.performance import PerformanceTracker
from risk.portfolio_allocator import PortfolioAllocator
from risk.risk_manager import RiskManager
from signals.generator import SignalGenerator

logger = logging.getLogger(__name__)

# ─── Graceful shutdown ────────────────────────────────────────────────────────
_STOP = threading.Event()

def _handle_signal(signum, frame):
    logger.info("Shutdown signal (%s) received — stopping …", signum)
    _STOP.set()

def _register_signals():
    """Register OS signal handlers — only safe to call from the main thread."""
    try:
        signal.signal(signal.SIGINT,  _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    except (OSError, ValueError):
        # Not the main thread (e.g. imported by web UI) — skip
        pass


class TradingBot:

    def __init__(self, live: bool = False,
                 stop_event: Optional[threading.Event] = None):
        self.live = live
        # Allow external controller (web UI) to inject a stop event;
        # fall back to the global one when running from the CLI.
        self._stop = stop_event if stop_event is not None else _STOP
        setup_logging("INFO")

        logger.info("╔══════════════════════════════════════════════╗")
        logger.info("║   Binance Futures AI Bot  —  Claude Edition  ║")
        logger.info("║   Mode : %-36s║", "LIVE ⚠️" if live else "TESTNET / PAPER (safe)")
        logger.info("╚══════════════════════════════════════════════╝")

        if live:
            logger.warning("LIVE TRADING active. Real capital at risk.")
            time.sleep(3)   # brief pause to let operator reconsider

        testnet = not live

        # ── Components ─────────────────────────────────────────────────────────
        self.fetcher = DataFetcher(testnet=testnet)
        self.client  = BinanceFuturesClient(testnet=testnet)
        self.alerts  = TelegramBot()   # sends alerts + responds to commands
        self.perf    = PerformanceTracker()

        equity = self.fetcher.get_account_equity()
        logger.info("Account equity: %.2f USDT", equity)

        self.risk      = RiskManager(initial_equity=equity)
        # Smart mode: rules pre-filter (free), Claude confirms only when score ≥ 5
        self.gen       = SignalGenerator(self.fetcher, claude_trader=ClaudeTrader())
        self.order     = OrderManager(self.client, self.risk)
        # Portfolio allocator: Claude sees equity + opportunities → decides exact split
        self.allocator = PortfolioAllocator()

        self.alerts.info(f"Bot started. Equity: {equity:.2f} USDT")

    def run(self) -> None:
        logger.info("Main loop started (interval=%ds, scanning full USDT-perp market).",
                    LOOP_INTERVAL_SEC)
        last_perf_log = datetime.utcnow()

        while not self._stop.is_set():
            loop_start = time.time()
            try:
                self._iteration()
            except Exception as exc:
                logger.error("Main-loop error: %s", exc, exc_info=True)
                self.alerts.error(str(exc))

            # Log performance summary every hour
            if (datetime.utcnow() - last_perf_log).seconds >= 3600:
                self.perf.print_summary()
                last_perf_log = datetime.utcnow()

            sleep_for = max(0, LOOP_INTERVAL_SEC - (time.time() - loop_start))
            self._stop.wait(sleep_for)

        logger.info("Bot stopped.")
        self.perf.print_summary()
        self.alerts.info("Bot stopped.")

    def _iteration(self) -> None:
        # 1. Refresh equity and risk guards
        equity = self.fetcher.get_account_equity()
        self.risk.update_equity(equity)
        logger.debug(
            "Equity=%.2f USDT | can_trade=%s | open=%d",
            equity, self.risk.can_trade, self.risk.open_count,
        )

        # 2. Sync positions — detect SL/TP hits that occurred while bot slept
        self.order.sync_positions()

        # 2a. Position health — re-place missing SL/TP, liquidation warnings, loss alerts
        self.order.check_position_health(alerts=self.alerts)

        # 2b. Trailing SL + breakeven — runs on every tick regardless of can_trade
        self.order.update_trailing_stops(alerts=self.alerts)

        # 2b. Daily profit target alert (one-shot)
        if self.risk._daily_target_just_hit:
            self.risk._daily_target_just_hit = False
            self.alerts.info(
                f"🎯 Daily profit target hit! Locking in gains — "
                f"no new trades today. Equity: ${equity:.2f} USDT"
            )

        if not self.risk.can_trade:
            logger.info("Risk guard active — skipping new trades.")
            return

        # 3. Always scan — needed for both rotation checks and new opens
        signals = self.gen.scan_and_rank()
        logger.info("%d signal(s) from market scan.", len(signals))

        # 4. Rotation: close underperforming positions when a better signal exists
        #    Acts like a professional trader — never sits in dead-capital trades
        if signals and self.risk.open_count > 0:
            self.order.rotate_positions(signals, alerts=self.alerts)

        # 5. Open new positions with freed / existing capacity
        if not self.risk.at_capacity and signals:
            available = self.client.get_available_balance()
            open_syms = list(self.risk._open_positions.keys())
            allocations = self.allocator.allocate(
                equity            = equity,
                available_balance = available,
                candidate_signals = signals,
                open_symbols      = open_syms,
            )
            logger.info(
                "Allocator: $%.2f available → %d position(s) planned",
                available, len(allocations),
            )

            for alloc in allocations:
                if self.risk.at_capacity:
                    break
                opened = self.order.open_allocated_trade(alloc)
                if opened:
                    pos      = self.risk._open_positions.get(alloc.symbol, {})
                    side_str = "LONG" if alloc.direction == 1 else "SHORT"
                    self.perf.record_open(
                        alloc.symbol, side_str,
                        qty=pos.get("qty", 0),
                        entry_price=alloc.entry_price,
                        confidence=alloc.confidence,
                    )
                    self.alerts.trade_opened(
                        symbol=alloc.symbol,
                        side=side_str,
                        qty=pos.get("qty", 0),
                        entry=pos.get("entry_price", alloc.entry_price),
                        sl=pos.get("stop_loss", 0),
                        tp=pos.get("take_profit", 0),
                        confidence=alloc.confidence,
                    )
        elif self.risk.at_capacity:
            logger.info("At max capacity — rotation check running each cycle.")


def main():
    _register_signals()
    parser = argparse.ArgumentParser(description="Run the Claude-powered AI trading bot.")
    parser.add_argument("--live", action="store_true",
                        help="Enable live trading (default: testnet/paper).")
    args = parser.parse_args()

    bot = TradingBot(live=args.live)
    bot.run()


if __name__ == "__main__":
    main()
