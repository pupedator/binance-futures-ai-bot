"""
web/bot_controller.py
----------------------
Thread-safe controller that starts / stops the TradingBot from the web UI.
"""

import logging
import threading
from datetime import datetime, timezone
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class BotController:

    def __init__(self):
        self._bot        = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._live_mode  = False
        self._start_time: Optional[datetime] = None
        self._last_error: Optional[str]      = None

    # ──────────────────────────────────────────────────────────────────────────
    # Control
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, live: bool = False) -> Tuple[bool, str]:
        if self.is_running:
            return False, "Bot is already running."

        self._stop_event.clear()
        self._live_mode  = live
        self._start_time = datetime.now(timezone.utc)
        self._last_error = None

        self._thread = threading.Thread(
            target=self._run, args=(live,),
            daemon=True, name="TradingBotThread",
        )
        self._thread.start()
        mode = "LIVE ⚠️" if live else "TESTNET"
        logger.info("Bot started via web UI — mode: %s", mode)
        return True, f"Bot started in {mode} mode."

    def stop(self) -> Tuple[bool, str]:
        if not self.is_running:
            return False, "Bot is not running."
        self._stop_event.set()
        logger.info("Bot stop requested via web UI.")
        return True, "Bot stopping… (current iteration will finish first)"

    def close_position(self, symbol: str) -> Tuple[bool, str]:
        """Manually close a specific position by symbol."""
        bot = self._bot
        if bot is None:
            return False, "Bot is not running."
        symbol = symbol.upper().strip()
        if not bot.risk.is_open(symbol):
            return False, f"No open position tracked for {symbol}."
        try:
            pnl = bot.order.close_trade(symbol)
            if pnl is not None:
                return True, f"Closed {symbol}. PnL: {pnl:+.2f} USDT"
            return True, f"Closed {symbol}."
        except Exception as exc:
            return False, f"Error closing {symbol}: {exc}"

    # ──────────────────────────────────────────────────────────────────────────
    # Internal runner
    # ──────────────────────────────────────────────────────────────────────────

    def _run(self, live: bool) -> None:
        import os, sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        try:
            from scripts.main import TradingBot
            self._bot = TradingBot(live=live, stop_event=self._stop_event)
            self._bot.run()
        except Exception as exc:
            self._last_error = str(exc)
            logger.error("Bot crashed: %s", exc, exc_info=True)
        finally:
            self._bot = None
            logger.info("Bot thread exited.")

    # ──────────────────────────────────────────────────────────────────────────
    # Status
    # ──────────────────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        data: dict = {
            "running":         self.is_running,
            "mode":            "live" if self._live_mode else "testnet",
            "uptime":          self._uptime(),
            "error":           self._last_error,
            "equity":          0.0,
            "open_positions":  [],
            "performance":     {},
            "risk":            {},
        }

        bot = self._bot          # snapshot — avoids race with _run() cleanup
        if bot is None:
            return data

        try:
            data["equity"] = bot.fetcher.get_account_equity()
        except Exception:
            pass

        try:
            data["risk"] = bot.risk.summary()
        except Exception:
            pass

        try:
            data["performance"] = bot.perf.metrics()
        except Exception:
            pass

        try:
            positions = bot.fetcher.get_open_positions()
            data["open_positions"] = [
                {
                    "symbol":      p.get("symbol", ""),
                    "side":        "LONG" if float(p.get("positionAmt", 0)) > 0 else "SHORT",
                    "qty":         abs(float(p.get("positionAmt", 0))),
                    "entry_price": float(p.get("entryPrice", 0)),
                    "mark_price":  float(p.get("markPrice",  0)),
                    "pnl":         round(float(p.get("unrealizedProfit", 0)), 2),
                }
                for p in positions
            ]
        except Exception:
            pass

        return data

    def _uptime(self) -> Optional[str]:
        if self._start_time is None or not self.is_running:
            return None
        delta = datetime.now(timezone.utc) - self._start_time
        h, rem = divmod(int(delta.total_seconds()), 3600)
        m, s   = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
