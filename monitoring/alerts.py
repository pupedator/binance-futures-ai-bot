"""
monitoring/alerts.py
---------------------
Sends real-time notifications via Telegram.
Falls back to a no-op if no token is configured.
"""

import logging
import threading
from typing import Optional

from config.settings import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)


class AlertManager:
    """
    Non-blocking Telegram alert sender.
    Each message is dispatched on a background thread so it never
    blocks the main trading loop.
    """

    def __init__(self, token: str = TELEGRAM_TOKEN,
                 chat_id: str = TELEGRAM_CHAT_ID):
        self._token   = token
        self._chat_id = chat_id
        self._enabled = bool(token and chat_id)

        if self._enabled:
            try:
                import telegram   # noqa: F401
                logger.info("Telegram alerts enabled (chat_id=%s)", chat_id)
            except ImportError:
                logger.warning("python-telegram-bot not installed — "
                               "Telegram alerts disabled.")
                self._enabled = False
        else:
            logger.info("Telegram alerts disabled (no token/chat_id configured).")

    def send(self, message: str) -> None:
        """Fire-and-forget message dispatch."""
        if not self._enabled:
            return
        threading.Thread(target=self._send_sync,
                         args=(message,), daemon=True).start()

    def _send_sync(self, message: str) -> None:
        try:
            import asyncio
            import telegram
            async def _post():
                bot = telegram.Bot(token=self._token)
                await bot.send_message(chat_id=self._chat_id,
                                       text=message,
                                       parse_mode="HTML")
            asyncio.run(_post())
        except Exception as exc:
            logger.warning("Telegram send failed: %s", exc)

    # ── Convenience methods ───────────────────────────────────────────────────

    def trade_opened(self, symbol: str, side: str, qty: float,
                     entry: float, sl: float, tp: float,
                     confidence: float) -> None:
        msg = (
            f"<b>🟢 TRADE OPENED</b>\n"
            f"Symbol     : <code>{symbol}</code>\n"
            f"Side       : <b>{side}</b>\n"
            f"Qty        : {qty:.6f}\n"
            f"Entry      : {entry:.4f}\n"
            f"Stop-Loss  : {sl:.4f}\n"
            f"Take-Profit: {tp:.4f}\n"
            f"Confidence : {confidence:.1%}"
        )
        self.send(msg)

    def trade_closed(self, symbol: str, side: str,
                     pnl: float, exit_price: float) -> None:
        emoji = "💰" if pnl >= 0 else "🔴"
        msg = (
            f"<b>{emoji} TRADE CLOSED</b>\n"
            f"Symbol : <code>{symbol}</code>\n"
            f"Side   : {side}\n"
            f"Exit   : {exit_price:.4f}\n"
            f"PnL    : <b>{pnl:+.2f} USDT</b>"
        )
        self.send(msg)

    def error(self, message: str) -> None:
        self.send(f"<b>⚠️ ERROR</b>\n{message}")

    def risk_alert(self, message: str) -> None:
        self.send(f"<b>🚨 RISK ALERT</b>\n{message}")

    def info(self, message: str) -> None:
        self.send(f"ℹ️ {message}")
