"""
monitoring/telegram_bot.py
---------------------------
Two-way Telegram bot for the trading bot.

Sends alerts automatically:
  • Trade opened / closed
  • Errors and risk alerts

Responds to commands:
  /status   — equity, positions, risk state
  /pos      — current open positions + unrealised PnL
  /pnl      — today's P&L summary
  /stop     — stop the trading bot
  /start    — start the trading bot (live mode)
  /help     — list commands

Implementation uses raw `requests` (no httpx / asyncio) to avoid SSL issues.
"""

import json
import logging
import threading
import time
from typing import Optional

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests

from config.settings import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)

_BASE = "https://api.telegram.org/bot{token}/{method}"


class TelegramBot:
    """
    Combines outbound alerts (fire-and-forget) with an inbound command
    handler that polls Telegram for messages.

    Pass a reference to BotController so commands like /stop can act on it.
    """

    def __init__(
        self,
        token:      str = TELEGRAM_TOKEN,
        chat_id:    str = TELEGRAM_CHAT_ID,
        controller  = None,   # web.bot_controller.BotController
    ):
        self._token      = token
        self._chat_id    = str(chat_id) if chat_id else ""
        self._controller = controller
        self._enabled    = bool(token and chat_id)
        self._thread: Optional[threading.Thread] = None
        self._stop_polling = threading.Event()

        if not self._enabled:
            logger.info("Telegram bot disabled — set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in .env")
        else:
            logger.info("Telegram bot enabled (chat_id=%s)", chat_id)

    # ──────────────────────────────────────────────────────────────────────────
    # Low-level API helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _api(self, method: str, **params) -> Optional[dict]:
        """Call a Telegram Bot API method. Retries up to 3 times on SSL/connection errors."""
        url = _BASE.format(token=self._token, method=method)
        for attempt in range(3):
            try:
                # New session each attempt to avoid stale keep-alive connections
                s = requests.Session()
                s.verify = False
                resp = s.post(url, json=params, timeout=15)
                data = resp.json()
                if not data.get("ok"):
                    logger.warning("Telegram API error (%s): %s", method, data.get("description"))
                return data
            except (requests.exceptions.SSLError, requests.exceptions.ConnectionError):
                if attempt < 2:
                    time.sleep(2 ** attempt)   # 1s, 2s
                    continue
                logger.warning("Telegram send failed (%s): SSL/connection error after 3 attempts", method)
                return None
            except Exception as exc:
                logger.warning("Telegram API call failed (%s): %s", method, exc)
                return None
        return None

    def _send_message(self, chat_id: str, text: str) -> None:
        self._api("sendMessage", chat_id=chat_id, text=text, parse_mode="HTML")

    # ──────────────────────────────────────────────────────────────────────────
    # Start / stop the polling thread
    # ──────────────────────────────────────────────────────────────────────────

    def start_polling(self) -> None:
        """Start background thread that polls Telegram for commands."""
        if not self._enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop_polling.clear()
        self._thread = threading.Thread(
            target=self._run_polling, daemon=True, name="TelegramPoller"
        )
        self._thread.start()
        logger.info("Telegram polling started")

    def stop_polling(self) -> None:
        self._stop_polling.set()

    def _run_polling(self) -> None:
        """Long-poll /getUpdates in a tight loop using a dedicated session."""
        offset = 0
        poll_session = requests.Session()
        poll_session.verify = False
        url = _BASE.format(token=self._token, method="getUpdates")
        last_report_date = None

        while not self._stop_polling.is_set():
            try:
                resp = poll_session.get(
                    url,
                    params={"timeout": 30, "offset": offset, "allowed_updates": ["message"]},
                    timeout=40,
                )
                data = resp.json()
                if data.get("ok"):
                    for update in data.get("result", []):
                        offset = update["update_id"] + 1
                        self._dispatch(update)
                else:
                    logger.warning("getUpdates error: %s", data.get("description"))
                    time.sleep(5)
            except requests.exceptions.ConnectionError:
                poll_session.close()
                poll_session = requests.Session()
                poll_session.verify = False
                time.sleep(3)
            except Exception as exc:
                logger.warning("Telegram polling error: %s", exc)
                time.sleep(10)

            # Daily PnL report at 23:55 UTC
            from datetime import datetime, timezone as tz
            now_utc = datetime.now(tz.utc)
            today   = now_utc.date()
            if now_utc.hour == 23 and now_utc.minute >= 55 and last_report_date != today:
                last_report_date = today
                threading.Thread(
                    target=self._send_daily_report,
                    args=(self._chat_id,), daemon=True
                ).start()

    # ──────────────────────────────────────────────────────────────────────────
    # Command dispatcher
    # ──────────────────────────────────────────────────────────────────────────

    def _dispatch(self, update: dict) -> None:
        msg = update.get("message") or update.get("edited_message")
        if not msg:
            return

        chat_id = str(msg.get("chat", {}).get("id", ""))
        if self._chat_id and chat_id != self._chat_id:
            logger.warning("Telegram: ignored message from unknown chat_id %s", chat_id)
            return

        text = (msg.get("text") or "").strip()
        cmd  = text.split()[0].split("@")[0].lower() if text else ""

        handlers = {
            "/start":  self._cmd_start,
            "/stop":   self._cmd_stop,
            "/status": self._cmd_status,
            "/pos":    self._cmd_positions,
            "/pnl":    self._cmd_pnl,
            "/help":   self._cmd_help,
        }

        if cmd == "/close":
            parts = text.split()
            symbol = parts[1].upper() if len(parts) > 1 else ""
            threading.Thread(
                target=self._cmd_close, args=(chat_id, symbol), daemon=True
            ).start()
        elif cmd in handlers:
            threading.Thread(target=handlers[cmd], args=(chat_id,), daemon=True).start()
        elif text:
            self._send_message(chat_id, "❓ Unknown command. Try /help")

    # ──────────────────────────────────────────────────────────────────────────
    # Command handlers
    # ──────────────────────────────────────────────────────────────────────────

    def _cmd_help(self, chat_id: str) -> None:
        text = (
            "📋 <b>Available commands</b>\n\n"
            "/status        — equity, risk state, position count\n"
            "/pos           — open positions + unrealised PnL\n"
            "/pnl           — today's performance summary\n"
            "/close SYMBOL  — close a position (e.g. /close BTCUSDT)\n"
            "/start         — start trading bot (live)\n"
            "/stop          — stop trading bot\n"
            "/help          — this message"
        )
        self._send_message(chat_id, text)

    def _cmd_close(self, chat_id: str, symbol: str) -> None:
        if not symbol:
            self._send_message(chat_id, "⚠️ Usage: /close BTCUSDT")
            return
        if self._controller is None:
            self._send_message(chat_id, "⚠️ No controller attached.")
            return
        ok, msg = self._controller.close_position(symbol)
        self._send_message(chat_id, f"{'✅' if ok else '⚠️'} {msg}")

    def _cmd_status(self, chat_id: str) -> None:
        data = self._get_status()
        if data is None:
            self._send_message(chat_id, "⚠️ Bot is not running.")
            return

        risk = data.get("risk", {})
        running   = "✅ Running" if data.get("running") else "⛔ Stopped"
        mode      = data.get("mode", "?").upper()
        equity    = data.get("equity", 0)
        dd        = risk.get("drawdown_pct", 0)
        can_trade = "✅" if risk.get("can_trade", False) else "🚫"
        max_pos   = risk.get("max_positions", "?")
        open_c    = risk.get("open_positions", 0)
        lev       = risk.get("leverage", "?")
        rpct      = risk.get("risk_pct", 0)

        text = (
            f"<b>📊 Bot Status</b>\n\n"
            f"State    : {running}\n"
            f"Mode     : {mode}\n"
            f"Equity   : <b>${equity:.2f} USDT</b>\n"
            f"Drawdown : {dd:.1f}%\n"
            f"Can trade: {can_trade}\n"
            f"Positions: {open_c} / {max_pos} (max)\n"
            f"Risk/trade: {rpct*100:.1f}%  Leverage: {lev}x\n"
            f"Uptime   : {data.get('uptime') or 'N/A'}"
        )
        self._send_message(chat_id, text)

    def _cmd_positions(self, chat_id: str) -> None:
        data      = self._get_status()
        positions = data.get("open_positions", []) if data else []

        if not positions:
            self._send_message(chat_id, "📭 No open positions.")
            return

        lines = ["<b>📌 Open Positions</b>\n"]
        for p in positions:
            pnl   = p.get("pnl", 0)
            emoji = "💚" if pnl >= 0 else "🔴"
            lines.append(
                f"{emoji} <b>{p['symbol']}</b> {p['side']}\n"
                f"   Qty   : {p['qty']:.6f}\n"
                f"   Entry : {p['entry_price']:.4f}\n"
                f"   Mark  : {p.get('mark_price', 0):.4f}\n"
                f"   PnL   : <b>{pnl:+.2f} USDT</b>\n"
            )
        self._send_message(chat_id, "\n".join(lines))

    def _cmd_pnl(self, chat_id: str) -> None:
        data = self._get_status()
        perf = data.get("performance", {}) if data else {}

        if not perf:
            self._send_message(chat_id, "📭 No performance data yet.")
            return

        text = (
            f"<b>📈 Performance</b>\n\n"
            f"Total trades : {perf.get('total_trades', 0)}\n"
            f"Win rate     : {perf.get('win_rate', 0)*100:.1f}%\n"
            f"Total PnL    : <b>{perf.get('total_pnl', 0):+.2f} USDT</b>\n"
            f"Best trade   : {perf.get('best_trade', 0):+.2f} USDT\n"
            f"Worst trade  : {perf.get('worst_trade', 0):+.2f} USDT"
        )
        self._send_message(chat_id, text)

    def _cmd_start(self, chat_id: str) -> None:
        if self._controller is None:
            self._send_message(chat_id, "⚠️ No controller attached.")
            return
        ok, msg = self._controller.start(live=True)
        self._send_message(chat_id, f"{'✅' if ok else '⚠️'} {msg}")

    def _cmd_stop(self, chat_id: str) -> None:
        if self._controller is None:
            self._send_message(chat_id, "⚠️ No controller attached.")
            return
        ok, msg = self._controller.stop()
        self._send_message(chat_id, f"{'✅' if ok else '⚠️'} {msg}")

    # ──────────────────────────────────────────────────────────────────────────
    # Outbound alerts (called from trading loop)
    # ──────────────────────────────────────────────────────────────────────────

    def send(self, message: str) -> None:
        """Non-blocking send — fires on a background thread."""
        if not self._enabled:
            return
        threading.Thread(
            target=self._send_message, args=(self._chat_id, message), daemon=True
        ).start()

    # ── Alert helpers (same interface as AlertManager) ─────────────────────────

    def trade_opened(self, symbol, side, qty, entry, sl, tp, confidence) -> None:
        rr = round((tp - entry) / max(entry - sl, 1e-9), 2) if side == "LONG" \
             else round((entry - tp) / max(sl - entry, 1e-9), 2)
        self.send(
            f"<b>🟢 TRADE OPENED</b>\n"
            f"Symbol      : <code>{symbol}</code>\n"
            f"Side        : <b>{side}</b>\n"
            f"Qty         : {qty:.6f}\n"
            f"Entry       : {entry:.4f}\n"
            f"Stop-Loss   : {sl:.4f}\n"
            f"Take-Profit : {tp:.4f}\n"
            f"R:R ratio   : 1 : {rr:.1f}\n"
            f"Confidence  : {confidence:.1%}"
        )

    def trade_closed(self, symbol, side, pnl, exit_price) -> None:
        emoji = "💰" if pnl >= 0 else "🔴"
        self.send(
            f"<b>{emoji} TRADE CLOSED</b>\n"
            f"Symbol : <code>{symbol}</code>\n"
            f"Side   : {side}\n"
            f"Exit   : {exit_price:.4f}\n"
            f"PnL    : <b>{pnl:+.2f} USDT</b>"
        )

    def error(self, message: str) -> None:
        self.send(f"<b>⚠️ ERROR</b>\n{message}")

    def risk_alert(self, message: str) -> None:
        self.send(f"<b>🚨 RISK ALERT</b>\n{message}")

    def info(self, message: str) -> None:
        self.send(f"ℹ️ {message}")

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _send_daily_report(self, chat_id: str) -> None:
        """Sends end-of-day performance summary to Telegram."""
        data = self._get_status()
        if not data:
            return
        perf   = data.get("performance", {})
        equity = data.get("equity", 0)
        risk   = data.get("risk", {})
        dd     = risk.get("drawdown_pct", 0)

        total_pnl  = perf.get("total_pnl", 0)
        total_tr   = perf.get("total_trades", 0)
        win_rate   = perf.get("win_rate", 0) * 100
        best       = perf.get("best_trade", 0)
        worst      = perf.get("worst_trade", 0)

        emoji = "📈" if total_pnl >= 0 else "📉"
        text = (
            f"{emoji} <b>Daily Report</b>\n\n"
            f"Equity     : <b>${equity:.2f} USDT</b>\n"
            f"Total PnL  : <b>{total_pnl:+.2f} USDT</b>\n"
            f"Trades     : {total_tr}\n"
            f"Win rate   : {win_rate:.1f}%\n"
            f"Best trade : {best:+.2f} USDT\n"
            f"Worst trade: {worst:+.2f} USDT\n"
            f"Drawdown   : {dd:.1f}%"
        )
        self._send_message(chat_id, text)

    def _get_status(self) -> Optional[dict]:
        if self._controller is None:
            return None
        try:
            return self._controller.get_status()
        except Exception:
            return None
