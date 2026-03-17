"""
execution/order_manager.py
---------------------------
Higher-level trade lifecycle management.  Coordinates between
BinanceFuturesClient (API) and RiskManager (sizing / guards).

Workflow for opening a trade
-----------------------------
1. Verify risk checks pass (RiskManager.can_trade, not at capacity, etc.)
2. Set leverage + isolated margin on the symbol
3. Compute qty / SL / TP via RiskManager.position_size
4. Place entry market order
5. Place SL stop-market order
6. Place TP take-profit-market order
7. Record position in RiskManager
"""

import logging
from typing import Optional, Tuple

from config.settings import (
    DEFAULT_LEVERAGE, ORDER_TYPE,
    TRAILING_SL_ATR_MULT, BREAKEVEN_ATR_TRIGGER, MAX_FUNDING_RATE,
)
from execution.binance_client import BinanceFuturesClient
from risk.risk_manager import RiskManager
from signals.generator import TradingSignal

logger = logging.getLogger(__name__)


class OrderManager:

    def __init__(self, client: BinanceFuturesClient, risk: RiskManager):
        self.client = client
        self.risk   = risk
        # track SL/TP order IDs so we can cancel them on manual close
        self._sl_orders: dict = {}   # symbol → orderId
        self._tp_orders: dict = {}   # symbol → orderId

    # ──────────────────────────────────────────────────────────────────────────
    # Open trade
    # ──────────────────────────────────────────────────────────────────────────

    def open_trade(self, signal: TradingSignal) -> bool:
        """
        Attempt to open a trade based on *signal*.

        Returns True if the trade was opened successfully, False otherwise.
        """
        symbol    = signal.symbol
        direction = signal.direction   # +1 or -1

        # ── Guard checks ──────────────────────────────────────────────────────
        if not self.risk.can_trade:
            logger.warning("Trade blocked by risk manager for %s", symbol)
            return False
        if self.risk.at_capacity:
            logger.info("Max positions reached — skipping %s", symbol)
            return False
        if self.risk.is_open(symbol):
            logger.info("Already have open position for %s — skipping", symbol)
            return False
        if signal.atr <= 0:
            logger.warning("ATR is 0 for %s — cannot size position", symbol)
            return False

        side       = "BUY"  if direction == 1 else "SELL"
        close_side = "SELL" if direction == 1 else "BUY"
        leverage   = self.risk.get_leverage(symbol)

        # ── Size the trade ─────────────────────────────────────────────────────
        qty, stop_dist, tp_dist = self.risk.position_size(
            signal.entry_price, signal.atr, leverage)
        if qty <= 0:
            logger.warning("Position size computed as 0 for %s — skipping", symbol)
            return False

        sl_price = self.risk.sl_price(signal.entry_price, signal.atr,
                                       "LONG" if direction == 1 else "SHORT")
        tp_price = self.risk.tp_price(signal.entry_price, signal.atr,
                                       "LONG" if direction == 1 else "SHORT")

        logger.info("Opening %s %s  qty=%.6f  entry≈%.4f  SL=%.4f  TP=%.4f",
                    side, symbol, qty, signal.entry_price, sl_price, tp_price)

        # Funding rate check
        if not self._funding_rate_ok(symbol):
            return False

        # ── Pre-flight: check available margin ────────────────────────────────
        required_margin = (qty * signal.entry_price) / leverage
        available       = self.client.get_available_balance()
        if required_margin > available * 0.95:   # 5% safety buffer
            logger.warning(
                "Insufficient margin for %s: need %.2f USDT, "
                "have %.2f USDT available — skipping",
                symbol, required_margin, available,
            )
            return False

        # ── API calls ──────────────────────────────────────────────────────────
        try:
            self.client.set_isolated_margin(symbol)
            self.client.set_leverage(symbol, leverage)

            # Entry
            entry_order = self.client.market_order(symbol, side, qty)

            # Get actual fill price (may differ from signal.entry_price)
            fill_price = float(entry_order.get("avgPrice", signal.entry_price))
            if fill_price == 0:
                fill_price = self.client.get_mark_price(symbol)

            # Recalculate SL / TP from actual fill price
            sl_price = self.risk.sl_price(fill_price, signal.atr,
                                           "LONG" if direction == 1 else "SHORT")
            tp_price = self.risk.tp_price(fill_price, signal.atr,
                                           "LONG" if direction == 1 else "SHORT")

            # Stop-loss
            try:
                sl_order = self.client.stop_market_order(
                    symbol, close_side, qty, sl_price)
                self._sl_orders[symbol] = sl_order.get("orderId")
            except Exception as exc:
                logger.error("SL order failed for %s: %s — will close manually", symbol, exc)

            # Take-profit
            try:
                tp_order = self.client.take_profit_market_order(
                    symbol, close_side, qty, tp_price)
                self._tp_orders[symbol] = tp_order.get("orderId")
            except Exception as exc:
                logger.error("TP order failed for %s: %s", symbol, exc)

            # Record in risk manager
            self.risk.record_trade_open(symbol, "LONG" if direction == 1 else "SHORT",
                                         qty, fill_price, sl_price, tp_price,
                                         confidence=signal.confidence,
                                         atr=signal.atr)
            return True

        except Exception as exc:
            logger.error("Failed to open trade for %s: %s", symbol, exc)
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # Open trade from allocator decision (Claude pre-decided qty/leverage)
    # ──────────────────────────────────────────────────────────────────────────

    def open_allocated_trade(self, decision) -> bool:
        """
        Open a trade using an AllocationDecision from PortfolioAllocator.

        qty = (usdt_allocation × leverage) / entry_price
        required_margin = usdt_allocation  (what we post as collateral)
        """
        from risk.portfolio_allocator import AllocationDecision
        d: AllocationDecision = decision

        if not self.risk.can_trade:
            return False
        if self.risk.at_capacity:
            return False
        if self.risk.is_open(d.symbol):
            logger.info("Already open position for %s — skipping", d.symbol)
            return False
        if d.atr <= 0 or d.entry_price <= 0:
            logger.warning("Missing price/ATR for %s — skipping", d.symbol)
            return False

        # Minimum confidence gate — only high-conviction trades
        MIN_CONFIDENCE = 0.68
        if d.confidence < MIN_CONFIDENCE:
            logger.info(
                "[%s] Confidence %.0f%% below %.0f%% threshold — skipping",
                d.symbol, d.confidence * 100, MIN_CONFIDENCE * 100,
            )
            return False

        # Funding rate check — skip if holding cost too high
        if not self._funding_rate_ok(d.symbol):
            return False

        # Check free margin before committing
        available = self.client.get_available_balance()
        if d.usdt_allocation > available * 0.92:
            logger.warning(
                "Insufficient margin for %s: need $%.2f, have $%.2f free",
                d.symbol, d.usdt_allocation, available,
            )
            return False

        side       = "BUY"  if d.direction == 1 else "SELL"
        close_side = "SELL" if d.direction == 1 else "BUY"
        trade_side = "LONG" if d.direction == 1 else "SHORT"

        # qty = leveraged notional / price
        qty = (d.usdt_allocation * d.leverage) / d.entry_price

        logger.info(
            "Allocated trade: %s %s  alloc=$%.2f  lev=%dx  qty≈%.6f  entry≈%.4f",
            side, d.symbol, d.usdt_allocation, d.leverage, qty, d.entry_price,
        )

        sl_price = self.risk.sl_price(d.entry_price, d.atr, trade_side)
        tp_price = self.risk.tp_price(d.entry_price, d.atr, trade_side)

        try:
            self.client.set_isolated_margin(d.symbol)
            self.client.set_leverage(d.symbol, d.leverage)

            entry_order = self.client.market_order(d.symbol, side, qty)
            fill_price  = float(entry_order.get("avgPrice", d.entry_price)) or d.entry_price
            if fill_price == 0:
                fill_price = self.client.get_mark_price(d.symbol)

            sl_price = self.risk.sl_price(fill_price, d.atr, trade_side)
            tp_price = self.risk.tp_price(fill_price, d.atr, trade_side)

            filled_qty = float(entry_order.get("executedQty", qty)) or qty

            try:
                sl_order = self.client.stop_market_order(d.symbol, close_side, filled_qty, sl_price)
                self._sl_orders[d.symbol] = sl_order.get("orderId")
            except Exception as exc:
                logger.error("SL order failed for %s: %s", d.symbol, exc)

            try:
                tp_order = self.client.take_profit_market_order(d.symbol, close_side, filled_qty, tp_price)
                self._tp_orders[d.symbol] = tp_order.get("orderId")
            except Exception as exc:
                logger.error("TP order failed for %s: %s", d.symbol, exc)

            self.risk.record_trade_open(d.symbol, trade_side, filled_qty,
                                        fill_price, sl_price, tp_price,
                                        confidence=d.confidence,
                                        atr=d.atr)
            logger.info(
                "Allocated trade opened: %s %s qty=%.6f @ %.4f  SL=%.4f  TP=%.4f",
                trade_side, d.symbol, filled_qty, fill_price, sl_price, tp_price,
            )
            return True

        except Exception as exc:
            logger.error("Failed to open allocated trade for %s: %s", d.symbol, exc)
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # Close trade
    # ──────────────────────────────────────────────────────────────────────────

    def close_trade(self, symbol: str) -> Optional[float]:
        """
        Manually close an open position for *symbol*.
        Cancels any pending SL / TP orders first.
        Returns realised PnL estimate or None.
        """
        if not self.risk.is_open(symbol):
            logger.warning("No open position tracked for %s", symbol)
            return None

        # Cancel SL / TP orders
        for order_dict in (self._sl_orders, self._tp_orders):
            oid = order_dict.pop(symbol, None)
            if oid:
                self.client.cancel_order(symbol, oid)

        # Market close
        try:
            self.client.cancel_all_orders(symbol)
            close_order = self.client.close_position(symbol)
            exit_price  = float(close_order.get("avgPrice", 0)) if close_order else None
            if not exit_price:
                exit_price = self.client.get_mark_price(symbol)
        except Exception as exc:
            logger.error("Error closing position for %s: %s", symbol, exc)
            exit_price = None

        pnl = self.risk.record_trade_close(symbol, exit_price)
        return pnl

    # ──────────────────────────────────────────────────────────────────────────
    # Position monitoring
    # ──────────────────────────────────────────────────────────────────────────

    def sync_positions(self) -> None:
        """
        Reconcile internal position tracking with the exchange.

        1. Removes internally tracked positions that no longer exist on Binance
           (SL / TP hit while bot was running or sleeping).
        2. Adds any live Binance positions that the bot doesn't know about
           (e.g. positions opened in a previous session / manual trades).
        """
        try:
            raw = self.client.get_all_positions()
            live: dict = {}
            for p in raw:
                amt = float(p.get("positionAmt", 0))
                if abs(amt) > 0:
                    live[p["symbol"]] = {
                        "positionAmt":      amt,
                        "entryPrice":       float(p.get("entryPrice", 0)),
                        "liquidationPrice": float(p.get("liquidationPrice", 0)),
                    }
        except Exception as exc:
            logger.error("sync_positions failed: %s", exc)
            return

        # ── Remove positions the bot tracks but Binance closed ────────────────
        closed = []
        for sym in list(self.risk._open_positions.keys()):
            if sym not in live:
                logger.info("Position for %s no longer live — syncing close.", sym)
                exit_price = self.client.get_mark_price(sym)
                self.risk.record_trade_close(sym, exit_price)
                self._sl_orders.pop(sym, None)
                self._tp_orders.pop(sym, None)
                closed.append(sym)
        if closed:
            logger.info("sync_positions: closed %s", closed)

        # ── Add positions Binance has but the bot doesn't know about ──────────
        added = []
        for sym, info in live.items():
            if not self.risk.is_open(sym):
                amt   = info["positionAmt"]
                side  = "LONG" if amt > 0 else "SHORT"
                entry = info["entryPrice"]
                liq   = info.get("liquidationPrice", 0)
                qty   = abs(amt)

                logger.info(
                    "Discovered untracked position: %s %s qty=%.6f @ %.4f — "
                    "placing SL/TP automatically",
                    side, sym, qty, entry,
                )

                # Compute ATR-based SL/TP and place orders immediately
                sl_price, tp_price = self._place_protection(sym, side, qty, entry, liq)

                self.risk.record_trade_open(sym, side, qty, entry,
                                            sl_price, tp_price,
                                            confidence=0.5)
                added.append(sym)
        if added:
            logger.info("sync_positions: discovered + protected %s", added)

    # ──────────────────────────────────────────────────────────────────────────
    # Auto-protection for discovered / legacy positions
    # ──────────────────────────────────────────────────────────────────────────

    def _get_atr(self, symbol: str, period: int = 14) -> float:
        """Compute ATR from the last 14 1-hour candles."""
        try:
            klines = self.client.client.futures_klines(
                symbol=symbol, interval="1h", limit=period + 5)
            highs  = [float(k[2]) for k in klines]
            lows   = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            trs = [
                max(highs[i] - lows[i],
                    abs(highs[i] - closes[i - 1]),
                    abs(lows[i]  - closes[i - 1]))
                for i in range(1, len(closes))
            ]
            return sum(trs[-period:]) / period
        except Exception:
            return 0.0

    def _place_protection(self, symbol: str, side: str,
                          qty: float, entry: float,
                          liq: float = 0.0) -> tuple:
        """
        Place SL + TP orders for a position that has none.
        Returns (sl_price, tp_price) that were actually used.
        SL for SHORT is capped below the liquidation price so it always fires.
        """
        atr = self._get_atr(symbol)
        if atr <= 0:
            logger.warning("Cannot place protection for %s — ATR=0", symbol)
            return 0.0, 0.0

        close_side = "BUY" if side == "SHORT" else "SELL"

        if side == "LONG":
            sl_raw = entry - atr * 2.0
            tp_raw = entry + atr * 3.0
        else:
            # Cap SL below liquidation price (with 0.7% buffer)
            sl_raw = entry + atr * 2.0
            if liq > 0:
                sl_raw = min(sl_raw, liq * 0.993)
            tp_raw = entry - atr * 3.0

        sl_price = self.client._round_price(symbol, sl_raw)
        tp_price = self.client._round_price(symbol, tp_raw)

        # Cancel any stale orders first
        self.client.cancel_all_orders(symbol)

        try:
            sl_order = self.client.stop_market_order(symbol, close_side, qty, sl_price)
            self._sl_orders[symbol] = sl_order.get("algoId") or sl_order.get("orderId")
            logger.info("Protection SL placed: %s %s @ %.5f", side, symbol, sl_price)
        except Exception as exc:
            logger.error("Failed to place protection SL for %s: %s", symbol, exc)

        try:
            tp_order = self.client.take_profit_market_order(symbol, close_side, qty, tp_price)
            self._tp_orders[symbol] = tp_order.get("algoId") or tp_order.get("orderId")
            logger.info("Protection TP placed: %s %s @ %.5f", side, symbol, tp_price)
        except Exception as exc:
            logger.error("Failed to place protection TP for %s: %s", symbol, exc)

        return sl_price, tp_price

    # ──────────────────────────────────────────────────────────────────────────
    # Position rotation  (professional trader behaviour)
    # ──────────────────────────────────────────────────────────────────────────

    # Tuning knobs
    _MIN_HOLD_MIN  = 15     # never exit a trade within first 15 minutes
    _STALE_MIN     = 30     # flat position for 30+ min = dead capital
    _LOSS_THRESH   = -0.005 # -0.5 % from entry = "losing trade"
    _PROFIT_LOCK   = 0.003  # +0.3 % profit = let the winner run, never rotate
    _CONF_EDGE     = 0.15   # new signal must beat current confidence by ≥15 pp

    def rotate_positions(self, signals: list, alerts=None) -> list:
        """
        Professional position management: close underperforming positions when
        a clearly better opportunity appears.

        Rules:
          1. Never touch a position in the first MIN_HOLD_MIN minutes.
          2. Never close a position that's already profitable (let winners run).
          3. Rotate if the position is LOSING (< -0.5%) AND a new signal with
             significantly higher confidence exists.
          4. Rotate if the position is STALE (flat for 30+ min) AND a much
             better signal exists — dead capital should work harder.
          5. New signal must beat the current trade's confidence by CONF_EDGE
             to justify the rotation cost (fees + slippage).

        Returns the list of symbols that were rotated out (slots now free).
        """
        from datetime import datetime, timezone

        if not signals or not self.risk._open_positions:
            return []

        now = datetime.now(timezone.utc)

        # Build a quick lookup of best unoccupied signal
        free_signals = [s for s in signals if not self.risk.is_open(s.symbol)]
        if not free_signals:
            return []

        rotated = []

        for symbol, pos in list(self.risk._open_positions.items()):
            opened_at = pos.get("opened_at")
            if opened_at is None:
                continue

            hold_min = (now - opened_at).total_seconds() / 60.0

            # Rule 1: minimum hold time
            if hold_min < self._MIN_HOLD_MIN:
                continue

            # Live mark price for PnL check
            try:
                mark = self.client.get_mark_price(symbol)
            except Exception:
                continue

            entry = pos.get("entry_price", 0)
            if entry == 0:
                continue

            side = pos.get("side", "LONG")
            pnl_pct = ((mark - entry) / entry) if side == "LONG" else ((entry - mark) / entry)

            # Rule 2: never cut a profitable trade
            if pnl_pct >= self._PROFIT_LOCK:
                continue

            is_losing = pnl_pct < self._LOSS_THRESH
            is_stale  = hold_min >= self._STALE_MIN and abs(pnl_pct) < self._PROFIT_LOCK

            if not (is_losing or is_stale):
                continue

            # Find best free signal that's significantly better
            best = max(free_signals, key=lambda s: s.confidence)
            current_conf = pos.get("confidence", 0.5)

            if best.confidence < current_conf + self._CONF_EDGE:
                logger.debug(
                    "Rotation candidate %s (%s, pnl=%.2f%%) — no signal "
                    "strong enough (best=%.0f%% vs need %.0f%%)",
                    symbol, "losing" if is_losing else "stale",
                    pnl_pct * 100, best.confidence * 100,
                    (current_conf + self._CONF_EDGE) * 100,
                )
                continue

            reason = "losing" if is_losing else "stale"
            logger.info(
                "ROTATE ▶ closing %s %s  (hold=%.0fmin  pnl=%+.2f%%  %s)  "
                "→ will open %s (conf=%.0f%%)",
                symbol, side, hold_min, pnl_pct * 100, reason,
                best.symbol, best.confidence * 100,
            )

            pnl = self.close_trade(symbol)

            if alerts:
                exit_price = self.client.get_mark_price(symbol)
                alerts.trade_closed(
                    symbol=symbol, side=side,
                    pnl=pnl or 0.0, exit_price=exit_price,
                )
                alerts.info(
                    f"🔄 Rotated: closed {symbol} ({reason} {pnl_pct*100:+.1f}%) "
                    f"→ opening {best.symbol} (conf {best.confidence:.0%})"
                )

            # Remove this symbol from free_signals perspective so we don't
            # rotate two old positions into the same new symbol
            free_signals = [s for s in free_signals if s.symbol != best.symbol]
            rotated.append(symbol)

        if rotated:
            logger.info("Rotation complete — freed slots: %s", rotated)

        return rotated

    # ──────────────────────────────────────────────────────────────────────────
    # Funding rate filter
    # ──────────────────────────────────────────────────────────────────────────

    def _funding_rate_ok(self, symbol: str) -> bool:
        """
        Returns False if the current funding rate is too expensive to hold.
        Binance charges funding every 8 h.  If |rate| > MAX_FUNDING_RATE we
        skip the trade — the fee would eat our edge.
        """
        try:
            data = self.client.client.futures_funding_rate(symbol=symbol, limit=1)
            if not data:
                return True
            rate = abs(float(data[0].get("fundingRate", 0)))
            if rate > MAX_FUNDING_RATE:
                logger.info(
                    "Skipping %s — funding rate %.4f%% exceeds limit %.4f%%",
                    symbol, rate * 100, MAX_FUNDING_RATE * 100,
                )
                return False
        except Exception:
            pass   # if we can't check, don't block the trade
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # Trailing stop-loss + breakeven management
    # ──────────────────────────────────────────────────────────────────────────

    def check_position_health(self, alerts=None) -> None:
        """
        Runs every tick. Autonomously:
          1. Re-places SL/TP if they're missing (order got cancelled / never placed).
          2. Fires a Telegram warning if a position is within 10% of liquidation.
          3. Fires a Telegram alert if unrealised loss exceeds 5%.
        The bot handles all of this — no manual intervention needed.
        """
        for symbol, pos in list(self.risk._open_positions.items()):
            side  = pos.get("side", "LONG")
            entry = pos.get("entry_price", 0)
            qty   = pos.get("qty", 0)
            liq   = 0.0

            try:
                mark = self.client.get_mark_price(symbol)
            except Exception:
                continue

            # ── Liquidation proximity warning ─────────────────────────────────
            try:
                raw = self.client.client.futures_position_information(symbol=symbol)
                if raw:
                    liq = float(raw[0].get("liquidationPrice", 0))
            except Exception:
                pass

            if liq > 0:
                if side == "LONG":
                    liq_dist_pct = (mark - liq) / mark
                else:
                    liq_dist_pct = (liq - mark) / mark

                if 0 < liq_dist_pct < 0.10:   # within 10% of liquidation
                    if alerts:
                        alerts.risk_alert(
                            f"⚠️ {symbol} {side} is {liq_dist_pct*100:.1f}% away from "
                            f"LIQUIDATION (mark={mark:.4f}, liq={liq:.4f})"
                        )
                    logger.warning(
                        "LIQUIDATION WARNING: %s %s mark=%.4f liq=%.4f (%.1f%% away)",
                        symbol, side, mark, liq, liq_dist_pct * 100,
                    )

            # ── Large loss alert ───────────────────────────────────────────────
            if entry > 0:
                pnl_pct = ((mark - entry) / entry) if side == "LONG" else ((entry - mark) / entry)
                if pnl_pct < -0.05 and not pos.get("_loss_alert_sent"):
                    if alerts:
                        pnl_usdt = pnl_pct * entry * qty
                        alerts.risk_alert(
                            f"📉 {symbol} {side} is down {pnl_pct*100:.1f}% "
                            f"({pnl_usdt:+.2f} USDT). Consider rotation or manual review."
                        )
                    self.risk._open_positions[symbol]["_loss_alert_sent"] = True
                    logger.warning(
                        "LOSS ALERT: %s %s pnl=%.2f%%", symbol, side, pnl_pct * 100)

            # ── Re-place missing SL/TP ────────────────────────────────────────
            has_sl = symbol in self._sl_orders and self._sl_orders[symbol]
            has_tp = symbol in self._tp_orders and self._tp_orders[symbol]

            if not (has_sl and has_tp) and entry > 0 and qty > 0:
                logger.warning(
                    "%s has missing orders (SL=%s TP=%s) — re-placing automatically",
                    symbol, has_sl, has_tp,
                )
                sl_price, tp_price = self._place_protection(symbol, side, qty, entry, liq)
                if sl_price:
                    self.risk._open_positions[symbol]["stop_loss"] = sl_price
                if tp_price:
                    self.risk._open_positions[symbol]["take_profit"] = tp_price
                if alerts and (sl_price or tp_price):
                    alerts.info(
                        f"🛡️ Auto-placed missing SL/TP for {symbol}: "
                        f"SL={sl_price:.4f}  TP={tp_price:.4f}"
                    )

            # ── 48-hour time exit — close dead trades that haven't moved ──────
            from config.settings import TRADE_MAX_HOLD_HOURS
            opened_at = pos.get("opened_at")
            if opened_at is not None and entry > 0:
                from datetime import datetime, timezone
                hold_hours = (datetime.now(timezone.utc) - opened_at).total_seconds() / 3600
                if hold_hours >= TRADE_MAX_HOLD_HOURS:
                    pnl_pct = ((mark - entry) / entry) if side == "LONG" else ((entry - mark) / entry)
                    # Only time-exit if trade is flat or barely profitable (not a winner)
                    if pnl_pct < 0.01:
                        logger.info(
                            "TIME EXIT: %s held %.1fh with pnl=%.2f%% — closing dead trade",
                            symbol, hold_hours, pnl_pct * 100,
                        )
                        if alerts:
                            alerts.info(
                                f"⏰ Time exit: {symbol} held {hold_hours:.0f}h with no movement "
                                f"({pnl_pct*100:+.1f}%) — closing to free capital."
                            )
                        try:
                            self.close_trade(symbol)
                        except Exception as exc:
                            logger.error("Time exit failed for %s: %s", symbol, exc)

    def update_trailing_stops(self, alerts=None) -> None:
        """
        Called every main-loop tick for all open positions.

        1. Breakeven: once price moves +1×ATR from entry, move SL to entry.
           The trade becomes risk-free — worst case is 0 loss.

        2. Trailing SL: once in profit, the SL follows price at 1.5×ATR
           distance, locking in gains progressively.  Only moves in the
           favourable direction — never gets worse.
        """
        for symbol, pos in list(self.risk._open_positions.items()):
            atr = pos.get("atr", 0)
            if atr <= 0:
                continue   # can't trail without ATR (e.g. discovered positions)

            side       = pos["side"]
            entry      = pos["entry_price"]
            current_sl = pos.get("stop_loss", 0)
            qty        = pos["qty"]

            try:
                mark = self.client.get_mark_price(symbol)
            except Exception:
                continue

            new_sl = None

            if side == "LONG":
                # ── Breakeven ──────────────────────────────────────────────
                if not pos.get("breakeven_set") and mark >= entry + atr * BREAKEVEN_ATR_TRIGGER:
                    new_sl = entry
                    self.risk._open_positions[symbol]["breakeven_set"] = True
                    logger.info("BREAKEVEN ✅ %s — SL moved to entry %.4f", symbol, entry)
                    if alerts:
                        alerts.info(f"✅ Breakeven set on {symbol} — trade is now risk-free")

                # ── Trailing SL ────────────────────────────────────────────
                trail_sl = mark - atr * TRAILING_SL_ATR_MULT
                if trail_sl > (current_sl or 0) + atr * 0.1:
                    # Only upgrade if meaningfully better than breakeven result
                    if new_sl is None or trail_sl > new_sl:
                        new_sl = trail_sl

            else:  # SHORT
                # ── Breakeven ──────────────────────────────────────────────
                if not pos.get("breakeven_set") and mark <= entry - atr * BREAKEVEN_ATR_TRIGGER:
                    new_sl = entry
                    self.risk._open_positions[symbol]["breakeven_set"] = True
                    logger.info("BREAKEVEN ✅ %s — SL moved to entry %.4f", symbol, entry)
                    if alerts:
                        alerts.info(f"✅ Breakeven set on {symbol} — trade is now risk-free")

                # ── Trailing SL ────────────────────────────────────────────
                trail_sl = mark + atr * TRAILING_SL_ATR_MULT
                if current_sl == 0 or trail_sl < current_sl - atr * 0.1:
                    if new_sl is None or trail_sl < new_sl:
                        new_sl = trail_sl

            if new_sl is not None:
                self._update_sl(symbol, side, qty, new_sl)

    def _update_sl(self, symbol: str, side: str, qty: float, new_sl: float) -> None:
        """Cancel the existing SL order and place a new one at new_sl."""
        close_side = "SELL" if side == "LONG" else "BUY"
        old_id = self._sl_orders.pop(symbol, None)
        if old_id:
            self.client.cancel_order(symbol, old_id)
        try:
            order = self.client.stop_market_order(symbol, close_side, qty, new_sl)
            self._sl_orders[symbol] = order.get("orderId")
            self.risk._open_positions[symbol]["stop_loss"] = new_sl
            logger.info("Trailing SL updated: %s → %.4f", symbol, new_sl)
        except Exception as exc:
            logger.error("Failed to update trailing SL for %s: %s", symbol, exc)
