"""
execution/binance_client.py
----------------------------
Thin abstraction over python-binance Futures REST endpoints for
trade execution.  All order placement goes through this class.
"""

import logging
import math
import time
from typing import Optional

from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException

from config.settings import API_KEY, API_SECRET, TESTNET

logger = logging.getLogger(__name__)


class BinanceFuturesClient:
    """
    Handles order placement, cancellation, leverage setting, and
    symbol precision lookups for Binance USD-M Futures.
    """

    def __init__(self, api_key: str = API_KEY,
                 api_secret: str = API_SECRET,
                 testnet: bool = TESTNET):
        self.client = Client(api_key, api_secret, testnet=testnet)
        if testnet:
            self.client.FUTURES_URL = "https://testnet.binancefuture.com"
        self._precision_cache: dict = {}
        logger.info("BinanceFuturesClient initialised (testnet=%s)", testnet)

    # ──────────────────────────────────────────────────────────────────────────
    # Symbol info / precision
    # ──────────────────────────────────────────────────────────────────────────

    def _get_symbol_info(self, symbol: str) -> dict:
        if symbol not in self._precision_cache:
            info = self.client.futures_exchange_info()
            for s in info["symbols"]:
                if s["symbol"] == symbol:
                    self._precision_cache[symbol] = s
                    break
        return self._precision_cache.get(symbol, {})

    def _round_qty(self, symbol: str, qty: float) -> float:
        """Round quantity to the symbol's step size."""
        info = self._get_symbol_info(symbol)
        for f in info.get("filters", []):
            if f["filterType"] == "LOT_SIZE":
                step = float(f["stepSize"])
                precision = max(0, -int(math.log10(step)))
                return round(math.floor(qty / step) * step, precision)
        return round(qty, 3)

    def _round_price(self, symbol: str, price: float) -> float:
        """Round price to the symbol's tick size."""
        info = self._get_symbol_info(symbol)
        for f in info.get("filters", []):
            if f["filterType"] == "PRICE_FILTER":
                tick = float(f["tickSize"])
                precision = max(0, -int(math.log10(tick)))
                return round(round(price / tick) * tick, precision)
        return round(price, 2)

    # ──────────────────────────────────────────────────────────────────────────
    # Leverage / margin
    # ──────────────────────────────────────────────────────────────────────────

    def set_leverage(self, symbol: str, leverage: int) -> None:
        try:
            self.client.futures_change_leverage(symbol=symbol, leverage=leverage)
            logger.debug("Set leverage %dx for %s", leverage, symbol)
        except BinanceAPIException as exc:
            # -4300 = leverage not changed (already set) — safe to ignore
            if exc.code != -4300:
                raise

    def set_isolated_margin(self, symbol: str) -> None:
        try:
            self.client.futures_change_margin_type(
                symbol=symbol, marginType="ISOLATED")
        except BinanceAPIException as exc:
            if exc.code == -4046:   # Already isolated — fine
                pass
            elif exc.code == -4168:  # Multi-Assets mode active — skip, use cross margin
                logger.warning(
                    "Multi-Assets mode is ON for %s — using cross margin instead. "
                    "Disable it in Binance Futures Settings for isolated margin.", symbol)
            else:
                raise

    # ──────────────────────────────────────────────────────────────────────────
    # Order placement
    # ──────────────────────────────────────────────────────────────────────────

    def market_order(self, symbol: str, side: str, qty: float) -> dict:
        """
        Place a market order.

        Parameters
        ----------
        side : "BUY" or "SELL"
        qty  : position size in base asset units
        """
        qty = self._round_qty(symbol, qty)
        if qty <= 0:
            raise ValueError(f"Computed quantity {qty} is too small for {symbol}")
        try:
            order = self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="MARKET",
                quantity=qty,
            )
            logger.info("Market order filled: %s %s %s qty=%.6f  orderId=%s",
                        side, symbol, order.get("status"), qty, order.get("orderId"))
            return order
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error("Market order failed (%s %s): %s", side, symbol, exc)
            raise

    def limit_order(self, symbol: str, side: str,
                    qty: float, price: float) -> dict:
        qty   = self._round_qty(symbol, qty)
        price = self._round_price(symbol, price)
        try:
            order = self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="LIMIT",
                timeInForce="GTC",
                quantity=qty,
                price=price,
            )
            logger.info("Limit order placed: %s %s @ %.4f qty=%.6f orderId=%s",
                        side, symbol, price, qty, order.get("orderId"))
            return order
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error("Limit order failed (%s %s @ %.4f): %s",
                         side, symbol, price, exc)
            raise

    def stop_market_order(self, symbol: str, side: str,
                          qty: float, stop_price: float) -> dict:
        """Place a STOP_MARKET order (used for stop-losses)."""
        qty        = self._round_qty(symbol, qty)
        stop_price = self._round_price(symbol, stop_price)
        try:
            order = self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="STOP_MARKET",
                quantity=qty,
                stopPrice=stop_price,
                closePosition=False,
            )
            logger.info("Stop-market placed: %s %s stopPrice=%.4f orderId=%s",
                        side, symbol, stop_price, order.get("orderId"))
            return order
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error("Stop-market failed: %s", exc)
            raise

    def take_profit_market_order(self, symbol: str, side: str,
                                 qty: float, stop_price: float) -> dict:
        """Place a TAKE_PROFIT_MARKET order."""
        qty        = self._round_qty(symbol, qty)
        stop_price = self._round_price(symbol, stop_price)
        try:
            order = self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="TAKE_PROFIT_MARKET",
                quantity=qty,
                stopPrice=stop_price,
                closePosition=False,
            )
            logger.info("TP order placed: %s %s stopPrice=%.4f orderId=%s",
                        side, symbol, stop_price, order.get("orderId"))
            return order
        except (BinanceAPIException, BinanceOrderException) as exc:
            logger.error("TP order failed: %s", exc)
            raise

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        try:
            result = self.client.futures_cancel_order(
                symbol=symbol, orderId=order_id)
            logger.info("Cancelled order %s for %s", order_id, symbol)
            return result
        except BinanceAPIException as exc:
            logger.warning("Cancel order failed (may already be filled): %s", exc)
            return {}

    def cancel_all_orders(self, symbol: str) -> None:
        try:
            self.client.futures_cancel_all_open_orders(symbol=symbol)
            logger.info("Cancelled all open orders for %s", symbol)
        except BinanceAPIException as exc:
            logger.warning("Cancel-all failed for %s: %s", symbol, exc)

    def close_position(self, symbol: str,
                       position_side: str = "BOTH") -> Optional[dict]:
        """
        Close an open position using a market order in the opposite direction.
        Reads the current position amount from the API.
        """
        positions = self.client.futures_position_information(symbol=symbol)
        for pos in positions:
            amt = float(pos.get("positionAmt", 0))
            if abs(amt) > 0:
                side = "SELL" if amt > 0 else "BUY"
                return self.market_order(symbol, side, abs(amt))
        logger.warning("close_position: no open position found for %s", symbol)
        return None

    def get_mark_price(self, symbol: str) -> float:
        data = self.client.futures_mark_price(symbol=symbol)
        return float(data.get("markPrice", 0))

    def get_available_balance(self, asset: str = "USDT") -> float:
        """
        Return the truly free margin USDT.
        Uses futures_account() → maxWithdrawAmount which is the most accurate
        figure for what Binance will actually allow you to use for new orders.
        """
        try:
            account = self.client.futures_account()
            # maxWithdrawAmount is the safest proxy for free margin
            val = float(account.get("maxWithdrawAmount", 0))
            if val > 0:
                return val
            # Fallback: availableBalance from per-asset list
            for b in account.get("assets", []):
                if b.get("asset") == asset:
                    return float(b.get("availableBalance", 0))
        except Exception as exc:
            logger.warning("get_available_balance failed: %s", exc)
        return 0.0

    def get_all_positions(self) -> list:
        """Return raw position information for all symbols."""
        return self.client.futures_position_information()
