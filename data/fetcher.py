"""
data/fetcher.py
---------------
Handles all communication with Binance Futures REST API for market data,
account information, and order-book snapshots.
"""

import logging
import time
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from config.settings import (
    API_KEY, API_SECRET, TESTNET,
    LOOKBACK_CANDLES, TIMEFRAME,
)

logger = logging.getLogger(__name__)


class DataFetcher:
    """
    Thin wrapper around the python-binance Client that provides
    clean DataFrames and handles retries / rate-limiting gracefully.
    """

    _INTERVAL_MAP = {
        "1m":  Client.KLINE_INTERVAL_1MINUTE,
        "3m":  Client.KLINE_INTERVAL_3MINUTE,
        "5m":  Client.KLINE_INTERVAL_5MINUTE,
        "15m": Client.KLINE_INTERVAL_15MINUTE,
        "30m": Client.KLINE_INTERVAL_30MINUTE,
        "1h":  Client.KLINE_INTERVAL_1HOUR,
        "2h":  Client.KLINE_INTERVAL_2HOUR,
        "4h":  Client.KLINE_INTERVAL_4HOUR,
        "6h":  Client.KLINE_INTERVAL_6HOUR,
        "8h":  Client.KLINE_INTERVAL_8HOUR,
        "12h": Client.KLINE_INTERVAL_12HOUR,
        "1d":  Client.KLINE_INTERVAL_1DAY,
    }

    def __init__(self, api_key: str = API_KEY, api_secret: str = API_SECRET,
                 testnet: bool = TESTNET, max_retries: int = 3):
        self.max_retries = max_retries
        self.client = Client(api_key, api_secret, testnet=testnet)
        if testnet:
            # Point REST base URL to futures testnet
            self.client.FUTURES_URL = "https://testnet.binancefuture.com"
        logger.info("DataFetcher initialised (testnet=%s)", testnet)

    # ──────────────────────────────────────────────────────────────────────────
    # Klines / OHLCV
    # ──────────────────────────────────────────────────────────────────────────

    def get_klines(self, symbol: str, interval: str = TIMEFRAME,
                   limit: int = LOOKBACK_CANDLES) -> pd.DataFrame:
        """
        Fetch the most recent *limit* closed OHLCV candles for *symbol*.

        Returns
        -------
        pd.DataFrame with columns:
            open_time, open, high, low, close, volume,
            close_time, quote_volume, trades, taker_buy_base,
            taker_buy_quote
        """
        binterval = self._INTERVAL_MAP.get(interval)
        if binterval is None:
            raise ValueError(f"Unknown interval '{interval}'. "
                             f"Valid: {list(self._INTERVAL_MAP)}")

        raw = self._retry(
            self.client.futures_klines,
            symbol=symbol,
            interval=binterval,
            limit=limit,
        )
        return self._parse_klines(raw)

    def _parse_klines(self, raw: list) -> pd.DataFrame:
        cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "_ignore",
        ]
        df = pd.DataFrame(raw, columns=cols)
        df.drop(columns=["_ignore"], inplace=True)

        # Convert types
        for col in ["open", "high", "low", "close", "volume",
                    "quote_volume", "taker_buy_base", "taker_buy_quote"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["trades"] = pd.to_numeric(df["trades"], errors="coerce").astype(int)

        df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        df.set_index("open_time", inplace=True)
        df.sort_index(inplace=True)

        # Drop the still-open (last) candle to avoid look-ahead bias
        df = df.iloc[:-1]
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Market info
    # ──────────────────────────────────────────────────────────────────────────

    def get_ticker_24h(self, symbol: str) -> dict:
        """Return 24-hour price change statistics for *symbol*."""
        return self._retry(self.client.futures_ticker, symbol=symbol)

    def get_all_tickers_24h(self) -> List[dict]:
        """Return 24-hour stats for all futures symbols."""
        return self._retry(self.client.futures_ticker)

    def get_active_usdt_perps(self) -> List[dict]:
        """
        Return all actively-trading USDT-margined perpetual contracts as a
        list of dicts with keys: symbol, priceChangePercent, quoteVolume.

        One bulk API call — very cheap on rate-limit quota.
        """
        tickers = self.get_all_tickers_24h()
        result  = []
        for t in tickers:
            sym = t.get("symbol", "")
            if not sym.endswith("USDT"):
                continue
            # Skip non-perpetual contracts (delivery contracts have a date suffix)
            # Delivery contracts look like BTCUSDT_230929 — skip them
            if "_" in sym:
                continue
            result.append({
                "symbol":             sym,
                "priceChangePercent": float(t.get("priceChangePercent", 0)),
                "quoteVolume":        float(t.get("quoteVolume",        0)),
                "lastPrice":          float(t.get("lastPrice",          0)),
            })
        return result

    def get_order_book(self, symbol: str, limit: int = 20) -> dict:
        """Return order book snapshot (bids / asks)."""
        return self._retry(self.client.futures_order_book,
                           symbol=symbol, limit=limit)

    def get_funding_rate(self, symbol: str) -> float:
        """Return the current funding rate for *symbol*."""
        info = self._retry(self.client.futures_mark_price, symbol=symbol)
        return float(info.get("lastFundingRate", 0))

    def get_open_interest(self, symbol: str) -> float:
        """Return notional open interest for *symbol*."""
        oi = self._retry(self.client.futures_open_interest, symbol=symbol)
        return float(oi.get("openInterest", 0))

    def get_symbol_info(self, symbol: str) -> Optional[dict]:
        """Return exchange info for a single futures symbol."""
        info = self._retry(self.client.futures_exchange_info)
        for s in info.get("symbols", []):
            if s["symbol"] == symbol:
                return s
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # Account
    # ──────────────────────────────────────────────────────────────────────────

    def get_account_balance(self, asset: str = "USDT") -> float:
        """Return available balance for *asset* in the futures wallet."""
        balances = self._retry(self.client.futures_account_balance)
        for b in balances:
            if b["asset"] == asset:
                return float(b["availableBalance"])
        return 0.0

    def get_account_equity(self, asset: str = "USDT") -> float:
        """Return total wallet balance (unrealised PnL included)."""
        account = self._retry(self.client.futures_account)
        return float(account.get("totalMarginBalance", 0))

    def get_open_positions(self) -> List[dict]:
        """Return all positions with non-zero position amount."""
        positions = self._retry(self.client.futures_position_information)
        return [p for p in positions if float(p.get("positionAmt", 0)) != 0]

    def get_open_orders(self, symbol: Optional[str] = None) -> List[dict]:
        """Return open orders, optionally filtered by symbol."""
        kwargs = {"symbol": symbol} if symbol else {}
        return self._retry(self.client.futures_get_open_orders, **kwargs)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _retry(self, fn, *args, **kwargs):
        """Call *fn* with exponential back-off on transient API errors."""
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except BinanceAPIException as exc:
                # -1003 = too many requests; others may be transient
                if attempt == self.max_retries or exc.code not in (-1003, -1001):
                    raise
                wait = 2 ** attempt
                logger.warning("BinanceAPIException %s (attempt %d/%d) — "
                               "retrying in %ds", exc.code, attempt,
                               self.max_retries, wait)
                time.sleep(wait)
            except Exception as exc:
                if attempt == self.max_retries:
                    raise
                wait = 2 ** attempt
                logger.warning("Unexpected error %s — retrying in %ds", exc, wait)
                time.sleep(wait)
