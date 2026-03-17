"""
utils/helpers.py
-----------------
Small utility functions used across the codebase.
"""

import functools
import logging
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")

_TIMEFRAME_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600,
    "8h": 28800, "12h": 43200, "1d": 86400,
}


def retry(max_attempts: int = 3, delay: float = 2.0,
          backoff: float = 2.0, exceptions=(Exception,)):
    """
    Decorator factory for retrying a function on exception.

    Usage
    -----
    @retry(max_attempts=5, delay=1.0)
    def unreliable_function():
        ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            wait = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        raise
                    logger.warning(
                        "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                        func.__name__, attempt, max_attempts, exc, wait,
                    )
                    time.sleep(wait)
                    wait *= backoff
        return wrapper
    return decorator


def timeframe_to_seconds(tf: str) -> int:
    """Convert a Binance timeframe string to seconds."""
    if tf not in _TIMEFRAME_SECONDS:
        raise ValueError(f"Unknown timeframe '{tf}'")
    return _TIMEFRAME_SECONDS[tf]


def format_price(price: float, decimals: int = 4) -> str:
    """Format a price with thousand-separators."""
    return f"{price:,.{decimals}f}"


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* between *lo* and *hi*."""
    return max(lo, min(hi, value))
