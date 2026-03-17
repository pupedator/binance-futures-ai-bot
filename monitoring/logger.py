"""
monitoring/logger.py
---------------------
Configures structured logging for the entire bot.
Outputs to both console (rich) and a rotating file.
"""

import logging
import logging.handlers
import os
from datetime import datetime

from rich.logging import RichHandler

from config.settings import LOG_DIR


def setup_logging(level: str = "INFO") -> None:
    """
    Call once at bot startup.  Creates:
      - Console handler  (rich, coloured)
      - File handler     (rotating, stored in LOG_DIR)
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Remove only console/file handlers — preserve any custom handlers
    # (e.g. WebLogHandler added by the web UI) that were attached before this call
    root.handlers = [
        h for h in root.handlers
        if not isinstance(h, (logging.StreamHandler, logging.handlers.RotatingFileHandler))
        or getattr(h, '_is_web_handler', False)
    ]

    # ── Console handler ───────────────────────────────────────────────────────
    console = RichHandler(
        level=numeric_level,
        rich_tracebacks=True,
        show_path=False,
        log_time_format="[%H:%M:%S]",
    )
    console.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console)

    # ── File handler ──────────────────────────────────────────────────────────
    log_file = os.path.join(
        LOG_DIR, f"bot_{datetime.utcnow().strftime('%Y%m%d')}.log")
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,   # 10 MB
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    ))
    root.addHandler(file_handler)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    logging.info("Logging initialised → %s", log_file)
