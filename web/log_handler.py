"""
web/log_handler.py
-------------------
In-memory logging handler that buffers the last N log records so the
web dashboard can poll for new entries without a WebSocket.

Usage
-----
    logging.getLogger().addHandler(web_log_handler)

Clients poll GET /api/logs?since=<seq> and receive only records newer
than <seq>, keeping bandwidth minimal.
"""

import logging
import threading
from collections import deque
from datetime import datetime, timezone


class WebLogHandler(logging.Handler):
    MAX_RECORDS = 600

    def __init__(self):
        super().__init__()
        self._records: deque = deque(maxlen=self.MAX_RECORDS)
        self._seq    = 0
        self._lock   = threading.Lock()
        self._is_web_handler = True  # prevents setup_logging() from clearing us
        self.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            datefmt="%H:%M:%S",
        ))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()

        with self._lock:
            self._seq += 1
            self._records.append({
                "seq":   self._seq,
                "time":  datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "level": record.levelname,
                "name":  record.name.split(".")[-1],
                "msg":   msg,
            })

    def get_since(self, since_seq: int = 0) -> list:
        with self._lock:
            return [r for r in self._records if r["seq"] > since_seq]

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq


# Module-level singleton — imported by app.py and attached to root logger
web_log_handler = WebLogHandler()
