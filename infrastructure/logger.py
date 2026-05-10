"""
infrastructure/logger.py – Centralised logging configuration.

Call setup_logging() once at app startup (in app.py).
Every module then calls get_logger(__name__) to obtain its own logger.

Log format:
    2026-05-10 12:34:56 | INFO  | infrastructure.llm | LLM call start | level=B1 msgs=7
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_DIR = Path("logs")
_LOG_FILE = _LOG_DIR / "app.log"
_MAX_BYTES = 5 * 1024 * 1024   # 5 MB per file
_BACKUP_COUNT = 3
_FMT = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_setup_done = False


def setup_logging(level: int = logging.DEBUG) -> None:
    """
    Configure the root logger with:
      - RotatingFileHandler → logs/app.log (5 MB × 3 backups)
      - StreamHandler → stderr (same level)

    Safe to call multiple times (idempotent).
    """
    global _setup_done
    if _setup_done:
        return

    _LOG_DIR.mkdir(exist_ok=True)

    formatter = logging.Formatter(_FMT, datefmt=_DATE_FMT)

    file_handler = RotatingFileHandler(
        _LOG_FILE,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(level)

    root = logging.getLogger()
    root.setLevel(level)

    # Avoid adding duplicate handlers on Streamlit hot-reloads
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        root.addHandler(file_handler)
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stderr
               for h in root.handlers):
        root.addHandler(stream_handler)

    # Quieten noisy third-party loggers
    for noisy in ("httpx", "httpcore", "openai", "chromadb", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _setup_done = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger. Call as get_logger(__name__)."""
    return logging.getLogger(name)
