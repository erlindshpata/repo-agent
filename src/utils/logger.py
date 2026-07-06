"""Structured console logging for RepoAgent.

Provides ``configure_logging()`` (call once at startup) and ``get_logger()``
for module-level loggers. Log level is driven by ``settings.log_level``.
"""
from __future__ import annotations

import logging
import sys

from config import settings

# A compact, readable format: time, level, logger name, message.
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"

_configured = False


def configure_logging(level: str | None = None) -> None:
    """Set up the root logger once. Safe to call multiple times (idempotent)."""
    global _configured
    if _configured:
        return

    resolved_level = (level or settings.log_level).upper()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(resolved_level)
    # Avoid duplicate handlers if something (e.g. a test harness) already added one.
    root.handlers.clear()
    root.addHandler(handler)

    # ChromaDB / httpx can be very chatty at INFO; keep them quiet unless DEBUG.
    if resolved_level != "DEBUG":
        for noisy in ("chromadb", "httpx", "httpcore", "urllib3", "docker"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger. Ensures logging is configured first."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
