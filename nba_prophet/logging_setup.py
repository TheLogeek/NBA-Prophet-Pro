"""Structured logging with secret redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

from .config import SETTINGS, Settings

_SECRET_PATTERNS = [
    (re.compile(r"(api[_-]?key|token|secret)([\"'=:\s]+)([A-Za-z0-9_\-]{12,})", re.I), r"\1\2***REDACTED***"),
    (re.compile(r"([?&]api[_-]?key=)[^&\s]+", re.I), r"\1***REDACTED***"),
]


def redact(message: Any) -> str:
    text = str(message)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    key = SETTINGS.odds_api_key
    if key:
        text = text.replace(key, "***REDACTED***")
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def configure_logging(settings: Settings = SETTINGS, level: int = logging.INFO) -> logging.Logger:
    settings.ensure_dirs()
    logger = logging.getLogger("nba_prophet")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    stream.addFilter(RedactingFilter())
    logger.addHandler(stream)

    file = logging.FileHandler(settings.log_dir / "nba_prophet.log", encoding="utf-8")
    file.setFormatter(formatter)
    file.addFilter(RedactingFilter())
    logger.addHandler(file)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"nba_prophet.{name}")
