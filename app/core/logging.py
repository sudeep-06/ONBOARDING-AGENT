"""Structured, secret-safe logging configuration for RepoMind."""

from __future__ import annotations

import logging
import re
import sys

# Patterns redacted from all log messages to prevent leaking credentials or tokens.
_SECRET_LOG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(gh[pousr]_[A-Za-z0-9_]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9_-]{20,})"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*['\"]?)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(token\s*[=:]\s*['\"]?)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
)


def redact_log_text(text: str) -> str:
    """Redact common secret patterns from a log string."""
    redacted = text
    for pattern in _SECRET_LOG_PATTERNS:
        if pattern.groups == 1:
            redacted = pattern.sub("[REDACTED]", redacted)
        else:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
    return redacted


class RedactingFilter(logging.Filter):
    """Logging filter that strips credential patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_log_text(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
        except (TypeError, ValueError):
            record.msg = "[UNFORMATTABLE LOG MESSAGE]"
            record.args = ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure application-wide logging with secret redaction."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if root_logger.handlers:
        for handler in root_logger.handlers:
            if not any(isinstance(f, RedactingFilter) for f in handler.filters):
                handler.addFilter(RedactingFilter())
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.addFilter(RedactingFilter())
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped to the given module name."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    return logger
