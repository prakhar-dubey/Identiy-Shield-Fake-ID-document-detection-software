"""Structured logging configuration with automatic sensitive ID masking."""

from __future__ import annotations

import logging
import re
from typing import Pattern

_SENSITIVE_PATTERNS: tuple[tuple[Pattern[str], str], ...] = (
    # Aadhaar-like 12 digits (spaced or continuous)
    (re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b"), "[MASKED_AADHAAR]"),
    # PAN-like 10 chars
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[MASKED_PAN]"),
    # Indian Passport-like
    (re.compile(r"\b[A-Z]\d{7}\b"), "[MASKED_PASSPORT]"),
    # Driving Licence-like
    (re.compile(r"\b[A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}\d{7}\b"), "[MASKED_DL]"),
)


def redact_sensitive_text(text: str) -> str:
    """Redact potential identity numbers from log strings."""
    redacted = text
    for pattern, replacement in _SENSITIVE_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class SensitiveDataFilter(logging.Filter):
    """Logging filter that prevents identity numbers from appearing in logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide logger with PII redaction."""
    root = logging.getLogger("identityshield")
    if not root.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SensitiveDataFilter())
        root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the identityshield namespace."""
    configure_logging()
    return logging.getLogger(f"identityshield.{name}")
