"""Structured JSON logging with automatic secret redaction."""
import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict

_SECRET_PATTERNS = [
    re.compile(r"(nr_live_[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(sk-[A-Za-z0-9_\-]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*)"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
]


def redact_secrets(value: str) -> str:
    """Mask API keys, bearer tokens, and provider secrets in log strings."""
    result = value
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        for attr in ("request_id", "organization_id", "project_id", "execution_id"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = val
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    root = logging.getLogger("neuroroute")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"neuroroute.{name}")
