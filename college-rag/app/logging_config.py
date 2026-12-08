"""Логирование в logs/app.log. Секреты маскируются."""
from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

SECRET_ENV = ("GROQ_API_KEY", "OPENROUTER_API_KEY", "OLLAMA_API_KEY", "QDRANT_API_KEY")
PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"sk-or-[A-Za-z0-9\-_]{10,}"),
    re.compile(r"(?i)(api[_-]?key|authorization|bearer|token)\s*[=:]\s*\S+"),
]


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for name in SECRET_ENV:
            value = os.getenv(name)
            if value and len(value) > 6:
                msg = msg.replace(value, "***")
        for pattern in PATTERNS:
            msg = pattern.sub("***", msg)
        record.msg, record.args = msg, ()
        return True


def setup_logging(level: str = "INFO", log_dir: Path | str | None = None) -> logging.Logger:
    logger = logging.getLogger("app")
    if getattr(logger, "_configured", False):
        return logger
    log_dir = Path(log_dir or Path(__file__).resolve().parent.parent / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    console = logging.StreamHandler()
    for handler in (file_handler, console):
        handler.setFormatter(fmt)
        handler.addFilter(RedactFilter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    logger._configured = True  # type: ignore[attr-defined]
    logger.info("application start")
    return logger
