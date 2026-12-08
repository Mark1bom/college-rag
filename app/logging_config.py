"""Standard logging configuration.

IMPORTANT: never log API keys or full resume/vacancy texts (personal data).
Only metadata (sizes, timings, errors) is logged.
"""

import logging
import os

LOG_FILE = os.path.join("logs", "app.log")
FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger: console + rotating-ish file handler."""
    os.makedirs("logs", exist_ok=True)
    root = logging.getLogger()
    if root.handlers:  # already configured (Streamlit reruns scripts)
        return
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(FMT))
    root.addHandler(console)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(FMT))
    root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
