from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = PROJECT_ROOT / "data" / "scout.log"

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    """Send log messages to the screen and to data/scout.log. Safe to call many times."""
    global _configured
    if _configured:
        return

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)

    root = logging.getLogger("scout")
    root.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    root.propagate = False
    _configured = True


def get_logger(name: str = "scout") -> logging.Logger:
    """Return a logger under the 'scout' family, setting up logging on first use.

    Names that do not already start with 'scout' are placed under it
    (for example 'fetch' becomes 'scout.fetch') so they share the handlers.
    """
    setup_logging()
    if name != "scout" and not name.startswith("scout."):
        name = f"scout.{name}"
    return logging.getLogger(name)


logger = get_logger("scout")