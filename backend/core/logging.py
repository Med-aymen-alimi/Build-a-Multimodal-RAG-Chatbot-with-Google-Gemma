"""Logging setup: console plus a rotating file under ``data/logs``."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s - %(message)s"
_HANDLER_MARK = "_knowledge_assistant"


def configure_logging(level: str, logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level.upper())

    # Replace only our own handlers, so repeated calls (tests, reloads) do not
    # duplicate every line.
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
            handler.close()

    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        RotatingFileHandler(
            logs_dir / "backend.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        ),
    ]
    for handler in handlers:
        handler.setFormatter(logging.Formatter(_FORMAT))
        setattr(handler, _HANDLER_MARK, True)
        root.addHandler(handler)

    logging.getLogger("httpx").setLevel(logging.WARNING)
