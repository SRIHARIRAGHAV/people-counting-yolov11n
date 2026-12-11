"""Application logging setup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .terminal_output import terminal_output


class _LiveStatusStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        with terminal_output.lock:
            try:
                message = self.format(record)
            except Exception:
                message = record.getMessage()
            terminal_output.write_log(message)


def setup_logger(name: str = "people_counting", log_dir: Optional[Path | str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )
    console = _LiveStatusStreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(directory / "people_counting.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger
