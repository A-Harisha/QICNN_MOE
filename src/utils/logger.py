"""
Logging utility for QICNN pipeline.
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger with a sensible default handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def configure_file_logging(log_dir, filename: str):
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_qicnn_file_handler", False):
            root.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(directory / filename, encoding="utf-8")
    handler._qicnn_file_handler = True
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def close_file_logging():
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_qicnn_file_handler", False):
            root.removeHandler(handler)
            handler.close()
