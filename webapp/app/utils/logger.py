"""Structured logging setup for the VisionAI application."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(app: Flask) -> logging.Logger:
    """Configure console and rotating file logging on the Flask app."""
    log_level_name = str(app.config.get("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    formatter = logging.Formatter(LOG_FORMAT)
    root_logger = logging.getLogger("visionai")
    root_logger.setLevel(log_level)

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(log_level)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        if not app.config.get("TESTING", False):
            log_dir = Path(app.config["LOG_DIR"])
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_dir / "app.log",
                maxBytes=2 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

    app.logger.handlers = root_logger.handlers
    app.logger.setLevel(log_level)
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the visionai namespace."""
    return logging.getLogger(f"visionai.{name}")
