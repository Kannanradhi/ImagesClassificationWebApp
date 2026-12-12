"""Application configuration classes driven by environment variables."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


class BaseConfig:
    """Shared base configuration."""

    APP_NAME = "VisionAI"
    MODEL_DISPLAY_NAME = "CIFAR-10 ANN Classifier"

    SECRET_KEY = os.environ.get("SECRET_KEY") or "dev-only-insecure-key-change-in-prod"
    DEBUG = _parse_bool(os.environ.get("FLASK_DEBUG"), default=False)
    TESTING = False

    MODEL_PATH = str(
        Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "img_intel.h5"))
        if os.path.isabs(os.environ.get("MODEL_PATH", ""))
        else BASE_DIR / os.environ.get("MODEL_PATH", "models/img_intel.h5")
    )

    _raw_temp_dir = os.environ.get("TEMP_UPLOAD_DIR", "instance/temp_uploads")
    TEMP_UPLOAD_DIR = str(
        Path(_raw_temp_dir)
        if os.path.isabs(_raw_temp_dir)
        else BASE_DIR / _raw_temp_dir
    )

    MAX_UPLOAD_SIZE_MB = max(1, _parse_int(os.environ.get("MAX_UPLOAD_SIZE_MB"), 5))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}

    IMAGE_TARGET_SIZE = (32, 32)
    CLASS_NAMES = [
        "Airplane",
        "Automobile",
        "Bird",
        "Cat",
        "Deer",
        "Dog",
        "Frog",
        "Horse",
        "Ship",
        "Truck",
    ]

    _raw_log_dir = os.environ.get("LOG_DIR", "logs")
    LOG_DIR = str(
        Path(_raw_log_dir)
        if os.path.isabs(_raw_log_dir)
        else BASE_DIR / _raw_log_dir
    )
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

    # Skip automatic TF model load only when explicitly overridden in unit tests
    AUTO_LOAD_MODEL = True


class DevelopmentConfig(BaseConfig):
    """Development configuration."""

    DEBUG = _parse_bool(os.environ.get("FLASK_DEBUG"), default=True)


class TestingConfig(BaseConfig):
    """Testing configuration."""

    TESTING = True
    DEBUG = False
    SECRET_KEY = "test-secret-key"
    AUTO_LOAD_MODEL = False


class ProductionConfig(BaseConfig):
    """Production configuration."""

    DEBUG = False
    TESTING = False

    @classmethod
    def validate(cls) -> None:
        secret = os.environ.get("SECRET_KEY", "")
        if not secret or secret == "replace-with-a-secure-random-secret-key":
            raise RuntimeError(
                "SECRET_KEY environment variable must be set to a strong value in production."
            )


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config_class(config_name: str | None = None) -> type[BaseConfig]:
    """Return the config class matching the environment name."""
    env = (config_name or os.environ.get("FLASK_ENV") or "development").strip().lower()
    return CONFIG_MAP.get(env, DevelopmentConfig)
