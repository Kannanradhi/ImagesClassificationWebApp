"""Flask application factory for VisionAI CIFAR-10 Classifier."""

from __future__ import annotations

from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.config import get_config_class
from app.routes import main_bp, prediction_bp
from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionConfig, PredictionService
from app.utils.logger import configure_logging


def create_app(
    config_name: str | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> Flask:
    """Create, configure, and wire the Flask application."""
    load_dotenv()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    config_cls = get_config_class(config_name)
    app.config.from_object(config_cls)
    if config_overrides:
        app.config.update(config_overrides)

    if hasattr(config_cls, "validate") and not app.config.get("TESTING"):
        config_cls.validate()

    logger = configure_logging(app)

    image_service = ImageService(app.config["TEMP_UPLOAD_DIR"])
    model_service = ModelService(app.config["MODEL_PATH"])

    if app.config.get("AUTO_LOAD_MODEL", True):
        model_service.load_model()

    prediction_config = PredictionConfig(
        class_names=list(app.config["CLASS_NAMES"]),
        target_size=tuple(app.config["IMAGE_TARGET_SIZE"]),
        allowed_extensions=set(app.config["ALLOWED_EXTENSIONS"]),
        allowed_image_formats=set(app.config["ALLOWED_IMAGE_FORMATS"]),
        max_content_length=int(app.config["MAX_CONTENT_LENGTH"]),
    )
    prediction_service = PredictionService(
        model_service=model_service,
        image_service=image_service,
        config=prediction_config,
    )

    app.extensions["image_service"] = image_service
    app.extensions["model_service"] = model_service
    app.extensions["prediction_service"] = prediction_service

    app.register_blueprint(main_bp)
    app.register_blueprint(prediction_bp)

    _register_error_handlers(app, logger)
    return app


def _register_error_handlers(app: Flask, logger: Any) -> None:
    """Register safe JSON error handlers that never leak stack traces."""

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error: RequestEntityTooLarge):
        max_mb = app.config.get("MAX_UPLOAD_SIZE_MB", 5)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Image file is too large. Maximum allowed size is {max_mb} MB.",
                    "code": "FILE_TOO_LARGE",
                }
            ),
            413,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException):
        return (
            jsonify(
                {
                    "success": False,
                    "error": error.description or "Request could not be processed.",
                    "code": f"HTTP_{error.code or 400}",
                }
            ),
            error.code or 400,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_exception(error: Exception):
        logger.exception("Unhandled application error: %s", error)
        return (
            jsonify(
                {
                    "success": False,
                    "error": "An internal server error occurred. Please try again later.",
                    "code": "INTERNAL_SERVER_ERROR",
                }
            ),
            500,
        )
