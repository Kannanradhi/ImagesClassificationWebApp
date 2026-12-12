"""Prediction and cleanup API routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from app.services.model_service import ModelPredictionError, ModelUnavailableError
from app.utils.logger import get_logger
from app.utils.validators import ValidationError

prediction_bp = Blueprint("prediction", __name__)
logger = get_logger("prediction_routes")


@prediction_bp.post("/predict")
def predict():
    """Validate an uploaded image, classify it via the ANN model, and return JSON."""
    if not request.files:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "No image file was received in the upload request.",
                    "code": "EMPTY_UPLOAD_REQUEST",
                }
            ),
            400,
        )

    file_storage = request.files.get("image") or request.files.get("file")
    prediction_service = current_app.extensions["prediction_service"]

    try:
        result = prediction_service.predict_upload(file_storage)
        return jsonify(result), 200
    except ValidationError as exc:
        logger.warning("Upload validation error [%s]: %s", exc.code, exc.message)
        return (
            jsonify({"success": False, "error": exc.message, "code": exc.code}),
            exc.status_code,
        )
    except ModelUnavailableError as exc:
        logger.error("Prediction attempted while model unavailable: %s", exc)
        return (
            jsonify(
                {
                    "success": False,
                    "error": str(exc),
                    "code": "MODEL_UNAVAILABLE",
                }
            ),
            503,
        )
    except ModelPredictionError as exc:
        logger.error("Model prediction error: %s", exc)
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Unable to generate a prediction for this image. Please try another image.",
                    "code": "PREDICTION_FAILED",
                }
            ),
            500,
        )
    except Exception:
        logger.exception("Unexpected error during /predict")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "An unexpected server error occurred. Please try again.",
                    "code": "SERVER_ERROR",
                }
            ),
            500,
        )


@prediction_bp.post("/clear")
def clear():
    """Clean up any residual files in the dedicated temporary upload directory."""
    image_service = current_app.extensions["image_service"]
    try:
        removed_count = image_service.cleanup_temp_dir()
        return (
            jsonify(
                {
                    "success": True,
                    "cleared_files": removed_count,
                    "message": "Prediction state and temporary uploads cleared.",
                }
            ),
            200,
        )
    except Exception:
        logger.exception("Unexpected error during /clear")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Failed to clear temporary upload files.",
                    "code": "CLEANUP_FAILED",
                }
            ),
            500,
        )
