"""Main UI and health check routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template

main_bp = Blueprint("main", __name__)


@main_bp.get("/")
def index():
    """Render the VisionAI dashboard."""
    model_service = current_app.extensions["model_service"]
    return render_template(
        "index.html",
        app_name=current_app.config["APP_NAME"],
        model_name=current_app.config["MODEL_DISPLAY_NAME"],
        max_upload_size_mb=current_app.config["MAX_UPLOAD_SIZE_MB"],
        allowed_extensions=sorted(current_app.config["ALLOWED_EXTENSIONS"]),
        class_names=current_app.config["CLASS_NAMES"],
        model_ready=model_service.is_ready,
    )


@main_bp.get("/health")
def health():
    """Return application and model readiness status without sensitive details."""
    model_service = current_app.extensions["model_service"]
    if model_service.is_ready:
        return (
            jsonify(
                {
                    "status": "healthy",
                    "model_loaded": True,
                    "model_name": current_app.config["MODEL_DISPLAY_NAME"],
                    "input_shape": [32, 32, 3],
                    "num_classes": len(current_app.config["CLASS_NAMES"]),
                }
            ),
            200,
        )

    return (
        jsonify(
            {
                "status": "degraded",
                "model_loaded": False,
                "model_name": current_app.config["MODEL_DISPLAY_NAME"],
                "message": (
                    "Trained model is unavailable. Generate models/img_intel.h5 "
                    "from CIFAR10_small_images_predict.ipynb and restart the server."
                ),
            }
        ),
        503,
    )
