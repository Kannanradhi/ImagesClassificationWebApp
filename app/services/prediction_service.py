"""Prediction orchestration service combining validation, preprocessing, and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from werkzeug.datastructures import FileStorage

from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.utils.image_preprocessing import preprocess_image
from app.utils.logger import get_logger
from app.utils.validators import validate_file_size, validate_image_content

logger = get_logger("prediction_service")

CONFIDENCE_DISCLAIMER = (
    "Percentages indicate model prediction confidence (softmax probabilities), "
    "not guaranteed classification accuracy."
)


@dataclass(frozen=True)
class PredictionConfig:
    """Configuration slice needed by PredictionService."""

    class_names: list[str]
    target_size: tuple[int, int]
    allowed_extensions: set[str]
    allowed_image_formats: set[str]
    max_content_length: int


class PredictionService:
    """Validates uploads, runs notebook-equivalent preprocessing, and formats predictions."""

    def __init__(
        self,
        model_service: ModelService,
        image_service: ImageService,
        config: PredictionConfig,
    ):
        self.model_service = model_service
        self.image_service = image_service
        self.config = config

    def predict_upload(self, file_storage: FileStorage | None) -> dict:
        """Process an uploaded image end-to-end and always clean up its temp file."""
        temp_path: Path | None = None
        try:
            temp_path, sanitized_name = self.image_service.save_temp_upload(
                file_storage=file_storage,
                allowed_extensions=self.config.allowed_extensions,
            )
            validate_file_size(temp_path, self.config.max_content_length)
            width, height = validate_image_content(
                temp_path,
                allowed_formats=self.config.allowed_image_formats,
            )

            tensor = preprocess_image(temp_path, target_size=self.config.target_size)
            probabilities = self.model_service.predict_probabilities(tensor)

            result = self._format_predictions(probabilities)
            result["image_info"] = {
                "filename": sanitized_name,
                "width": width,
                "height": height,
                "processed_size": list(self.config.target_size),
            }
            logger.info(
                "Predicted class='%s' (confidence=%.2f%%) for file='%s'",
                result["predicted_class"],
                result["confidence"],
                sanitized_name,
            )
            return result
        finally:
            self.image_service.delete_temp_file(temp_path)

    def _format_predictions(self, probabilities: np.ndarray) -> dict:
        """Build top-1 and top-3 prediction structure from 10 class probabilities."""
        if len(probabilities) != len(self.config.class_names):
            raise ValueError(
                f"Expected {len(self.config.class_names)} probabilities, got {len(probabilities)}."
            )

        sorted_indices = np.argsort(probabilities)[::-1]
        top_three = [
            {
                "class_name": self.config.class_names[int(idx)],
                "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
            }
            for idx in sorted_indices[:3]
        ]

        best = top_three[0]
        return {
            "success": True,
            "predicted_class": best["class_name"],
            "confidence": best["confidence"],
            "top_predictions": top_three,
            "confidence_note": CONFIDENCE_DISCLAIMER,
        }
