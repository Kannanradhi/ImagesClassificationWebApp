"""Reusable TensorFlow/Keras model loader and inference service."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.utils.logger import get_logger

logger = get_logger("model_service")

EXPECTED_IMAGE_SHAPE = (32, 32, 3)
EXPECTED_NUM_CLASSES = 10


class ModelUnavailableError(Exception):
    """Raised when the trained model is missing or failed to load."""


class ModelPredictionError(Exception):
    """Raised when model inference fails or produces invalid output."""


class ModelService:
    """Loads the CIFAR-10 ANN Keras .h5 model once and exposes thread-safe prediction."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self._model: Any = None
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._input_shape: tuple[int | None, ...] | None = None
        self._output_shape: tuple[int | None, ...] | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def input_shape(self) -> tuple[int | None, ...] | None:
        return self._input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...] | None:
        return self._output_shape

    def load_model(self) -> bool:
        """Load the .h5 Keras model once and validate its input/output shapes."""
        if not self.model_path.is_file():
            self._model = None
            self._load_error = (
                "Model file 'models/img_intel.h5' was not found. "
                "Run the notebook CIFAR10_small_images_predict.ipynb (or scripts/train_model.py) "
                "to export img_intel.h5 into the models/ directory."
            )
            logger.error(self._load_error)
            return False

        try:
            import keras

            # Load for inference without unsafe custom objects
            loaded = keras.models.load_model(str(self.model_path), compile=False)
            self._validate_model_shapes(loaded)
            self._model = loaded
            self._load_error = None
            logger.info(
                "Loaded Keras model from %s | input_shape=%s | output_shape=%s",
                self.model_path.name,
                self._input_shape,
                self._output_shape,
            )
            return True
        except Exception as exc:
            self._model = None
            self._load_error = (
                "Failed to load the CIFAR-10 ANN model. Verify TensorFlow/Keras compatibility "
                "and model file integrity."
            )
            logger.exception("Error loading Keras model from %s: %s", self.model_path, exc)
            return False

    def _validate_model_shapes(self, model: Any) -> None:
        """Verify model expects (batch, 32, 32, 3) input and outputs (batch, 10) classes."""
        in_shape = tuple(model.input_shape)
        out_shape = tuple(model.output_shape)

        if len(in_shape) != 4 or in_shape[1:] != EXPECTED_IMAGE_SHAPE:
            raise ValueError(
                f"Unexpected model input shape {in_shape}; expected (batch, 32, 32, 3)."
            )
        if len(out_shape) != 2 or out_shape[1] != EXPECTED_NUM_CLASSES:
            raise ValueError(
                f"Unexpected model output shape {out_shape}; expected (batch, 10)."
            )

        self._input_shape = in_shape
        self._output_shape = out_shape

    def predict_probabilities(self, input_batch: np.ndarray) -> np.ndarray:
        """Run inference on a (1, 32, 32, 3) normalized float32 tensor."""
        if not self.is_ready:
            raise ModelUnavailableError(
                self._load_error
                or "Model is not available. Please generate models/img_intel.h5 from the notebook."
            )

        if input_batch.shape != (1, *EXPECTED_IMAGE_SHAPE):
            raise ModelPredictionError(
                f"Invalid input tensor shape {input_batch.shape}; expected (1, 32, 32, 3)."
            )

        try:
            with self._lock:
                raw_predictions = self._model.predict(input_batch, verbose=0)
            probs = np.asarray(raw_predictions, dtype=np.float64)
            if probs.ndim != 2 or probs.shape[0] != 1 or probs.shape[1] != EXPECTED_NUM_CLASSES:
                raise ModelPredictionError(
                    f"Model produced unexpected output shape {probs.shape}."
                )
            vector = probs[0]
            if not np.all(np.isfinite(vector)):
                raise ModelPredictionError("Model output contains non-finite values.")
            return vector
        except ModelPredictionError:
            raise
        except Exception as exc:
            logger.exception("Model inference failed: %s", exc)
            raise ModelPredictionError("Prediction failed while evaluating the image.") from exc
