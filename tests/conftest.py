"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import create_app


class FakeModel:
    """Deterministic lightweight mock Keras model for fast unit tests."""

    input_shape = (None, 32, 32, 3)
    output_shape = (None, 10)

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.shape == (1, 32, 32, 3)
        # Predict Cat (index 3) highest, Dog (index 5) second, Frog (index 6) third
        probs = np.array([[0.005, 0.003, 0.004, 0.8745, 0.003, 0.082, 0.0215, 0.003, 0.002, 0.002]])
        return probs


def make_test_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 64), mode: str = "RGB") -> io.BytesIO:
    """Create an in-memory valid JPG or PNG image."""
    buf = io.BytesIO()
    img = Image.new(mode, size, color=(120, 180, 210) if mode == "RGB" else (120, 180, 210, 255))
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture()
def app_with_mock_model(tmp_path: Path):
    """Flask test app wired with FakeModel and isolated temp directory."""
    temp_dir = tmp_path / "temp_uploads"
    app = create_app(
        "testing",
        config_overrides={
            "TEMP_UPLOAD_DIR": str(temp_dir),
            "AUTO_LOAD_MODEL": False,
        },
    )
    model_service = app.extensions["model_service"]
    model_service._model = FakeModel()
    model_service._input_shape = FakeModel.input_shape
    model_service._output_shape = FakeModel.output_shape
    model_service._load_error = None
    return app


@pytest.fixture()
def client(app_with_mock_model):
    """Flask test client using mock model."""
    return app_with_mock_model.test_client()


@pytest.fixture()
def app_without_model(tmp_path: Path):
    """Flask test app with missing/unavailable model."""
    temp_dir = tmp_path / "temp_uploads"
    return create_app(
        "testing",
        config_overrides={
            "TEMP_UPLOAD_DIR": str(temp_dir),
            "MODEL_PATH": str(tmp_path / "nonexistent_model.h5"),
            "AUTO_LOAD_MODEL": True,
        },
    )
