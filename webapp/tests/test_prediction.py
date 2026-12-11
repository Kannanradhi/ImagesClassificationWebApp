"""Tests for preprocessing, prediction response format, and real H5 model integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app import create_app
from app.config import BaseConfig
from app.utils.image_preprocessing import preprocess_image
from tests.conftest import make_test_image_bytes


def test_valid_jpg_upload_prediction_format(app_with_mock_model, client):
    img_bytes = make_test_image_bytes("JPEG", size=(80, 60))
    response = client.post(
        "/predict",
        data={"image": (img_bytes, "sample.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["success"] is True
    assert payload["predicted_class"] == "Cat"
    assert payload["confidence"] == 87.45
    assert "confidence_note" in payload
    assert len(payload["top_predictions"]) == 3
    assert payload["top_predictions"] == [
        {"class_name": "Cat", "confidence": 87.45},
        {"class_name": "Dog", "confidence": 8.2},
        {"class_name": "Frog", "confidence": 2.15},
    ]

    # Ensure temporary upload was cleaned up immediately
    temp_dir = Path(app_with_mock_model.config["TEMP_UPLOAD_DIR"])
    assert list(temp_dir.iterdir()) == []


def test_valid_png_rgba_upload_converts_to_rgb(client):
    img_bytes = make_test_image_bytes("PNG", size=(48, 48), mode="RGBA")
    response = client.post(
        "/predict",
        data={"image": (img_bytes, "transparent.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["image_info"]["processed_size"] == [32, 32]
    assert len(payload["top_predictions"]) == 3


def test_preprocessing_matches_notebook_specification(tmp_path: Path):
    img_path = tmp_path / "test_rgba.png"
    img_path.write_bytes(make_test_image_bytes("PNG", size=(100, 50), mode="RGBA").read())

    tensor = preprocess_image(img_path, target_size=(32, 32))
    assert tensor.shape == (1, 32, 32, 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


@pytest.mark.skipif(
    not Path(BaseConfig.MODEL_PATH).is_file(),
    reason="Trained model models/img_intel.h5 not present.",
)
def test_real_trained_model_integration(tmp_path: Path):
    """Integration test loading the actual models/img_intel.h5 and verifying 10-class output."""
    app = create_app(
        "testing",
        config_overrides={
            "TEMP_UPLOAD_DIR": str(tmp_path / "temp_uploads"),
            "MODEL_PATH": BaseConfig.MODEL_PATH,
            "AUTO_LOAD_MODEL": True,
        },
    )
    model_service = app.extensions["model_service"]
    assert model_service.is_ready is True

    # Verify raw 10-class softmax probability vector
    sample_tensor = np.random.rand(1, 32, 32, 3).astype(np.float32)
    probs = model_service.predict_probabilities(sample_tensor)
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)

    # Verify full HTTP /predict endpoint with real model
    client = app.test_client()
    img_bytes = make_test_image_bytes("JPEG", size=(64, 64))
    response = client.post(
        "/predict",
        data={"image": (img_bytes, "real_test.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["predicted_class"] in BaseConfig.CLASS_NAMES
    assert 0.0 <= payload["confidence"] <= 100.0
    assert len(payload["top_predictions"]) == 3
    confidences = [item["confidence"] for item in payload["top_predictions"]]
    assert confidences == sorted(confidences, reverse=True)
