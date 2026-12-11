"""Tests for Flask UI, health, prediction, and clear routes."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import make_test_image_bytes


def test_homepage_loads_successfully(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "VisionAI" in html
    assert "See Beyond Pixels" in html
    assert "CIFAR-10 ANN Classifier" in html
    assert "Clear Image" in html


def test_health_endpoint_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True
    assert payload["input_shape"] == [32, 32, 3]
    assert payload["num_classes"] == 10


def test_health_endpoint_when_model_unavailable(app_without_model):
    client = app_without_model.test_client()
    response = client.get("/health")
    assert response.status_code == 503
    payload = response.get_json()
    assert payload["status"] == "degraded"
    assert payload["model_loaded"] is False


def test_predict_when_model_unavailable(app_without_model):
    client = app_without_model.test_client()
    img_bytes = make_test_image_bytes("JPEG")
    response = client.post(
        "/predict",
        data={"image": (img_bytes, "cat.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "MODEL_UNAVAILABLE"


def test_clear_endpoint_cleans_only_temp_dir(app_with_mock_model, tmp_path: Path):
    client = app_with_mock_model.test_client()
    temp_dir = Path(app_with_mock_model.config["TEMP_UPLOAD_DIR"])
    residual = temp_dir / "leftover.jpg"
    residual.write_bytes(b"tempdata")

    outside_file = tmp_path / "important_file.txt"
    outside_file.write_text("do not delete", encoding="utf-8")

    response = client.post("/clear")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["cleared_files"] == 1
    assert not residual.exists()
    assert outside_file.exists()
