"""Tests for image upload validation and error handling."""

from __future__ import annotations

import io
from pathlib import Path

from app import create_app
from tests.conftest import FakeModel, make_test_image_bytes


def test_missing_image_empty_request(client):
    response = client.post("/predict", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "EMPTY_UPLOAD_REQUEST"


def test_missing_image_empty_filename(client):
    response = client.post(
        "/predict",
        data={"image": (io.BytesIO(b""), "")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "NO_FILE_SELECTED"


def test_invalid_file_extension(client):
    response = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "UNSUPPORTED_EXTENSION"


def test_invalid_image_content_disguised_extension(client):
    response = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"not really an image payload"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "CORRUPTED_IMAGE"


def test_oversized_image_rejected(tmp_path: Path):
    app = create_app(
        "testing",
        config_overrides={
            "TEMP_UPLOAD_DIR": str(tmp_path / "temp_uploads"),
            "MAX_CONTENT_LENGTH": 128,
            "MAX_UPLOAD_SIZE_MB": 1,
            "AUTO_LOAD_MODEL": False,
        },
    )
    app.extensions["model_service"]._model = FakeModel()
    client = app.test_client()

    big_img = make_test_image_bytes("PNG", size=(200, 200))
    response = client.post(
        "/predict",
        data={"image": (big_img, "large.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["code"] == "FILE_TOO_LARGE"
