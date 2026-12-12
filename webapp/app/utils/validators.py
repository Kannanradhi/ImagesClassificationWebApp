"""Validation utilities for uploaded image files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

# Guard against decompression-bomb images (e.g. > 25 megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000


class ValidationError(Exception):
    """Raised when an uploaded file fails validation."""

    def __init__(self, message: str, status_code: int = 400, code: str = "VALIDATION_ERROR"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def validate_file_present(file_storage: FileStorage | None) -> FileStorage:
    """Ensure a non-empty uploaded file is present in the request."""
    if file_storage is None or not file_storage.filename or not file_storage.filename.strip():
        raise ValidationError(
            "No image file was provided. Please select a JPG, JPEG, or PNG image.",
            status_code=400,
            code="NO_FILE_SELECTED",
        )
    return file_storage


def extract_extension(filename: str) -> str:
    """Return lowercase extension without leading dot."""
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].strip().lower()


def validate_extension(filename: str, allowed_extensions: Iterable[str]) -> str:
    """Validate that the filename has an allowed image extension."""
    ext = extract_extension(filename)
    allowed = {e.lower() for e in allowed_extensions}
    if not ext or ext not in allowed:
        raise ValidationError(
            "Unsupported file extension. Please upload a JPG, JPEG, or PNG image.",
            status_code=400,
            code="UNSUPPORTED_EXTENSION",
        )
    return ext


def validate_file_size(file_path: Path, max_bytes: int) -> int:
    """Validate that the saved upload is non-empty and within the max byte limit."""
    size = file_path.stat().st_size
    if size == 0:
        raise ValidationError(
            "The uploaded file is empty. Please select a valid image.",
            status_code=400,
            code="EMPTY_FILE",
        )
    if size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValidationError(
            f"Image file is too large. Maximum allowed size is {max_mb:.0f} MB.",
            status_code=413,
            code="FILE_TOO_LARGE",
        )
    return size


def validate_image_content(file_path: Path, allowed_formats: Iterable[str]) -> tuple[int, int]:
    """Verify actual image bytes, format, and integrity using Pillow."""
    allowed = {fmt.upper() for fmt in allowed_formats}
    try:
        with Image.open(file_path) as img:
            img_format = (img.format or "").upper()
            if img_format not in allowed:
                raise ValidationError(
                    "Invalid image content. The file must be a valid JPG or PNG image.",
                    status_code=400,
                    code="INVALID_IMAGE_FORMAT",
                )
            img.verify()

        # Re-open and force full pixel decode to catch truncated/corrupted payloads
        with Image.open(file_path) as img:
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValidationError(
                    "The uploaded image has invalid dimensions.",
                    status_code=400,
                    code="INVALID_IMAGE_DIMENSIONS",
                )
            return width, height
    except ValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValidationError(
            "The image resolution is too large to process safely.",
            status_code=400,
            code="IMAGE_TOO_LARGE_DIMENSIONS",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValidationError(
            "The uploaded file appears to be corrupted or is not a valid image.",
            status_code=400,
            code="CORRUPTED_IMAGE",
        ) from exc
