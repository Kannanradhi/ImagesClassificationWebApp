"""Controlled temporary upload storage and cleanup service."""

from __future__ import annotations

import uuid
from pathlib import Path

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from app.utils.logger import get_logger
from app.utils.validators import validate_extension, validate_file_present

logger = get_logger("image_service")


class ImageService:
    """Manages temporary image uploads inside a dedicated directory."""

    def __init__(self, temp_upload_dir: str | Path):
        self.temp_dir = Path(temp_upload_dir).resolve()
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _is_within_temp_dir(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
            return resolved != self.temp_dir and resolved.is_relative_to(self.temp_dir)
        except OSError:
            return False

    def save_temp_upload(
        self,
        file_storage: FileStorage | None,
        allowed_extensions: set[str] | tuple[str, ...],
    ) -> tuple[Path, str]:
        """Validate filename/extension and write upload safely into temp_dir."""
        checked = validate_file_present(file_storage)
        original_name = secure_filename(checked.filename or "")
        ext = validate_extension(original_name, allowed_extensions)

        unique_name = f"{uuid.uuid4().hex}.{ext}"
        target_path = (self.temp_dir / unique_name).resolve()
        if not self._is_within_temp_dir(target_path):
            raise ValueError("Resolved upload path is outside the temporary upload directory.")

        checked.save(target_path)
        logger.debug("Saved temporary upload to %s", target_path.name)
        return target_path, original_name

    def delete_temp_file(self, file_path: Path | None) -> bool:
        """Delete a single temporary file if and only if it resides in temp_dir."""
        if file_path is None:
            return False
        if not self._is_within_temp_dir(file_path):
            logger.warning("Refused to delete path outside temp_dir: %s", file_path)
            return False
        try:
            if file_path.is_file():
                file_path.unlink()
                logger.debug("Deleted temporary file %s", file_path.name)
                return True
        except OSError as exc:
            logger.warning("Failed to delete temporary file %s: %s", file_path.name, exc)
        return False

    def cleanup_temp_dir(self) -> int:
        """Delete all regular files inside temp_dir without touching anything outside."""
        removed = 0
        if not self.temp_dir.exists():
            return 0
        for entry in self.temp_dir.iterdir():
            if entry.is_file() and self._is_within_temp_dir(entry):
                try:
                    entry.unlink()
                    removed += 1
                except OSError as exc:
                    logger.warning("Could not remove temp file %s: %s", entry.name, exc)
        logger.info("Cleaned %d temporary file(s) from upload directory.", removed)
        return removed
