"""Image preprocessing matching CIFAR10_small_images_predict.ipynb."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def preprocess_image(
    image_path: Path | str,
    target_size: tuple[int, int] = (32, 32),
) -> np.ndarray:
    """Load an image, convert to RGB, resize to 32x32, normalize / 255.0, and add batch dim.

    Matches the preprocessing in CIFAR10_small_images_predict.ipynb:
      - RGB 32x32 image
      - Pixel normalization: x / 255.0
      - Output tensor shape: (1, 32, 32, 3), dtype float32
    """
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb_image = oriented.convert("RGB")
        resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
        pixel_array = np.asarray(resized, dtype=np.float32)

    normalized = pixel_array / 255.0
    batched = np.expand_dims(normalized, axis=0)
    return batched
