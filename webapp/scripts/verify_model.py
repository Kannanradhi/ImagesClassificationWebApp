"""Verification script for the saved CIFAR-10 ANN model (models/img_intel.h5)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import BaseConfig  # noqa: E402
from app.services.model_service import ModelService  # noqa: E402


def main() -> int:
    model_path = Path(BaseConfig.MODEL_PATH)
    print(f"Checking model at: {model_path}")
    service = ModelService(model_path)
    if not service.load_model():
        print(f"FAILED: {service.load_error}")
        return 1

    print(f"Input shape : {service.input_shape}")
    print(f"Output shape: {service.output_shape}")

    dummy = np.random.rand(1, 32, 32, 3).astype(np.float32)
    probs = service.predict_probabilities(dummy)
    print(f"Predicted probabilities shape: {probs.shape}")
    print(f"Probability sum: {probs.sum():.6f}")
    top_idx = int(np.argmax(probs))
    print(
        f"Sample dummy top class: {BaseConfig.CLASS_NAMES[top_idx]} "
        f"({probs[top_idx] * 100:.2f}%)"
    )
    print("SUCCESS: Model verified and ready for inference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
