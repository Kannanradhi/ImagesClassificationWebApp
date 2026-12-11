"""Standalone training/export script reproducing CIFAR10_small_images_predict.ipynb."""

from __future__ import annotations

from pathlib import Path

import keras
from keras.layers import Dense, Flatten
from keras.models import Sequential

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "img_intel.h5"


def train_and_export() -> None:
    """Train the exact ANN from CIFAR10_small_images_predict.ipynb and save img_intel.h5."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    model = Sequential()
    model.add(Flatten())
    model.add(Dense(units=200, activation="relu"))
    model.add(Dense(units=100, activation="relu"))
    model.add(Dense(units=10, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        x=x_train,
        y=y_train,
        batch_size=50,
        epochs=10,
        validation_split=0.2,
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {loss:.4f} | Test accuracy: {acc:.4f}")

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_OUTPUT_PATH))
    print(f"Saved model to: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    train_and_export()
