from pathlib import Path
import sys

import numpy as np

from forward_propagation import forward_propagation
from image_reader import read_image
from model_store import load_model, training_lock

ROOT = Path(__file__).resolve().parent


def read_weights():
    with training_lock():
        return load_model(read_only=True)


def predict(path, weights):
    x = read_image(path).reshape(-1, 1) / 255.0
    probabilities = forward_propagation(x, *weights)
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{path} 预测结果出现非有限值")
    return int(np.argmax(probabilities))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "test-images" / "2.png"
    print(f"{path.name} 预测数字为 {predict(path, read_weights())}")
