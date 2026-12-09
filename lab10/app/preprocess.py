"""Input schema and preprocessing for the Fashion-MNIST service.

Input:  28 x 28 grayscale image, float32 pixel values scaled to [0, 1]
        (i.e. raw uint8 / 255, the output of torchvision ToTensor()).
Output: 10 class probabilities (softmax), in the order of CLASSES.
The service applies the training normalisation ((x - MEAN) / STD) itself.
"""
import hashlib

import numpy as np

HEIGHT = WIDTH = 28
MIN_VALUE, MAX_VALUE = 0.0, 1.0
MEAN, STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class InputError(ValueError):
    """Raised for a request that does not match the input schema (-> HTTP 400)."""


def validate_image(data):
    try:
        arr = np.asarray(data, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError("image must be a 28x28 array of numbers")
    if arr.shape != (HEIGHT, WIDTH):
        raise InputError(f"image must have shape (28, 28), got {tuple(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < MIN_VALUE or hi > MAX_VALUE:
        raise InputError(f"pixel values must be in [0, 1] (got min {lo:.3f}, max {hi:.3f}); "
                         "send uint8 pixels divided by 255")
    return arr


def to_model_input(img):
    """(28, 28) in [0, 1] -> (1, 1, 28, 28) float32, normalised like the training data."""
    return ((img - MEAN) / STD).astype(np.float32).reshape(1, 1, HEIGHT, WIDTH)


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def input_hash(img):
    return hashlib.sha256(np.ascontiguousarray(img, dtype=np.float32).tobytes()).hexdigest()


def summary_features(img):
    """Cheap per-request statistics kept in the log and used for drift detection."""
    return {"mean": float(img.mean()), "std": float(img.std()),
            "ink": float((img > 0.5).mean())}
