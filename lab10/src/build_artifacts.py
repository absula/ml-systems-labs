"""
Step 1: select the final model artifact and freeze everything the service and CI need.

  model/model.onnx              <- lab08/results/onnx/student_kd.onnx (distilled student, fp32)
  model/metadata.json           version, source, Lab 8 accuracy, regression threshold, schemas
  tests/data/fashion_test_1000.npz   first 1000 Fashion-MNIST test images (uint8) + labels
  reference/train_reference.npz      drift reference: per-image mean/std/ink of 10,000 training images

Run from the repo root (needs torch/torchvision, unlike the service):
    python lab10/src/build_artifacts.py
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab10"
SOURCE = ROOT / "lab08" / "results" / "onnx" / "student_kd.onnx"
SEED = 0


def features(images01):
    flat = images01.reshape(len(images01), -1)
    return {"mean": flat.mean(1), "std": flat.std(1), "ink": (flat > 0.5).mean(1)}


def main():
    lab8 = json.loads((ROOT / "lab08" / "results" / "results.json").read_text())
    acc = lab8["onnx"]["student_kd"]["ort_test_acc"]

    (LAB / "model").mkdir(exist_ok=True)
    shutil.copy(SOURCE, LAB / "model" / "model.onnx")
    sha = hashlib.sha256((LAB / "model" / "model.onnx").read_bytes()).hexdigest()
    meta = {
        "version": f"student_kd-{sha[:8]}",
        "source": str(SOURCE.relative_to(ROOT)),
        "sha256": sha,
        "architecture": "SmallCNN (Lab 7 distilled student), 105,866 params, fp32 ONNX opset 17",
        "lab8_test_accuracy": acc,
        "regression_threshold": acc - 0.02,
        "input_schema": {"name": "image", "shape": [28, 28], "dtype": "float32",
                         "range": [0.0, 1.0], "meaning": "grayscale pixels / 255"},
        "normalisation": {"mean": 0.2860, "std": 0.3530, "applied_by": "service"},
        "output_schema": {"probabilities": "10 floats, softmax, sum to 1",
                          "classes": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                                      "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]},
    }
    (LAB / "model" / "metadata.json").write_text(json.dumps(meta, indent=2))

    test = datasets.FashionMNIST(ROOT / "data", train=False, download=True)
    (LAB / "tests" / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LAB / "tests" / "data" / "fashion_test_1000.npz",
                        images=test.data[:1000].numpy(), labels=test.targets[:1000].numpy())

    train = datasets.FashionMNIST(ROOT / "data", train=True, download=True)
    idx = np.random.default_rng(SEED).choice(len(train.data), 10_000, replace=False)
    ref = features(train.data.numpy()[idx].astype(np.float32) / 255.0)
    (LAB / "reference").mkdir(exist_ok=True)
    np.savez_compressed(LAB / "reference" / "train_reference.npz",
                        **{k: v.astype(np.float32) for k, v in ref.items()})
    print(json.dumps(meta, indent=2))
    print({k: (float(v.mean()), float(v.std())) for k, v in ref.items()})


if __name__ == "__main__":
    main()
