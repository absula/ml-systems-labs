"""Models and helpers shared by Labs 7-10.

Labs 8-10 import this file with  sys.path.insert(0, "<repo>/lab07/src").
"""
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "lab07" / "results" / "models"
MEAN, STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class BigCNN(nn.Module):
    """Oversized baseline / teacher. Channel widths are arguments so that structured
    pruning can rebuild a physically smaller copy of the same architecture.
    Default (32, 64, 128, 150) -> 1,035,132 parameters."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=150):
        super().__init__()
        self.widths = (c1, c2, c3, hidden)
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(c3 * 7 * 7, hidden), nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SmallCNN(nn.Module):
    """Student, 105,866 parameters."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_model(name):
    """Load a model saved by lab7.py: {'widths': ..., 'state_dict': ...} or a SmallCNN state."""
    ckpt = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    if ckpt["arch"] == "BigCNN":
        model = BigCNN(*ckpt["widths"])
    else:
        model = SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def save_model(model, name):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    arch = type(model).__name__
    payload = {"arch": arch, "state_dict": model.state_dict()}
    if arch == "BigCNN":
        payload["widths"] = model.widths
    torch.save(payload, MODELS_DIR / f"{name}.pt")


def fashion_tensors(seed=0, val_size=5000):
    """Whole Fashion-MNIST as normalised float tensors (fast: no per-sample DataLoader).
    Same 55k/5k split rule as Labs 3 and 6 (random permutation with a fixed seed)."""
    root = REPO_ROOT / "data"
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)

    def norm(x):
        return ((x.float() / 255.0 - MEAN) / STD).unsqueeze(1)

    perm = torch.randperm(len(tr.data), generator=torch.Generator().manual_seed(seed))
    tr_idx, va_idx = perm[val_size:], perm[:val_size]
    x, y = norm(tr.data), tr.targets
    return {
        "train": (x[tr_idx], y[tr_idx]),
        "val": (x[va_idx], y[va_idx]),
        "test": (norm(te.data), te.targets),
    }


def count_params(model, nonzero=False):
    if nonzero:
        return int(sum((p != 0).sum().item() for p in model.parameters()))
    return sum(p.numel() for p in model.parameters())


def file_size_mb(obj):
    """Size of torch.save(obj) in MB."""
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    torch.save(obj, path)
    size = os.path.getsize(path) / 2**20
    os.remove(path)
    return size


def latency_ms(model, batch=1, runs=100, warmup=10, threads=4):
    """Median CPU latency (ms) of one forward pass."""
    torch.set_num_threads(threads)
    # move the model *outside* inference_mode: parameters created inside it could not be trained later
    model = model.cpu().eval()
    x = torch.randn(batch, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def accuracy(model, x, y, device="cpu", batch=1000):
    model = model.to(device).eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            correct += (model(x[i:i + batch].to(device)).argmax(1).cpu() == y[i:i + batch]).sum().item()
    return correct / len(x)
