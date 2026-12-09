"""
Lab 6: YAML-driven training script (Ch. 8, Ch. 5.5, Ch. 13.3)

Everything comes from one config file (lab06/config.yaml). Single values can be overridden
from the command line, which is how experiments.py runs every study:

    python lab06/src/train.py                                   # baseline run
    python lab06/src/train.py --set optim.name=sgd --set optim.lr=0.05
    python lab06/src/train.py --set train.stop_after_epoch=3    # "crash" after epoch 3
    python lab06/src/train.py --set train.resume=lab06/checkpoints/last.pt

Each run: fixes all seeds, saves a full checkpoint after every epoch (model, optimizer,
scheduler, RNG and data-order state), logs params / per-epoch metrics / artifacts to MLflow,
and optionally writes a JSON summary (--out).
"""
import argparse
import copy
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import psutil
import torch
import torch.nn as nn
import yaml
from torch.profiler import record_function
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "lab06" / "config.yaml"


# ---------------------------------------------------------------- config
def _parse_value(text):
    return yaml.safe_load(text)  # "3" -> 3, "null" -> None, "0.1" -> 0.1, "sgd" -> "sgd"


def load_config(path=DEFAULT_CONFIG, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = _parse_value(value)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def build_datasets(cfg):
    d = cfg["data"]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((d["mean"],), (d["std"],))])
    root = REPO_ROOT / d["root"]
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    n_val = d["val_size"]
    train, val = random_split(full, [len(full) - n_val, n_val],
                              generator=torch.Generator().manual_seed(cfg["seed"]))
    return train, val, test


def build_loaders(cfg, shuffle_gen):
    train, val, test = build_datasets(cfg)
    d = cfg["data"]
    nw = d["num_workers"]
    kw = dict(num_workers=nw, persistent_workers=nw > 0)
    return (
        DataLoader(train, batch_size=d["batch_size"], shuffle=True, generator=shuffle_gen, **kw),
        DataLoader(val, batch_size=512, num_workers=0),
        DataLoader(test, batch_size=512, num_workers=0),
    )


# ---------------------------------------------------------------- model
class CNN(nn.Module):
    """The Lab 3 CNN: Conv16-Pool-Conv32-Pool-Linear(1568,10), 20,490 params."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


MODELS = {"CNN": CNN}


def build_optimizer(cfg, params):
    o = cfg["optim"]
    if o["name"] == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"])
    raise ValueError(o["name"])


def build_scheduler(cfg, opt):
    s, epochs = cfg["scheduler"], cfg["train"]["epochs"]
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["gamma"],
                                                          patience=s["patience"])
    raise ValueError(s["name"])


# ---------------------------------------------------------------- train / eval
def train_one_epoch(model, loader, opt, loss_fn, device, accum, on_step=None):
    """One pass over the training set. Phases are wrapped in record_function so that
    torch.profiler can attribute time to data loading / forward / backward / optimizer."""
    model.train()
    total_loss = correct = seen = 0
    opt.zero_grad(set_to_none=True)
    it = iter(loader)
    n_batches = len(loader)
    t0 = time.perf_counter()
    for i in range(n_batches):
        with record_function("data_loading"):
            x, y = next(it)
            x, y = x.to(device), y.to(device)
        with record_function("forward"):
            out = model(x)
            loss = loss_fn(out, y)
        with record_function("backward"):
            (loss / accum).backward()
        if (i + 1) % accum == 0 or i + 1 == n_batches:
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad(set_to_none=True)
        total_loss += loss.item() * y.numel()
        correct += (out.argmax(1) == y).sum().item()
        seen += y.numel()
        if on_step is not None:
            on_step()
    elapsed = time.perf_counter() - t0
    return {"train_loss": total_loss / seen, "train_acc": correct / seen,
            "train_time_s": elapsed, "throughput": seen / elapsed}


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = correct = seen = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += loss_fn(out, y).item() * y.numel()
        correct += (out.argmax(1) == y).sum().item()
        seen += y.numel()
    return total_loss / seen, correct / seen


def save_checkpoint(path, model, opt, sched, epoch, history, shuffle_gen, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "history": history,
        "shuffle_gen": shuffle_gen.get_state(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "config": cfg,
    }, tmp)
    os.replace(tmp, path)  # atomic: a crash while saving never leaves a half-written checkpoint


# ---------------------------------------------------------------- main loop
def run(cfg, out_path=None):
    t = cfg["train"]
    torch.set_num_threads(t["threads"])
    device = torch.device(t["device"])
    seed_everything(cfg["seed"])
    shuffle_gen = torch.Generator().manual_seed(cfg["seed"])
    train_dl, val_dl, test_dl = build_loaders(cfg, shuffle_gen)
    model = MODELS[cfg["model"]["name"]]().to(device)
    opt = build_optimizer(cfg, model.parameters())
    sched = build_scheduler(cfg, opt)
    loss_fn = nn.CrossEntropyLoss()
    history, start_epoch = [], 1

    if t["resume"]:
        ckpt = torch.load(REPO_ROOT / t["resume"], weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if sched is not None:
            sched.load_state_dict(ckpt["scheduler"])
        shuffle_gen.set_state(ckpt["shuffle_gen"])
        torch.set_rng_state(ckpt["torch_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        random.setstate(ckpt["python_rng"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {t['resume']} at epoch {ckpt['epoch']}")

    ckpt_path = REPO_ROOT / cfg["checkpoint"]["dir"] / cfg["checkpoint"]["name"]
    mlflow.set_tracking_uri((REPO_ROOT / cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    rss_start = psutil.Process().memory_info().rss
    peak_param_mem = sum(p.numel() * p.element_size() for p in model.parameters())

    with mlflow.start_run(run_name=cfg["mlflow"]["run_name"]):
        mlflow.log_params(flatten(cfg))
        mlflow.log_text(yaml.safe_dump(cfg, sort_keys=False), "config.yaml")
        for epoch in range(start_epoch, t["epochs"] + 1):
            stats = train_one_epoch(model, train_dl, opt, loss_fn, device, t["grad_accum_steps"])
            val_loss, val_acc = evaluate(model, val_dl, loss_fn, device)
            lr = opt.param_groups[0]["lr"]
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(val_loss)
            elif sched is not None:
                sched.step()
            row = {"epoch": epoch, **stats, "val_loss": val_loss, "val_acc": val_acc, "lr": lr}
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(f"epoch {epoch:2d}  loss {stats['train_loss']:.4f}  train_acc {stats['train_acc']:.4f}  "
                  f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  lr {lr:.2e}  "
                  f"{stats['throughput']:.0f} samples/s", flush=True)
            save_checkpoint(ckpt_path, model, opt, sched, epoch, history, shuffle_gen, cfg)
            if t["stop_after_epoch"] is not None and epoch >= t["stop_after_epoch"]:
                print(f"stopping after epoch {epoch} (simulated interruption)")
                break
        test_loss, test_acc = evaluate(model, test_dl, loss_fn, device)
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
        if sys.platform != "darwin":
            peak_rss *= 1024
        summary = {
            "test_loss": test_loss, "test_acc": test_acc,
            "peak_rss_mb": peak_rss / 2**20, "rss_start_mb": rss_start / 2**20,
            "param_mb": peak_param_mem / 2**20,
            "mean_throughput": float(np.mean([h["throughput"] for h in history[start_epoch - 1:]] or [0])),
        }
        mlflow.log_metrics(summary)
        mlflow.log_dict({"history": history, "summary": summary}, "history.json")
        mlflow.log_artifact(str(ckpt_path), "checkpoint")
        print(f"test_acc {test_acc:.4f}  peak RSS {summary['peak_rss_mb']:.0f} MB")

    result = {"config": copy.deepcopy(cfg), "history": history, "summary": summary}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None, help="write config + history + summary as JSON")
    args = ap.parse_args()
    run(load_config(args.config, args.set), args.out)


if __name__ == "__main__":
    main()
