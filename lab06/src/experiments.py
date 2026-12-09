"""
Lab 6: all studies, each one a set of train.py runs from the same config.yaml.

2. torch.profiler breakdown of one epoch (data loading / forward / backward / optimizer)
3. num_workers in [0, 1, 2, 4, 8]
4. batch size in [32, 64, 128, 256, 512] (5 epochs each)
5. {StepLR, CosineAnnealingLR, ReduceLROnPlateau} x {SGD+momentum, Adam}, 10 epochs each
6. gradient accumulation: batch 64 x 4 steps vs batch 256
7. interrupt after epoch 3, resume from checkpoint, compare with an uninterrupted run

Every training run is a separate `python lab06/src/train.py --set ...` process, so peak memory
(ru_maxrss) is measured per run and every run is logged to MLflow on its own.

Run (from the repo root):  python lab06/src/experiments.py           (about 30 min on an M1)
                            python lab06/src/experiments.py --plots   (re-plot from saved JSON)
                            python lab06/src/experiments.py --profile (redo only the profiler step)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402

ROOT = T.REPO_ROOT
RESULTS = ROOT / "lab06" / "results"
RUNS = RESULTS / "runs"

WORKERS = [0, 1, 2, 4, 8]
BATCHES = [32, 64, 128, 256, 512]
SCHEDULERS = ["step", "cosine", "plateau"]
OPTIMIZERS = {"sgd": 0.05, "adam": 0.001}


def train_run(name, *overrides):
    """Run train.py in a fresh process; cache the JSON so a re-run skips finished runs."""
    out = RUNS / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    cmd = [sys.executable, str(ROOT / "lab06/src/train.py"), "--out", str(out),
           "--set", f"mlflow.run_name={name}", *[a for o in overrides for a in ("--set", o)]]
    print(f"\n>>> {name}: {' '.join(overrides)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print("\n".join(l for l in res.stdout.splitlines() if "INFO mlflow" not in l), flush=True)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f"{name} failed")
    return json.loads(out.read_text())


# ---------------------------------------------------------------- 2. profiler
def profile_epoch():
    cfg = T.load_config()
    torch.set_num_threads(cfg["train"]["threads"])
    T.seed_everything(cfg["seed"])
    train_dl, _, _ = T.build_loaders(cfg, torch.Generator().manual_seed(cfg["seed"]))
    model = T.CNN()
    opt = T.build_optimizer(cfg, model.parameters())
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        stats = T.train_one_epoch(model, train_dl, opt, nn.CrossEntropyLoss(), "cpu", 1)
    wall = stats["train_time_s"]  # the loop itself; the profiler's post-processing is not counted
    events = {e.key: e for e in prof.key_averages()}
    phases = ["data_loading", "forward", "backward", "optimizer_step"]
    # record_function ranges report CPU wall time of everything inside them (all threads' work
    # appears inside the calling thread's range because each op blocks until it finishes).
    ms = {p: events[p].cpu_time_total / 1e3 for p in phases}
    total = sum(ms.values())
    breakdown = {p: {"ms": ms[p], "share": ms[p] / total} for p in phases}
    breakdown["sum_of_phases_ms"] = total
    breakdown["loop_wall_ms"] = wall * 1e3
    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=25)
    (RESULTS / "profile_table.txt").write_text(table)
    print(table)
    print(json.dumps(breakdown, indent=2))
    return breakdown, stats


# ---------------------------------------------------------------- 3. data-loader only
def loader_only_throughput(nw):
    cfg = T.load_config(overrides=[f"data.num_workers={nw}"])
    torch.set_num_threads(cfg["train"]["threads"])
    dl, _, _ = T.build_loaders(cfg, torch.Generator().manual_seed(0))
    t0 = time.perf_counter()
    n = sum(x.shape[0] for x, _ in dl)          # epoch 1, includes worker start-up
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    n = sum(x.shape[0] for x, _ in dl)          # epoch 2, persistent workers already running
    second = time.perf_counter() - t0
    return {"epoch1_s": first, "epoch2_s": second, "samples_per_s": n / second}


# ---------------------------------------------------------------- run everything
def run_all():
    RUNS.mkdir(parents=True, exist_ok=True)
    out = {}

    print("\n=== 2. Profiling one epoch ===")
    out["profile"], _ = profile_epoch()

    print("\n=== 3. num_workers ===")
    out["workers"] = {}
    for nw in WORKERS:
        r = train_run(f"workers_{nw}", f"data.num_workers={nw}", "train.epochs=2")
        lo = loader_only_throughput(nw)
        out["workers"][nw] = {
            "train_epoch1_s": r["history"][0]["train_time_s"],
            "train_epoch2_s": r["history"][1]["train_time_s"],
            "train_throughput_epoch2": r["history"][1]["throughput"],
            "loader_only": lo,
        }
        print(f"num_workers={nw}: train {r['history'][1]['throughput']:.0f}/s, "
              f"loader only {lo['samples_per_s']:.0f}/s")

    print("\n=== 4. Batch size ===")
    out["batch"] = {}
    for bs in BATCHES:
        r = train_run(f"batch_{bs}", f"data.batch_size={bs}", "train.epochs=5")
        out["batch"][bs] = {
            "throughput": r["summary"]["mean_throughput"],
            "peak_rss_mb": r["summary"]["peak_rss_mb"],
            "rss_start_mb": r["summary"]["rss_start_mb"],
            "val_acc": r["history"][-1]["val_acc"],
            "test_acc": r["summary"]["test_acc"],
        }

    print("\n=== 5. Optimizers x schedulers ===")
    out["sched"] = {}
    for opt_name, lr in OPTIMIZERS.items():
        for s in SCHEDULERS:
            r = train_run(f"{opt_name}_{s}", f"optim.name={opt_name}", f"optim.lr={lr}",
                          f"scheduler.name={s}", "train.epochs=10")
            out["sched"][f"{opt_name}_{s}"] = {
                "history": r["history"], "test_acc": r["summary"]["test_acc"],
                "best_val_acc": max(h["val_acc"] for h in r["history"]),
            }

    print("\n=== 6. Gradient accumulation ===")
    out["accum"] = {}
    for name, bs, acc in [("batch256", 256, 1), ("batch64_accum4", 64, 4), ("batch64", 64, 1)]:
        r = train_run(f"accum_{name}", f"data.batch_size={bs}", f"train.grad_accum_steps={acc}",
                      "train.epochs=5")
        out["accum"][name] = {"history": r["history"], "test_acc": r["summary"]["test_acc"],
                              "throughput": r["summary"]["mean_throughput"],
                              "peak_rss_mb": r["summary"]["peak_rss_mb"]}

    print("\n=== 7. Interrupt and resume ===")
    full = train_run("resume_full", "train.epochs=6", "checkpoint.dir=lab06/checkpoints/full")
    part = train_run("resume_part1", "train.epochs=6", "train.stop_after_epoch=3",
                     "checkpoint.dir=lab06/checkpoints/interrupted")
    rest = train_run("resume_part2", "train.epochs=6", "checkpoint.dir=lab06/checkpoints/interrupted",
                     "train.resume=lab06/checkpoints/interrupted/last.pt")
    out["resume"] = {"full": full["history"], "part1": part["history"], "resumed": rest["history"],
                     "full_test_acc": full["summary"]["test_acc"],
                     "resumed_test_acc": rest["summary"]["test_acc"]}

    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, default=str))
    export_mlflow()
    return out


def export_mlflow():
    cfg = T.load_config()
    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_uri"]).as_uri())
    df = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]])
    keep = ["run_id", "tags.mlflow.runName", "status", "params.optim.name", "params.optim.lr",
            "params.scheduler.name", "params.data.batch_size", "params.data.num_workers",
            "params.train.grad_accum_steps", "params.train.epochs", "metrics.val_acc",
            "metrics.test_acc", "metrics.mean_throughput", "metrics.peak_rss_mb"]
    df = df[[c for c in keep if c in df.columns]].sort_values("tags.mlflow.runName")
    df.to_csv(RESULTS / "mlflow_runs.csv", index=False)
    print(f"exported {len(df)} MLflow runs to results/mlflow_runs.csv")


# ---------------------------------------------------------------- plots
def plots(out):
    # 3. workers
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = out["workers"]
    ks = sorted(w, key=int)
    ax.plot([int(k) for k in ks], [w[k]["loader_only"]["samples_per_s"] for k in ks], "o-",
            label="data loader alone")
    ax.plot([int(k) for k in ks], [w[k]["train_throughput_epoch2"] for k in ks], "s-",
            label="full training step")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("samples / s (epoch 2)")
    ax.set_title("Data-loader workers (CPU, 4 compute threads)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "num_workers.png", dpi=150)

    # 4. batch
    b = out["batch"]
    ks = sorted(b, key=int)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    xs = [int(k) for k in ks]
    for ax, key, label in zip(axes, ["throughput", "peak_rss_mb", "test_acc"],
                              ["throughput (samples/s)", "peak RSS (MB)", "test accuracy after 5 epochs"]):
        ax.plot(xs, [b[k][key] for k in ks], "o-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel("batch size")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_size.png", dpi=150)

    # 5. schedulers
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, r in out["sched"].items():
        ep = [h["epoch"] for h in r["history"]]
        style = "-" if name.startswith("adam") else "--"
        axes[0].plot(ep, [h["val_acc"] for h in r["history"]], style, marker="o", ms=3, label=name)
        axes[1].plot(ep, [h["lr"] for h in r["history"]], style, marker="o", ms=3, label=name)
    axes[0].set_ylabel("validation accuracy")
    axes[1].set_ylabel("learning rate")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "schedulers.png", dpi=150)

    # 6. accumulation + 7. resume
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, r in out["accum"].items():
        axes[0].plot([h["epoch"] for h in r["history"]], [h["train_loss"] for h in r["history"]],
                     marker="o", label=name)
    axes[0].set_title("Gradient accumulation: train loss")
    rs = out["resume"]
    axes[1].plot([h["epoch"] for h in rs["full"]], [h["val_loss"] for h in rs["full"]], "o-",
                 lw=4, alpha=0.35, label="uninterrupted")
    axes[1].plot([h["epoch"] for h in rs["part1"]], [h["val_loss"] for h in rs["part1"]], "x-",
                 label="run 1 (stopped after epoch 3)")
    new = [h for h in rs["resumed"] if h["epoch"] > 3]
    axes[1].plot([h["epoch"] for h in new], [h["val_loss"] for h in new], "s--",
                 label="run 2 (resumed from checkpoint)")
    axes[1].axvline(3.5, color="grey", ls=":")
    axes[1].set_title("Interrupt + resume: validation loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("train loss")
    axes[1].set_ylabel("validation loss")
    fig.tight_layout()
    fig.savefig(RESULTS / "accum_resume.png", dpi=150)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", action="store_true", help="only re-draw plots from results.json")
    ap.add_argument("--profile", action="store_true", help="only redo the profiler step")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.profile:
        out = json.loads((RESULTS / "results.json").read_text())
        out["profile"], _ = profile_epoch()
        (RESULTS / "results.json").write_text(json.dumps(out, indent=2, default=str))
        return
    if args.plots:
        plots(json.loads((RESULTS / "results.json").read_text()))
        return
    sys.stdout = Tee(sys.__stdout__, open(RESULTS / "log.txt", "w"))
    plots(run_all())


if __name__ == "__main__":
    main()
