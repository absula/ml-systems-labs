"""
Lab 7: Compression: pruning and distillation (Ch. 9, Ch. 10.3-10.4)

1. Oversized baseline CNN (1.04M params) on Fashion-MNIST.
2. Magnitude pruning: unstructured global and per-layer at [0, .25, .5, .75, .9, .95],
   3 fine-tuning epochs with the mask fixed; structured filter pruning (L2 norm) at [10, 25, 50]%.
3. Latency and on-disk size, dense vs sparse (CSR) formats.
4. Knowledge distillation into a 106k-param student (T=4, alpha=0.5) vs the same student alone.
5. Summary table by the Ch. 9 efficiency pillars.

Run (from the repo root):  python lab07/src/lab7.py      (about 20 min on an M1, training on MPS)
Outputs: lab07/results/ (results.json, log.txt, *.png, models/*.pt)
"""
import copy
import gzip
import io
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from thop import profile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (BigCNN, SmallCNN, accuracy, count_params, fashion_tensors,  # noqa: E402
                    file_size_mb, latency_ms, save_model)

SEED = 0
RESULTS = Path(__file__).resolve().parents[1] / "results"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACS = [0.10, 0.25, 0.50]
BASELINE_EPOCHS, FINETUNE_EPOCHS, STUDENT_EPOCHS = 8, 3, 10
BATCH = 128
T_KD, ALPHA = 4.0, 0.5


# ---------------------------------------------------------------- training
def train(model, data, epochs, lr=1e-3, teacher=None, label=""):
    """Adam + cosine. With a teacher the loss is the Hinton distillation loss."""
    model.to(DEVICE)
    x, y = (t.to(DEVICE) for t in data["train"])   # whole training set on the device once
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(SEED)
    if teacher is not None:
        teacher.to(DEVICE).eval()
    t_start = time.perf_counter()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x), generator=gen).to(DEVICE)
        total = 0.0
        for i in range(0, len(x), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = x[idx], y[idx]
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(xb)
                # KL(p_teacher || p_student) on temperature-softened distributions, scaled by T^2
                kd = F.kl_div(F.log_softmax(out / T_KD, dim=1), F.softmax(t_logits / T_KD, dim=1),
                              reduction="batchmean")
                loss = ALPHA * loss + (1 - ALPHA) * T_KD ** 2 * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val = accuracy(model, *data["val"], device=DEVICE)
        history.append({"epoch": epoch, "loss": total / len(x), "val_acc": val})
        print(f"  [{label}] epoch {epoch}: loss {total / len(x):.4f}  val_acc {val:.4f}", flush=True)
    return history, time.perf_counter() - t_start


def prunable(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def sparsity_report(model):
    """Fraction of zero weights, overall and per layer (weights only, biases excluded)."""
    per_layer, zeros, total = {}, 0, 0
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight
            z = (w == 0).sum().item()
            per_layer[name] = z / w.numel()
            zeros += z
            total += w.numel()
    return zeros / total, per_layer


def flops(model):
    m = copy.deepcopy(model).cpu().eval()
    macs, _ = profile(m, inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
    return 2 * int(macs)


# ---------------------------------------------------------------- 2a. unstructured
def unstructured(baseline, data, sparsity, scope):
    model = copy.deepcopy(baseline)
    if sparsity > 0:
        if scope == "global":
            prune.global_unstructured(prunable(model), pruning_method=prune.L1Unstructured,
                                      amount=sparsity)
        else:
            for m, n in prunable(model):
                prune.l1_unstructured(m, n, amount=sparsity)
    before = accuracy(model, *data["test"], device=DEVICE)
    # Fine-tune. The pruning hooks recompute weight = weight_orig * mask on every forward,
    # so the mask stays fixed and pruned weights stay exactly zero.
    hist, _ = train(model, data, FINETUNE_EPOCHS, lr=1e-4, label=f"{scope} {sparsity:.2f}")
    if sparsity > 0:
        for m, n in prunable(model):
            prune.remove(m, n)  # bake the mask into .weight
    model.cpu()
    s, per_layer = sparsity_report(model)
    return model, {"sparsity_target": sparsity, "sparsity_actual": s, "per_layer": per_layer,
                   "acc_before_ft": before, "acc": accuracy(model, *data["test"]),
                   "history": hist}


# ---------------------------------------------------------------- 2b. structured
def structured(baseline, frac):
    """Remove the `frac` lowest-L2 filters of every conv layer and rebuild a smaller BigCNN.
    Removing filter k of a conv also removes input channel k of the next layer; for the last
    conv it removes the 49 matching input columns of the first Linear layer."""
    base = copy.deepcopy(baseline).cpu()
    convs = [base.features[0], base.features[2], base.features[5]]
    keep = []
    for conv in convs:
        n_out = conv.out_channels
        n_keep = n_out - int(round(n_out * frac))
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        keep.append(torch.sort(torch.topk(norms, n_keep).indices).values)
    c1, c2, c3 = (len(k) for k in keep)
    small = BigCNN(c1, c2, c3, base.widths[3])
    new_convs = [small.features[0], small.features[2], small.features[5]]
    prev = torch.arange(1)  # single input channel
    with torch.no_grad():
        for old, new, k in zip(convs, new_convs, keep):
            new.weight.copy_(old.weight[k][:, prev])
            new.bias.copy_(old.bias[k])
            prev = k
        cols = (keep[2].unsqueeze(1) * 49 + torch.arange(49)).flatten()
        small.classifier[2].weight.copy_(base.classifier[2].weight[:, cols])
        small.classifier[2].bias.copy_(base.classifier[2].bias)
        small.classifier[4].load_state_dict(base.classifier[4].state_dict())
    return small


# ---------------------------------------------------------------- 3. sparse storage / kernels
def sparse_state(model):
    """State dict with every weight stored as CSR (conv kernels flattened to 2-D)."""
    out = {}
    for k, v in model.state_dict().items():
        if k.endswith("weight"):
            out[k] = (v.shape, v.reshape(v.shape[0], -1).to_sparse_csr())
        else:
            out[k] = v
    return out


def gzip_size_mb(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return len(gzip.compress(buf.getvalue())) / 2**20


@torch.inference_mode()
def fc_kernel_latency(weight, batch, runs=200):
    """fc1 (150 x 6272) alone: dense matmul vs torch.sparse CSR matmul, median ms."""
    torch.set_num_threads(4)
    x = torch.randn(batch, weight.shape[1])
    w_csr = weight.to_sparse_csr()

    def bench(fn):
        for _ in range(20):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return sorted(ts)[len(ts) // 2]

    return bench(lambda: x @ weight.t()), bench(lambda: (w_csr @ x.t()).t())


# ---------------------------------------------------------------- plots
def plot_sparsity(res):
    fig, ax = plt.subplots(figsize=(8, 5))
    for scope, marker in [("global", "o"), ("layer", "s")]:
        rows = res["unstructured"][scope]
        ax.plot([r["sparsity_actual"] * 100 for r in rows], [r["acc"] * 100 for r in rows],
                marker=marker, label=f"unstructured, {scope} (after 3 ep. fine-tune)")
        ax.plot([r["sparsity_actual"] * 100 for r in rows], [r["acc_before_ft"] * 100 for r in rows],
                marker=marker, ls=":", alpha=0.5, label=f"unstructured, {scope} (before fine-tune)")
    st = res["structured"]
    ax.plot([0] + [r["param_reduction"] * 100 for r in st],
            [res["baseline"]["acc"] * 100] + [r["acc"] * 100 for r in st], "^-", color="black",
            label="structured filters (x = % params removed)")
    ax.set_xlabel("sparsity (% of weights zero / removed)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(80, 93)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy vs sparsity, Fashion-MNIST, 1.04M-param CNN")
    fig.tight_layout()
    fig.savefig(RESULTS / "sparsity_curves.png", dpi=150)


def plot_distillation(res):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in ["student_plain", "student_kd"]:
        h = res["distillation"][name]["history"]
        ax.plot([r["epoch"] for r in h], [r["val_acc"] * 100 for r in h], "o-", label=name)
    ax.axhline(res["baseline"]["val_acc"] * 100, color="grey", ls="--", label="teacher (val)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "distillation.png", dpi=150)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def describe(model, acc, extra=None):
    d = {"params": count_params(model), "nonzero_params": count_params(model, nonzero=True),
         "size_mb": file_size_mb(model.state_dict()), "flops": flops(model),
         "latency_b1_ms": latency_ms(model, 1), "latency_b64_ms": latency_ms(model, 64, runs=50),
         "acc": acc}
    d.update(extra or {})
    return d


def main():
    RESULTS.mkdir(exist_ok=True)
    sys.stdout = Tee(sys.__stdout__, open(RESULTS / "log.txt", "w"))
    torch.manual_seed(SEED)
    data = fashion_tensors(SEED)
    res = {"device_train": DEVICE}

    # 1. baseline
    print("\n=== 1. Oversized baseline ===")
    torch.manual_seed(SEED)
    baseline = BigCNN()
    hist, t_train = train(baseline, data, BASELINE_EPOCHS, label="baseline")
    baseline.cpu().eval()
    save_model(baseline, "baseline")
    res["baseline"] = describe(baseline, accuracy(baseline, *data["test"]),
                               {"val_acc": hist[-1]["val_acc"], "train_s": t_train,
                                "epochs": BASELINE_EPOCHS, "history": hist})
    print({k: v for k, v in res["baseline"].items() if k != "history"})

    # 2a. unstructured
    print("\n=== 2. Unstructured magnitude pruning ===")
    res["unstructured"] = {"global": [], "layer": []}
    for scope in ["global", "layer"]:
        for s in SPARSITIES:
            model, r = unstructured(baseline, data, s, scope)
            res["unstructured"][scope].append(r)
            print(f"{scope:6s} target {s:.2f}  actual {r['sparsity_actual']:.3f}  "
                  f"acc before ft {r['acc_before_ft']:.4f}  after ft {r['acc']:.4f}")
            if scope == "global" and s == 0.9:
                save_model(model, "pruned_global90")
                res["global90_model"] = describe(model, r["acc"])

    # 2b. structured
    print("\n=== 2. Structured filter pruning ===")
    res["structured"] = []
    for frac in FILTER_FRACS:
        small = structured(baseline, frac)
        before = accuracy(small, *data["test"])
        hist, t_ft = train(small, data, FINETUNE_EPOCHS, lr=1e-4, label=f"filters -{frac:.0%}")
        small.cpu().eval()
        save_model(small, f"structured{int(frac * 100)}")
        r = describe(small, accuracy(small, *data["test"]),
                     {"filter_frac": frac, "widths": small.widths, "acc_before_ft": before,
                      "history": hist})
        r["param_reduction"] = 1 - r["params"] / res["baseline"]["params"]
        res["structured"].append(r)
        print(f"filters -{frac:.0%}: widths {small.widths}  params {r['params']:,}  "
              f"acc before ft {before:.4f} after {r['acc']:.4f}  lat b1 {r['latency_b1_ms']:.3f} ms")

    # 3. latency + storage
    print("\n=== 3. Latency and storage, dense vs sparse ===")
    storage = []
    for scope in ["global", "layer"]:
        for s in [0.0, 0.5, 0.75, 0.9, 0.95]:
            if scope == "layer" and s == 0.0:
                continue  # identical to global 0.0
            # magnitude mask only (no fine-tuning needed: size and speed do not depend on values)
            m = copy.deepcopy(baseline)
            if s > 0:
                if scope == "global":
                    prune.global_unstructured(prunable(m), pruning_method=prune.L1Unstructured, amount=s)
                else:
                    for mod, n in prunable(m):
                        prune.l1_unstructured(mod, n, amount=s)
                for mod, n in prunable(m):
                    prune.remove(mod, n)
            row = {"scope": scope, "sparsity": s,
                   "dense_pt_mb": file_size_mb(m.state_dict()),
                   "dense_gzip_mb": gzip_size_mb(m.state_dict()),
                   "csr_pt_mb": file_size_mb(sparse_state(m)),
                   "latency_b1_ms": latency_ms(m, 1), "latency_b64_ms": latency_ms(m, 64, runs=50)}
            storage.append(row)
            print(row)
    res["storage"] = storage
    fc = []
    w = baseline.classifier[2].weight.detach()
    for s in [0.0, 0.5, 0.9, 0.95, 0.99]:
        ws = w.clone()
        if s > 0:
            thr = ws.abs().flatten().kthvalue(int(s * ws.numel())).values
            ws[ws.abs() <= thr] = 0
        for b in [1, 64]:
            d, sp = fc_kernel_latency(ws, b)
            fc.append({"sparsity": s, "batch": b, "dense_ms": d, "csr_ms": sp})
            print(f"fc1 sparsity {s:.2f} batch {b:3d}: dense {d:.4f} ms  CSR {sp:.4f} ms")
    res["fc_kernel"] = fc

    # 4. distillation
    print("\n=== 4. Distillation ===")
    res["distillation"] = {}
    for name, teacher in [("student_plain", None), ("student_kd", baseline)]:
        torch.manual_seed(SEED)
        student = SmallCNN()
        hist, t_train = train(student, data, STUDENT_EPOCHS, teacher=teacher, label=name)
        student.cpu().eval()
        save_model(student, name)
        res["distillation"][name] = describe(student, accuracy(student, *data["test"]),
                                             {"train_s": t_train, "epochs": STUDENT_EPOCHS,
                                              "history": hist})
        print(name, {k: v for k, v in res["distillation"][name].items() if k != "history"})

    (RESULTS / "results.json").write_text(json.dumps(res, indent=2, default=list))
    plot_sparsity(res)
    plot_distillation(res)


if __name__ == "__main__":
    main()
