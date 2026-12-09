"""
Individual project: baseline MLP for UCI Adult (income > 50K).

Run from the repo root:  python project/src/train_baseline.py
Writes project/models/baseline_mlp.pt and project/metrics.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, SEED, load_preprocessor, load_splits  # noqa: E402

PROJECT = ROOT / "project"
EPOCHS, BATCH, LR, PATIENCE = 40, 256, 1e-3, 5


class IncomeMLP(nn.Module):
    def __init__(self, n_in, h1=64, h2=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                 nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_proba(model, X):
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def train(X_tr, y_tr, X_val, y_val):
    torch.manual_seed(SEED)
    model = IncomeMLP(X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = loss_fn(model(Xv), yv).item()
        history.append({"epoch": epoch, "val_loss": val_loss})
        print(f"epoch {epoch:2d}  val_loss {val_loss:.4f}")
        if val_loss < best - 1e-4:
            best, best_state, wait = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"early stop at epoch {epoch}, best val_loss {best:.4f}")
                break
    model.load_state_dict(best_state)
    return model.eval(), history


def main():
    torch.set_num_threads(1)
    X_tr, y_tr, X_val, y_val, X_te, y_te, raw_test = load_splits()
    print(f"train {X_tr.shape}, val {X_val.shape}, test {X_te.shape}")
    model, history = train(X_tr, y_tr, X_val, y_val)

    # decision threshold chosen on validation (F1 is the success metric), never on test
    p_val = predict_proba(model, X_val)
    grid = np.round(np.arange(0.20, 0.71, 0.01), 2)
    f1s = [f1_score(y_val, p_val >= t) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])

    p = predict_proba(model, X_te)
    pred = p >= thr
    pre = load_preprocessor()

    def lat(fn, runs=200):
        for _ in range(20):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return {"p50": statistics.median(ts), "p95": ts[int(0.95 * len(ts)) - 1]}

    x1 = torch.from_numpy(X_te[:1])
    row = raw_test.iloc[:1]
    with torch.inference_mode():
        model_lat = lat(lambda: model(x1))
        e2e_lat = lat(lambda: model(torch.from_numpy(pre.transform(row).astype(np.float32))))

    (PROJECT / "models").mkdir(parents=True, exist_ok=True)
    path = PROJECT / "models" / "baseline_mlp.pt"
    torch.save({"state_dict": model.state_dict(), "n_in": X_tr.shape[1], "threshold": thr}, path)

    metrics = {
        "model": "IncomeMLP 107-64-32-1 (fp32)",
        "params": sum(p.numel() for p in model.parameters()),
        "size_kb": path.stat().st_size / 1024,
        "threshold_from_val": thr,
        "epochs_trained": len(history),
        "test": {
            "f1": float(f1_score(y_te, pred)),
            "accuracy": float(accuracy_score(y_te, pred)),
            "precision": float(precision_score(y_te, pred)),
            "recall": float(recall_score(y_te, pred)),
            "roc_auc": float(roc_auc_score(y_te, p)),
            "n": int(len(y_te)),
        },
        "latency_ms_cpu_1thread": {"model_only": model_lat, "preprocess_plus_model": e2e_lat},
        "reference_lab4_logreg": {"f1": 0.6696, "accuracy": 0.8578},
        "constraints": {"latency_ms_max": 50, "size_mb_max": 5},
        "torch": torch.__version__,
        "seed": SEED,
    }
    (PROJECT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
