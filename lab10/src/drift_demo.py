"""
Step 6: drift demonstration through the real service code path.

Phase A: 200 normal test images        -> /drift  (expected: no alert)
Phase B: 200 brightness-shifted images -> /drift  (expected: alert, written to logs/alerts.jsonl)
         shift: x -> clip(0.6 * x + 0.35, 0, 1)  (washed-out, over-exposed camera)

Every request goes through POST /predict, so logs/requests.jsonl holds the evidence.
Run from the repo root:  python lab10/src/drift_demo.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
os.environ["LOG_PATH"] = str(LAB / "logs" / "requests.jsonl")
os.environ["ALERT_PATH"] = str(LAB / "logs" / "alerts.jsonl")
sys.path.insert(0, str(LAB))
from fastapi.testclient import TestClient  # noqa: E402

from app import monitoring  # noqa: E402
from app.main import app  # noqa: E402


def main():
    for p in ("requests.jsonl", "alerts.jsonl"):
        (LAB / "logs" / p).unlink(missing_ok=True)
    d = np.load(LAB / "tests" / "data" / "fashion_test_1000.npz")
    images = d["images"].astype(np.float32) / 255.0
    labels = d["labels"]
    rng = np.random.default_rng(0)
    idx_a = rng.choice(1000, 200, replace=False)
    idx_b = rng.choice(1000, 200, replace=False)
    out = {}
    with TestClient(app) as client:
        correct = 0
        for i in idx_a:
            r = client.post("/predict", json={"image": images[i].tolist()}).json()
            correct += r["predicted_class"] == labels[i]
        out["phase_a"] = {"accuracy": correct / len(idx_a), "drift": client.get("/drift").json()}

        correct = 0
        for i in idx_b:
            shifted = np.clip(0.6 * images[i] + 0.35, 0, 1)
            r = client.post("/predict", json={"image": shifted.tolist()}).json()
            correct += r["predicted_class"] == labels[i]
        out["phase_b"] = {"accuracy": correct / len(idx_b), "drift": client.get("/drift").json()}

    # what the retraining policy would say if this alert repeated on 3 consecutive days
    out["policy_example"] = monitoring.retraining_decision(
        {"2026-12-07": True, "2026-12-08": True, "2026-12-09": out["phase_b"]["drift"]["alert"]},
        reference_accuracy=out["phase_a"]["accuracy"], current_accuracy=out["phase_b"]["accuracy"])
    for phase in ("phase_a", "phase_b"):
        dr = out[phase]["drift"]
        print(f"{phase}: accuracy {out[phase]['accuracy']:.3f}, alert {dr['alert']}")
        for f, v in dr["features"].items():
            print(f"   {f:5s} KS p={v['ks_p']:.2e}  PSI={v['psi']:.3f}  "
                  f"ref mean {v['ref_mean']:.3f} recent mean {v['recent_mean']:.3f}  drift={v['drift']}")
    print("policy:", out["policy_example"])
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "drift_demo.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
