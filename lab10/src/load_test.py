"""
Step 4: load test. Starts the service with uvicorn (1 worker, ORT_THREADS=1), runs Locust headless
at 1, 10, 50 and 100 concurrent users (30 s each) and compares with the Lab 9 offline numbers.

Run from the repo root:  python lab10/src/load_test.py
Outputs: lab10/results/load_test.json, load_test.csv, load_test.png, locust_*.csv
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import requests

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab10"
RESULTS = LAB / "results"
PORT = 8765
USERS = [1, 10, 50, 100]
DURATION = "30s"


def offline_ort(threads):
    """Lab 9 protocol (warm-up 10, 100 reps, batch 1) on the same ONNX file, in-process."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(LAB / "model" / "model.onnx"), opts, providers=["CPUExecutionProvider"])
    d = np.load(LAB / "tests" / "data" / "fashion_test_1000.npz")
    x = ((d["images"][:1].astype(np.float32) / 255.0 - 0.2860) / 0.3530)[:, None]
    for _ in range(10):
        sess.run(None, {"image": x})
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
            "p99": float(np.percentile(ts, 99))}


def main():
    RESULTS.mkdir(exist_ok=True)
    env = dict(os.environ, ORT_THREADS="1", LOG_PATH=str(LAB / "logs" / "loadtest_requests.jsonl"))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", str(LAB),
                               "--port", str(PORT), "--log-level", "warning"], env=env)
    try:
        for _ in range(100):
            try:
                if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=1).ok:
                    break
            except requests.ConnectionError:
                time.sleep(0.2)
        rows = []
        for u in USERS:
            prefix = RESULTS / f"locust_u{u}"
            subprocess.run([sys.executable, "-m", "locust", "-f", str(LAB / "locustfile.py"),
                            "--host", f"http://127.0.0.1:{PORT}", "--headless", "-u", str(u),
                            "-r", str(u), "-t", DURATION, "--csv", str(prefix), "--only-summary",
                            "--loglevel", "WARNING"], check=True, cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(f"{prefix}_stats.csv") as f:
                agg = [r for r in csv.DictReader(f) if r["Name"] == "Aggregated"][0]
            row = {"users": u, "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
                   "rps": float(agg["Requests/s"]), "p50_ms": float(agg["50%"]),
                   "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
                   "mean_ms": float(agg["Average Response Time"])}
            rows.append(row)
            print(row, flush=True)
            for suffix in ("_stats_history.csv", "_failures.csv", "_exceptions.csv"):
                Path(f"{prefix}{suffix}").unlink(missing_ok=True)
    finally:
        server.terminate()
        server.wait()
    # server-side latency recorded in the request log (model + validation, no HTTP/JSON)
    log = [json.loads(l) for l in (LAB / "logs" / "loadtest_requests.jsonl").read_text().splitlines()]
    server_side = [r["latency_ms"] for r in log]
    lab9 = json.loads((ROOT / "lab09" / "results" / "results.json").read_text())
    out = {
        "load_test": rows,
        "offline_ort_1thread": offline_ort(1),
        "offline_ort_4threads": offline_ort(4),
        "lab9_pytorch_4threads": {k: lab9["latency"]["steady"][k] for k in ("p50", "p95", "p99")},
        "lab9_ort_4threads": {k: lab9["runtime_comparison"]["onnxruntime"][k] for k in ("p50", "p95", "p99")},
        "server_side_latency_ms": {"p50": statistics.median(server_side),
                                   "p95": float(np.percentile(server_side, 95)),
                                   "p99": float(np.percentile(server_side, 99)), "n": len(server_side)},
    }
    (LAB / "logs" / "loadtest_requests.jsonl").unlink()
    with open(RESULTS / "load_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "load_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, m in [("p50_ms", "o"), ("p95_ms", "s"), ("p99_ms", "^")]:
        ax.plot(USERS, [r[k] for r in rows], marker=m, label=k.replace("_ms", ""))
    ax.axhline(out["offline_ort_1thread"]["p50"], color="grey", ls="--", label="offline ORT p50 (1 thread)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(USERS, [str(u) for u in USERS])
    ax.set_xlabel("concurrent users (closed loop, no think time)")
    ax.set_ylabel("latency (ms)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "load_test.png", dpi=150)


if __name__ == "__main__":
    main()
