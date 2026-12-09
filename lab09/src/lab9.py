"""
Lab 9: Benchmarking and acceleration concepts (Ch. 11, 12, 18)

Follows lab09/protocol.md (written before any measurement).
2. single-sample latency percentiles + histogram + cold start
3. throughput vs batch size
4. speedup vs CPU threads
5. roofline-style matmul / element-wise add experiment
6. energy and carbon with CodeCarbon (training run + inference run)
7. PyTorch vs ONNX Runtime under the same protocol

Run (from the repo root):  python lab09/src/lab9.py
Outputs: lab09/results/ (results.json, log.txt, *.png)
"""
import json
import os
import platform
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
import psutil
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from thop import profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from models import SmallCNN, fashion_tensors, load_model  # noqa: E402

RESULTS = ROOT / "lab09" / "results"
MODEL_NAME = "student_kd"                      # the model deployed in Lab 10
ONNX_PATH = ROOT / "lab08" / "results" / "onnx" / f"{MODEL_NAME}.onnx"
SEED, WARMUP, REPS, THREADS = 42, 10, 100, 4
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
MAX_THREADS = os.cpu_count()
THREAD_COUNTS = sorted(set([1, 2, 4, 8, MAX_THREADS]))
MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2**16, 2**18, 2**20, 2**22, 2**24, 2**25]

# Published peaks for the Apple M1 (see report for sources and assumptions)
PEAK_FLOPS_NEON = 4 * 3.2e9 * 32 + 4 * 2.064e9 * 16   # 4 P-cores x 32 FP32 FLOP/cycle + 4 E-cores x 16
PEAK_BW = 68.25e9                                       # LPDDR4X-4266, 128-bit bus


def timeit(fn, warmup=WARMUP, reps=REPS):
    """Protocol timer: `warmup` untimed calls, then `reps` timed calls (ms, perf_counter_ns)."""
    for _ in range(warmup):
        fn()
    out = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out[i] = (time.perf_counter_ns() - t0) / 1e6
    return out


def pct(a):
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max())}


def environment():
    try:
        power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        power = "unknown"
    return {"platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "torch": torch.__version__, "onnxruntime": ort.__version__,
            "power_source": power.splitlines()[0] if power else "unknown",
            "load_avg_1_5_15": os.getloadavg(), "cpu_percent_before": psutil.cpu_percent(interval=1.0),
            "mem_available_gb": psutil.virtual_memory().available / 2**30,
            "warmup": WARMUP, "reps": REPS, "seed": SEED, "threads": THREADS}


# ---------------------------------------------------------------- 2. latency
COLD_START_SNIPPET = r"""
import time; t0 = time.perf_counter()
import sys, torch; sys.path.insert(0, sys.argv[1]); torch.set_num_threads(4)
t1 = time.perf_counter()
from models import load_model
m = load_model(sys.argv[2]); x = torch.randn(1, 1, 28, 28)
t2 = time.perf_counter()
ts = []
with torch.inference_mode():
    for _ in range(5):
        a = time.perf_counter(); m(x); ts.append((time.perf_counter() - a) * 1e3)
print(f"{(t1-t0)*1e3:.1f} {(t2-t1)*1e3:.1f} " + " ".join(f"{t:.4f}" for t in ts))
"""


def latency_study(model, x_one):
    print("\n=== 2. Single-sample latency ===")
    # cold start in fresh processes: import, model load, first calls
    cold = []
    for _ in range(5):
        out = subprocess.run([sys.executable, "-c", COLD_START_SNIPPET, str(ROOT / "lab07" / "src"),
                              MODEL_NAME], capture_output=True, text=True, check=True).stdout.split()
        cold.append({"import_torch_ms": float(out[0]), "load_model_ms": float(out[1]),
                     "first_calls_ms": [float(v) for v in out[2:]]})
    with torch.inference_mode():
        lat = timeit(lambda: model(x_one))
    s = pct(lat)
    print(f"steady state (warm-up {WARMUP}, {REPS} reps): {s}")
    for c in cold:
        print(f"cold process: import torch {c['import_torch_ms']:.0f} ms, load {c['load_model_ms']:.0f} ms, "
              f"first 5 calls {c['first_calls_ms']}")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(lat * 1e3, bins=30, color="#4c72b0", alpha=0.85)
    for k, ls in [("p50", "-"), ("p95", "--"), ("p99", ":")]:
        ax.axvline(s[k] * 1e3, color="black", ls=ls, label=f"{k} = {s[k] * 1e3:.0f} µs")
    first = statistics.median([c["first_calls_ms"][0] for c in cold])
    ax.set_title(f"Single-sample latency, {MODEL_NAME}, CPU {THREADS} threads "
                 f"(cold first call median {first:.2f} ms, off-scale)")
    ax.set_xlabel("latency (µs)")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_hist.png", dpi=150)
    return {"steady": s, "samples_ms": lat.tolist(), "cold_start": cold}


# ---------------------------------------------------------------- 3. throughput
def throughput_study(model, x_test):
    print("\n=== 3. Throughput vs batch size ===")
    rows = []
    for b in BATCHES:
        xb = x_test[:b]
        with torch.inference_mode():
            t = timeit(lambda: model(xb))
        med = float(np.median(t))
        rows.append({"batch": b, "median_ms": med, "p95_ms": float(np.percentile(t, 95)),
                     "throughput": b / (med / 1e3)})
        print(f"batch {b:4d}: {med:.3f} ms  ->  {rows[-1]['throughput']:,.0f} samples/s")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(BATCHES, [r["throughput"] for r in rows], "o-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (samples/s, median)")
    ax.set_title(f"Throughput vs batch, {MODEL_NAME}, CPU {THREADS} threads")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput_batch.png", dpi=150)
    return rows


# ---------------------------------------------------------------- 4. threads
def thread_study(model, x_test):
    print("\n=== 4. CPU threads ===")
    rows = []
    for batch in [1, 128]:
        xb = x_test[:batch]
        base = None
        for n in THREAD_COUNTS:
            torch.set_num_threads(n)
            with torch.inference_mode():
                t = timeit(lambda: model(xb))
            med = float(np.median(t))
            base = base or med
            rows.append({"batch": batch, "threads": n, "median_ms": med, "speedup": base / med})
            print(f"batch {batch:3d} threads {n}: {med:.3f} ms  speedup {base / med:.2f}x")
    torch.set_num_threads(THREADS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(THREAD_COUNTS, THREAD_COUNTS, "k--", label="ideal linear")
    for batch in [1, 128]:
        r = [x for x in rows if x["batch"] == batch]
        ax.plot([x["threads"] for x in r], [x["speedup"] for x in r], "o-", label=f"batch {batch}")
    ax.axvline(4, color="grey", ls=":", lw=1)
    ax.text(4.1, 1.2, "4 P-cores | +4 E-cores", fontsize=8, color="grey")
    ax.set_xlabel("torch.set_num_threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "thread_speedup.png", dpi=150)
    return rows


# ---------------------------------------------------------------- 5. roofline
def roofline_study(model, x_test):
    print("\n=== 5. Roofline ===")
    torch.set_num_threads(MAX_THREADS)
    g = torch.Generator().manual_seed(SEED)
    mm = []
    for n in MATMUL_SIZES:
        a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
        c = torch.empty(n, n)
        reps = 100 if n <= 512 else 20
        t = float(np.median(timeit(lambda: torch.mm(a, b, out=c), warmup=5, reps=reps))) / 1e3
        flops = 2 * n ** 3 / t
        ai = 2 * n ** 3 / (3 * 4 * n * n)       # FLOP per byte if each matrix moves once
        mm.append({"n": n, "time_s": t, "gflops": flops / 1e9, "intensity": ai,
                   "frac_peak_neon": flops / PEAK_FLOPS_NEON})
        print(f"matmul {n:5d}: {t * 1e3:8.3f} ms  {flops / 1e9:7.1f} GFLOP/s  AI {ai:.0f} FLOP/B")
    add = []
    for N in ADD_SIZES:
        a, b = torch.randn(N, generator=g), torch.randn(N, generator=g)
        c = torch.empty(N)
        t = float(np.median(timeit(lambda: torch.add(a, b, out=c), warmup=5, reps=50))) / 1e3
        bw = 3 * 4 * N / t
        add.append({"N": N, "mb_moved": 3 * 4 * N / 2**20, "time_s": t, "gb_s": bw / 1e9,
                    "gflops": N / t / 1e9, "intensity": 1 / 12, "frac_peak_bw": bw / PEAK_BW})
        print(f"add {N:9d} ({3 * 4 * N / 2**20:6.1f} MB): {t * 1e3:8.3f} ms  {bw / 1e9:6.1f} GB/s")
    # the CNN itself as a point on the roofline (batch 128)
    m = SmallCNN()
    m.load_state_dict(model.state_dict())
    macs, _ = profile(m.eval(), inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
    xb = x_test[:128]
    with torch.inference_mode():
        t = float(np.median(timeit(lambda: model(xb)))) / 1e3
    weight_bytes = sum(p.numel() * 4 for p in model.parameters())
    act_bytes = 128 * 4 * (784 + 16 * 784 * 2 + 16 * 196 + 32 * 196 * 2 + 32 * 49 + 64 + 10)
    cnn = {"flops_per_image": 2 * macs, "gflops": 128 * 2 * macs / t / 1e9,
           "intensity": 128 * 2 * macs / (weight_bytes + act_bytes)}
    print(f"CNN batch 128: {cnn['gflops']:.1f} GFLOP/s, AI ~{cnn['intensity']:.1f} FLOP/B")
    torch.set_num_threads(THREADS)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(PEAK_FLOPS_NEON, ai * PEAK_BW) / 1e9, "k-", label="M1 CPU roof (NEON, DRAM)")
    ax.scatter([r["intensity"] for r in mm], [r["gflops"] for r in mm], c="#c44e52", zorder=3,
               label="matmul n×n")
    for r in mm:
        ax.annotate(str(r["n"]), (r["intensity"], r["gflops"]), xytext=(5, -10),
                    textcoords="offset points", fontsize=8)
    ax.scatter([1 / 12] * len(add), [r["gflops"] for r in add], c="#4c72b0", marker="s", zorder=3,
               label="element-wise add (sizes)")
    ax.scatter([cnn["intensity"]], [cnn["gflops"]], c="#55a868", marker="*", s=200, zorder=3,
               label="student CNN, batch 128")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=150)
    return {"matmul": mm, "add": add, "cnn": cnn,
            "peak_flops_neon": PEAK_FLOPS_NEON, "peak_bw": PEAK_BW,
            "ridge_point": PEAK_FLOPS_NEON / PEAK_BW}


# ---------------------------------------------------------------- 6. energy
def energy_study(data):
    print("\n=== 6. CodeCarbon ===")
    from codecarbon import OfflineEmissionsTracker
    out = {}

    def tracked(name, fn):
        tr = OfflineEmissionsTracker(country_iso_code="POL", measure_power_secs=1, log_level="error",
                                     save_to_file=False, tracking_mode="process")
        tr.start()
        t0 = time.perf_counter()
        extra = fn()
        dur = time.perf_counter() - t0
        kg = tr.stop()
        d = tr.final_emissions_data
        out[name] = {"duration_s": dur, "energy_kwh": d.energy_consumed, "emissions_kg": kg,
                     "cpu_energy_kwh": d.cpu_energy, "ram_energy_kwh": d.ram_energy,
                     "cpu_power_w": d.cpu_power, "ram_power_w": d.ram_power,
                     "cpu_model": d.cpu_model, "country": d.country_name, **(extra or {})}
        print(name, out[name])

    def train_run():
        torch.manual_seed(SEED)
        m = SmallCNN()
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        x, y = data["train"]
        for _ in range(2):
            perm = torch.randperm(len(x))
            for i in range(0, len(x), 128):
                idx = perm[i:i + 128]
                opt.zero_grad()
                F.cross_entropy(m(x[idx]), y[idx]).backward()
                opt.step()
        return {"what": "SmallCNN, 2 epochs, 55k images, CPU 4 threads"}

    model = load_model(MODEL_NAME)
    x_test = data["test"][0]

    def infer_run():
        with torch.inference_mode():
            for i in range(len(x_test)):
                model(x_test[i:i + 1])
        return {"what": f"{MODEL_NAME}, 10,000 single-image inferences, CPU 4 threads",
                "n_inferences": len(x_test)}

    tracked("training", train_run)
    tracked("inference", infer_run)
    out["inference"]["kwh_per_inference"] = out["inference"]["energy_kwh"] / out["inference"]["n_inferences"]
    return out


# ---------------------------------------------------------------- 7. PyTorch vs ORT
def runtime_comparison(model, x_one, sessions=5):
    print("\n=== 7. PyTorch vs ONNX Runtime ===")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    sess = ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])
    xn = x_one.numpy()
    runs = {"pytorch": [], "onnxruntime": []}
    for s in range(sessions):                    # interleaved so slow drift hits both equally
        with torch.inference_mode():
            runs["pytorch"].append(timeit(lambda: model(x_one)))
        runs["onnxruntime"].append(timeit(lambda: sess.run(None, {"image": xn})))
        print(f"session {s}: torch p50 {np.median(runs['pytorch'][-1]) * 1e3:.1f} µs, "
              f"ORT p50 {np.median(runs['onnxruntime'][-1]) * 1e3:.1f} µs")
    res = {}
    for k, v in runs.items():
        meds = [float(np.median(r)) for r in v]
        allv = np.concatenate(v)
        res[k] = {"session_medians_ms": meds, "median_of_medians_ms": float(np.median(meds)),
                  "run_to_run_range_ms": max(meds) - min(meds), **pct(allv)}
    diff = res["pytorch"]["median_of_medians_ms"] - res["onnxruntime"]["median_of_medians_ms"]
    spread = max(res["pytorch"]["run_to_run_range_ms"], res["onnxruntime"]["run_to_run_range_ms"])
    overlap = not (max(res["onnxruntime"]["session_medians_ms"]) < min(res["pytorch"]["session_medians_ms"])
                   or max(res["pytorch"]["session_medians_ms"]) < min(res["onnxruntime"]["session_medians_ms"]))
    u = mannwhitneyu(np.concatenate(runs["pytorch"]), np.concatenate(runs["onnxruntime"]))
    res["difference_ms"] = diff
    res["max_run_to_run_range_ms"] = spread
    res["session_medians_overlap"] = overlap
    res["mann_whitney_p"] = float(u.pvalue)
    res["speedup_ort"] = res["pytorch"]["median_of_medians_ms"] / res["onnxruntime"]["median_of_medians_ms"]
    print(f"difference {diff * 1e3:.1f} µs vs run-to-run range {spread * 1e3:.1f} µs; "
          f"session medians overlap: {overlap}; Mann-Whitney p = {u.pvalue:.2e}")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([np.concatenate(runs["pytorch"]) * 1e3, np.concatenate(runs["onnxruntime"]) * 1e3],
               labels=["PyTorch eager", "ONNX Runtime"], showfliers=False)
    for i, k in enumerate(["pytorch", "onnxruntime"], start=1):
        ax.scatter([i] * sessions, np.array(res[k]["session_medians_ms"]) * 1e3, color="red", zorder=3,
                   s=15, label="session medians" if i == 1 else None)
    ax.set_ylabel("latency (µs), batch 1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "pytorch_vs_ort.png", dpi=150)
    return res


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
    RESULTS.mkdir(exist_ok=True)
    sys.stdout = Tee(sys.__stdout__, open(RESULTS / "log.txt", "w"))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(THREADS)
    res = {"environment": environment()}
    print(res["environment"])
    data = fashion_tensors(0)
    x_test = data["test"][0]
    x_one = x_test[torch.randint(len(x_test), (1,), generator=torch.Generator().manual_seed(SEED))]
    model = load_model(MODEL_NAME)

    res["latency"] = latency_study(model, x_one)
    res["throughput"] = throughput_study(model, x_test)
    res["threads"] = thread_study(model, x_test)
    res["roofline"] = roofline_study(model, x_test)
    res["runtime_comparison"] = runtime_comparison(model, x_one)
    res["energy"] = energy_study(data)
    res["environment"]["load_avg_after"] = os.getloadavg()
    (RESULTS / "results.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
