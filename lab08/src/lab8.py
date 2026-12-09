"""
Lab 8: Quantization and export (Ch. 10.3-10.5, 10.8)

1. Manual symmetric quantization of one weight tensor at 8 / 4 / 2 bits, per-tensor vs per-channel.
2. Post-training dynamic quantization (Linear layers, int8).
3. Post-training static quantization (FX graph mode), calibrated on 500 random training images;
   control run calibrated on 500 random-noise images.
4. ONNX export + numerical check (max |diff| < 1e-4) + ONNX Runtime latency.
5. Pruned / distilled models combined with quantization; one comparison table and plots.

Uses the models saved by Lab 7 (lab07/results/models). Run from the repo root:
    python lab08/src/lab8.py
Outputs: lab08/results/ (results.json, log.txt, variants.csv, *.png, onnx/*.onnx)
"""
import copy
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from models import accuracy, count_params, fashion_tensors, file_size_mb, latency_ms, load_model  # noqa: E402

SEED = 0
RESULTS = ROOT / "lab08" / "results"
ONNX_DIR = RESULTS / "onnx"
PRUNED = "structured25"      # the structured-pruned model chosen from Lab 7 (see report)
DISTILLED = "student_kd"
N_CALIB = 500
# qnnpack is the int8 backend for ARM (Apple Silicon); fbgemm is the x86 one.
BACKEND = "qnnpack" if platform.machine() in ("arm64", "aarch64") else "fbgemm"


# ---------------------------------------------------------------- 1. manual quantization
def quantize_symmetric(w, bits, per_channel):
    """Symmetric, zero-point 0. scale = max|W| / qmax, qmax = 2^(bits-1) - 1 (127, 7, 1).
    Per-channel: one scale per output channel (row of the weight matrix)."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        scale = (amax / qmax).reshape(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    w_hat = q.float() * scale
    return q, scale, w_hat


def manual_quantization(baseline, data):
    print("\n=== 1. Manual symmetric quantization ===")
    rows = []
    tensors = {"classifier.2.weight (fc1, 150x6272)": baseline.classifier[2].weight.detach(),
               "features.5.weight (conv3, 128x64x3x3)": baseline.features[5].weight.detach()}
    for tname, w in tensors.items():
        signal = (w ** 2).mean().item()
        for bits in [8, 4, 2]:
            for per_channel in [False, True]:
                q, scale, w_hat = quantize_symmetric(w, bits, per_channel)
                mse = ((w - w_hat) ** 2).mean().item()
                rows.append({
                    "tensor": tname, "bits": bits,
                    "scaling": "per-channel" if per_channel else "per-tensor",
                    "mse": mse, "sqnr_db": 10 * np.log10(signal / mse),
                    "zero_fraction": (q == 0).float().mean().item(),
                    "distinct_levels": int(q.unique().numel()),
                })
                r = rows[-1]
                print(f"{tname[:22]:22s} {bits}-bit {r['scaling']:11s}  MSE {mse:.3e}  "
                      f"SQNR {r['sqnr_db']:5.1f} dB  zeros {r['zero_fraction']:.2f}")
    # What the error means for the model: fake-quantize *all* conv/linear weights.
    acc_rows = []
    for bits in [8, 4, 2]:
        for per_channel in [False, True]:
            m = copy.deepcopy(baseline)
            with torch.no_grad():
                for mod in m.modules():
                    if isinstance(mod, (nn.Conv2d, nn.Linear)):
                        mod.weight.copy_(quantize_symmetric(mod.weight, bits, per_channel)[2])
            acc_rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                             "test_acc": accuracy(m, *data["test"])})
            print(f"all weights {bits}-bit {acc_rows[-1]['scaling']:11s}: "
                  f"test acc {acc_rows[-1]['test_acc']:.4f}")
    return {"tensor_errors": rows, "model_accuracy": acc_rows}


# ---------------------------------------------------------------- 2. dynamic
def dynamic_quant(model):
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


# ---------------------------------------------------------------- 3. static
def static_quant(model, calib):
    m = copy.deepcopy(model).eval()
    qmap = get_default_qconfig_mapping(BACKEND)
    prepared = prepare_fx(m, qmap, example_inputs=(calib[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib), 100):
            prepared(calib[i:i + 100])       # observers record activation ranges
    return convert_fx(prepared)


# ---------------------------------------------------------------- 4. ONNX
def export_onnx(model, name, x_test):
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    path = ONNX_DIR / f"{name}.onnx"
    torch.onnx.export(model.eval(), torch.randn(1, 1, 28, 28), str(path), opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    x = x_test[:1000]
    with torch.inference_mode():
        ref = model(x).numpy()
    out = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(ref - out).max())
    agree = float((ref.argmax(1) == out.argmax(1)).mean())

    def ort_latency(batch, runs):
        xb = np.random.default_rng(0).standard_normal((batch, 1, 28, 28)).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"image": xb})
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {"image": xb})
            ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)

    full = sess.run(None, {"image": x_test.numpy()})[0]
    return {"path": str(path.relative_to(ROOT)), "size_mb": path.stat().st_size / 2**20,
            "max_abs_diff": diff, "within_1e-4": diff < 1e-4, "argmax_agreement": agree,
            "ort_latency_b1_ms": ort_latency(1, 100), "ort_latency_b64_ms": ort_latency(64, 50),
            "_logits": full}


# ---------------------------------------------------------------- 5. variants
def measure(name, model, data, kind):
    r = {"variant": name, "kind": kind, "test_acc": accuracy(model, *data["test"]),
         "size_mb": file_size_mb(model.state_dict()),
         "latency_b1_ms": latency_ms(model, 1), "latency_b64_ms": latency_ms(model, 64, runs=50)}
    print(f"{name:22s} acc {r['test_acc']:.4f}  size {r['size_mb']:.3f} MB  "
          f"lat b1 {r['latency_b1_ms']:.3f} ms  b64 {r['latency_b64_ms']:.3f} ms", flush=True)
    return r


def plot_variants(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, label in [(axes[0], "latency_b1_ms", "CPU latency, batch 1 (ms, median of 100)"),
                           (axes[1], "size_mb", "model size on disk (MB)")]:
        for _, r in df.iterrows():
            marker = "o" if r["kind"] == "fp32" else "s"
            ax.scatter(r[col], r["test_acc"] * 100, s=90, marker=marker, zorder=3)
            ax.annotate(r["variant"], (r[col], r["test_acc"] * 100), textcoords="offset points",
                        xytext=(6, 4), fontsize=8)
        ax.set_xlabel(label)
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[1].set_xscale("log")
    axes[0].set_title("Accuracy vs latency (circles fp32, squares int8)")
    axes[1].set_title("Accuracy vs size")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants.png", dpi=150)


def plot_manual(manual):
    df = pd.DataFrame(manual["tensor_errors"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (tensor, scaling), g in df.groupby(["tensor", "scaling"]):
        ax.plot(g["bits"], g["sqnr_db"], "o-", label=f"{tensor.split(' ')[0]} {scaling}")
    ax.set_xlabel("bits")
    ax.set_ylabel("SQNR (dB), higher is better")
    ax.set_xticks([2, 4, 8])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=150)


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
    torch.backends.quantized.engine = BACKEND
    print(f"quantization backend: {BACKEND} ({platform.machine()}, torch {torch.__version__})")
    data = fashion_tensors(SEED)
    x_train = data["train"][0]
    calib_idx = torch.randperm(len(x_train), generator=torch.Generator().manual_seed(SEED))[:N_CALIB]
    calib = x_train[calib_idx]
    noise = torch.randn(N_CALIB, 1, 28, 28)

    baseline = load_model("baseline")
    pruned = load_model(PRUNED)
    distilled = load_model(DISTILLED)
    res = {"backend": BACKEND, "pruned_model": PRUNED, "distilled_model": DISTILLED}

    res["manual"] = manual_quantization(baseline, data)
    plot_manual(res["manual"])

    print("\n=== 2-3, 5. Variants ===")
    variants = [
        measure("baseline", baseline, data, "fp32"),
        measure(f"pruned ({PRUNED})", pruned, data, "fp32"),
        measure(f"distilled ({DISTILLED})", distilled, data, "fp32"),
        measure("dynamic quant", dynamic_quant(baseline), data, "int8"),
        measure("static quant", static_quant(baseline, calib), data, "int8"),
        measure("pruned + static quant", static_quant(pruned, calib), data, "int8"),
        measure("distilled + static quant", static_quant(distilled, calib), data, "int8"),
        # extra rows, not required by the manual
        measure("pruned + dynamic quant", dynamic_quant(pruned), data, "int8"),
        measure("distilled + dynamic quant", dynamic_quant(distilled), data, "int8"),
    ]
    df = pd.DataFrame(variants)
    df.to_csv(RESULTS / "variants.csv", index=False)
    res["variants"] = variants
    plot_variants(df)

    print("\n=== 3. Calibration data matters: same 500-image budget, different calibration sets ===")
    from models import MEAN, STD
    y_train = data["train"][1]
    one_class = x_train[(y_train == 1).nonzero().flatten()[:N_CALIB]]          # trousers only
    calib_sets = {
        "500 random training images (used above)": calib,
        "500 standard-normal noise images": noise,
        "500 training images of one class (Trouser)": one_class,
        "500 training images without normalisation (bug: raw [0, 1] pixels)": calib * STD + MEAN,
        "500 blank images (all background)": torch.full((N_CALIB, 1, 28, 28), -MEAN / STD),
    }
    res["calibration_study"] = {}
    for name, cset in calib_sets.items():
        acc = accuracy(static_quant(baseline, cset), *data["test"])
        res["calibration_study"][name] = acc
        print(f"  {name:70s} test acc {acc:.4f}")

    print("\n=== 4. ONNX export ===")
    res["onnx"] = {}
    for name, model in [("baseline", baseline), (DISTILLED, distilled)]:
        r = export_onnx(model, name, data["test"][0])
        logits = r.pop("_logits")
        r["ort_test_acc"] = float((logits.argmax(1) == data["test"][1].numpy()).mean())
        r["torch_latency_b1_ms"] = latency_ms(model, 1)
        r["torch_latency_b64_ms"] = latency_ms(model, 64, runs=50)
        res["onnx"][name] = r
        print(f"{name}: {r}")

    res["param_counts"] = {"baseline": count_params(baseline), "pruned": count_params(pruned),
                           "distilled": count_params(distilled)}
    (RESULTS / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
