# Lab 8: Quantization and export

Code: [`src/lab8.py`](src/lab8.py). Run `python lab08/src/lab8.py` from the repo root (about 1 min). It uses the models saved by Lab 7 and writes `results/results.json`, `results/log.txt`, [`results/variants.csv`](results/variants.csv), the plots and the ONNX files in `results/onnx/`.

Setup: PyTorch 2.3.1, ONNX 1.16.1, ONNX Runtime 1.18.0, Apple M1. **Quantization backend: `qnnpack`** (the int8 backend for ARM, i.e. Apple Silicon; `fbgemm` is the x86 one and is not available in this build: `torch.backends.quantized.supported_engines` = `['qnnpack', 'none']`). Latency: CPU, 4 threads, median of 100 runs at batch 1 and of 50 at batch 64, 10 warm-up runs. The final run was done on battery power with other jobs having just finished, so batch-1 numbers around 0.5 ms move by ±0.2 ms between runs; batch-64 numbers are stable to a few percent.

## 1. Manual quantization of one weight tensor

Symmetric quantization with zero-point 0: `scale = max|W| / qmax`, `q = clamp(round(W / scale), −qmax, qmax)`, `Ŵ = q · scale`, with qmax = 2^(b−1) − 1 = 127 / 7 / 1 for 8 / 4 / 2 bits. Per-channel uses one scale per output channel (row). Tensor: the 150×6272 weight of the big Linear layer of the Lab 7 baseline (940,800 values). The conv3 weight (128×64×3×3) is in `results.json` and behaves the same.

| Bits | Scaling | MSE | SQNR | Weights mapped to 0 |
|---:|---|---:|---:|---:|
| 8 | per-tensor | 3.77e-07 | 32.5 dB | 5% |
| 8 | per-channel | **1.17e-07** | **37.6 dB** | 2% |
| 4 | per-tensor | 1.09e-04 | 7.9 dB | 69% |
| 4 | per-channel | 3.83e-05 | 12.5 dB | 29% |
| 2 | per-tensor | 6.68e-04 | 0.1 dB | **100%** |
| 2 | per-channel | 6.03e-04 | 0.5 dB | 89% |

![manual quantization](results/manual_quant.png)

What this error means for the model (all Conv and Linear weights fake-quantized, activations in fp32):

| Bits | Per-tensor | Per-channel |
|---:|---:|---:|
| fp32 | 93.32% | 93.32% |
| 8 | 93.25% | 93.31% |
| 4 | 92.40% | 93.07% |
| 2 | 14.53% | 28.36% |

* **Each bit removed roughly multiplies the MSE by 4** (about 6 dB of SQNR per bit), as expected for a uniform quantizer: the step size doubles and the error power grows with the square of the step. From 8 to 4 bits it is 290× (24.6 dB), close to the theoretical 4⁴ = 256×.
* **Per-channel is always better**, by 4–6 dB here. One outlier weight sets the per-tensor scale for the whole matrix. Most rows have a much smaller range, so with per-tensor scaling they use only a few of the available levels. At 4 bits per-tensor, 69% of the weights round to zero; per-channel cuts that to 29%.
* **8-bit is free** (−0.01 points per-channel). **4-bit weights still work** with per-channel scales (−0.25 points), even without quantization-aware training. **2-bit symmetric breaks the model.** With qmax = 1 there are only three levels {−s, 0, +s}, and s = max|W| is so large that every weight of the Linear layer (per-tensor) rounds to 0. 2-bit would need a learned or percentile scale, a non-zero zero-point, or QAT.

## 2. Post-training dynamic quantization

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, torch.qint8)`. Linear weights are stored as int8; activations are quantized on the fly per batch. Convolutions stay fp32, because PyTorch's dynamic quantization supports only Linear and RNN layers.

| Model | Test acc | Size | Latency b1 | Latency b64 |
|---|---:|---:|---:|---:|
| Baseline fp32 | 93.32% | 3.95 MB | 0.52 ms | 23.0 ms |
| Dynamic int8 | 93.25% | **1.26 MB** | 0.54 ms | 24.5 ms |

The size drops 3.1×, because 91% of the parameters are in the Linear layers. Latency does not improve: 96% of the FLOPs are in the convolutions, which still run in fp32, and quantizing activations at run time adds work.

## 3. Post-training static quantization

FX graph mode: `prepare_fx` with `get_default_qconfig_mapping("qnnpack")` (Conv+ReLU and Linear+ReLU are fused automatically), then calibration on **500 random training images** (seed 0), then `convert_fx`. Weights **and** activations are int8, with activation scales and zero-points fixed from the calibration ranges.

| Model | Test acc | Size | Latency b1 | Latency b64 |
|---|---:|---:|---:|---:|
| Baseline fp32 | 93.32% | 3.95 MB | 0.52 ms | 23.0 ms |
| Static int8 | **93.42%** | **1.00 MB** | 0.63 ms | 19.8–23.2 ms (two runs) |

Accuracy is unchanged (+0.1 points is noise), and the size is 4× smaller. Speed on the M1 is disappointing. qnnpack's int8 convolutions are not much faster than PyTorch's fp32 ones on this CPU (fp32 uses NEON and Apple's tuned libraries), and at batch 1 the quantize/dequantize steps and fused-op overhead eat the gain. The first run gave 19.8 ms at batch 64 (−14%), the final one 23.2 ms. On x86 with fbgemm and VNNI instructions, or on mobile ARM cores, int8 usually gives 2–4×.

**Why the calibration set must represent real data.** Static quantization freezes, once, the range of every activation tensor from what the observers saw during calibration. During inference, values outside that range are clipped, and a range that is too wide wastes the 256 levels. The same 500-image budget with different calibration sets:

| Calibration set (500 images) | Test acc |
|---|---:|
| Random training images (normal case) | **93.42%** |
| Standard-normal noise | 93.31% |
| Training images of one class only (Trouser) | 93.44% |
| Training images **without normalisation** (preprocessing bug: raw [0, 1] pixels) | **66.90%** |
| Blank images (all background) | **75.55%** |

* What matters is that the calibration data covers the **range and the preprocessing** of real inputs, not their exact content. Noise happens to cover the normalised range [−0.81, 2.02] well, and Trouser images contain both background and bright pixels, so both still work for this small model.
* A preprocessing mismatch is fatal. Calibrating on un-normalised pixels makes every activation range about 3× too small, so real inputs are clipped hard (−26 points). Blank images produce almost no activations in the deeper layers, so those ranges collapse (−18 points).
* In practice the calibration set should be a random sample of real traffic that has gone through **exactly** the production preprocessing, and it should cover the edge cases (dark, bright, rare classes). Otherwise accuracy can look fine on a quick test and then fail on inputs that were never seen during calibration.

## 4. ONNX export and ONNX Runtime

`torch.onnx.export(..., opset_version=17, dynamic_axes={batch})`, then `onnx.checker.check_model`, then the outputs on 1,000 test images compared with PyTorch, then latency in ONNX Runtime (CPUExecutionProvider, 4 intra-op threads).

| Model | Max abs diff of logits | < 1e-4 | Same argmax | ORT test acc | PyTorch b1 / b64 | **ORT b1 / b64** |
|---|---:|:---:|---:|---:|---:|---:|
| Baseline | 1.9e-05 | yes | 100% | 93.32% | 0.28 / 22.8 ms | 0.75 / 20.2 ms |
| Distilled student | 2.2e-05 | yes | 100% | 90.91% | 0.079 / 3.21 ms | **0.041 / 1.43 ms** |

Both exports agree with PyTorch within 2.2e-05, well inside the 1e-4 tolerance. The remaining difference is float32 rounding from a different operation order in ORT's kernels. Every one of the 10,000 test predictions is identical. ORT is **1.9× faster at batch 1 and 2.2× faster at batch 64 for the student**: for a small graph, the per-operator overhead of PyTorch eager dispatch dominates, and ORT removes it with graph optimisations (constant folding, Conv+ReLU fusion) and a lean C++ executor. For the big baseline ORT is 11% faster at batch 64. Its batch-1 result (0.75 ms) is an outlier of this run; the first run measured 0.36 ms. Lab 9 repeats the PyTorch vs ORT comparison properly, with repeated sessions.

## 5. Combined variants

"Pruned" is the Lab 7 structured model with 25% of the filters removed (best accuracy/latency trade-off there). "Distilled" is the Lab 7 student trained with the teacher.

| Variant | Params | Test acc | Size | Latency b1 | Latency b64 |
|---|---:|---:|---:|---:|---:|
| Baseline (fp32) | 1,035,132 | 93.32% | 3.95 MB | 0.52 ms | 23.0 ms |
| Pruned, −25% filters (fp32) | 759,484 | 93.20% | 2.90 MB | 0.28 ms | 17.3 ms |
| Distilled student (fp32) | 105,866 | 90.91% | 0.41 MB | **0.08 ms** | 3.19 ms |
| Dynamic quant (baseline) | 1,035,132 | 93.25% | 1.26 MB | 0.54 ms | 24.5 ms |
| Static quant (baseline) | 1,035,132 | **93.42%** | 1.00 MB | 0.63 ms | 23.2 ms |
| Pruned + static quant | 759,484 | 93.21% | 0.73 MB | 0.50 ms | 15.1 ms |
| Distilled + static quant | 105,866 | 90.97% | **0.11 MB** | 0.24 ms | **3.11 ms** |
| *extra:* pruned + dynamic quant | 759,484 | 93.23% | 0.88 MB | 0.39 ms | 17.5 ms |
| *extra:* distilled + dynamic quant | 105,866 | 90.95% | 0.12 MB | 0.21 ms | 3.27 ms |

The ONNX Runtime version of the distilled student (fp32) is the fastest of all: 0.041 ms at batch 1, 1.43 ms at batch 64, 0.41 MB.

![variants](results/variants.png)

* **Compression methods stack.** Pruning removes 27% of the parameters and quantization then divides the bytes by about 4: pruned + static is 5.4× smaller than the baseline at the same accuracy. Distillation + static quantization is **37× smaller** (0.11 MB) for −2.4 points.
* **Quantization saves size, not time, on this CPU.** Every int8 variant has about the same or a worse batch-1 latency than its fp32 source. The time savings come from changing the architecture (pruning: −25% at b64; the student: 7× fewer ms) and from the runtime (ORT).
* **Accuracy is flat** within 0.15 points across all quantized variants of the same network. The accuracy cost is decided by the architecture (student −2.4 points), not by int8.

### Which variant for which platform

| Platform | Typical limits | Choice | Why |
|---|---|---|---|
| **Cloud** (server CPU/GPU, batched requests) | accuracy first, throughput and cost per request | **Baseline fp32, or pruned −25% fp32, served with ONNX Runtime** | Best accuracy (93.3%). Size does not matter; pruning gives 25% more throughput at −0.1 points. On x86 servers, static int8 via fbgemm would add more throughput. |
| **Edge** (Raspberry-Pi-class ARM, Jetson; tens of MB, CPU) | latency per request, moderate memory | **Pruned −25% + static int8** (0.73 MB, 93.2%) | Near-baseline accuracy at 5.4× smaller size. On ARM Cortex-A, qnnpack int8 is usually faster than fp32, unlike on the M1. |
| **Mobile** (phone app, download size, battery) | app size, energy per inference | **Distilled student + static int8** (0.11 MB, 91.0%), or the fp32 student in ORT Mobile / Core ML | 0.11 MB adds nothing noticeable to an app. 27× fewer FLOPs than the baseline means much less energy per image. |
| **TinyML** (Cortex-M MCU, ≤ 256 KB RAM, ≤ 1 MB flash, int8 only) | flash and RAM in KB, integer arithmetic | **Distilled student + static int8**, the only variant that fits | 106 KB of int8 weights fits in flash. The largest activation (16×28×28 int8 = 12.5 KB) fits in RAM. MCUs have no FPU-heavy kernels, so full-integer static quantization is required, and it must be calibrated on real, correctly preprocessed data (step 3). The baseline (1 MB even in int8) does not fit. |

## 6. Individual project milestone

Committed in [`../project`](../project/README.md):

* **Data pipeline from Lab 4:** [`project/src/data.py`](../project/src/data.py) imports the Lab 4 ingestion, validation and split code and the train-fitted preprocessor, without copying them.
* **Trained baseline model:** [`project/src/train_baseline.py`](../project/src/train_baseline.py) → [`project/models/baseline_mlp.pt`](../project/models/baseline_mlp.pt), an MLP 107-64-32-1 with 9,025 parameters (38 KB).
* **[`project/metrics.json`](../project/metrics.json):** test F1 **0.700** (target ≥ 0.67, Lab 4 LogisticRegression 0.670), accuracy 0.836, ROC-AUC 0.916; latency p95 0.017 ms for the model only and 3.5 ms with preprocessing (limit 50 ms); size 38 KB (limit 5 MB).
