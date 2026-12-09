# Lab 9: Benchmarking and acceleration concepts

Code: [`src/lab9.py`](src/lab9.py). Run `python lab09/src/lab9.py` from the repo root (about 1.5 min). It writes `results/results.json` (all raw samples and the recorded environment), `results/log.txt` and the plots.

## 1. Protocol

The protocol was written and committed **before** the first measurement: [`protocol.md`](protocol.md) (see the git history: the protocol commit comes before the results). In short:

* **Workload:** single-sample inference of the Fashion-MNIST CNN. The model is the distilled student from Lab 7 (105,866 params), because that is the model deployed in Lab 10.
* **Input:** a real normalised test image picked with seed 42.
* **Metrics:** latency p50 / p95 / p99 (plus mean, std, min, max) and throughput.
* **Run rules:** **10 warm-up** calls, **100 timed repetitions**, `perf_counter_ns`, seed 42, 4 threads unless the thread count is the variable. Cold start is measured separately in fresh processes. The two runtimes are compared in 5 interleaved sessions.
* **Conditions:** laptop plugged in, other apps closed, environment recorded by the script.
* **Hardware:** Apple M1 (4P + 4E cores, 8 GB LPDDR4X), macOS, Python 3.11.8, PyTorch 2.3.1, ONNX Runtime 1.18.0, CodeCarbon 2.4.2.

**Deviations, recorded honestly.** The script logs the actual conditions (`results.json` → `environment`). The run was made **on battery** (`pmset`: "Battery Power"), because the charger was not available, and with a 1-minute load average of 2.8 from the Lab 7–8 runs that had just finished. macOS on battery can lower the clock of the efficiency cores and is more aggressive with scheduling. So the absolute numbers are a little pessimistic and noisier than on mains power. The comparisons inside this lab (percentiles, scaling shapes, PyTorch vs ORT) were all made under the same conditions.

## 2. Single-sample latency

Steady state, 10 warm-up + 100 timed calls, batch 1, PyTorch eager, 4 threads:

| p50 | p95 | p99 | mean | std | min | max |
|---:|---:|---:|---:|---:|---:|---:|
| **83.3 µs** | **134.2 µs** | **211.8 µs** | 92.4 µs | 27.3 µs | 81.9 µs | 238.5 µs |

![latency histogram](results/latency_hist.png)

The distribution is **right-skewed**: a tight main mode at 82–90 µs and a long tail. p99 is 2.5× p50. The tail comes from OS scheduling (another thread or process takes the core), timer interrupts, and the 4 intra-op threads having to wake up and synchronise. The mean (92 µs) is pulled up by the tail, which is why percentiles are reported and not the mean.

**Cold start**, in 5 fresh Python processes:

| Phase | Median of 5 |
|---|---:|
| `import torch` | 661 ms |
| Load the model (`models.py` import + `torch.load`) | 436 ms |
| 1st inference call | 0.34 ms |
| 2nd call | 0.094 ms |
| 3rd–5th calls | 0.080–0.085 ms |

* **The first call is 4× slower than the steady state.** It includes lazy initialisation: the thread pool is created, the convolution algorithm is chosen, buffers are allocated, and code and weights are not yet in the instruction and data caches. After 2 calls the latency is at its steady level, so the 10 warm-up calls of the protocol are more than enough.
* The real cold start is the process start: **about 1.1 s** before the first prediction is possible, 13,000× the steady-state latency. For serving, the model must be loaded once at startup, not per request. Lab 10 does exactly that. In serverless setups this cost is paid on every scale-up.

## 3. Throughput vs batch size

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median latency (ms) | 0.151 | 0.182 | 0.197 | 0.332 | 0.855 | 1.350 | 2.602 | 5.019 |
| Throughput (samples/s) | 6,611 | 10,969 | 20,322 | **24,083** | 18,716 | 23,697 | 24,597 | **25,503** |

![throughput vs batch](results/throughput_batch.png)

* From batch 1 to 4, the latency barely grows (0.15 → 0.20 ms), so throughput rises 3×. At batch 1 the fixed per-call cost dominates: Python and dispatcher overhead, thread wake-up, plus tiny matrices that cannot fill the SIMD units.
* **Throughput stops improving at batch 8**, at about 24k samples/s. From there on, latency grows linearly with the batch: the CPU is now compute-bound on the convolutions, and more samples only mean proportionally more work. 128 adds only 6% over 8.
* The dip at batch 16 (18.7k/s) is reproducible in both runs. Batch 16 most likely falls on a less efficient convolution tiling path. Batching is still the cheapest throughput gain: 3.6× for free, up to batch 8, if the application can wait to collect 8 requests.

## 4. Speedup vs CPU threads

`torch.set_num_threads(n)` for n = 1, 2, 4, 8 (8 = `os.cpu_count()` = max).

| Threads | Batch 1 latency | Speedup | Batch 128 latency | Speedup | Ideal |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.145 ms | 1.00× | 11.27 ms | 1.00× | 1× |
| 2 | 0.116 ms | 1.25× | 6.95 ms | 1.62× | 2× |
| 4 | 0.201 ms | 0.72× | 4.88 ms | **2.31×** | 4× |
| 8 (max) | 0.348 ms | 0.42× | 6.89 ms | 1.64× | 8× |

![thread speedup](results/thread_speedup.png)

* **Batch 1 does not scale at all.** One image is about 2.2 MFLOP, about 30 µs of real work split into 6 small layers. Splitting each layer across threads costs more in synchronisation (fork/join barriers in OpenMP) than it saves. The best setting for single requests is 1–2 threads; with 8 threads the call is 2.4× **slower** than with 1.
* **Batch 128 scales sub-linearly**: 1.62× with 2 threads and 2.31× with 4 (58% parallel efficiency). The serial parts (Python, layer launches, pooling) and the shared memory bandwidth limit it, as Amdahl's law predicts.
* **8 threads are slower than 4**, for both batch sizes. The M1 has only 4 performance cores. The other 4 are efficiency cores that run at 2.06 GHz with narrower SIMD units, and OpenMP splits the work evenly, so the slowest thread decides when the layer finishes. Using all cores is not the same as using the best cores. This is why the protocol fixed 4 threads.

## 5. Roofline-style experiment

Run with 8 threads (the library's default parallelism) on preallocated output tensors, so allocation is not timed.

**Published peaks (Apple M1 CPU).** Each Firestorm performance core has 4 × 128-bit NEON FMA units: 4 lanes × 2 FLOP × 4 units = 32 FP32 FLOP/cycle × 3.2 GHz = 102 GFLOP/s, ×4 cores = 410 GFLOP/s. Each Icestorm efficiency core has about 16 FLOP/cycle at 2.06 GHz, ×4 = 132 GFLOP/s. **CPU NEON peak ≈ 542 GFLOP/s.** Memory: LPDDR4X-4266 on a 128-bit bus = 4266 MT/s × 16 B = **68.25 GB/s**. Ridge point = 542 / 68.25 ≈ **7.9 FLOP/byte**.

**Matrix multiplication** (`torch.mm(a, b, out=c)`, n×n float32). FLOP/s = 2n³ / time. Arithmetic intensity (minimum traffic, every matrix moved once) = 2n³ / (3 · 4 · n²) = n / 6.

| n | Time | Achieved | % of NEON peak | Intensity | Class |
|---:|---:|---:|---:|---:|---|
| 128 | 0.006 ms | 714 GFLOP/s | 132% | 21 FLOP/B | compute-bound |
| 256 | 0.034 ms | 997 GFLOP/s | 184% | 43 FLOP/B | compute-bound |
| 512 | 0.235 ms | **1,141 GFLOP/s** | 211% | 85 FLOP/B | compute-bound |
| 1024 | 2.145 ms | 1,001 GFLOP/s | 185% | 171 FLOP/B | compute-bound |
| 2048 | 19.35 ms | 888 GFLOP/s | 164% | 341 FLOP/B | compute-bound |

**Element-wise add** (`torch.add(a, b, out=c)`, N float32). Bytes = 3 · 4 · N (read a, read b, write c). 1 FLOP per 12 bytes, so intensity = 0.083 FLOP/byte.

| N | Data moved | Time | Bandwidth | % of DRAM peak | Class |
|---:|---:|---:|---:|---:|---|
| 65,536 | 0.8 MB | 0.016 ms | 50 GB/s | – (in cache) | overhead-bound |
| 262,144 | 3 MB | 0.017 ms | **190 GB/s** | – (in L2) | memory-bound (cache) |
| 1,048,576 | 12 MB | 0.110 ms | 114 GB/s | – (partly cache) | memory-bound |
| 4,194,304 | 48 MB | 1.01 ms | 50 GB/s | 73% | memory-bound (DRAM) |
| 16,777,216 | 192 MB | 4.41 ms | 46 GB/s | 67% | memory-bound (DRAM) |
| 33,554,432 | 384 MB | 9.08 ms | 44 GB/s | 65% | memory-bound (DRAM) |

![roofline](results/roofline.png)

**Classification.**

* **All matmuls are compute-bound.** Their intensity (21–341 FLOP/B) is far right of the 7.9 FLOP/B ridge, and their speed is set by arithmetic throughput, not by memory.
* The matmuls run **above the published NEON peak** (up to 2.1×), so the black roof in the plot is not the real ceiling. PyTorch on macOS calls Apple's Accelerate BLAS, which uses the **AMX matrix coprocessor** (undocumented, about 1.5–2 TFLOP/s FP32 per cluster in public measurements). The roofline is only as good as the peak you assume: with AMX the compute roof moves up, and the ridge moves to about 20–30 FLOP/B. n = 128 (21 FLOP/B) then sits near the ridge and is also limited by call overhead (6 µs per call).
* Peak efficiency is at n = 512, where the matrices (3 MB) fit in the 12 MB L2. At 1024–2048 the working set spills to DRAM and the blocked algorithm reaches 78–88% of the n = 512 rate.
* **The element-wise add is memory-bound** at every size: 0.083 FLOP/B, 1/95 of the ridge. Once its data no longer fits in the caches (≥ 48 MB), it streams at 44–50 GB/s, **65–73% of the theoretical DRAM bandwidth**, a typical sustained fraction for a single stream (refresh, page misses, read/write turnaround). When it fits in L2 (3 MB) it reaches 190 GB/s, above DRAM speed, which shows the cache hierarchy. The 0.8 MB case is slower again because the 16 µs per call are mostly fixed overhead (dispatch, thread start), not data movement.
* **The student CNN** (batch 128, about 12.7 FLOP/B counting weights plus activations once) runs at **41 GFLOP/s**: right of the NEON ridge, so not memory-bound, but at only 8% of the NEON peak and 4% of what the matmul reached. It is limited by **kernel efficiency**: 16–32 channels are too narrow for the vector units and AMX tiles, the layers are small, and pooling and ReLU are separate passes. This connects to Lab 3: FLOP counts do not predict latency for small convolutions.

## 6. Energy and carbon (CodeCarbon)

`OfflineEmissionsTracker(country_iso_code="POL", tracking_mode="process", measure_power_secs=1)`:

| Run | What | Duration | Energy | CO₂eq |
|---|---|---:|---:|---:|
| Training | SmallCNN, 2 epochs × 55k images, CPU 4 threads | 17.5 s | 2.55 × 10⁻⁵ kWh (92 J) | **16.1 mg** |
| Inference | student, 10,000 single-image calls, CPU 4 threads | 1.0 s | 1.48 × 10⁻⁶ kWh (5.3 J) | **0.94 mg** |
| per inference | | 0.1 ms | 1.5 × 10⁻¹⁰ kWh (**0.53 mJ**) | 0.09 µg |

CodeCarbon used CPU power 5.0 W, RAM power 0.22 W, and the Polish grid intensity of about 0.63 kg CO₂eq/kWh (16.1 mg / 25.5 µWh).

* **Training vs inference (Ch. 18.3.4).** One training run here costs the same energy as about **172,000 inferences** (92 J / 0.53 mJ). For a deployed model that serves millions of requests, inference energy overtakes training energy within a day. The total footprint is decided by the deployment: efficiency work on the serving model (Labs 7–8) pays back many times.

**Why these are estimates, not measurements:**

1. **No power was measured.** On macOS, CodeCarbon reads real power only through `powermetrics`, which needs `sudo`. Without it, it falls back to a fixed CPU power for the detected model (5 W for "Apple M1") × the measured time. The 5 W is plausible for 4 busy P-cores, but it is the same number whether the CPU runs 1 thread or 8, and the GPU, display, SSD and memory controller are not included. RAM power is a per-GB rule of thumb.
2. **Process attribution.** `tracking_mode="process"` scales by this process's CPU share. Shared costs (OS, idle power, cooling) are not counted.
3. **Grid intensity is an annual country average.** Real emissions depend on the hour (the marginal power plant) and on the actual supplier. A laptop on battery shifts the emissions to whenever it is charged.
4. **Short runs.** With `measure_power_secs=1` the 1-second inference run is about one sample, so ±1 s of timing changes the result a lot. Embodied carbon (manufacturing the laptop) is ignored, and for small workloads it usually dominates.

Use these as **orders of magnitude for comparisons** (training vs inference, model A vs model B on the same machine), not as absolute numbers.

## 7. PyTorch vs ONNX Runtime

Same model (the Lab 8 ONNX export of the student), same input, same 4 threads, same protocol (10 warm-up + 100 calls). 5 sessions **interleaved** (PT, ORT, PT, ORT, …), so slow drift (heat, background load) affects both.

| Runtime | Session medians (µs) | Median of medians | Run-to-run range | p95 (all 500) | p99 (all 500) |
|---|---|---:|---:|---:|---:|
| PyTorch eager | 135.9, 135.6, 136.6, 152.7, 156.7 | 136.6 µs | 21.0 µs | 409.7 µs | 619.8 µs |
| ONNX Runtime | 57.4, 33.6, 57.7, 91.7, 57.6 | **57.6 µs** | 58.1 µs | 93.5 µs | 126.2 µs |

![pytorch vs ort](results/pytorch_vs_ort.png)

* **Difference: 79 µs** (ORT is **2.37× faster**). The largest run-to-run range of the session medians is 58 µs (ORT), and the PyTorch range is 21 µs. **The difference is larger than the run-to-run variation, and the session-median intervals do not overlap** (slowest ORT session 91.7 µs < fastest PyTorch session 135.6 µs). A Mann-Whitney U test on the 500 vs 500 samples gives p ≈ 10⁻¹⁶⁰, but with this many samples almost any difference is "significant", so the overlap check is the more honest criterion. **Conclusion: ORT is faster for this model, and the effect is real.**
* The gap is per-call overhead, not arithmetic. PyTorch eager goes through Python, the dispatcher and autograd bookkeeping for every one of about 10 ops. ORT runs one pre-optimised graph (fused Conv+ReLU, constant-folded shapes) from C++. ORT's tail is also much shorter (p99 126 vs 620 µs).
* **Run-to-run variation is not small.** The same PyTorch model measured 83 µs (p50) in step 2 and 137 µs here, a few minutes later in the same process (after the thread study had changed the OpenMP pool). ORT's sessions spread from 34 to 92 µs. A single 100-call run would not support a 1.2× claim; it does support a 2.4× claim only because the effect is larger than all the observed variation. This is the point of Ch. 12.9: report the variation, repeat in sessions, interleave, and state what difference the setup can resolve.
