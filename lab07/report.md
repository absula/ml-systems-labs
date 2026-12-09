# Lab 7: Compression: pruning and distillation

Code: [`src/lab7.py`](src/lab7.py) (all experiments) and [`src/models.py`](src/models.py) (models and measurement helpers, also used by Labs 8–10). Run `python lab07/src/lab7.py` from the repo root (about 15 min on an M1). It writes `results/results.json`, `results/log.txt`, the plots and the trained models in `results/models/`. Labs 8–10 use those models.

Setup: PyTorch 2.3.1, Apple M1. **Training on MPS**, every **latency on the CPU with 4 threads** (median of 100 runs at batch 1 and of 50 at batch 64, 10 warm-up runs). Fashion-MNIST with the same 55k / 5k / 10k split as Labs 3 and 6, the whole dataset kept on the device as one tensor. Adam with a cosine schedule everywhere. Accuracy is test accuracy. Batch-1 timings of about 0.5 ms are noisy (±0.2 ms between runs), so for speed comparisons the batch-64 numbers are the reliable ones.

## 1. Oversized baseline

`BigCNN`: Conv(1→32) → Conv(32→64) → MaxPool → Conv(64→128) → MaxPool → Dropout 0.3 → Linear(6272→150) → Linear(150→10), all 3×3 convs with padding 1 and ReLU.

| Params | Size on disk | FLOPs / image | Latency b1 / b64 | Epochs | Test accuracy |
|---:|---:|---:|---:|---:|---:|
| 1,035,132 | 3.95 MB | 60.1 M | 0.53 / 21.8 ms | 8 (101 s on MPS) | **93.32%** |

91% of the parameters are in the first Linear layer (940,950), but 96% of the FLOPs are in the convolutions. This split explains most of what follows.

## 2. Magnitude pruning

**Unstructured.** Weights of every Conv and Linear layer (biases excluded) are ranked by |w|. The smallest ones are masked with `torch.nn.utils.prune`, either **globally** (one threshold for the whole network, `global_unstructured`) or **per layer** (the same fraction in every layer, `l1_unstructured`). Then 3 fine-tuning epochs at lr 1e-4. The pruning hook recomputes `weight = weight_orig * mask` on every forward, so the mask stays fixed and pruned weights stay exactly zero. After fine-tuning the mask is made permanent with `prune.remove`. Sparsity 0 is the control: the same 3 extra epochs, no pruning.

| Target sparsity | Global, before FT | **Global, after FT** | Per layer, before FT | **Per layer, after FT** |
|---:|---:|---:|---:|---:|
| 0 | 93.32% | 93.42% | 93.32% | 93.51% |
| 0.25 | 93.33% | 93.46% | 93.01% | 93.37% |
| 0.50 | 93.35% | 93.40% | 87.26% | 93.31% |
| 0.75 | 92.97% | 93.44% | 67.60% | 92.07% |
| 0.90 | 91.04% | **93.14%** | 25.41% | 85.02% |
| 0.95 | 85.35% | **91.82%** | 22.05% | 75.26% |

**Structured.** In every conv layer the filters with the smallest L2 norm are removed. A **physically smaller network** is then built: removing filter k of a conv also removes input channel k of the next conv, and for the last conv it removes the 49 matching input columns of Linear(6272→150). Then 3 fine-tuning epochs.

| Filters removed | Widths (c1, c2, c3) | Params | FLOPs | Before FT | **After FT** | Latency b1 / b64 |
|---:|---|---:|---:|---:|---:|---:|
| 0% | 32, 64, 128 | 1,035,132 | 60.1 M | | 93.32% | 0.53 / 21.8 ms |
| 10% | 29, 58, 115 | 922,541 | 49.4 M | 91.09% | 93.32% | 0.43 / 20.2 ms |
| 25% | 24, 48, 96 | 759,484 | 34.3 M | 87.73% | **93.20%** | 0.38 / 16.7 ms |
| 50% | 16, 32, 64 | 495,356 | 15.6 M | 85.28% | 92.67% | 0.23 / 11.4 ms |

![sparsity curves](results/sparsity_curves.png)

(Structured points are plotted against the share of parameters removed: 11%, 27%, 52%.)

* **Global beats per-layer by a wide margin at high sparsity** (93.1% vs 85.0% at 90%). The global threshold decides where to cut. At 90% global sparsity it removed 92% of the big Linear layer but only 13% of the tiny first conv (320 weights) and 48% of the output layer. Per-layer pruning forces 90% out of the first conv too, and that layer has almost no redundancy: it is the only path from the pixels.
* **Up to 75% global sparsity costs nothing** after fine-tuning, and even before fine-tuning the drop is under 0.4 points. The model is heavily over-parameterised for Fashion-MNIST.
* **Fine-tuning recovers most of the damage**: +6.5 points at 95% global, +60 points at 90% per layer. It cannot fully repair per-layer 95% (75%).
* **Structured pruning is harder per removed parameter**: 52% fewer parameters cost 0.65 points, while 52% unstructured sparsity costs nothing. Whole filters are coarse units and also remove compute from the layers that matter most. But it is the only variant here that **actually removes FLOPs** (−74% at 50% of filters, because conv FLOPs scale with c_in × c_out).

## 3. Latency and storage: dense vs sparse

Masked models, without fine-tuning (size and speed do not depend on the weight values):

| Global sparsity | Dense `.pt` | Dense + gzip | CSR `.pt` (int64 indices) | Latency b64 |
|---:|---:|---:|---:|---:|
| 0 | 3.95 MB | 3.67 MB | 11.85 MB | 23.4 ms |
| 0.50 | 3.95 MB | 2.16 MB | 5.93 MB | 23.1 ms |
| 0.75 | 3.95 MB | 1.25 MB | 2.97 MB | 23.4 ms |
| 0.90 | 3.95 MB | 0.67 MB | 1.19 MB | 22.6 ms |
| 0.95 | 3.95 MB | 0.45 MB | 0.60 MB | 21.9 ms |

Per-layer pruning gives the same sizes (same number of zeros) and the same latency (22.1–22.4 ms at b64).

The big Linear layer alone (150×6272), dense matmul vs `torch.sparse` CSR matmul:

| Sparsity of fc1 | Dense b1 | CSR b1 | Dense b64 | CSR b64 |
|---:|---:|---:|---:|---:|
| 0 | 0.025 ms | 9.15 ms | 0.21 ms | 33.1 ms |
| 0.50 | 0.025 ms | 4.75 ms | 0.25 ms | 16.4 ms |
| 0.90 | 0.025 ms | 1.03 ms | 0.22 ms | 3.68 ms |
| 0.95 | 0.025 ms | 0.48 ms | 0.24 ms | 1.95 ms |
| 0.99 | 0.025 ms | 0.10 ms | 0.24 ms | 0.51 ms |

* **Storage.** Zeros stored densely still take 4 bytes each, so the dense file never shrinks. CSR stores a value (4 B) plus a column index (8 B, int64) for every non-zero, plus row pointers, so it only beats dense above about 67% sparsity (3.0 MB at 75%, 1.2 MB at 90%). General-purpose compression of the dense file does even better (0.67 MB at 90%), because long runs of zeros compress well. Real gains need a compact sparse format with int16 or relative indices, or pruning plus quantization.
* **Latency: no speed-up from unstructured sparsity on the CPU.** The masked models run the same dense kernels on the same tensor shapes, and multiplying by 0 costs as much as multiplying by anything else, so batch-64 latency stays at 22–23 ms from 0% to 95%. The batch-1 numbers jump between 0.3 and 0.7 ms with no trend; that is timing noise, not an effect of sparsity.
* **Why sparse kernels do not rescue it.** The CSR kernel is **370× slower** than dense at 0% sparsity and still **8–19× slower at 95%**. Even at 99% it does not catch up (0.10 vs 0.025 ms). The reasons:
  1. Dense GEMM is compute-optimised: contiguous memory, SIMD (NEON) on 4–8 floats at a time, register blocking and cache tiling, so it runs near peak FLOP/s.
  2. Sparse matmul does indirect loads (`x[col[j]]`): irregular, data-dependent addresses that defeat vectorisation and prefetching. Each useful multiply-add also needs an index load, and the index is bigger than the value.
  3. Its work is about nnz plus per-row overhead, and the overhead does not shrink with sparsity. Break-even needs very high sparsity (well above 99% here) and large matrices.
  4. Unstructured zeros are scattered, so no whole cache line, SIMD lane or tile can be skipped.
* **What does speed things up is structured pruning**: −25% filters gives 21.8 → 16.7 ms (−23%), −50% gives 11.4 ms (−48%), because it shrinks the dense tensors themselves. Hardware support such as 2:4 sparsity on NVIDIA Ampere is the exception that helps unstructured-like patterns, and only on that hardware.

## 4. Distillation

Teacher: the BigCNN baseline (93.32%). Student: `SmallCNN`, Conv(1→16) → Pool → Conv(16→32) → Pool → Linear(1568→64) → Linear(64→10), **105,866 params**, 2.23 MFLOPs. Both students: 10 epochs, Adam lr 1e-3, cosine, same seed and data order.

Loss with the teacher:

    loss = α · CE(student, y) + (1 − α) · T² · KL(softmax(teacher/T) ‖ softmax(student/T)),   T = 4, α = 0.5

The KL is computed with `F.kl_div(log_softmax(s/T), softmax(t/T))`, which is KL(teacher ‖ student), the standard Hinton form. The manual writes the arguments the other way round, but the teacher distribution is the target. The T² factor keeps the soft-target gradients at the same scale as the hard-label ones.

| Model | Params | Size | FLOPs | Latency b1 / b64 | Train time (MPS) | Test acc |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (baseline) | 1,035,132 | 3.95 MB | 60.1 M | 0.53 / 21.8 ms | 101 s (8 ep.) | 93.32% |
| Student without teacher | 105,866 | 0.41 MB | 2.2 M | 0.08 / 3.3 ms | 26 s | **91.00%** |
| Student with distillation | 105,866 | 0.41 MB | 2.2 M | 0.09 / 3.5 ms | 58 s | **90.91%** |

![distillation](results/distillation.png)

* **The student is 10× smaller, 27× cheaper in FLOPs and 6–7× faster at batch 1** than the teacher, and loses 2.3–2.4 points of accuracy.
* **In this setup distillation did not help.** The distilled student ends 0.09 points below the plain one (90.91 vs 91.00%). That is within seed noise: the validation curves cross several times, and the KD student was ahead at epochs 2–5. This is an honest negative result. Likely reasons:
  * Fashion-MNIST has clean labels and only 10 classes, so the "dark knowledge" in the teacher's soft labels (for example shirt vs T-shirt vs pullover similarity) adds little over the hard labels.
  * The teacher is only 2.3 points better than the student. Distillation pays off most when the gap is large or labelled data is scarce.
  * With α = 0.5 and T = 4, half of the gradient comes from soft targets that are close to uniform for easy images. In 10 epochs that slows fitting of the hard labels. A longer schedule or a lower T would be the next things to try.
* Distillation also **costs training compute**: every student step needs a teacher forward pass, so training took 2.3× longer (58 vs 26 s).

## 5. Summary by the Ch. 9 efficiency pillars

Energy is a proxy here; Lab 9 measures it with CodeCarbon. Inference column: CPU time for 10,000 images at batch 64 (= latency b64 × 10,000 / 64). At a roughly constant CPU power draw this is proportional to inference energy.

| Model | **Data** (labelled samples × epochs used) | **Model**: params / non-zero / file | **Compute**: FLOPs per image, latency b1 / b64 | **Energy** (proxy): training time, CPU time per 10k images | Test acc |
|---|---|---|---|---|---:|
| Baseline | 55k × 8 | 1.04 M / 1.04 M / 3.95 MB | 60.1 M, 0.53 / 21.8 ms | 101 s, 3.4 s | 93.32% |
| Global unstructured 90% | 55k × (8 + 3) | 1.04 M / **0.10 M** / 3.95 MB (0.67 MB gzip, 1.19 MB CSR) | 60.1 M (zeros still computed), 0.69 / 23.4 ms | +3 FT epochs, 3.7 s | 93.14% |
| Per-layer unstructured 90% | 55k × (8 + 3) | 1.04 M / 0.10 M / 3.95 MB | 60.1 M, same as baseline | +3 FT epochs, ≈3.5 s | 85.02% |
| Structured, −25% filters | 55k × (8 + 3) | 0.76 M / 0.76 M / 2.90 MB | 34.3 M, 0.38 / 16.7 ms | +3 FT epochs, 2.6 s | 93.20% |
| Structured, −50% filters | 55k × (8 + 3) | 0.50 M / 0.50 M / 1.89 MB | 15.6 M, 0.23 / 11.4 ms | +3 FT epochs, 1.8 s | 92.67% |
| Student, plain | 55k × 10 | 0.11 M / 0.11 M / 0.41 MB | 2.2 M, 0.08 / 3.3 ms | 26 s, 0.51 s | 91.00% |
| Student, distilled | 55k × 10 + teacher soft labels | 0.11 M / 0.11 M / 0.41 MB | 2.2 M, 0.09 / 3.5 ms | 58 s (incl. teacher passes), 0.55 s | 90.91% |

**Conclusion.**

* **Data.** No method needed more labelled data. Pruning reuses the training set for 3 short epochs. Distillation adds soft labels from the teacher (free once the teacher exists), but in this task they gave no gain.
* **Model.** Unstructured pruning removes 90% of the weights for −0.2 points, but that saving is real only in a sparse or compressed **storage** format. In memory and in the kernels the model stays 1.04 M dense. Structured pruning and the student shrink the model itself.
* **Compute.** Only the methods that change tensor shapes save compute on a CPU: −50% filters halves batch-64 latency, and the student is 6–7× faster than the teacher. Unstructured sparsity gives no speed-up on dense CPU kernels, and CSR kernels are slower still at any sparsity we would actually use.
* **Energy.** It follows compute at inference time: the student uses about 15% of the baseline's CPU time per image. Training-side, distillation doubles the student's training cost, and every pruning variant needs the full baseline training first.

The best trade-off depends on the target. For the **smallest and fastest** model, the **student** (0.41 MB, 0.08 ms) at −2.3 points. For **the baseline's accuracy at lower cost**, **structured pruning at 25%** (−0.1 points, −27% params, −43% FLOPs, −23% latency). Lab 8 uses these two for the pruned and distilled variants. Unstructured pruning is worth it only to shrink a download or a flash image, not to make inference faster.
