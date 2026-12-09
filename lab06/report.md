# Lab 6: Training pipelines and project proposal

Code: [`src/train.py`](src/train.py) (the training script) and [`src/experiments.py`](src/experiments.py) (all studies). Configuration: [`config.yaml`](config.yaml). From the repo root:

```bash
python lab06/src/train.py                       # one run from config.yaml
python lab06/src/train.py --set optim.name=sgd --set optim.lr=0.05
python lab06/src/experiments.py                 # every study below, about 35 min on an M1
mlflow ui --backend-store-uri lab06/mlruns      # browse the runs
```

`experiments.py` writes `results/results.json`, `results/log.txt`, the plots, one JSON per run in `results/runs/` and an export of all MLflow runs in [`results/mlflow_runs.csv`](results/mlflow_runs.csv). `mlruns/` and `checkpoints/` are git-ignored.

Setup: Python 3.11, PyTorch 2.3.1, MLflow 2.14.1, Apple M1 (4 performance + 4 efficiency cores), training on the **CPU with 4 threads**. I used the CPU on purpose: on MPS the kernels run asynchronously, so the profiler would charge GPU time to whatever call happens to synchronise. Data: Fashion-MNIST, 55,000 / 5,000 train / validation split (seed 0), official 10k test set. Timings vary by a few percent from run to run.

## 1. YAML-driven pipeline

The model is the Lab 3 CNN (the best model there: 89.19% test accuracy, 20,490 parameters). Everything that changes a run lives in one YAML file:

| Section | Keys |
|---|---|
| `seed` | Python, NumPy and torch seeds, the validation split and the shuffle generator |
| `data` | root, val_size, batch_size, num_workers, normalisation |
| `model` | name |
| `optim` | adam / sgd, lr, momentum, weight_decay |
| `scheduler` | none / step / cosine / plateau and their parameters |
| `train` | epochs, grad_accum_steps, device, threads, stop_after_epoch, resume |
| `checkpoint`, `mlflow` | where checkpoints and runs go |

`--set key=value` overrides one value (parsed as YAML, with a check that the key exists), so every study is "config.yaml plus a few overrides", and the full resolved config is stored with the run. Each run:

* **Seeds** everything and uses its own `torch.Generator` for the shuffle order.
* **Checkpoints** after every epoch: model, optimizer, scheduler, epoch, history, the shuffle generator state and the torch / NumPy / Python RNG states. The file is written to a temporary name and then renamed (`os.replace`), so a crash while saving never leaves a broken `last.pt`.
* **Logs to MLflow**: all config values as params; train loss/acc, val loss/acc, lr, epoch time and throughput per epoch as metrics; test accuracy, peak memory and mean throughput at the end; the config, the history and the checkpoint as artifacts.

Each study run is a separate `train.py` process, so peak memory is measured per run and runs cannot affect each other. 22 MLflow runs in total.

## 2. Profile of one epoch (`torch.profiler`)

Each phase of the training step is wrapped in `record_function`. The table shows the CPU time inside each range, summed over one epoch (430 batches of 128, `num_workers=0`):

| Phase | Time | Share |
|---|---:|---:|
| Data loading (`next(iter(loader))`: PIL → tensor → normalise, collate) | 3.82 s | **31.2%** |
| Forward | 2.24 s | 18.3% |
| Backward | 5.95 s | **48.6%** |
| Optimizer step (Adam) | 0.23 s | 1.9% |
| Sum | 12.25 s | 100% |

The full operator table is in [`results/profile_table.txt`](results/profile_table.txt). Observations:

* **Backward is the largest phase**, and almost all of it (5.2 s) is `convolution_backward`. The backward pass computes two gradients per conv layer (weights and inputs), so it costs about 2.7× the forward here.
* **Data loading takes almost a third of the epoch** with `num_workers=0`. The DataLoader converts every 28×28 image separately (PIL → `ToTensor` → `Normalize`). The table shows about 400k tiny `aten::to` / `_to_copy` calls: per-sample Python and dispatch overhead, not real work.
* The optimizer step is negligible because the model has only 20k parameters.
* The same epoch without the profiler takes 14.4 s (workers study, `num_workers=0`), so the four phases cover the whole loop. The profiler then needed about 4 minutes to post-process roughly a million events. That time is not part of the epoch, and the first version of the script counted it by mistake; the field was removed.

## 3. `num_workers`

Each setting was trained for 2 epochs. Epoch 2 is reported, because with `persistent_workers=True` the workers are already running by then. "Loader alone" iterates the DataLoader without a model.

| num_workers | Training throughput (samples/s) | Loader alone (samples/s) | Loader start-up, epoch 1 |
|---:|---:|---:|---:|
| 0 | 3,821 | 21,475 | 2.7 s (no workers) |
| 1 | 5,474 | 19,356 | 6.2 s |
| **2** | **5,633** | 40,458 | 6.2 s |
| 4 | 5,336 | 66,046 | 11.9 s |
| 8 | 5,157 | 57,041 | 18.6 s |

![num_workers](results/num_workers.png)

* **With 0 workers the bottleneck is data loading**: the main thread prepares the batch and then computes, one after the other. One worker overlaps the two and gives +43%.
* **From 1 worker on, the bottleneck is compute.** The loader alone delivers 19k–66k samples/s, but the training step only consumes about 5.5k/s, so faster loading cannot help (step 2 shows backward convolution as the main cost).
* **More than 2 workers makes training slower.** The M1 has 8 cores and 4 of them are already used by the compute threads. Extra workers compete with them for cores and memory bandwidth, and on the 4 efficiency cores they are slow anyway. The loader alone also drops at 8 workers (57k vs 66k). On macOS the workers are started with `spawn`, so each one re-imports torch and copies the dataset: start-up grows from 6 s to 19 s. That is 1–2 extra epochs of loading for a short run, which is why `persistent_workers` matters.
* **Best setting here: 2 workers.**
* **Reproducibility catch:** the run with `num_workers=0` and the runs with workers give the same epoch 1 but a different epoch 2 (train loss 0.3438 vs 0.3418). With workers, the DataLoader draws a base seed for them from the same generator that shuffles the data, so the shuffle order of later epochs changes. `num_workers` is therefore part of the experiment definition, not just a speed knob, and it is stored in the logged config.

## 4. Batch size (5 epochs, Adam lr 1e-3, cosine)

| Batch | Throughput (samples/s) | Peak RSS (MB) | Test accuracy |
|---:|---:|---:|---:|
| 32 | 3,631 | 595 | **90.86%** |
| 64 | 4,474 | 532 | 90.32% |
| 128 | 4,271 | 566 | 89.61% |
| 256 | 4,566 | 519 | 88.56% |
| 512 | **4,784** | 636 | 87.28% |

![batch size](results/batch_size.png)

* **Throughput** rises by only 32% from 32 to 512. On the CPU the convolutions already use all 4 threads at batch 32, so larger batches only spread the per-batch Python and dispatch overhead over more samples.
* **Peak memory** is process RSS (`ru_maxrss`). About 443 MB of it is already there before training (Python, torch, the dataset). The activations for a batch are small: about 170 KB per image in the forward pass, roughly 90 MB at batch 512 plus their gradients. That shows up only at 512 (+190 MB over the start). Between 32 and 256 the differences (519–595 MB) are allocator noise, not a trend. On a GPU with a larger model, memory would be the hard limit on batch size.
* **Accuracy falls with batch size** at a fixed learning rate and a fixed 5-epoch budget: batch 512 makes 108 updates per epoch, batch 32 makes 1,719. Large batches would need a larger learning rate (linear scaling rule with warm-up) or more epochs. Here the faster batch does not mean faster training to a target accuracy.

## 5. Learning-rate schedules and optimizers (10 epochs each)

SGD with momentum 0.9 at lr 0.05, Adam at lr 1e-3. StepLR: ×0.3 every 4 epochs. Cosine: T_max = 10 epochs. ReduceLROnPlateau: ×0.3 after 1 epoch without validation-loss improvement.

| Optimizer | Scheduler | Best val acc | Test acc |
|---|---|---:|---:|
| SGD+momentum | StepLR | **92.18%** | 91.07% |
| SGD+momentum | **Cosine** | 91.86% | **91.31%** |
| SGD+momentum | Plateau | 91.48% | 91.01% |
| Adam | StepLR | 91.18% | 90.52% |
| Adam | Cosine | 91.18% | 90.78% |
| Adam | Plateau | 91.50% | 90.54% |

![schedulers](results/schedulers.png)

* **SGD with momentum beats Adam under the same 10-epoch budget**, by about 0.5 points of test accuracy for every schedule. SGD at lr 0.05 is ahead from the first epoch (87.9% vs 86.8% validation accuracy) and stays ahead. This matches the common observation that well-tuned SGD generalises a bit better on convolutional nets.
* **Cosine gives the best test accuracy for both optimizers** and the smoothest curve. It needs no extra hyperparameters and ends with a learning rate close to 0. StepLR shows its typical jumps after each decay. Plateau reacts to noise in the validation loss: for SGD it cut the rate at epoch 5 after one bad epoch.
* The differences between schedules (0.2–0.3 points) are about the size of seed-to-seed variation. I ran one seed per setting, so only the optimizer gap (consistent across all three schedules) is a clear result.
* **The best setting, SGD + cosine, reaches 91.31% test accuracy**, 2.1 points more than the same CNN in Lab 3 (5 epochs, Adam, constant lr).

## 6. Gradient accumulation

Batch 64 with 4 accumulation steps: the loss is divided by 4, gradients are summed over 4 mini-batches, and `optimizer.step()` runs every 4th batch. This is compared with a real batch of 256 under the same config (5 epochs, Adam, cosine).

| Run | Train loss per epoch | Test acc | Throughput |
|---|---|---:|---:|
| batch 256 | 0.6194, 0.3765, 0.3339, 0.3085, 0.2952 | 88.56% | 4,434/s |
| batch 64 × accum 4 | 0.6194, 0.3765, 0.3340, 0.3085, 0.2952 | 88.58% | 4,073/s |
| batch 64 (no accumulation, reference) | 0.4718, 0.3186, 0.2778, 0.2496, 0.2328 | 90.32% | 4,288/s |

* The accumulated run follows the batch-256 run to **3–4 decimals** (left plot: the two curves cover each other). That is expected: the CNN has no BatchNorm, so the mean of 4 gradients over 64 samples is exactly the gradient over 256 samples, and the same samples are seen in the same order. The tiny differences come from float summation order.
* It is 8% slower, because it runs four small kernels instead of one big one. The gain is memory: activations are only ever held for 64 samples. With BatchNorm the equivalence would break, since the statistics would come from 64 samples, not 256.
* The plain batch-64 run is better than both, for the same reason as in step 4: 4× more optimizer updates.

## 7. Interrupt and resume

Run 1 is started for 6 epochs with `train.stop_after_epoch=3` and stops after saving the epoch-3 checkpoint. Run 2 is the same command with `train.resume=lab06/checkpoints/interrupted/last.pt`. Both are compared with an uninterrupted 6-epoch run.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | Test acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uninterrupted, val loss | 0.37116 | 0.34212 | 0.32254 | 0.29218 | 0.27146 | 0.27230 | 89.78% |
| Stopped + resumed, val loss | 0.37116 | 0.34212 | 0.32254 | 0.29218 | 0.27146 | 0.27230 | 89.78% |

![accumulation and resume](results/accum_resume.png)

The resumed curve continues the interrupted one **without any jump and is identical to the uninterrupted run** to all printed decimals. This needs more than the model weights:

* the **optimizer state** (Adam moments), otherwise the first steps after resuming are too large;
* the **scheduler state**, otherwise the learning rate restarts from 1e-3;
* the **shuffle generator and the RNG states**, otherwise epochs 4–6 see the data in a different order. The curve would still be smooth but not identical.

## 8. Individual project proposal

The one-page proposal is in [`../project/proposal.md`](../project/proposal.md): income classification on UCI Adult (reusing the Lab 4 pipeline), F1 of the positive class as the success metric, deployment limits latency ≤ 50 ms and size ≤ 5 MB, planned optimization int8 quantization compared with magnitude pruning.
