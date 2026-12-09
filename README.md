# ML Systems Labs — Abil Sultan

Labs for *Introduction to Machine Learning Systems* (V. J. Reddi).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: `pyarrow` is pinned to 15.0.2 instead of 16.1.0 because `mlflow==2.14.1` requires `pyarrow<16`.

## Labs

- [lab01](lab01/report.md) — environment and first system measurements
- [lab02](lab02/report.md) — a two-hidden-layer neural network from scratch in NumPy (forward, backprop, gradient check, training, timing)
- [lab03](lab03/report.md) — MLP vs CNN vs attention on Fashion-MNIST: parameters, hand vs thop FLOPs, latency, accuracy trade-offs
- [lab04](lab04/report.md) — leakage-free data pipeline for UCI Adult: validation report, train-only cleaning, derived features, label audit, SHA256 hashing, [data card](lab04/data_card.md)
- [lab05](lab05/report.md) — scalar autograd engine, gradient checks, eager vs compiled PyTorch
- [lab06](lab06/report.md) — YAML-driven training pipeline with MLflow and checkpoints, torch.profiler, num_workers / batch size / scheduler / optimizer studies, gradient accumulation, resume
- [lab07](lab07/report.md) — global, per-layer and structured magnitude pruning, sparse storage vs real latency, knowledge distillation
- [lab08](lab08/report.md) — manual int8/4/2-bit quantization, dynamic and static PTQ, ONNX export, deployment variants
- [lab09](lab09/report.md) — benchmark [protocol](lab09/protocol.md), latency percentiles, throughput and thread scaling, roofline, CodeCarbon, PyTorch vs ONNX Runtime
- [lab10](lab10/report.md) — FastAPI service, pytest + GitHub Actions CI, Locust load test, request logging, drift detection, retraining policy
- [project](project/README.md) — individual project: income classifier for UCI Adult ([proposal](project/proposal.md))
