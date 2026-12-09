# Lab 10: Deployment and MLOps

```
lab10/
├── app/main.py            FastAPI service: /health, /predict, /drift
├── app/preprocess.py      input schema, validation, normalisation, hashing
├── app/monitoring.py      request log, KS / PSI drift check, retraining policy
├── model/                 model.onnx + metadata.json (final artifact, threshold)
├── reference/             drift reference statistics from the training set
├── tests/                 pytest: unit, API (TestClient), regression; tests/data = fixed 1000 images
├── locustfile.py          load test user
├── src/build_artifacts.py step 1: freeze artifact, test set, drift reference
├── src/load_test.py       step 4: uvicorn + Locust at 1/10/50/100 users
├── src/drift_demo.py      step 6: drift simulation through the real service
├── logs/                  requests.jsonl and alerts.jsonl from the drift demo
└── results/               load-test table and plot, drift demo report
.github/workflows/ci.yml   CI: install + pytest on every push
```

```bash
uvicorn app.main:app --app-dir lab10 --port 8000            # run the service
pytest lab10/tests -v                                       # what CI runs
python lab10/src/load_test.py                               # step 4
python lab10/src/drift_demo.py                              # step 6
```

The service needs only `numpy`, `scipy`, `onnxruntime` and `fastapi` ([`requirements.txt`](requirements.txt)), not PyTorch. That keeps the CI install small and fast.

## 1. Final model and schemas

**Artifact:** the distilled student from Lab 7, exported to ONNX in Lab 8 (`lab08/results/onnx/student_kd.onnx`, copied to [`model/model.onnx`](model/model.onnx)). 105,866 params, 0.41 MB, fp32, 90.91% test accuracy, outputs identical to PyTorch within 2.2e-5 (Lab 8). It is the fastest variant in Lab 8 (0.04 ms in ONNX Runtime), and the accuracy loss against the 1M baseline (−2.4 points) is acceptable for a demo service. [`model/metadata.json`](model/metadata.json) stores its SHA256, version, source, the Lab 8 accuracy and the derived regression threshold.

| | Schema |
|---|---|
| **Input** | `{"image": [[float × 28] × 28]}`: one 28×28 grayscale image, float32, pixel values in **[0, 1]** (uint8 / 255, as produced by `ToTensor()`) |
| Normalisation | done **by the service**: (x − 0.2860) / 0.3530, the training statistics. Clients never see the normalised scale. |
| **Output** | `probabilities`: **10 floats** (softmax, sum to 1, class order T-shirt/top … Ankle boot), plus `predicted_class`, `label`, `confidence`, `latency_ms`, `model_version` |

## 2. REST service (FastAPI)

* **The model is loaded once at startup** in the `lifespan` handler (ONNX Runtime session, metadata, drift reference), and kept in `app.state`. A test checks that the load count stays 1 after many requests.
* **`POST /predict`**: validate → normalise → ONNX Runtime → softmax → log → respond.
* **`GET /health`**: status, whether the model is loaded, model version, uptime.
* **`GET /drift`**: runs the drift check on the last 200 logged requests (step 6).
* **Validation with clear 400 errors.** Wrong shape (`image must have shape (28, 28), got (20, 28)`), values outside [0, 1] (`pixel values must be in [0, 1] (got min 0.000, max 255.000); send uint8 pixels divided by 255`), NaN/inf, ragged rows, missing field, non-numeric values and invalid JSON all return **400** with an `error`/`detail` message. FastAPI's default for schema errors is 422; a custom `RequestValidationError` handler turns these into 400 with a readable list of problems and the expected format.
* ONNX Runtime runs with 1 intra-op thread (`ORT_THREADS`). Concurrency comes from FastAPI's thread pool serving several requests at once; Lab 9 showed that more threads do not help single images.

## 3. Tests (pytest)

31 tests in [`tests/`](tests), 1 s locally:

| File | What it covers |
|---|---|
| [`test_preprocess.py`](tests/test_preprocess.py) (18 tests, **unit**) | valid image passes; wrong shapes (5 cases), out-of-range (3), NaN and ragged input rejected; normalisation matches training; softmax is a distribution; hash deterministic and sensitive; drift statistics: PSI ≈ 0 for the same distribution and > 0.2 for a shift; drift check alerts only on a shift; retraining policy |
| [`test_api.py`](tests/test_api.py) (10 tests, **API**, `TestClient`) | `/health`; valid `/predict` (10 probabilities summing to 1, argmax = predicted class, correct class); model loaded once; 400 for wrong shape, out-of-range, missing field, non-numeric, invalid JSON; every valid request logged with all fields, rejected ones not; `/drift` |
| [`test_regression.py`](tests/test_regression.py) (3 tests, **regression**) | accuracy on the **fixed 1000 test images** (first 1000 of the official test set, committed as `tests/data/fashion_test_1000.npz`) must be ≥ **threshold = Lab 8 accuracy − 0.02 = 0.9091 − 0.02 = 0.8891**; the threshold in the metadata really is Lab 8 − 0.02; the HTTP path and the batch path agree |

The model scores **0.9170 on the fixed 1000** (slightly above its 0.9091 on the full test set), so it passes with 2.8 points of margin. A retrained or re-exported model that loses more than 2 points fails CI before it can be deployed.

## 4. Load test (Locust)

[`src/load_test.py`](src/load_test.py) starts `uvicorn` (1 worker, 1 ORT thread) and runs Locust headless for 30 s at each concurrency. Users are closed-loop with no think time: each user sends the next request as soon as the previous one returns (real test images, pre-serialised JSON). 0 failures in 205,573 requests.

| Concurrent users | Requests | Throughput | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 34,093 | 1,175 req/s | 1 ms | 1 ms | 1 ms |
| 10 | 60,336 | **2,080 req/s** | 5 ms | 6 ms | 8 ms |
| 50 | 56,438 | 1,945 req/s | 25 ms | 31 ms | 42 ms |
| 100 | 54,706 | 1,884 req/s | 52 ms | 65 ms | 75 ms |

(Locust rounds percentiles to whole milliseconds; the mean at 1 user is 0.83 ms.)

![load test](results/load_test.png)

**Comparison with offline numbers (Lab 9, same model, same machine):**

| Measurement | p50 | p95 | p99 |
|---|---:|---:|---:|
| Offline ORT, 1 thread (this lab, Lab 9 protocol) | 0.056 ms | 0.059 ms | 0.063 ms |
| Offline ORT, 4 threads (Lab 9) | 0.058 ms | 0.094 ms | 0.126 ms |
| Offline PyTorch eager, 4 threads (Lab 9) | 0.083 ms | 0.134 ms | 0.212 ms |
| Inside the service (validate + infer + log), from `latency_ms` of 210,899 requests | 0.17 ms | 0.52 ms | 1.03 ms |
| **Online, 1 user** (HTTP round trip) | ~0.8 ms | 1 ms | 1 ms |
| **Online, 100 users** | 52 ms | 65 ms | 75 ms |

* **Offline model time is a small part of online latency.** At 1 user the model takes 0.06 ms of a 0.83 ms round trip, **about 7%**. The rest is HTTP, JSON parsing of 784 floats, pydantic validation, logging and the client. The 0.17 ms "inside the service" includes validation, hashing and the log write. Optimising the model further would barely change what a client sees.
* **The service saturates at about 2,000 req/s, already at 10 users.** One uvicorn worker is one Python process, and JSON decoding and validation hold the GIL, so beyond about 2 requests in flight the extra users only wait in the queue. From 10 to 100 users throughput is flat (2,080 → 1,884 req/s) and **latency grows linearly** with the number of users, exactly as Little's law predicts: W = N / λ = 100 / 1,884 req/s = 53 ms (measured p50 52 ms); 50 / 1,945 = 25.7 ms (measured 25 ms).
* The p99/p50 ratio stays at 1.4–1.6 under load, so queueing is fair and there are no stalls, but the absolute latency is set by the queue, not by the model. **The Lab 9 offline p99 of 0.13 ms says nothing about the 75 ms p99 at 100 users.**
* Ways to scale: more uvicorn workers (one per core), micro-batching requests in the server (Lab 9: batch 8 gives 3.6× throughput), a binary input format instead of JSON lists of floats, and rate limits or autoscaling at the front. Caveat: Locust ran on the same 8-core laptop as the server, so the client took part of the CPU. A real test would use separate machines.

## 5. CI (GitHub Actions)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml): on every push and pull request, checkout → Python 3.11 (pip cache) → `pip install -r lab10/requirements.txt` → `pytest lab10/tests -v`.

Runs (all on [Actions](https://github.com/absula/ml-systems-labs/actions)):

| Run | Commit | Result | What happened |
|---|---|---|---|
| [#48399647800](https://github.com/absula/ml-systems-labs/actions/runs/48399647800) | `d48a1cd` first Lab 10 commit | ❌ failed (25 passed, 6 errors) | **Not planned, a real bug CI caught:** `tests/data/fashion_test_1000.npz` was never committed, because the repo-wide `data/` rule in `.gitignore` also matched `lab10/tests/data/`. Locally the file existed, so all tests passed. A classic "works on my machine". |
| [#48399841698](https://github.com/absula/ml-systems-labs/actions/runs/48399841698) | `577b3fa` adds the file (`!lab10/tests/data/` in `.gitignore`) | ✅ **passed**, 31/31 | the passing run |
| [#48400013455](https://github.com/absula/ml-systems-labs/actions/runs/48400013455) | `86c2878` **deliberately broken**: normalisation mean in the service changed from 0.2860 to 0.5 | ❌ **failed**, 1 failed / 30 passed | `test_accuracy_on_fixed_1000`: `assert 0.848 >= 0.8891`. A training–serving skew of this kind returns 200 OK and still looks plausible (85% accuracy), so only the regression test notices it. The unit test for normalisation did *not* fail, because it reads the same wrong constant, which shows why an end-to-end accuracy check is needed. |
| next run | the commit with this report, which restores 0.2860 | ✅ passed | back to green |

## 6. Monitoring

**Request log.** Every successful `/predict` appends one JSON line to `logs/requests.jsonl`:

```json
{"time": "2026-12-09T20:29:11.431+00:00", "input_hash": "4abfb3bd…", "prediction": 0, "label": "T-shirt/top",
 "confidence": 0.9972, "latency_ms": 0.22, "features": {"mean": 0.198, "std": 0.197, "ink": 0.037}}
```

The input is stored as a SHA256 hash (traceability and duplicate detection without storing user images) plus three cheap summary statistics used for drift: mean pixel value, pixel standard deviation and "ink" (fraction of pixels > 0.5). Writes are serialised with a lock.

**Drift detection.** The reference is the same three statistics on 10,000 random training images ([`reference/train_reference.npz`](reference)). `/drift` compares the last 200 requests with the reference, for each statistic:

* two-sample **Kolmogorov–Smirnov** test (`scipy.stats.ks_2samp`), **alert if p < 0.01**
* **PSI** over 10 quantile bins of the reference, **alert if PSI > 0.2**

An alert is appended to `logs/alerts.jsonl`.

**Simulation** ([`src/drift_demo.py`](src/drift_demo.py), through the real `/predict` endpoint): 200 normal test images, then 200 images with a brightness/contrast shift x → clip(0.6·x + 0.35, 0, 1) (a washed-out, over-exposed camera):

| Phase | Accuracy | Statistic | KS p | PSI | Ref mean → recent mean | Drift |
|---|---:|---|---:|---:|---|:---:|
| A: normal | 86.5% | mean | 0.84 | 0.026 | 0.287 → 0.283 | no |
| | | std | 0.91 | 0.037 | 0.321 → 0.319 | no |
| | | ink | 0.72 | 0.020 | 0.317 → 0.309 | no |
| **B: shifted** | **47.0%** | mean | **8e-127** | **6.30** | 0.287 → 0.526 | **yes** |
| | | std | **4e-106** | **5.87** | 0.321 → 0.195 | **yes** |
| | | ink | **7e-10** | **0.92** | 0.317 → 0.416 | **yes** |

Evidence: [`logs/requests.jsonl`](logs/requests.jsonl) (400 requests; the second 200 have visibly higher `features.mean`) and [`logs/alerts.jsonl`](logs/alerts.jsonl) (one `input_drift` alert with the full report). Full output: [`results/drift_demo.json`](results/drift_demo.json). No false alarm on normal traffic, a clear alert on shifted traffic. The shift halves the accuracy (86.5% → 47.0%) and the model's confidence stays high, so without drift monitoring the failure would be silent: the service returns 200 OK with wrong answers.

**Retraining trigger policy** (implemented in `monitoring.retraining_decision`, unit-tested):

1. **Retrain if a drift alert fires on 3 consecutive calendar days.** The drift check runs at least daily on the last window of traffic. One day can be a fluke: a holiday, one unusual client, a broken camera. Three days in a row means the input distribution has really moved.
2. **Retrain immediately if accuracy on freshly labelled data drops by more than 5 percentage points** below the accuracy at deployment (90.9%, i.e. below 85.9%). This needs a labelled sample of recent traffic (e.g. a small weekly human-labelled audit), because drift on the inputs alone cannot show concept drift (same images, different correct labels).
3. Retraining goes through the same gates as any change: the new model must pass this CI, including the regression threshold, and is rolled out only if it beats the current one on the recent labelled data. On the demo data the policy returns `retrain: true` for both reasons (3-day drift run, accuracy −39.5 points).

**Two sources of hidden technical debt in this system:**

1. **Preprocessing duplicated between training and serving (training–serving skew).** The normalisation constants and the "[0, 1] pixels" contract exist twice: in the training code (`lab07/src/models.py`, `MEAN, STD`) and in the service (`lab10/app/preprocess.py`). Nothing ties them together. If the training normalisation changes, the service keeps running with the old one, returns 200 OK and is silently wrong. Lab 8 measured how bad that is: one normalisation mismatch took accuracy from 93% to 67%. Fix: put the normalisation inside the exported ONNX graph, or ship it in `metadata.json` and have the service read it, plus a test that compares the service output with the training pipeline on the same images.
2. **Frozen, hand-copied artifacts and data dependencies (pipeline jungle).** The deployed model is a file copied by `build_artifacts.py` from a Lab 8 output, which depends on Lab 7 training, with no automated lineage, no model registry, and only a SHA256 to tie them together. The regression set (the same 1000 images forever) and the drift reference (one 10k sample) are frozen too. Over time models get tuned to pass exactly those 1000 images, and the reference stops describing "normal" traffic. The monitoring also sees only three summary statistics and no labels, so drift that keeps mean, std and ink unchanged (e.g. a new clothing style) goes unnoticed. Fix: an automated pipeline (train → export → evaluate → register → deploy) with versioned data and models, a rotating labelled audit set, and a periodically refreshed reference.

## 7. Commit and project milestone

Docker was optional and is not included: the service is a single `uvicorn` command with a 7-package requirements file.

**Individual project milestone, deployed prototype:** [`../project/app.py`](../project/app.py) serves the project's income classifier (Lab 4 preprocessor + baseline MLP from Lab 8) with FastAPI: the model is loaded once, `/predict` takes the 14 raw census fields, every field is checked against the Lab 4 schema with 400 errors, and the response has the probability and the decision at the validation-chosen threshold. 7 tests in [`../project/tests/test_app.py`](../project/tests/test_app.py) (health, prediction, a high-income profile scores higher, invalid and missing fields → 400) pass locally. See [`../project/README.md`](../project/README.md).
