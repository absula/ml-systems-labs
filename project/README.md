# Individual project: income classifier for UCI Adult

Abil Sultan, ID 73971. Proposal: [proposal.md](proposal.md).

| Milestone | Status | Files |
|---|---|---|
| Lab 6: proposal | done | [proposal.md](proposal.md) |
| Lab 8: data pipeline, trained baseline, `metrics.json` | done | [src/data.py](src/data.py), [src/train_baseline.py](src/train_baseline.py), [models/baseline_mlp.pt](models/baseline_mlp.pt), [metrics.json](metrics.json) |
| Lab 10: deployed prototype | done | [app.py](app.py), [tests/test_app.py](tests/test_app.py) |
| Optimization study (quantization vs pruning) | planned | |

## Data pipeline (Lab 4, reused)

`src/data.py` does not copy the Lab 4 code, it imports it: `lab4.ingest()` (OpenML download + schema mapping), `lab4.split()` (stratified 70/30, seed 42, train-only deduplication) and the preprocessor fitted on train in Lab 4 (`lab04/results/preprocessor.joblib`). A further 10% of the training split is held out (stratified) for early stopping and threshold selection.

## Baseline

```bash
python project/src/train_baseline.py    # about 30 s; downloads the data on the first run
```

MLP 107 → 64 → 32 → 1, Adam lr 1e-3, batch 256, BCE, early stopping on validation loss (patience 5). The decision threshold that maximises F1 on **validation** is 0.31, lower than 0.5 because the positive class is the minority.

Test split (14,653 rows, used once), from [metrics.json](metrics.json):

| Model | F1 (>50K) | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Lab 4 LogisticRegression (threshold 0.5) | 0.670 | 0.858 | | | |
| **MLP baseline (threshold 0.31)** | **0.700** | 0.836 | 0.624 | 0.797 | 0.916 |

The MLP beats the success target (F1 ≥ 0.67) by 3 points. Accuracy is lower than the logistic regression because the threshold trades precision for recall, which is the right trade for F1. With threshold 0.5 the accuracy would be higher and the F1 lower.

| Constraint | Limit | Baseline |
|---|---|---|
| Size | ≤ 5 MB | 9,025 params, **38 KB** file |
| Latency, model only (CPU, 1 thread) | ≤ 50 ms | p50 0.016 ms, p95 0.017 ms |
| Latency, preprocessing + model | ≤ 50 ms | p50 1.5 ms, p95 3.5 ms |

The baseline is already about 130× below the size limit and 15× below the latency limit, and almost all the latency is pandas/scikit-learn preprocessing (about 99%). The optimization study therefore has to show its value in a different way, for example by fitting a much smaller budget or by speeding up the preprocessing, not just by shrinking the MLP.

## Prototype service

```bash
uvicorn app:app --app-dir project --port 8001
curl -X POST localhost:8001/predict -H 'content-type: application/json' -d '{"record": {"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education-num": 13, "marital-status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}}'
pytest project/tests
```

The preprocessor and the model are loaded once at startup. Every record is checked against the Lab 4 schema (all 14 fields present, numeric types and ranges, known category values), and anything else gets a 400 with the reason.
