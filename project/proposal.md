# Individual project proposal

**Student:** Abil Sultan, ID 73971
**Title:** A small, fast income classifier for UCI Adult, deployable on a CPU-only edge box

## Problem

Predict whether a person's yearly income is above $50K from 14 census attributes (age, education, occupation, hours per week, …). It is a binary tabular classification task. The goal of the project is not the highest possible score but a model that is **accurate enough, small and fast**, and that runs on cheap CPU-only hardware behind a simple API. It is a teaching project: the data has known demographic bias (see the [Lab 4 data card](../lab04/data_card.md)) and the model must not be used for decisions about real people.

## Dataset

UCI Adult / Census Income (OpenML id 1590): 48,842 rows, 6 numeric and 8 categorical features, 23.9% positive class. The data pipeline from Lab 4 is reused as it is: schema and range validation, split before any cleaning (70/30, stratified, seed 42), train-only duplicate removal, median / most-frequent imputation, 1–99 percentile clipping, scaling and one-hot encoding fitted on train only, plus the two derived features `capital_net` and `hours_per_age`. This gives 107 input features. 10% of the training split is held out as validation for early stopping and threshold selection. The test split is used only once for the final numbers.

## Success metric

* **Primary:** F1 of the positive class (`>50K`) on the held-out test split. The classes are imbalanced, so accuracy alone is misleading (always predicting `<=50K` gives 76%).
* **Target:** F1 ≥ 0.67, at least as good as the Lab 4 LogisticRegression baseline (F1 0.670, accuracy 0.858), with accuracy reported next to it.
* **After optimization:** the compressed model may lose at most **0.01 F1** against the fp32 neural baseline.

## Deployment constraints

| Constraint | Limit | How it is measured |
|---|---|---|
| Latency | **≤ 50 ms** per request (p95), batch 1 | preprocessing + model, CPU, 1 thread, warm-up 10, 100 repetitions |
| Model size | **≤ 5 MB** on disk | size of the saved model file (the preprocessor is reported separately) |
| Hardware | CPU only, no GPU | Apple M1 for development, x86 Linux in CI |
| Interface | REST `/predict` with a JSON record of the 14 raw features | FastAPI, same pattern as Lab 10 |

Both limits are loose for a tabular MLP, so the real goal is to see how far below them the model can go and what each optimization costs in F1.

## Model and planned optimization

1. **Baseline:** MLP 107 → 64 → 32 → 1 (about 9k parameters), Adam, binary cross-entropy, early stopping on validation loss. Decision threshold chosen on validation to maximise F1.
2. **Planned optimization: post-training int8 quantization** (dynamic quantization of the Linear layers, and static quantization calibrated on a few hundred training rows), compared with **magnitude pruning** of the first layer (50–90% sparsity, short fine-tuning). For each variant I will report F1, accuracy, size and p50/p95 latency, and check the 50 ms / 5 MB limits.
3. **Deployment:** export the chosen variant (ONNX or TorchScript), serve it with FastAPI together with the fitted Lab 4 preprocessor, add input validation and request logging.

## Milestones

| Lab | Milestone |
|---|---|
| 6 | this proposal |
| 8 | data pipeline (Lab 4), trained baseline model, `metrics.json` |
| 10 | deployed prototype (REST service) |
| later | quantization / pruning study, final report |

## Risks

* At about 9k parameters the model is already far below the size limit, so compression may bring no real benefit. That is a valid result and will be reported as such.
* On a model this small, int8 kernels can be slower than fp32 because the quantize/dequantize overhead dominates.
* Preprocessing (pandas + scikit-learn) may take more time than the model itself, so latency is measured end to end.
