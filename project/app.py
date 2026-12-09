"""
Individual project prototype: income classifier as a REST service (Lab 10 milestone).

    uvicorn app:app --app-dir project --port 8001          (from the repo root)

POST /predict  {"record": {"age": 39, "workclass": "State-gov", ...}}   (the 14 raw UCI features)
GET  /health

The Lab 4 preprocessor (fitted on train only) and the baseline MLP are loaded once at startup.
Input is checked against the Lab 4 schema (types, ranges, category dictionary) -> 400 on error.
"""
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))
from data import FEATURES, load_preprocessor, lab4  # noqa: E402
from train_baseline import IncomeMLP  # noqa: E402

MODEL_PATH = PROJECT / "models" / "baseline_mlp.pt"


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(1)
    ckpt = torch.load(MODEL_PATH, weights_only=False)
    model = IncomeMLP(ckpt["n_in"])
    model.load_state_dict(ckpt["state_dict"])
    app.state.model = model.eval()
    app.state.threshold = ckpt["threshold"]
    app.state.pre = load_preprocessor()
    yield


app = FastAPI(title="Adult income classifier (project prototype)", lifespan=lifespan)


class Record(BaseModel):
    record: Dict[str, Any]


def validate(rec):
    missing = [f for f in FEATURES if f not in rec]
    extra = [k for k in rec if k not in FEATURES]
    if missing or extra:
        raise ValueError(f"missing fields {missing}, unknown fields {extra}")
    for col in lab4.NUM_COLS:
        v = rec[col]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
            raise ValueError(f"{col} must be a number")
        lo, hi = lab4.RANGES.get(col, (0, np.inf))
        if col == "education-num":
            lo, hi = 1, 16
        if not lo <= v <= hi:
            raise ValueError(f"{col}={v} outside [{lo}, {hi}]")
    for col in lab4.CAT_COLS:
        if rec[col] not in lab4.CATEGORIES[col]:
            raise ValueError(f"{col}={rec[col]!r} is not a known category")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model"), "threshold": app.state.threshold}


@app.post("/predict")
def predict(req: Record):
    t0 = time.perf_counter()
    try:
        validate(req.record)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    row = pd.DataFrame([req.record], columns=FEATURES)
    x = torch.from_numpy(app.state.pre.transform(row).astype(np.float32))
    with torch.inference_mode():
        p = float(torch.sigmoid(app.state.model(x))[0])
    return {"probability_over_50k": p, "prediction": ">50K" if p >= app.state.threshold else "<=50K",
            "threshold": app.state.threshold, "latency_ms": (time.perf_counter() - t0) * 1e3}


if __name__ == "__main__":
    print(json.dumps({"fields": FEATURES}))
