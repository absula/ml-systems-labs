"""
Fashion-MNIST inference service (Lab 10).

    uvicorn app.main:app --app-dir lab10 --port 8000          (from the repo root)

GET  /health   liveness + model info
POST /predict  {"image": [[28 floats in [0, 1]] x 28]} -> 10 class probabilities
GET  /drift    KS / PSI drift check over the most recent requests (alerts go to logs/alerts.jsonl)

Settings (environment variables): MODEL_PATH, LOG_PATH, ALERT_PATH, REFERENCE_PATH,
DRIFT_WINDOW (default 200), ORT_THREADS (default 1).
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import monitoring
from app.preprocess import (CLASSES, InputError, input_hash, softmax, summary_features,
                            to_model_input, validate_image)

LAB_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", LAB_DIR / "model" / "model.onnx"))
LOG_PATH = Path(os.environ.get("LOG_PATH", LAB_DIR / "logs" / "requests.jsonl"))
ALERT_PATH = Path(os.environ.get("ALERT_PATH", LAB_DIR / "logs" / "alerts.jsonl"))
REFERENCE_PATH = Path(os.environ.get("REFERENCE_PATH", LAB_DIR / "reference" / "train_reference.npz"))
DRIFT_WINDOW = int(os.environ.get("DRIFT_WINDOW", 200))
ORT_THREADS = int(os.environ.get("ORT_THREADS", 1))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # the model is loaded exactly once, when the process starts
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ORT_THREADS
    app.state.session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
    app.state.input_name = app.state.session.get_inputs()[0].name
    meta_path = MODEL_PATH.with_name("metadata.json")
    app.state.metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    app.state.reference = monitoring.load_reference(REFERENCE_PATH)
    app.state.started = time.time()
    app.state.load_count = getattr(app.state, "load_count", 0) + 1
    yield


app = FastAPI(title="Fashion-MNIST classifier", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: List[List[float]]


class PredictResponse(BaseModel):
    probabilities: List[float]
    predicted_class: int
    label: str
    confidence: float
    latency_ms: float
    model_version: str


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # malformed JSON / wrong types -> 400 with a readable message instead of FastAPI's 422
    errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(status_code=400, content={
        "error": "invalid request",
        "detail": errors,
        "expected": "{'image': 28x28 list of floats in [0, 1]}"})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "session"),
            "model": MODEL_PATH.name, "model_version": app.state.metadata.get("version", "unknown"),
            "uptime_s": round(time.time() - app.state.started, 1)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        img = validate_image(req.image)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logits = app.state.session.run(None, {app.state.input_name: to_model_input(img)})[0][0]
    probs = softmax(logits)
    k = int(probs.argmax())
    latency = (time.perf_counter() - t0) * 1e3
    monitoring.append_jsonl(LOG_PATH, {
        "time": monitoring.now_iso(), "input_hash": input_hash(img), "prediction": k,
        "label": CLASSES[k], "confidence": float(probs[k]), "latency_ms": round(latency, 3),
        "features": summary_features(img)})
    return PredictResponse(probabilities=probs.tolist(), predicted_class=k, label=CLASSES[k],
                           confidence=float(probs[k]), latency_ms=latency,
                           model_version=app.state.metadata.get("version", "unknown"))


@app.get("/drift")
def drift():
    recent = monitoring.read_jsonl(LOG_PATH, last=DRIFT_WINDOW)
    report = monitoring.check_drift(app.state.reference, recent)
    if report["alert"]:
        monitoring.append_jsonl(ALERT_PATH, {"type": "input_drift", **report})
    return report
