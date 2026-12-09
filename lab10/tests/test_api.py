"""API tests with FastAPI's TestClient."""
import json

import numpy as np


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_valid(client, test_images):
    images, labels = test_images
    r = client.post("/predict", json={"image": images[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert np.isclose(sum(body["probabilities"]), 1.0, atol=1e-5)
    assert body["predicted_class"] == int(np.argmax(body["probabilities"]))
    assert body["confidence"] == max(body["probabilities"])
    assert body["predicted_class"] == labels[0]   # first test image is an easy ankle boot


def test_model_loaded_once(client, test_images):
    from app.main import app
    for img in test_images[0][:5]:
        assert client.post("/predict", json={"image": img.tolist()}).status_code == 200
    assert app.state.load_count == 1


def test_wrong_shape_is_400(client):
    r = client.post("/predict", json={"image": [[0.0] * 28] * 20})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_out_of_range_is_400(client):
    img = np.zeros((28, 28))
    img[0, 0] = 255
    r = client.post("/predict", json={"image": img.tolist()})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_missing_field_is_400(client):
    r = client.post("/predict", json={"pixels": [[0.0] * 28] * 28})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid request"


def test_non_numeric_is_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400


def test_not_json_is_400(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_every_request_is_logged(client, test_images, log_path):
    before = len(log_path.read_text().splitlines()) if log_path.exists() else 0
    client.post("/predict", json={"image": test_images[0][1].tolist()})
    lines = log_path.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms", "features"]:
        assert key in rec
    # rejected requests are not logged as predictions
    client.post("/predict", json={"image": [[2.0] * 28] * 28})
    assert len(log_path.read_text().splitlines()) == before + 1


def test_drift_endpoint(client):
    r = client.get("/drift")
    assert r.status_code == 200
    assert "alert" in r.json()
