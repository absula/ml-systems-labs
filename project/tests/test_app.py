"""Tests for the project prototype (need torch + scikit-learn, so they are not part of the Lab 10 CI job).

    pytest project/tests
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402

RECORD = {"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors",
          "education-num": 13, "marital-status": "Never-married", "occupation": "Adm-clerical",
          "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 2174,
          "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_predict(client):
    r = client.post("/predict", json={"record": RECORD})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_over_50k"] <= 1
    assert body["prediction"] in ("<=50K", ">50K")
    assert body["latency_ms"] < 50


def test_high_earner_scores_higher(client):
    rich = dict(RECORD, age=50, education="Doctorate", **{"education-num": 16,
                "marital-status": "Married-civ-spouse", "relationship": "Husband",
                "occupation": "Exec-managerial", "capital-gain": 15024, "hours-per-week": 60})
    p_rich = client.post("/predict", json={"record": rich}).json()["probability_over_50k"]
    p_base = client.post("/predict", json={"record": RECORD}).json()["probability_over_50k"]
    assert p_rich > p_base


@pytest.mark.parametrize("change", [{"age": 5}, {"sex": "Unknown"}, {"hours-per-week": "forty"}])
def test_invalid_record_is_400(client, change):
    assert client.post("/predict", json={"record": dict(RECORD, **change)}).status_code == 400


def test_missing_field_is_400(client):
    rec = dict(RECORD)
    rec.pop("age")
    assert client.post("/predict", json={"record": rec}).status_code == 400
