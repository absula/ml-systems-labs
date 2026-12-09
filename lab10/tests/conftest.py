import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

# Tests never write into the real logs/ folder.
_TMP = Path(tempfile.mkdtemp(prefix="lab10-tests-"))
os.environ.setdefault("LOG_PATH", str(_TMP / "requests.jsonl"))
os.environ.setdefault("ALERT_PATH", str(_TMP / "alerts.jsonl"))


@pytest.fixture(scope="session")
def test_images():
    d = np.load(LAB_DIR / "tests" / "data" / "fashion_test_1000.npz")
    return d["images"].astype(np.float32) / 255.0, d["labels"]


@pytest.fixture(scope="session")
def metadata():
    return json.loads((LAB_DIR / "model" / "metadata.json").read_text())


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:     # runs the startup (model load) once for the whole session
        yield c


@pytest.fixture(scope="session")
def log_path():
    return Path(os.environ["LOG_PATH"])
