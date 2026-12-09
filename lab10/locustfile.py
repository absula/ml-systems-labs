"""Locust load test: every simulated user posts real test images back to back (closed loop).

    locust -f lab10/locustfile.py --host http://127.0.0.1:8000 --headless -u 10 -r 10 -t 30s
"""
import json
import random
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

_d = np.load(Path(__file__).resolve().parent / "tests" / "data" / "fashion_test_1000.npz")
PAYLOADS = [json.dumps({"image": (img.astype(np.float32) / 255.0).tolist()})
            for img in _d["images"][:200]]


class Client(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        with self.client.post("/predict", data=random.choice(PAYLOADS),
                              headers={"content-type": "application/json"},
                              catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")
