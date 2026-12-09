"""Unit tests: input validation, preprocessing, drift statistics, retraining policy."""
import numpy as np
import pytest

from app import monitoring
from app.preprocess import (MEAN, STD, InputError, input_hash, softmax, summary_features,
                            to_model_input, validate_image)


def test_valid_image_passes(test_images):
    img = validate_image(test_images[0][0].tolist())
    assert img.shape == (28, 28) and img.dtype == np.float32


@pytest.mark.parametrize("bad", [
    np.zeros((28, 27)), np.zeros((1, 28, 28)), np.zeros(784), [[0.0] * 28] * 27, [],
])
def test_wrong_shape_rejected(bad):
    with pytest.raises(InputError, match="shape"):
        validate_image(bad)


@pytest.mark.parametrize("value", [-0.01, 1.01, 255.0])
def test_out_of_range_rejected(value):
    img = np.zeros((28, 28))
    img[3, 4] = value
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate_image(img)


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[0, 0] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate_image(img)


def test_ragged_rejected():
    with pytest.raises(InputError):
        validate_image([[0.0] * 28] * 27 + [[0.0] * 5])


def test_normalisation_matches_training():
    x = to_model_input(np.full((28, 28), 0.5, dtype=np.float32))
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32
    assert np.allclose(x, (0.5 - MEAN) / STD)
    assert np.allclose(to_model_input(np.zeros((28, 28), np.float32)), -MEAN / STD)


def test_softmax_is_a_distribution():
    p = softmax(np.array([1.0, 2.0, 3.0, -50.0, 1000.0]))
    assert np.isclose(p.sum(), 1.0) and (p >= 0).all() and p.argmax() == 4


def test_hash_is_deterministic_and_sensitive():
    a = np.zeros((28, 28), np.float32)
    b = a.copy()
    b[5, 5] = 0.1
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
    assert len(input_hash(a)) == 64


def test_summary_features():
    f = summary_features(np.ones((28, 28), np.float32))
    assert f == {"mean": 1.0, "std": 0.0, "ink": 1.0}


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert monitoring.psi(ref, rng.normal(0, 1, 2000)) < 0.05
    assert monitoring.psi(ref, rng.normal(1.0, 1, 2000)) > monitoring.PSI_THRESHOLD


def test_drift_check_alerts_only_on_shift():
    rng = np.random.default_rng(1)
    ref = {f: rng.normal(0.3, 0.1, 5000) for f in monitoring.FEATURES}
    same = [{"features": {f: float(rng.normal(0.3, 0.1)) for f in monitoring.FEATURES}} for _ in range(200)]
    shifted = [{"features": {f: float(rng.normal(0.6, 0.1)) for f in monitoring.FEATURES}} for _ in range(200)]
    assert monitoring.check_drift(ref, same)["alert"] is False
    assert monitoring.check_drift(ref, shifted)["alert"] is True
    assert "note" in monitoring.check_drift(ref, same[:5])


def test_retraining_policy():
    ok = monitoring.retraining_decision({"2026-12-01": True, "2026-12-02": True, "2026-12-04": True}, 0.90, 0.88)
    assert ok["retrain"] is False
    drift = monitoring.retraining_decision({"2026-12-01": True, "2026-12-02": True, "2026-12-03": True}, 0.90)
    assert drift["retrain"] is True and "consecutive" in drift["reasons"][0]
    acc = monitoring.retraining_decision({}, 0.90, 0.84)
    assert acc["retrain"] is True and "accuracy" in acc["reasons"][0]
