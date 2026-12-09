"""Project data pipeline = the Lab 4 pipeline, reused without changes.

ingest -> validate schema -> stratified 70/30 split (seed 42) -> drop train duplicates ->
preprocessor fitted on train only (lab04/results/preprocessor.joblib).
A further 10% of train is held out as validation for threshold selection / early stopping.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab04" / "src"))
import lab4  # noqa: E402  (config, schema, ingest, split, preprocessor from Lab 4)

PREPROCESSOR_PATH = ROOT / "lab04" / "results" / "preprocessor.joblib"
FEATURES = lab4.FEATURES
SEED = lab4.SEED


def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)


def load_splits(val_size=0.10):
    """Returns float32 arrays: X_train, y_train, X_val, y_val, X_test, y_test, plus raw test rows."""
    _, df, _ = lab4.ingest()
    train, test, _ = lab4.split(df)
    pre = load_preprocessor()
    y_train_all = (train[lab4.TARGET] == lab4.POS).astype(np.float32).to_numpy()
    y_test = (test[lab4.TARGET] == lab4.POS).astype(np.float32).to_numpy()
    X_train_all = pre.transform(train[FEATURES]).astype(np.float32)
    X_test = pre.transform(test[FEATURES]).astype(np.float32)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train_all, y_train_all, test_size=val_size,
                                                random_state=SEED, stratify=y_train_all)
    return X_tr, y_tr, X_val, y_val, X_test, y_test, test[FEATURES].reset_index(drop=True)
