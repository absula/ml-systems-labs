"""Request logging and input-drift detection.

Every /predict call appends one JSON line to logs/requests.jsonl. Drift is checked on the
per-image summary statistics (mean, std, ink fraction) of the most recent requests against
the same statistics computed on the training set (reference/train_reference.npz):

  * two-sample Kolmogorov-Smirnov test, alert if p < 0.01
  * Population Stability Index with 10 quantile bins of the reference, alert if PSI > 0.2
"""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

KS_P_THRESHOLD = 0.01
PSI_THRESHOLD = 0.2
FEATURES = ("mean", "std", "ink")
_lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record)
    with _lock, path.open("a") as f:
        f.write(line + "\n")


def read_jsonl(path, last=None):
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    if last is not None:
        lines = lines[-last:]
    return [json.loads(l) for l in lines if l.strip()]


def psi(reference, current, bins=10, eps=1e-4):
    """PSI = sum (cur% - ref%) * ln(cur% / ref%) over quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def load_reference(path):
    ref = np.load(path)
    return {k: ref[k] for k in FEATURES}


def retraining_decision(daily_drift_alerts, reference_accuracy, current_accuracy=None,
                        consecutive_days=3, max_accuracy_drop=0.05):
    """Retraining trigger policy.

    daily_drift_alerts: {"YYYY-MM-DD": bool} - whether a drift alert fired on that day.
    Retrain if drift alerted on `consecutive_days` consecutive calendar days, or if the
    accuracy measured on freshly labelled data dropped by more than `max_accuracy_drop`
    (absolute, 0.05 = 5 percentage points) below the accuracy at deployment.
    """
    from datetime import date, timedelta

    reasons = []
    days = sorted(date.fromisoformat(d) for d, alert in daily_drift_alerts.items() if alert)
    run = best = 0
    prev = None
    for d in days:
        run = run + 1 if prev is not None and d - prev == timedelta(days=1) else 1
        best = max(best, run)
        prev = d
    if best >= consecutive_days:
        reasons.append(f"drift alert on {best} consecutive days (limit {consecutive_days})")
    if current_accuracy is not None and reference_accuracy - current_accuracy > max_accuracy_drop:
        reasons.append(f"accuracy dropped {reference_accuracy - current_accuracy:.3f} "
                       f"(limit {max_accuracy_drop})")
    return {"retrain": bool(reasons), "reasons": reasons}


def check_drift(reference, recent):
    """reference: {feature: array}, recent: list of log records with 'features'."""
    report = {"time": now_iso(), "n_recent": len(recent), "features": {}, "alert": False}
    if len(recent) < 30:
        report["note"] = "not enough recent requests (need >= 30)"
        return report
    for f in FEATURES:
        cur = np.array([r["features"][f] for r in recent])
        p = float(ks_2samp(reference[f], cur).pvalue)
        s = psi(reference[f], cur)
        drift = p < KS_P_THRESHOLD or s > PSI_THRESHOLD
        report["features"][f] = {"ks_p": p, "psi": s, "ref_mean": float(reference[f].mean()),
                                 "recent_mean": float(cur.mean()), "drift": drift}
        report["alert"] |= drift
    return report
