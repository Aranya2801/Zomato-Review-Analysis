from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import LABELS


def bootstrap_ci(y_true, y_pred, metric="macro_f1", n=1000, seed=0):
    """Percentile bootstrap 95% CI on the test set."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        vals.append(_metric(y_true[b], y_pred[b], metric))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _metric(y_true, y_pred, metric):
    if metric == "macro_f1":
        return f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    raise ValueError(metric)


def summary(y_true, y_pred, with_ci=True) -> dict:
    out = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0), 4),
    }
    per = f1_score(y_true, y_pred, average=None, labels=LABELS, zero_division=0)
    out.update({f"f1_{l.lower()}": round(float(v), 4) for l, v in zip(LABELS, per)})
    if with_ci:
        lo, hi = bootstrap_ci(y_true, y_pred)
        out["macro_f1_ci"] = [round(lo, 4), round(hi, 4)]
    return out
