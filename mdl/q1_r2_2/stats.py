"""Small dependency-light statistics helpers used by R2.2 tools."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

# Two-sided 95% Student-t critical values for small samples.  Values are enough
# for the fixed seed counts used here; fall back to normal for larger n.
_T975 = {
    2: 12.706204736, 3: 4.302652730, 4: 3.182446305, 5: 2.776445105,
    6: 2.570581836, 7: 2.446911851, 8: 2.364624252, 9: 2.306004135,
    10: 2.262157163, 11: 2.228138852, 12: 2.200985160, 20: 2.093024054,
    30: 2.045229642, 100: 1.984216952,
}


def summarize(values: Iterable[float]) -> dict:
    vals = np.asarray([float(v) for v in values], dtype=np.float64)
    n = int(len(vals))
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None, "min": None, "max": None, "values": []}
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else 0.0
    tcrit = _T975.get(n, 1.96)
    half = tcrit * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
        "values": [round(float(v), 4) for v in vals],
    }


def balanced_accuracy(y_true, y_pred, classes=None) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if classes is None:
        classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    recs = []
    for c in classes:
        mask = y_true == c
        if mask.any():
            recs.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recs)) if recs else float("nan")


def cramers_v(a, b) -> float:
    """Bias-free enough Cramer's V for descriptor-vs-label association checks."""
    a = np.asarray([str(v) for v in a])
    b = np.asarray([str(v) for v in b])
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    table = np.zeros((len(ua), len(ub)), dtype=np.float64)
    np.add.at(table, (ia, ib), 1.0)
    n = table.sum()
    if n == 0:
        return 0.0
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / n
    chi2 = float(((table - expected) ** 2 / np.maximum(expected, 1e-12)).sum())
    denom = n * max(1, min(table.shape[0] - 1, table.shape[1] - 1))
    return float(math.sqrt(max(0.0, chi2 / max(denom, 1e-12))))
