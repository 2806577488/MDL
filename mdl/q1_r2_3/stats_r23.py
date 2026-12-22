"""Small stats helper for Q1-R2.3 (kept dependency-light)."""

from __future__ import annotations

import math

import numpy as np

_T975 = {2: 12.706204736, 3: 4.302652730, 4: 3.182446305, 5: 2.776445105, 6: 2.570581836,
         7: 2.446911851, 8: 2.364624252, 9: 2.306004135, 10: 2.262157163}


def summarize(values) -> dict:
    vals = np.asarray([float(v) for v in values], dtype=np.float64)
    n = int(len(vals))
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else 0.0
    half = (_T975.get(n, 1.96) * std / math.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": round(mean, 4), "std": round(std, 4), "ci95_low": round(mean - half, 4), "ci95_high": round(mean + half, 4), "values": [round(float(v), 4) for v in vals]}
