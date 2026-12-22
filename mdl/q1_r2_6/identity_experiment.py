"""A/B/C matchers: frozen S3 features + visible history positions only (no Oracle IDs)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .history_builder import QueryInput, MatchCandidate, candidate_window
from .protocol import K_VALUES, TAU_COSINE, TAU_FUSED


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / max(float(np.linalg.norm(x)), 1e-8)


def cosine(a, b) -> float:
    return float(np.dot(_unit(a), _unit(b)))


def appearance_scores(query: QueryInput, k: int, mode: str) -> dict[str, float]:
    """mode: single (last obs only) | max | mean over the candidate's last k prior obs."""
    out = {}
    for c in query.candidates:
        feats, _pos, _times = candidate_window(c, 1 if mode == "single" else k)
        sims = [cosine(query.feature, f) for f in feats]
        if not sims:
            continue
        if mode == "mean":
            out[c.key] = float(np.mean(sims))
        else:
            out[c.key] = float(np.max(sims))
    return out


def motion_scores(query: QueryInput, k: int) -> dict[str, float]:
    """Negative Euclidean distance between query visible center and constant-velocity prediction."""
    out = {}
    for c in query.candidates:
        _f, pos, ts = candidate_window(c, k)
        if not pos:
            continue
        p_last = np.asarray(pos[-1], dtype=float); t_last = int(ts[-1])
        if len(pos) >= 2 and int(ts[-1]) > int(ts[-2]):
            dt = int(ts[-1]) - int(ts[-2])
            v = (np.asarray(pos[-1], dtype=float) - np.asarray(pos[-2], dtype=float)) / float(dt)
            pred = p_last + v * float(int(query.t) - t_last)
        else:
            pred = p_last  # K=1 or only one visible position: velocity 0 (absolute position)
        qpos = np.asarray(query.center, dtype=float)
        out[c.key] = -float(np.linalg.norm(qpos - pred))
    return out


def rank_normalize(scores: dict[str, float]) -> dict[str, float]:
    keys = list(scores.keys()); m = len(keys)
    if m == 0:
        return {}
    if m == 1:
        return {keys[0]: 1.0}
    vals = {k: float(scores[k]) for k in keys}
    out = {}
    for k in keys:
        n_greater = sum(1 for j in keys if vals[j] > vals[k])
        n_equal = sum(1 for j in keys if vals[j] == vals[k])
        avg_rank = 1.0 + n_greater + (n_equal - 1) / 2.0
        out[k] = 1.0 - (avg_rank - 1.0) / (m - 1.0)
    return out


def fused_scores(query: QueryInput, k: int) -> dict[str, float]:
    app = appearance_scores(query, k, "max")
    motion = motion_scores(query, k)
    keys = [c.key for c in query.candidates]
    # normalize over the same candidate set; both score dicts contain all candidates
    app_n = rank_normalize({k2: app[k2] for k2 in keys})
    mot_n = rank_normalize({k2: motion[k2] for k2 in keys})
    return {k2: 0.5 * app_n[k2] + 0.5 * mot_n[k2] for k2 in keys}


@dataclass
class Prediction:
    query_id: str
    method: str            # A | B_max | B_mean | C
    k: int
    aggregate: str         # single | max | mean | fused
    top_key: str | None
    scores: dict[str, float]
    output_track_keys: tuple[str, ...]

    def as_dict(self) -> dict:
        return {"query_id": self.query_id, "method": self.method, "K": int(self.k),
                "aggregate": self.aggregate, "top_key": self.top_key,
                "scores": {k: round(float(v), 6) for k, v in sorted(self.scores.items())},
                "output_track_keys": list(self.output_track_keys)}


def predict(query: QueryInput, method: str, k: int) -> Prediction:
    if method == "A":
        if int(k) != 1:
            raise ValueError("A is the single-frame baseline (K=1)")
        scores = appearance_scores(query, 1, "single"); aggregate = "single"; tau = TAU_COSINE
        out_method = "A"
    elif method == "B_max":
        scores = appearance_scores(query, k, "max"); aggregate = "max"; tau = TAU_COSINE
        out_method = "B_max"
    elif method == "B_mean":
        scores = appearance_scores(query, k, "mean"); aggregate = "mean"; tau = TAU_COSINE
        out_method = "B_mean"
    elif method == "C":
        scores = fused_scores(query, k); aggregate = "fused"; tau = TAU_FUSED
        out_method = "C"
    else:
        raise ValueError(method)
    # deterministic tie-break by opaque candidate key, independent of input order
    order = sorted(scores.keys(), key=lambda key: (-float(scores[key]), key))
    top = order[0] if order else None
    top_score = float(scores[top]) if top is not None else 0.0
    out_keys = tuple(sorted([key for key, score in scores.items() if score >= top_score - float(tau) - 1e-12]))
    return Prediction(query_id=query.query_id, method=out_method, k=int(k), aggregate=aggregate,
                      top_key=top, scores={key: float(scores[key]) for key in order},
                      output_track_keys=out_keys)


def predict_all(queries: list[QueryInput]) -> list[Prediction]:
    preds: list[Prediction] = []
    for q in queries:
        preds.append(predict(q, "A", 1))
        for k in K_VALUES:
            preds.append(predict(q, "B_max", k))
            preds.append(predict(q, "B_mean", k))
            preds.append(predict(q, "C", k))
    return preds
