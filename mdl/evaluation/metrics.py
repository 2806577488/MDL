"""Small, dependency-free metric helpers (Hungarian matching, ARI, NMI)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def linear_sum_assignment(cost: np.ndarray) -> list[int]:
    """Minimum-cost assignment for a rectangular matrix with rows <= cols.

    Returns a list of assigned column indices, one per row (all rows matched).
    Implemented from the classic O(n^2 m) potentials algorithm; no scipy needed.
    """
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    if n > m:
        raise ValueError("linear_sum_assignment requires rows <= cols")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            ans[p[j] - 1] = j - 1
    return ans


def _comb2(x: float) -> float:
    return x * (x - 1) / 2.0


def _encode(labels: Sequence) -> np.ndarray:
    uniq = {v: i for i, v in enumerate(sorted(set(labels)))}
    return np.asarray([uniq[v] for v in labels], dtype=np.int64)


def adjusted_rand_index(a: Sequence, b: Sequence) -> float:
    a_arr, b_arr = _encode(list(a)), _encode(list(b))
    n = len(a_arr)
    if n < 2:
        return float("nan")
    M = np.zeros((int(a_arr.max()) + 1, int(b_arr.max()) + 1), dtype=float)
    np.add.at(M, (a_arr, b_arr), 1)
    sum_comb = _comb2(M).sum()
    sum_a = _comb2(M.sum(axis=1)).sum()
    sum_b = _comb2(M.sum(axis=0)).sum()
    total = _comb2(n)
    expected = sum_a * sum_b / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:
        return 1.0
    return float((sum_comb - expected) / (max_index - expected))


def normalized_mutual_info(a: Sequence, b: Sequence) -> float:
    a_arr, b_arr = _encode(list(a)), _encode(list(b))
    n = len(a_arr)
    if n == 0:
        return float("nan")
    M = np.zeros((int(a_arr.max()) + 1, int(b_arr.max()) + 1), dtype=float)
    np.add.at(M, (a_arr, b_arr), 1)
    P = M / n
    pi = P.sum(axis=1)
    pj = P.sum(axis=0)
    nz = P > 0
    mi = float((P[nz] * np.log(P[nz] / (pi[:, None] * pj[None, :])[nz])).sum())
    hi = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hj = float(-(pj[pj > 0] * np.log(pj[pj > 0])).sum())
    if hi + hj == 0:
        return 1.0
    return 2.0 * mi / (hi + hj)


def best_label_mapping(pred: Sequence, true: Sequence) -> dict:
    """Map each predicted cluster id to a truth label by maximum agreement."""
    preds = sorted(set(pred))
    trues = sorted(set(true))
    if not preds or not trues:
        return {}
    pi = {v: i for i, v in enumerate(preds)}
    ti = {v: i for i, v in enumerate(trues)}
    M = np.zeros((len(preds), len(trues)), dtype=float)
    for p, t in zip(pred, true):
        M[pi[p], ti[t]] += 1.0
    size = max(len(preds), len(trues))
    padded = np.zeros((size, size), dtype=float)
    padded[: len(preds), : len(trues)] = -M  # minimize negative agreement
    rows = linear_sum_assignment(padded)
    mapping = {}
    for i, j in enumerate(rows):
        if i < len(preds) and j < len(trues):
            mapping[preds[i]] = trues[j]
    return mapping


def match_detections_to_truth(
    dets: Sequence,
    truth_objects: Sequence[dict],
    width: float,
    height: float,
    gate_px: float = 6.0,
):
    """Optimal one-to-one centroid matching under a pixel gate.

    Returns a list of ``(det_index, truth_index, distance_px)``.
    """
    n, m = len(dets), len(truth_objects)
    if n == 0 or m == 0:
        return []
    big = 1e6
    size = max(n, m)
    cost = np.full((size, size), big, dtype=float)
    for i, p in enumerate(dets):
        for j, o in enumerate(truth_objects):
            tx = o["position"][0] * (width - 1)
            ty = o["position"][1] * (height - 1)
            d = math.hypot(p.cx - tx, p.cy - ty)
            cost[i, j] = d if d <= gate_px else big + d
    rows = linear_sum_assignment(cost)
    pairs = []
    for i, j in enumerate(rows):
        if i < n and 0 <= j < m and cost[i, j] <= gate_px:
            pairs.append((i, j, float(cost[i, j])))
    return pairs
