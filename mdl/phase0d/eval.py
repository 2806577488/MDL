"""Oracle-side evaluation for Phase 0D (never called during learner updates).

The label mapping prototype-id -> colour/shape name is fitted on a separate
oracle-labelled calibration pool after a learning checkpoint, then frozen for
the held-out test pool.  The learner itself only ever receives frames.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from ..evaluation.metrics import adjusted_rand_index, best_label_mapping, normalized_mutual_info
from .features import ObjectFeatures, single_object_features
from .streams import (
    BG_RGB,
    HELDOUT_COMBO,
    NEW_VALUE_SET,
    STAGE1_ALL_COMBOS,
    STAGE1_COMBOS,
    STAGE1_SET,
    VARIATION_RADII,
    ObjectStreamSpec,
    eval_pool_spec,
    render_object_view,
)


@dataclass
class FeaturePool:
    name: str
    features: list[ObjectFeatures]
    meta: list[dict]
    missing: int = 0

    def __len__(self):
        return len(self.meta)


def _to_pool(name: str, frames_truth: list[tuple[np.ndarray, dict]]) -> FeaturePool:
    feats, metas = [], []
    missing = 0
    for frame, truth in frames_truth:
        f = single_object_features(frame)
        if f is None:
            missing += 1
            continue
        feats.append(f)
        metas.append(truth)
    return FeaturePool(name=name, features=feats, meta=metas, missing=missing)


def make_balanced_pool(spec: ObjectStreamSpec, seed: int, n_per_combo: int, name: str) -> FeaturePool:
    frames_truth = []
    for ci, combo in enumerate(spec.combos):
        one = replace(spec, combos=(combo,))
        for i in range(n_per_combo):
            rng = random.Random(f"{seed}:{name}:{ci}:{i}")
            frames_truth.append(render_object_view(one, rng))
    return _to_pool(name, frames_truth)


# Fixed probe seeds; deliberately disjoint from training streams.
POOL_SEEDS = {
    "cal_stage1": 9101,
    "test_stage1": 9102,
    "cal_stage2": 9103,
    "test_stage2": 9104,
    "test_variation": 9105,
}


def build_eval_pools() -> dict[str, FeaturePool]:
    cal1 = eval_pool_spec(("red", "blue"), ("circle", "square"))
    cal2 = eval_pool_spec(("red", "blue", "green"), ("circle", "square", "triangle"))
    var = eval_pool_spec(
        ("red", "blue"), ("circle", "square"), radii=VARIATION_RADII, color_jitter=12
    )
    # variation pool intentionally contains all four combos of the stage1 vocabulary
    var = replace(var, combos=STAGE1_ALL_COMBOS)
    pools = {
        "cal_stage1": make_balanced_pool(cal1, POOL_SEEDS["cal_stage1"], 8, "cal_stage1"),
        "test_stage1": make_balanced_pool(cal1, POOL_SEEDS["test_stage1"], 30, "test_stage1"),
        "cal_stage2": make_balanced_pool(cal2, POOL_SEEDS["cal_stage2"], 8, "cal_stage2"),
        "test_stage2": make_balanced_pool(cal2, POOL_SEEDS["test_stage2"], 20, "test_stage2"),
        "test_variation": make_balanced_pool(var, POOL_SEEDS["test_variation"], 30, "test_variation"),
    }
    return pools


def _prediction_mapping(learner, cal_pool: FeaturePool):
    colors, shapes = [], []
    for feat in cal_pool.features:
        a = learner.assign(feat)
        colors.append(a["color_idx"] if a["color_idx"] is not None else -1)
        shapes.append(a["shape_idx"] if a["shape_idx"] is not None else -1)
    mc = best_label_mapping(colors, [m["color"] for m in cal_pool.meta])
    ms = best_label_mapping(shapes, [m["shape"] for m in cal_pool.meta])
    return mc, ms


def _subset_metrics(mask, color_ok, shape_ok, both_ok) -> dict:
    n = int(np.sum(mask))
    if n == 0:
        return {"n": 0, "color_acc": None, "shape_acc": None, "both_acc": None}
    return {
        "n": n,
        "color_acc": round(float(color_ok[mask].mean()), 4),
        "shape_acc": round(float(shape_ok[mask].mean()), 4),
        "both_acc": round(float(both_ok[mask].mean()), 4),
    }


def evaluate_pool(learner, cal_pool: FeaturePool, test_pool: FeaturePool, subsets: Optional[list[str]] = None) -> dict:
    """Map prototypes on calibration pool, freeze names, score on the held-out pool."""
    mc, ms = _prediction_mapping(learner, cal_pool)
    true_colors = np.asarray([m["color"] for m in test_pool.meta])
    true_shapes = np.asarray([m["shape"] for m in test_pool.meta])
    combos = [m["combo"] for m in test_pool.meta]
    color_ids, shape_ids, c_ok, s_ok, both_ok = [], [], [], [], []
    for feat, tc, ts in zip(test_pool.features, true_colors, true_shapes):
        a = learner.assign(feat)
        ci, si = a["color_idx"], a["shape_idx"]
        color_ids.append(ci if ci is not None else -1)
        shape_ids.append(si if si is not None else -1)
        pc = mc.get(ci) if ci is not None else None
        ps = ms.get(si) if si is not None else None
        c_ok.append(pc == tc)
        s_ok.append(ps == ts)
        both_ok.append((pc == tc) and (ps == ts))
    color_ok = np.asarray(c_ok, dtype=bool)
    shape_ok = np.asarray(s_ok, dtype=bool)
    both_ok = np.asarray(both_ok, dtype=bool)
    n = len(test_pool)
    out = {
        "n_test": n,
        "n_calibration": len(cal_pool),
        "n_missing_features": test_pool.missing,
        "color_acc": round(float(color_ok.mean()), 4) if n else None,
        "shape_acc": round(float(shape_ok.mean()), 4) if n else None,
        "both_acc": round(float(both_ok.mean()), 4) if n else None,
        "ari_color": round(adjusted_rand_index(color_ids, true_colors.tolist()), 4) if n > 1 else None,
        "ari_shape": round(adjusted_rand_index(shape_ids, true_shapes.tolist()), 4) if n > 1 else None,
        "nmi_color": round(normalized_mutual_info(color_ids, true_colors.tolist()), 4) if n > 1 else None,
        "nmi_shape": round(normalized_mutual_info(shape_ids, true_shapes.tolist()), 4) if n > 1 else None,
        "n_color_prototypes": int(len(learner.color_protos)),
        "n_shape_prototypes": int(len(learner.shape_protos)),
        "n_composition_cells": len(learner.composition),
        "label_mapping": {
            "color": {str(k): v for k, v in sorted(mc.items())},
            "shape": {str(k): v for k, v in sorted(ms.items())},
        },
        "subsets": {},
    }
    if subsets:
        for sub in subsets:
            if sub == "all":
                mask = np.ones(n, dtype=bool)
            elif sub == "stage1_seen":
                mask = np.asarray([c in STAGE1_SET for c in combos])
            elif sub == "unseen_combo":
                mask = np.asarray([c == HELDOUT_COMBO for c in combos])
            elif sub == "new_values":
                mask = np.asarray([c in NEW_VALUE_SET for c in combos])
            elif sub == "stage2_old_seen":
                # stage1's three training combos, excluding the held-out combo
                mask = np.asarray([c in STAGE1_SET for c in combos])
            else:
                raise ValueError(sub)
            out["subsets"][sub] = _subset_metrics(mask, color_ok, shape_ok, both_ok)
    return out


def evaluate_stage1(learner, pools: dict) -> dict:
    return evaluate_pool(
        learner, pools["cal_stage1"], pools["test_stage1"], ["all", "stage1_seen", "unseen_combo"]
    )


def evaluate_stage2(learner, pools: dict) -> dict:
    return evaluate_pool(
        learner,
        pools["cal_stage2"],
        pools["test_stage2"],
        ["all", "stage2_old_seen", "unseen_combo", "new_values"],
    )


def evaluate_variation(learner, pools: dict) -> dict:
    return evaluate_pool(
        learner, pools["cal_stage2"], pools["test_variation"], ["all", "unseen_combo"]
    )


def filter_pool(pool: FeaturePool, predicate) -> FeaturePool:
    idx = [i for i, m in enumerate(pool.meta) if predicate(m)]
    return FeaturePool(
        name=pool.name + "_subset",
        features=[pool.features[i] for i in idx],
        meta=[pool.meta[i] for i in idx],
        missing=0,
    )


CONTINUAL_VOCABS = {
    2: (("red", "blue"), ("circle", "square")),
    3: (("red", "blue", "green"), ("circle", "square", "triangle")),
    4: (("red", "blue", "green", "yellow"), ("circle", "square", "triangle", "diamond")),
}
CONTINUAL_POOL_SEEDS = {
    2: (7101, 7102),
    3: (7103, 7104),
    4: (7105, 7106),
}


def build_continual_pools() -> dict:
    pools = {}
    for v, (colors, shapes) in CONTINUAL_VOCABS.items():
        spec = eval_pool_spec(colors, shapes)
        cs, ts = CONTINUAL_POOL_SEEDS[v]
        pools[f"cal_{v}"] = make_balanced_pool(spec, cs, 6, f"cont_cal_{v}")
        pools[f"test_{v}"] = make_balanced_pool(spec, ts, 12 if v < 4 else 10, f"cont_test_{v}")
    return pools
