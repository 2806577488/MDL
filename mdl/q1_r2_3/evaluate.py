"""Representation evaluation helpers for Q1-R2.3 (torch environment)."""

from __future__ import annotations

import numpy as np

from ..q1.eval import evaluate_representation, shuffle_ablation_score
from ..r1.perception import encode_frames
from .protocol import (
    PROBE_N_PER_COMBO, PROBE_SUITES,
)
from .probes import build_probe_pools

PRIMARY_FOUR = ("background", "size", "position", "rotation")


def evaluate_encoder(model, pools: dict, device: str = "cuda", batch_size: int = 128) -> dict:
    model.eval()
    emb = {name: encode_frames(model, p.frames, device=device, batch_size=batch_size) for name, p in pools.items()}
    rep = evaluate_representation(emb, pools, include_clustering=True)
    shuf = shuffle_ablation_score(emb, pools)
    return {"metrics": rep, "roll_feature_shuffle": shuf}


def evaluate_rep_only(model, pools: dict, device: str = "cuda", batch_size: int = 128) -> dict:
    model.eval()
    emb = {name: encode_frames(model, p.frames, device=device, batch_size=batch_size) for name, p in pools.items()}
    return evaluate_representation(emb, pools, include_clustering=True)


def mean_seed_metrics(reps: list[dict]) -> dict:
    suites_out = {}
    for suite in ("base", "background", "size", "position", "rotation", "background_unseen", "noise", "occlusion"):
        block = {}
        for k in ("shape_ba", "color_ba", "both_ba", "roll_ba", "knn_shape_ba", "knn_color_ba", "retrieval_combo_top1"):
            vals = [float(rep["suites"][suite][k]) for rep in reps if suite in rep["suites"] and k in rep["suites"][suite]]
            if vals:
                block[k] = round(float(np.mean(vals)), 4)
        suites_out[suite] = block
    geo = {}
    for k in ("shape_auroc_score_-cos", "color_auroc_score_-cos", "kmeans4_shape_ari", "kmeans4_shape_nmi", "kmeans4_color_ari", "kmeans4_color_nmi"):
        vals = [float(rep["geometry"][k]) for rep in reps if "geometry" in rep and k in rep["geometry"]]
        if vals:
            geo[k] = round(float(np.mean(vals)), 4)
    geo["effective_rank"] = round(float(np.mean([rep["embedding_stats"]["effective_rank_probe_fit"] for rep in reps])), 4)
    return {"suites": suites_out, "geometry": geo}
