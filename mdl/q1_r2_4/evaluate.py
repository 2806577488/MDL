"""R2.4 representation evaluation on Full Frame, Canonical Object and functional views."""

from __future__ import annotations

import numpy as np

from ..q1.eval import evaluate_representation, shuffle_ablation_score
from ..r1.perception import encode_frames, ridge_probe_fit, ridge_probe_predict
from ..q1_r2_2.stats import balanced_accuracy
from .probes import ROLL_CLASSES


def evaluate_encoder(model, pools: dict, device: str = "cuda", batch_size: int = 128) -> dict:
    model.eval()
    emb = {name: encode_frames(model, p.frames, device=device, batch_size=batch_size) for name, p in pools.items()}
    rep = evaluate_representation(emb, pools, include_clustering=True)
    shuf = shuffle_ablation_score(emb, pools)
    return {"metrics": rep, "roll_feature_shuffle": shuf}


def evaluate_functional(model, fit_pool, test_pool, device: str = "cuda") -> dict:
    """Ridge roll-category readout fit on independent fit views and tested on unseen camera/background views."""
    model.eval()
    xf = encode_frames(model, fit_pool.frames, device=device, batch_size=128)
    xt = encode_frames(model, test_pool.frames, device=device, batch_size=128)
    yf = [m["roll_class"] for m in fit_pool.meta]
    yt = [m["roll_class"] for m in test_pool.meta]
    pr = ridge_probe_fit(xf, yf, list(ROLL_CLASSES), lam=1.0)
    pred = ridge_probe_predict(pr, xt)
    ba = balanced_accuracy(np.asarray(yt), np.asarray(pred), list(ROLL_CLASSES))
    # numeric displacement regression (2/3/4/6 px) as a second functional readout
    num_fit = np.asarray([float(y) for y in yf], dtype=np.float32)
    # simple ridge closed form with intercept, used only as an auxiliary regression readout
    Xa = np.concatenate([xf, np.ones((len(xf), 1), dtype=np.float32)], axis=1)
    A = Xa.T @ Xa + np.eye(Xa.shape[1], dtype=np.float32)
    A[-1, -1] -= 1.0
    beta = np.linalg.solve(A, Xa.T @ num_fit)
    yhat = np.concatenate([xt, np.ones((len(xt), 1), dtype=np.float32)], axis=1) @ beta
    yt_num = np.asarray([float(y) for y in yt], dtype=np.float32)
    rmse = float(np.sqrt(np.mean((yhat - yt_num) ** 2)))
    return {
        "roll_class_balanced_accuracy": round(float(ba), 4),
        "roll_class_accuracy": round(float(np.mean(np.asarray(pred) == np.asarray(yt))), 4),
        "roll_px_regression_rmse": round(rmse, 4),
        "n_fit": len(yf), "n_test": len(yt),
        "fit_view": "standard full-scene probes", "test_view": "unseen zoom/pan combos + rust/navy backgrounds",
    }


def mean_seed_metrics(reps: list[dict]) -> dict:
    out_suites = {}
    suites = ("base", "background", "size", "position", "rotation", "background_unseen", "noise", "occlusion")
    for suite in suites:
        block = {}
        for k in ("shape_ba", "color_ba", "both_ba", "roll_ba", "knn_shape_ba", "knn_color_ba", "retrieval_combo_top1"):
            vals = [float(rep["suites"][suite][k]) for rep in reps if suite in rep["suites"] and k in rep["suites"][suite]]
            if vals:
                block[k] = round(float(np.mean(vals)), 4)
        out_suites[suite] = block
    geo = {}
    for k in ("shape_auroc_score_-cos", "color_auroc_score_-cos", "kmeans4_shape_ari", "kmeans4_shape_nmi", "kmeans4_color_ari", "kmeans4_color_nmi"):
        vals = [float(rep["geometry"][k]) for rep in reps if "geometry" in rep and k in rep["geometry"]]
        if vals:
            geo[k] = round(float(np.mean(vals)), 4)
    geo["effective_rank"] = round(float(np.mean([rep["embedding_stats"]["effective_rank_probe_fit"] for rep in reps])), 4)
    return {"suites": out_suites, "geometry": geo}
