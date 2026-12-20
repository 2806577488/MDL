"""Q1 evaluation: balanced probes, kNN, clustering geometry, retrieval and roll function."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..r1.perception import (
    EncoderConfig, ExperienceEncoder, choose_device, encode_raw_pixel_downsample,
    encode_frames, ridge_probe_fit, ridge_probe_predict, load_encoder_checkpoint,
)
from ..r1.probes import ProbePool
from ..evaluation.metrics import adjusted_rand_index, normalized_mutual_info
from ..world import ALL_COMBOS, TRAIN_COMBOS
from .env import ROLL_PX
from .experience import flatten_bank
from .probes import build_q1_probe_pools, Q1_TEST_SUITES, Q1_PRIMARY_SUITES

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("circle", "square", "triangle", "diamond")
ROLL_CLASSES = [str(x) for x in sorted(set(ROLL_PX.values()))]  # 2,3,4,6
ROLL_BY_SHAPE = {s: str(ROLL_PX[s]) for s in SHAPES}
HELDOUT_COMBOS = {f"{c}_{s}" for (s, c) in ALL_COMBOS if (s, c) not in set(TRAIN_COMBOS)}


def load_q1_encoder(path: str | Path, device: str = "auto"):
    import torch
    device = choose_device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = EncoderConfig(**ck["encoder_config"])
    model = ExperienceEncoder(cfg)
    model.load_state_dict(ck["encoder_state"])
    model.to(device).eval()
    return model, ck, device


def raw_downsample_frames(frames: np.ndarray) -> np.ndarray:
    return encode_raw_pixel_downsample(frames, 16)


def hand_features_frames(frames: np.ndarray) -> tuple[np.ndarray, int]:
    from ..phase0d.features import single_object_features
    rows, miss = [], 0
    for f in frames:
        x = single_object_features(f)
        if x is None:
            miss += 1
            rows.append(np.zeros(67, dtype=np.float32))
        else:
            rows.append(np.concatenate([x.color.astype(np.float32), x.shape.astype(np.float32)]))
    return np.stack(rows), miss


def encode_for_method(model_enc, pools: dict[str, ProbePool], device: str = "cuda") -> dict[str, np.ndarray]:
    return {name: encode_frames(model_enc, pool.frames, device=device, batch_size=128) for name, pool in pools.items()}


def _balanced_acc(y_true: np.ndarray, y_pred: np.ndarray, classes) -> float:
    recs = []
    for c in classes:
        mask = np.asarray(y_true) == c
        if mask.any():
            recs.append(float((np.asarray(y_pred)[mask] == c).mean()))
    return float(np.mean(recs)) if recs else float("nan")


def _auroc_scores(pos: np.ndarray, neg: np.ndarray):
    pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos, nneg = len(pos), len(neg)
    return float((ranks[:npos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def _kmeans(X: np.ndarray, k: int, restarts: int = 5, seed: int = 0):
    X = np.asarray(X, dtype=np.float32)
    best = None
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        centers = X[rng.choice(len(X), size=min(k, len(X)), replace=False)].copy()
        for _ in range(30):
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = d.argmin(axis=1)
            new = np.stack([X[labels == j].mean(axis=0) if (labels == j).any() else centers[j] for j in range(len(centers))])
            if np.allclose(new, centers, atol=1e-6):
                centers = new
                break
            centers = new
        d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        inertia = float(d.min(axis=1).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels.copy())
    return best[1], best[0]


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True); Y = Y - Y.mean(axis=0, keepdims=True)
    num = np.sum((X.T @ Y) ** 2)
    den = np.sqrt(np.sum((X.T @ X) ** 2) * np.sum((Y.T @ Y) ** 2)) + 1e-12
    return float(num / den)


def evaluate_representation(embeddings: dict[str, np.ndarray], pools: dict[str, ProbePool], *, include_clustering: bool = True) -> dict:
    """Core Q1 metrics; all labels used only in this evaluation function."""
    fit = pools["probe_fit"]
    Xf = np.asarray(embeddings["probe_fit"], dtype=np.float32)
    yc = np.asarray([m["color"] for m in fit.meta])
    ys = np.asarray([m["shape"] for m in fit.meta])
    yroll = np.asarray([ROLL_BY_SHAPE[m["shape"]] for m in fit.meta])
    cprobe = ridge_probe_fit(Xf, yc, list(COLORS), lam=1.0)
    sprobe = ridge_probe_fit(Xf, ys, list(SHAPES), lam=1.0)
    rprobe = ridge_probe_fit(Xf, yroll, ROLL_CLASSES, lam=1.0)
    # cosine 5-NN readout
    Xn_fit = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-9)
    combo_fit = np.asarray([m["combo"] for m in fit.meta])
    col_fit = np.asarray([m["color"] for m in fit.meta])
    shape_fit = np.asarray([m["shape"] for m in fit.meta])

    out = {"n_fit_labels": int(len(fit)), "suites": {}}
    # embedding stats
    sv = np.linalg.svd(Xn_fit - Xn_fit.mean(axis=0, keepdims=True), compute_uv=False)
    p = (sv ** 2) / max(float((sv ** 2).sum()), 1e-12)
    out["embedding_stats"] = {"dim": int(Xf.shape[1]), "mean_dim_std": round(float(Xf.std(axis=0).mean()), 4), "effective_rank_probe_fit": round(float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())), 3)}

    for name, pool in pools.items():
        X = np.asarray(embeddings[name], dtype=np.float32)
        tc = np.asarray([m["color"] for m in pool.meta]); ts = np.asarray([m["shape"] for m in pool.meta])
        tcombo = np.asarray([m["combo"] for m in pool.meta]); troll = np.asarray([ROLL_BY_SHAPE[m["shape"]] for m in pool.meta])
        pc = ridge_probe_predict(cprobe, X); ps = ridge_probe_predict(sprobe, X); pr = ridge_probe_predict(rprobe, X)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        sims = Xn @ Xn_fit.T
        nn_idx = np.argmax(sims, axis=1)
        nn_combo = combo_fit[nn_idx]
        retrieval = float((nn_combo == tcombo).mean())
        # kNN k=5 vote for shape/color
        top5 = np.argsort(-sims, axis=1)[:, :5]
        knn_c = np.asarray([np.bincount([COLORS.index(col_fit[j]) for j in row], minlength=4).argmax() for row in top5])
        knn_s = np.asarray([np.bincount([SHAPES.index(shape_fit[j]) for j in row], minlength=4).argmax() for row in top5])
        knn_c = np.asarray(COLORS)[knn_c]; knn_s = np.asarray(SHAPES)[knn_s]
        rec = {
            "n": int(len(pool)),
            "shape_ba": round(_balanced_acc(ts, ps, SHAPES), 4),
            "color_ba": round(_balanced_acc(tc, pc, COLORS), 4),
            "both_ba": round(_balanced_acc(np.asarray([f"{a}|{b}" for a, b in zip(tc, ts)]), np.asarray([f"{a}|{b}" for a, b in zip(pc, ps)]), sorted(set(f"{a}|{b}" for a in COLORS for b in SHAPES))), 4),
            "roll_ba": round(_balanced_acc(troll, pr, ROLL_CLASSES), 4),
            "knn_color_ba": round(_balanced_acc(tc, knn_c, COLORS), 4),
            "knn_shape_ba": round(_balanced_acc(ts, knn_s, SHAPES), 4),
            "retrieval_combo_top1": round(retrieval, 4),
        }
        # heldout combo subset
        mask_h = np.asarray([bool(m.get("heldout_combo", m.get("combo") in HELDOUT_COMBOS)) for m in pool.meta])
        if mask_h.any():
            rec["heldout_n"] = int(mask_h.sum())
            rec["heldout_shape_ba"] = round(_balanced_acc(ts[mask_h], ps[mask_h], SHAPES), 4)
            rec["heldout_color_ba"] = round(_balanced_acc(tc[mask_h], pc[mask_h], COLORS), 4)
            rec["heldout_both_ba"] = round(_balanced_acc(np.asarray([f"{a}|{b}" for a, b in zip(tc[mask_h], ts[mask_h])]), np.asarray([f"{a}|{b}" for a, b in zip(pc[mask_h], ps[mask_h])]), sorted(set(f"{a}|{b}" for a in COLORS for b in SHAPES))), 4)
        out["suites"][name] = rec

    # geometry on base suite
    if "base" in pools:
        Xb = np.asarray(embeddings["base"], dtype=np.float32)
        Xbn = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-9)
        sim = Xbn @ Xbn.T
        D = 1.0 - sim
        meta_b = pools["base"].meta
        sb = np.asarray([m["shape"] for m in meta_b]); cb = np.asarray([m["color"] for m in meta_b]); comb = np.asarray([m["combo"] for m in meta_b])
        iu = np.triu_indices(len(Xb), 1)
        dvec = D[iu]
        def med(mask): return round(float(np.median(dvec[mask])), 4) if mask.any() else None
        same_s = (sb[iu[0]] == sb[iu[1]]); same_c = (cb[iu[0]] == cb[iu[1]]); same_k = (comb[iu[0]] == comb[iu[1]])
        geo = {
            "shape_same_med": med(same_s), "shape_diff_med": med(~same_s),
            "color_same_med": med(same_c), "color_diff_med": med(~same_c),
            "combo_same_med": med(same_k), "combo_diff_med": med(~same_k),
            "shape_auroc_score_-cos": round(_auroc_scores(-dvec[same_s], -dvec[~same_s]), 4),
            "color_auroc_score_-cos": round(_auroc_scores(-dvec[same_c], -dvec[~same_c]), 4),
        }
        if include_clustering:
            for attr, labels in (("shape", sb), ("color", cb)):
                cluster_ids, inertia = _kmeans(Xb, 4, restarts=5, seed=0)
                geo[f"kmeans4_{attr}_ari"] = round(adjusted_rand_index(cluster_ids.tolist(), labels.tolist()), 4)
                geo[f"kmeans4_{attr}_nmi"] = round(normalized_mutual_info(cluster_ids.tolist(), labels.tolist()), 4)
        out["geometry"] = geo
    return out


def shuffle_ablation_score(embeddings: dict[str, np.ndarray], pools: dict[str, ProbePool], seed: int = 0) -> dict:
    """Destroy feature-label correspondence by permuting every embedding column across test samples."""
    fit = pools["probe_fit"]
    Xf = np.asarray(embeddings["probe_fit"], dtype=np.float32)
    yroll = np.asarray([ROLL_BY_SHAPE[m["shape"]] for m in fit.meta])
    rprobe = ridge_probe_fit(Xf, yroll, ROLL_CLASSES, lam=1.0)
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("background_unseen", "size", "position"):
        if name not in pools:
            continue
        X = np.asarray(embeddings[name], dtype=np.float32).copy()
        for j in range(X.shape[1]):
            X[:, j] = X[rng.permutation(len(X)), j]
        troll = np.asarray([ROLL_BY_SHAPE[m["shape"]] for m in pools[name].meta])
        pred = ridge_probe_predict(rprobe, X)
        out[name] = round(_balanced_acc(troll, pred, ROLL_CLASSES), 4)
    vals = list(out.values())
    out["mean"] = round(float(np.mean(vals)), 4) if vals else None
    return out
