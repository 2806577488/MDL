"""Evaluation helpers for Q1-R2.2 conditions A/B/C and CTF-1 discovery."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ..q1.eval import evaluate_representation, shuffle_ablation_score
from ..q1.experience import flatten_bank
from ..q1.probes import build_q1_probe_pools, Q1_TEST_SUITES
from ..r1.perception import encode_frames
from ..r1.probes import ProbePool
from .regions import (
    ctf_crop_episode,
    ctf_crop_frame,
    mask_bbox,
    oracle_crop_frame,
    oracle_crop_probe_frame,
    oracle_probe_mask,
    oracle_truth_mask,
    region_metrics,
)

PRIMARY_FOUR = ("background", "size", "position", "rotation")
REGION_SUITES = ("base", "background", "size", "position", "rotation", "background_unseen", "occlusion", "noise")


def episode_pool(bank: list[dict], condition: str, name: str = "episode_test") -> ProbePool:
    if condition not in ("A_full_scene", "B_oracle_crop", "C_ctf1"):
        raise ValueError(condition)
    frames, meta = [], []
    for ep in bank:
        o = ep["oracle"]
        if condition == "A_full_scene":
            ep_frames = [ep["frames"][t] for t in range(len(ep["frames"]))]
        elif condition == "B_oracle_crop":
            ep_frames = [oracle_crop_frame(ep["frames"][t], o["truth"][t]) for t in range(len(ep["frames"]))]
        else:
            crops, _ = ctf_crop_episode(ep)
            ep_frames = crops
        for t in range(len(ep["frames"])):
            frames.append(ep_frames[t])
            meta.append({
                "episode_id": ep["episode_id"], "step": t, "shape": o["shape"], "color": o["color"],
                "combo": o["combo"], "radius": o["radius"], "angle": o["angle"], "split": ep["split"],
                "heldout_combo": o["heldout_combo"], "roll_px": o["roll_px"],
                "held": bool(ep["sensors"][t][2] > 0.5),
            })
    return ProbePool(name=name, frames=np.stack(frames).astype(np.uint8), meta=meta)


def condition_probe_frames(condition: str, probe: ProbePool) -> np.ndarray:
    if condition == "A_full_scene":
        return np.asarray(probe.frames, dtype=np.uint8)
    if condition == "B_oracle_crop":
        return np.stack([oracle_crop_probe_frame(f, m) for f, m in zip(probe.frames, probe.meta)], axis=0).astype(np.uint8)
    if condition == "C_ctf1":
        return np.stack([ctf_crop_frame(f).crop for f in probe.frames], axis=0).astype(np.uint8)
    raise ValueError(condition)


def build_condition_pools(condition: str, offset: int, bank: list[dict]) -> dict[str, ProbePool]:
    base = build_q1_probe_pools(n_per_combo=10, seed_offset=int(offset))
    out = {k: ProbePool(name=k, frames=condition_probe_frames(condition, p), meta=list(p.meta)) for k, p in base.items()}
    out["episode"] = episode_pool(bank, condition, name="episode")
    return out


def encode_pools(model, pools: dict[str, ProbePool], device: str) -> dict[str, np.ndarray]:
    model.eval()
    return {k: encode_frames(model, p.frames, device=device, batch_size=128) for k, p in pools.items()}


def evaluate_pools(model, pools: dict[str, ProbePool], device: str) -> dict:
    emb = encode_pools(model, pools, device)
    rep = evaluate_representation(emb, pools, include_clustering=True)
    shuf = shuffle_ablation_score(emb, pools)
    return {"metrics": rep, "roll_feature_shuffle": shuf}


def aggregate_metric(rep: dict, suite: str, key: str) -> float:
    return float(rep["suites"][suite][key])


def mean_seed_metrics(metric_dicts: list[dict]) -> dict:
    """Mean over seeds for the fields referenced by the protocol gates."""
    def m(rep, suite, key):
        return float(rep["suites"][suite][key])
    suites = {s: {} for s in ("base", "background", "size", "position", "rotation", "background_unseen", "noise", "occlusion", "episode")}
    for s in suites:
        for k in ("shape_ba", "color_ba", "both_ba", "roll_ba", "knn_shape_ba", "knn_color_ba", "retrieval_combo_top1"):
            vals = []
            for rep in metric_dicts:
                if s in rep["suites"] and k in rep["suites"][s]:
                    vals.append(float(rep["suites"][s][k]))
            if vals:
                suites[s][k] = round(float(np.mean(vals)), 4)
    geo = {}
    for k in ("shape_auroc_score_-cos", "color_auroc_score_-cos", "kmeans4_shape_ari", "kmeans4_shape_nmi", "kmeans4_color_ari", "kmeans4_color_nmi"):
        vals = [float(rep["geometry"][k]) for rep in metric_dicts if "geometry" in rep and k in rep["geometry"]]
        if vals:
            geo[k] = round(float(np.mean(vals)), 4)
    geo["effective_rank"] = round(float(np.mean([rep["embedding_stats"]["effective_rank_probe_fit"] for rep in metric_dicts])), 4)
    return {"suites": suites, "geometry": geo}


def _stats(vals):
    vals = [float(v) for v in vals if np.isfinite(v)]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": len(vals), "mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
        "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4),
    }


def _corr(a, b) -> float:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_ctf_regions(pools: dict[str, ProbePool], bank: list[dict]) -> dict:
    """Oracle-scored CTF-1 region quality on probe pools and continuous episodes."""
    out = {"format": "mdl-q1-r2.2-ctf1-region-eval-v1", "suites": {}, "probe_primary": {}, "episode_tracking": {}}
    for suite in REGION_SUITES:
        if suite not in pools:
            continue
        rows = []
        for f, m in zip(pools[suite].frames, pools[suite].meta):
            prop = ctf_crop_frame(f)
            target = oracle_probe_mask(f, m)
            r = region_metrics(prop.mask, target)
            r.update({"valid": bool(prop.valid), "candidate_count": int(prop.candidate_count), "selection": prop.selection})
            rows.append(r)
        out["suites"][suite] = {
            "n": len(rows),
            "iou_mean": round(float(np.mean([r["iou"] for r in rows])), 4),
            "iou_median": round(float(np.median([r["iou"] for r in rows])), 4),
            "recall_mean": round(float(np.mean([r["recall"] for r in rows])), 4),
            "precision_mean": round(float(np.mean([r["precision"] for r in rows])), 4),
            "valid_rate": round(float(np.mean([r["valid"] for r in rows])), 4),
            "center_abs_err_px_mean": round(float(np.nanmean([r["center_abs_err_px"] for r in rows])), 4),
            "center_abs_err_px_median": round(float(np.nanmedian([r["center_abs_err_px"] for r in rows])), 4),
            "selection_counts": dict(Counter(r["selection"] for r in rows)),
        }
    prim = ("base", "background", "size", "position")
    out["probe_primary"] = {
        "suites": list(prim),
        "iou_mean": round(float(np.mean([out["suites"][s]["iou_mean"] for s in prim])), 4),
        "recall_mean": round(float(np.mean([out["suites"][s]["recall_mean"] for s in prim])), 4),
    }
    # Continuous episode tracking with causal history inside each episode.
    rows = []
    consec_ious = []
    occ_rows, after_occ_rows = [], []
    for ep in bank:
        crops, props = ctf_crop_episode(ep)
        prev_pred = None
        occluded_prev = False
        for t, (p, tr) in enumerate(zip(props, ep["oracle"]["truth"])):
            full = oracle_truth_mask(tr)
            occ = np.zeros_like(full, dtype=bool)
            for x0, y0, x1, y1, _rgb in tr.get("occluders", []):
                occ[y0:y1, x0:x1] = True
            target = full & ~occ
            rm = region_metrics(p.mask, target)
            pm = mask_bbox(p.mask); tm = mask_bbox(target if target.any() else full)
            if pm is not None and tm is not None:
                px, py = (pm[0] + pm[2] - 1) / 2.0, (pm[1] + pm[3] - 1) / 2.0
                tx, ty = (tm[0] + tm[2] - 1) / 2.0, (tm[1] + tm[3] - 1) / 2.0
            else:
                px = py = tx = ty = float("nan")
            row = {**rm, "pred_cx": px, "pred_cy": py, "true_cx": tx, "true_cy": ty, "occluded": bool(occ.any()), "valid": bool(p.valid)}
            rows.append(row)
            if prev_pred is not None:
                consec_ious.append(region_metrics(p.mask, prev_pred)["iou"])
            if occ.any():
                occ_rows.append(row)
            if occluded_prev and not occ.any() and target.any():
                after_occ_rows.append(row)
            occluded_prev = bool(occ.any())
            prev_pred = p.mask if p.valid else prev_pred
    xs_p = [r["pred_cx"] for r in rows]; xs_t = [r["true_cx"] for r in rows]
    ys_p = [r["pred_cy"] for r in rows]; ys_t = [r["true_cy"] for r in rows]
    # flatten x/y pairs for a single correlation number; also report per-axis
    flat_p = np.asarray([v for r in rows for v in (r["pred_cx"], r["pred_cy"]) if np.isfinite(v)])
    flat_t = np.asarray([v for r in rows for v in (r["true_cx"], r["true_cy"]) if np.isfinite(v)])
    min_len = min(len(flat_p), len(flat_t))
    out["episode_tracking"] = {
        "n_frames": len(rows),
        "valid_rate": round(float(np.mean([r["valid"] for r in rows])), 4),
        "iou_mean": round(float(np.mean([r["iou"] for r in rows])), 4),
        "iou_median": round(float(np.median([r["iou"] for r in rows])), 4),
        "recall_mean": round(float(np.mean([r["recall"] for r in rows])), 4),
        "precision_mean": round(float(np.mean([r["precision"] for r in rows])), 4),
        "center_mae_px_mean": round(float(np.nanmean([r["center_abs_err_px"] for r in rows])), 4),
        "center_mae_px_median": round(float(np.nanmedian([r["center_abs_err_px"] for r in rows])), 4),
        "center_corr_flattened": round(_corr(flat_p[:min_len], flat_t[:min_len]), 4),
        "center_corr_x": round(_corr(xs_p, xs_t), 4),
        "center_corr_y": round(_corr(ys_p, ys_t), 4),
        "consecutive_pred_iou_mean": round(float(np.mean(consec_ious)), 4) if consec_ious else None,
        "occluded_frames": len(occ_rows),
        "occluded_iou_mean": round(float(np.mean([r["iou"] for r in occ_rows])), 4) if occ_rows else None,
        "after_occlusion_frames": len(after_occ_rows),
        "after_occlusion_iou_mean": round(float(np.mean([r["iou"] for r in after_occ_rows])), 4) if after_occ_rows else None,
        "after_occlusion_recall_mean": round(float(np.mean([r["recall"] for r in after_occ_rows])), 4) if after_occ_rows else None,
    }
    return out


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
