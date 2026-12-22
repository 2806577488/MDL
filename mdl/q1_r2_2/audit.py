"""Q1-R2.2 baseline reproduction and experience/data audit (read-only for Q1)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from ..q1.env import ROLL_PX
from ..q1.eval import (
    ROLL_BY_SHAPE,
    ROLL_CLASSES,
    _auroc_scores,
    _kmeans,
    evaluate_representation,
    load_q1_encoder,
    shuffle_ablation_score,
)
from ..q1.experience import (
    Q1_TEST_SEEDS,
    Q1_TRAIN_SEEDS,
    Q1_VAL_SEEDS,
    budget_summary,
    generate_q1_bank,
    summarize_q1_bank,
)
from ..q1.probes import build_q1_probe_pools
from ..r1.perception import encode_frames
from ..world import EXTENT_FACTOR, SHAPES, shape_mask
from .stats import balanced_accuracy, cramers_v, summarize

KEY_SUITES = ("base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion", "episode_test")
BASELINE_SEEDS = (1101, 1102, 1103, 1104, 1105)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_state(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _truth_arrays(truth: dict):
    objs = truth["objects"]
    if len(objs) != 1:
        raise ValueError(f"Q1-R2.2 baseline audit expects one object, got {len(objs)}")
    o = objs[0]
    return o["shape"], int(o["radius"]), float(o["x"]), float(o["y"]), float(o["angle"])


def oracle_object_mask(truth: dict) -> np.ndarray:
    shape, r, x, y, ang = _truth_arrays(truth)
    return shape_mask(shape, r, x, y, ang)


def _visible_and_occluder_masks(truth: dict) -> tuple[np.ndarray, np.ndarray]:
    mask = oracle_object_mask(truth)
    occ = np.zeros_like(mask, dtype=bool)
    for x0, y0, x1, y1, _rgb in truth.get("occluders", []):
        occ[y0:y1, x0:x1] = True
    return mask & ~occ, occ


def _bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return float(inter / union) if union else 1.0


def _agg(values) -> dict:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(float(np.mean(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def reload_baseline(repo: Path, device: str = "cuda") -> dict:
    """Reload all five frozen Q1-R2.1 D checkpoints and recompute their test metrics."""
    import torch

    bank = generate_q1_bank("test")
    pools = {k: v for k, v in build_q1_probe_pools(n_per_combo=10, seed_offset=0).items()}
    frames, meta = [], []
    for ep in bank:
        o = ep["oracle"]
        for t in range(len(ep["frames"])):
            frames.append(ep["frames"][t])
            meta.append({
                "episode_id": ep["episode_id"], "step": t, "shape": o["shape"], "color": o["color"],
                "combo": o["combo"], "radius": o["radius"], "angle": o["angle"], "split": ep["split"],
                "heldout_combo": o["heldout_combo"], "roll_px": o["roll_px"],
                "held": bool(ep["sensors"][t][2] > 0.5),
            })
    from ..r1.probes import ProbePool
    pools["episode_test"] = ProbePool(name="episode_test", frames=np.stack(frames).astype(np.uint8), meta=meta)
    agg_path = repo / "runs/q1/q1_aggregate.json"
    q1_agg = json.loads(agg_path.read_text(encoding="utf-8")) if agg_path.exists() else {}
    per_seed: dict[str, Any] = {}
    metric_rows: dict[str, list[float]] = defaultdict(list)
    for seed in BASELINE_SEEDS:
        sdir = repo / f"runs/q1/formal/S3_SIL/seed-{seed}"
        cfg_path = sdir / "config.json"
        ckpt_path = sdir / "D_online.pt"
        saved_path = sdir / "metrics_D.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        model, ck, chosen_device = load_q1_encoder(ckpt_path, device=device)
        expected_cfg_ok = (
            cfg.get("candidate") == "S3_SIL"
            and int(cfg.get("steps")) == 900
            and int(cfg.get("batch_size")) == 64
            and float(cfg.get("lr")) == 1e-3
            and float(cfg.get("weight_decay")) == 1e-4
            and int(cfg.get("seed")) == seed
        )
        ec = ck["encoder_config"]
        enc_ok = (
            tuple(ec["channels"]) == (32, 64, 96, 128)
            and int(ec["embed_dim"]) == 64
            and int(ec["hidden_dim"]) == 256
            and int(ec["num_actions"]) == 11
            and int(ec["seed"]) == seed
            and int(ec["steps"]) == 900
            and int(ec["batch_size"]) == 64
            and float(ec["rec_weight"]) == 0.0
            and float(ec["action_weight"]) == 0.0
        )
        emb = {name: encode_frames(model, pool.frames, device=chosen_device, batch_size=128) for name, pool in pools.items()}
        rep = evaluate_representation(emb, pools, include_clustering=True)
        shuf = shuffle_ablation_score(emb, pools)
        # Exact comparison to the preserved Q1 metrics (rounded to 4 decimals in JSON).
        max_diff = 0.0
        n_compared = 0
        diffs = []
        for suite in KEY_SUITES:
            for key, val in saved["metrics"]["suites"][suite].items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    new = rep["suites"][suite].get(key)
                    if isinstance(new, (int, float)):
                        d = abs(float(new) - float(val))
                        max_diff = max(max_diff, d)
                        n_compared += 1
                        if d > 1e-4 + 1e-9:
                            diffs.append(f"suites.{suite}.{key}: {val} -> {new}")
        for key, val in saved["metrics"].get("geometry", {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                new = rep["geometry"].get(key)
                if isinstance(new, (int, float)):
                    d = abs(float(new) - float(val))
                    max_diff = max(max_diff, d)
                    n_compared += 1
                    if d > 1e-4 + 1e-9:
                        diffs.append(f"geometry.{key}: {val} -> {new}")
        for key, val in saved.get("roll_feature_shuffle", {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                new = shuf.get(key)
                if isinstance(new, (int, float)):
                    d = abs(float(new) - float(val))
                    max_diff = max(max_diff, d)
                    n_compared += 1
                    if d > 1e-4 + 1e-9:
                        diffs.append(f"roll_shuffle.{key}: {val} -> {new}")
        for suite in KEY_SUITES:
            metric_rows[f"{suite}.shape_ba"].append(rep["suites"][suite]["shape_ba"])
            metric_rows[f"{suite}.color_ba"].append(rep["suites"][suite]["color_ba"])
            metric_rows[f"{suite}.retrieval_combo_top1"].append(rep["suites"][suite]["retrieval_combo_top1"])
        metric_rows["geometry.shape_auroc"].append(rep["geometry"]["shape_auroc_score_-cos"])
        metric_rows["geometry.shape_ari"].append(rep["geometry"]["kmeans4_shape_ari"])
        metric_rows["geometry.effective_rank"].append(rep["embedding_stats"]["effective_rank_probe_fit"])
        metric_rows["roll_shuffle.mean"].append(shuf["mean"])
        per_seed[str(seed)] = {
            "config_ok": bool(expected_cfg_ok),
            "encoder_config_ok": bool(enc_ok),
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "config_sha256": _sha256_file(cfg_path),
            "state_sha256": _hash_state(ck["encoder_state"]),
            "chosen_device": chosen_device,
            "torch": torch.__version__,
            "n_metrics_compared": n_compared,
            "max_abs_metric_diff": round(max_diff, 8),
            "mismatches": diffs,
            "recomputed": rep,
            "roll_feature_shuffle": shuf,
        }
    aggs = {k: summarize(v) for k, v in metric_rows.items()}
    # Reconcile the aggregate means against the preserved q1 aggregate file where possible.
    aggregate_comparison = {}
    for suite in KEY_SUITES:
        for key in ("shape_ba", "color_ba", "retrieval_combo_top1"):
            saved_block = q1_agg.get("D", {}).get("suites", {}).get(suite, {}).get(key)
            if saved_block and saved_block.get("mean") is not None:
                aggregate_comparison[f"{suite}.{key}"] = {
                    "saved_mean": saved_block["mean"],
                    "recomputed_mean": aggs[f"{suite}.{key}"]["mean"],
                    "abs_diff": round(abs(saved_block["mean"] - aggs[f"{suite}.{key}"]["mean"]), 6),
                }
    return {
        "format": "mdl-q1-r2.2-baseline-reload-v1",
        "candidate": "S3_SIL",
        "checkpoint_kind": "D_online (formal Q1-R2.1)",
        "seeds": list(BASELINE_SEEDS),
        "probe_offset": 0,
        "per_seed": per_seed,
        "aggregates": aggs,
        "aggregate_comparison": aggregate_comparison,
        "all_configs_ok": all(v["config_ok"] and v["encoder_config_ok"] for v in per_seed.values()),
        "all_metrics_reproduced_within_1e4": all(not v["mismatches"] and v["max_abs_metric_diff"] <= 1e-4 + 1e-9 for v in per_seed.values()),
        "max_abs_metric_diff_all": max(v["max_abs_metric_diff"] for v in per_seed.values()),
        "n_metrics_compared_total": sum(v["n_metrics_compared"] for v in per_seed.values()),
    }


def _shape_geometry() -> dict:
    out = {"fixed_center_radius": {}, "pair_iou_at_angle0": {}, "area_by_condition": {}}
    base = {s: shape_mask(s, 7, 40.0, 40.0, 0.0) for s in SHAPES}
    for s, m in base.items():
        b = _bbox(m)
        out["pair_iou_at_angle0"][s] = {
            "area_px": int(m.sum()), "bbox_xyxy": b,
            "bbox_w": int(b[2] - b[0]), "bbox_h": int(b[3] - b[1]),
        }
    for i, a in enumerate(SHAPES):
        for b in SHAPES[i + 1:]:
            out["pair_iou_at_angle0"][f"{a}__{b}"] = round(_iou(base[a], base[b]), 4)
    for s in SHAPES:
        out["area_by_condition"][s] = {}
        for r in (4, 5, 6, 7, 8, 9, 10, 11):
            for ang in (0.0, 30.0, 60.0, 90.0):
                m = shape_mask(s, r, 40.0, 40.0, ang)
                out["area_by_condition"][s][f"r{r}_a{int(ang)}"] = int(m.sum())
    return out


def audit_bank(bank: list[dict], split: str) -> dict:
    areas_full, areas_visible, area_ratios, bboxes = [], [], [], []
    frame_hashes = []
    changed_rows = []
    step_rows = []
    iou_full_steps, iou_visible_steps = [], []
    center_steps, angle_changes, radius_changes = [], 0, 0
    roll_rows = []
    occlusion_frames = 0
    touched_edge = 0
    by_shape_area = defaultdict(list)
    by_radius_area = defaultdict(list)
    by_shape_motion = defaultdict(list)
    by_bg = Counter()
    bg_change_episodes = 0
    action_object_motion = defaultdict(lambda: {"n": 0, "moved": 0, "changed_pixels": []})
    prev_masks = None
    object_px_changed_by_class = Counter()
    for ep in bank:
        truth = ep["oracle"]["truth"]
        n_frames = len(truth)
        ep_masks = []
        ep_visible = []
        for t, tr in enumerate(truth):
            shape, r, x, y, ang = _truth_arrays(tr)
            m = oracle_object_mask(tr)
            vis, occ = _visible_and_occluder_masks(tr)
            ep_masks.append(m)
            ep_visible.append(vis)
            af = int(m.sum()); av = int(vis.sum())
            areas_full.append(af); areas_visible.append(av); area_ratios.append(av / max(af, 1))
            by_shape_area[shape].append(af)
            by_radius_area[str(r)].append(af)
            b = _bbox(m); bboxes.append(b)
            touched_edge += int(b[0] <= 1 or b[1] <= 1 or b[2] >= 79 or b[3] >= 79)
            occlusion_frames += int(occ.any())
            by_bg[tr["bg_name"]] += 1
            frame_hashes.append(hashlib.sha1(ep["frames"][t].tobytes()).hexdigest())
        if any(e.get("type") == "background" for e in ep.get("external_changes", [])):
            bg_change_episodes += 1
        # per-action step audit: frames[t] -> frames[t+1] after action t
        for t in range(n_frames - 1):
            t0, t1 = truth[t], truth[t + 1]
            s0, r0, x0, y0, a0 = _truth_arrays(t0)
            s1, r1, x1, y1, a1 = _truth_arrays(t1)
            m0, m1 = ep_masks[t], ep_masks[t + 1]
            v0, v1 = ep_visible[t], ep_visible[t + 1]
            dc = math.hypot(x1 - x0, y1 - y0)
            da = abs(((a1 - a0 + 180.0) % 360.0) - 180.0)
            dr = abs(r1 - r0)
            mu = m0 | m1
            diff = np.abs(ep["frames"][t + 1].astype(np.int16) - ep["frames"][t].astype(np.int16)).max(axis=2) > 3
            obj_px = int((diff & mu).sum())
            bg_px = int((diff & ~mu).sum())
            global_view = (t0["bg_rgb"] != t1["bg_rgb"]) or (t0.get("occluders", []) != t1.get("occluders", []))
            if obj_px and not bg_px:
                cls = "foreground_only"
            elif obj_px and bg_px:
                cls = "both_foreground_and_background"
            elif bg_px:
                cls = "background_only_or_global"
            else:
                cls = "no_change"
            object_px_changed_by_class[cls] += 1
            changed_rows.append({
                "n_changed": int(diff.sum()), "changed_frac": float(diff.mean()),
                "obj_changed": obj_px, "bg_changed": bg_px,
                "obj_share": float(obj_px / max(int(diff.sum()), 1)),
                "global_view_change": bool(global_view), "class": cls,
                "iou_full": _iou(m0, m1), "iou_visible": _iou(v0, v1),
            })
            iou_full_steps.append(_iou(m0, m1)); iou_visible_steps.append(_iou(v0, v1))
            center_steps.append(dc); angle_changes += int(da > 1e-6); radius_changes += int(dr > 0)
            action = int(ep["actions"][t])
            ev = ep["events"][t]
            moved = (dc > 1e-6 or da > 1e-6 or dr > 0)
            a = action_object_motion[str(action)]
            a["n"] += 1; a["moved"] += int(moved); a["changed_pixels"].append(int(diff.sum()))
            by_shape_motion[s0].append(dc)
            if ev.get("action_name") == "roll" and ev.get("roll", {}).get("result") == "rolled":
                roll_rows.append({
                    "shape": s0, "radius": r0, "displacement_px": dc,
                    "canonical_px": float(ROLL_PX[s0]), "matches_canonical": abs(dc - float(ROLL_PX[s0])) < 0.1,
                    "iou": _iou(m0, m1), "changed_pixels": int(diff.sum()),
                })
            step_rows.append({"displacement_px": dc, "dradius": dr, "dangle": da, "moved": moved})
    return {
        "budget": budget_summary(bank),
        "summary": summarize_q1_bank(bank),
        "occupancy": {
            "full_object_area_px": _agg(areas_full),
            "visible_object_area_px": _agg(areas_visible),
            "visible_over_full_area": _agg(area_ratios),
            "full_area_fraction_of_6400px": round(float(np.mean(areas_full) / 6400.0), 5),
            "visible_area_fraction_of_6400px": round(float(np.mean(areas_visible) / 6400.0), 5),
            "by_shape_full_area_px": {k: _agg(v) for k, v in by_shape_area.items()},
            "by_radius_full_area_px": {k: _agg(v) for k, v in by_radius_area.items()},
            "frames_with_occluder_active": int(occlusion_frames),
            "object_bbox_touches_within_1px_of_border": int(touched_edge),
        },
        "dynamics": {
            "steps_with_any_object_motion": int(sum(1 for r in step_rows if r["moved"])),
            "steps_total": len(step_rows),
            "center_displacement_px": _agg(center_steps),
            "steps_with_radius_change": int(radius_changes),
            "steps_with_angle_change": int(angle_changes),
            "consecutive_mask_iou_full": _agg(iou_full_steps),
            "consecutive_mask_iou_visible": _agg(iou_visible_steps),
            "changed_pixel_classes": dict(object_px_changed_by_class),
            "changed_pixel_rows": {
                "changed_pixels": _agg([r["n_changed"] for r in changed_rows]),
                "changed_fraction": _agg([r["changed_frac"] for r in changed_rows]),
                "object_changed_pixels": _agg([r["obj_changed"] for r in changed_rows]),
                "background_changed_pixels": _agg([r["bg_changed"] for r in changed_rows]),
                "object_share_of_changed": _agg([r["obj_share"] for r in changed_rows]),
                "steps_with_global_view_change": int(sum(1 for r in changed_rows if r["global_view_change"])),
            },
            "by_action": {
                k: {"n": v["n"], "moved": v["moved"], "moved_rate": round(v["moved"] / max(v["n"], 1), 4), "changed_pixels": _agg(v["changed_pixels"])}
                for k, v in sorted(action_object_motion.items(), key=lambda kv: int(kv[0]))
            },
            "center_displacement_by_shape_px": {k: _agg(v) for k, v in by_shape_motion.items()},
            "moved_rolls_by_shape": {
                s: {
                    "n": len(v := [r for r in roll_rows if r["shape"] == s]),
                    "displacement_px": _agg([r["displacement_px"] for r in v]),
                    "canonical_px": float(ROLL_PX[s]),
                    "fraction_exact_canonical": round(float(np.mean([r["matches_canonical"] for r in v])), 4) if v else None,
                    "iou": _agg([r["iou"] for r in v]),
                    "changed_pixels": _agg([r["changed_pixels"] for r in v]),
                } for s in SHAPES
            },
        },
        "episodes": {
            "n": len(bank),
            "n_with_background_change": int(bg_change_episodes),
            "n_with_occlusion": int(sum(1 for e in bank if e["oracle"]["occlusion"]["enabled"])),
            "n_with_lighting": int(sum(1 for e in bank if e["oracle"]["lighting"]["enabled"])),
            "single_object_track_id_values": sorted(set(int(o["track_id"]) for e in bank for tr in e["oracle"]["truth"] for o in tr["objects"])),
            "all_frames_same_object_track": all(len({int(o["track_id"]) for o in tr["objects"]}) == 1 for e in bank for tr in e["oracle"]["truth"]),
            "all_episodes_constant_shape_color": all(
                len({(o["shape"], o["color"]) for tr in e["oracle"]["truth"] for o in tr["objects"]}) == 1 for e in bank
            ),
            "backgrounds_observed": dict(by_bg),
        },
        "frame_hashes_sha1": frame_hashes,
    }


def data_audit(train: list[dict], val: list[dict], test: list[dict]) -> dict:
    audits = {"train": audit_bank(train, "train"), "val": audit_bank(val, "val"), "test": audit_bank(test, "test")}
    for split in ("train", "val", "test"):
        audits[split].pop("frame_hashes_sha1", None)
    # Frame-hash leak check across splits.
    frame_hash_lists = {}
    for split, bank in (("train", train), ("val", val), ("test", test)):
        frame_hash_lists[split] = [hashlib.sha1(ep["frames"][t].tobytes()).hexdigest() for ep in bank for t in range(len(ep["frames"]))]
    train_hashes, val_hashes, test_hashes = (set(frame_hash_lists[s]) for s in ("train", "val", "test"))
    leakage = {
        "seed_sets": {
            "train": [min(Q1_TRAIN_SEEDS), max(Q1_TRAIN_SEEDS)],
            "val": [min(Q1_VAL_SEEDS), max(Q1_VAL_SEEDS)],
            "test": [min(Q1_TEST_SEEDS), max(Q1_TEST_SEEDS)],
            "overlap_train_val": len(set(Q1_TRAIN_SEEDS) & set(Q1_VAL_SEEDS)),
            "overlap_train_test": len(set(Q1_TRAIN_SEEDS) & set(Q1_TEST_SEEDS)),
            "overlap_val_test": len(set(Q1_VAL_SEEDS) & set(Q1_TEST_SEEDS)),
        },
        "unique_frame_hashes": {s: len(set(v)) for s, v in frame_hash_lists.items()},
        "cross_split_identical_frames": {
            "train_val": len(train_hashes & val_hashes),
            "train_test": len(train_hashes & test_hashes),
            "val_test": len(val_hashes & test_hashes),
        },
        "combos": {
            "train": sorted({e["oracle"]["combo"] for e in train}),
            "val": sorted({e["oracle"]["combo"] for e in val}),
            "test": sorted({e["oracle"]["combo"] for e in test}),
            "train_n": len({e["oracle"]["combo"] for e in train}),
            "val_n": len({e["oracle"]["combo"] for e in val}),
            "test_n": len({e["oracle"]["combo"] for e in test}),
            "heldout_only_in_val_test": sorted({e["oracle"]["combo"] for e in val + test} - {e["oracle"]["combo"] for e in train}),
        },
    }
    # Descriptor-vs-label association (episode level) on the learner-independent metadata.
    assoc = {}
    for split, bank in (("train", train), ("val", val), ("test", test)):
        shapes = [e["oracle"]["shape"] for e in bank]
        colors = [e["oracle"]["color"] for e in bank]
        init_bg = [e["oracle"]["initial_truth"]["bg_name"] for e in bank]
        radii = [str(e["oracle"]["initial_truth"]["objects"][0]["radius"]) for e in bank]
        angles = [str(e["oracle"]["initial_truth"]["objects"][0]["angle"]) for e in bank]
        attached = [str(e["oracle"]["initial_truth"]["holding"]) for e in bank]
        assoc[split] = {
            "cramers_v_shape_vs_initial_background": round(cramers_v(shapes, init_bg), 4),
            "cramers_v_color_vs_initial_background": round(cramers_v(colors, init_bg), 4),
            "cramers_v_shape_vs_initial_radius": round(cramers_v(shapes, radii), 4),
            "cramers_v_color_vs_initial_radius": round(cramers_v(colors, radii), 4),
            "cramers_v_shape_vs_initial_angle": round(cramers_v(shapes, angles), 4),
            "cramers_v_shape_vs_initial_holding": round(cramers_v(shapes, attached), 4),
            "cramers_v_color_vs_initial_holding": round(cramers_v(colors, attached), 4),
        }
    # Probe pools: metadata-only shortcuts (descriptor is balanced by construction).
    probes = build_q1_probe_pools(n_per_combo=10, seed_offset=0)
    probe_assoc = {}
    for name in ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion"):
        p = probes[name]
        sh = [m["shape"] for m in p.meta]; co = [m["color"] for m in p.meta]
        bgs = [m["background"] for m in p.meta]; rs = [str(m["radius"]) for m in p.meta]; angs = [str(m["angle"]) for m in p.meta]
        probe_assoc[name] = {
            "cramers_v_shape_vs_background": round(cramers_v(sh, bgs), 4),
            "cramers_v_shape_vs_radius": round(cramers_v(sh, rs), 4),
            "cramers_v_shape_vs_angle": round(cramers_v(sh, angs), 4),
            "cramers_v_color_vs_background": round(cramers_v(co, bgs), 4),
            "cramers_v_color_vs_radius": round(cramers_v(co, rs), 4),
        }
    return {
        "format": "mdl-q1-r2.2-data-audit-v1",
        "per_split": audits,
        "shape_geometry": _shape_geometry(),
        "leakage_and_shortcuts": leakage,
        "metadata_label_association": assoc,
        "probe_metadata_label_association": probe_assoc,
        "qualitative_findings": [
            "Q1 is a single-object episode stream: track_id is always one and every frame of an episode belongs to the same object by construction. This makes persistence easy in one sense (no distractor identity ambiguity), but does not prove that any learner represents it.",
            "The learner-facing encoder in Q1-R2.1 received raw frames only; track_id/shape/color/bbox/radius/roll_px remained in oracle.",
            "The crop upper bound is an oracle diagnostic and must never be used as a zero-supervision candidate.",
        ],
    }
