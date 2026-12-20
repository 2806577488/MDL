#!/usr/bin/env python
"""Q3: cognitive uncertainty, known-unknown ledger and calibration on OPAL features.

Run from the MDL directory with the bundled Python (numpy + Pillow only):

    python tools/q3_calibration.py --out runs/q3/q3_calibration_results.json

This experiment is deliberately *only* on the frozen Phase 0D OPAL
hand-engineered colour / silhouette features.  It is NOT on the R2 learnable
representation.  Seeds are all new and disjoint from the Phase 0D / R1 pools:

    base training (stage1, 300 steps) : 3101
    label-mapping pool (stage1)       : 3201
    stage2 label-mapping pool         : 3203
    validation detection pools        : 3301, 3302
    validation scheduling streams     : 3311, 3312
    test detection pools              : 3401, 3402, 3403
    test scheduling streams           : 3501, 3502, 3503
    final stage2 test pool            : 3414
    active-EIG training (all 9 combos): 3601  (900 steps)
    active observation pool           : 3701  (40 per combo = 360)
    active validation trial seeds     : 3801, 3802
    active test trial seeds           : 3901, 3902, 3903
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.evaluation.metrics import best_label_mapping  # noqa: E402
from mdl.phase0d.eval import eval_pool_spec, make_balanced_pool  # noqa: E402
from mdl.phase0d.features import ObjectFeatures, single_object_features  # noqa: E402
from mdl.phase0d.opal import OpalConfig  # noqa: E402
from mdl.phase0d.streams import (  # noqa: E402
    HELDOUT_COMBO,
    STAGE1_COMBOS,
    STAGE2_ALL_COMBOS,
    VARIATION_RADII,
    ConceptStream,
    ObjectStreamSpec,
    SchedulingStream,
    Segment,
)
from mdl.q3.calibration import (  # noqa: E402
    EIG_PROBE_POLICIES,
    ProbeConfig,
    auroc,
    bootstrap_ci,
    classification_metrics,
    ece_mce,
    eig_contrast,
    entropy,
    mean_std,
    run_probe_trial,
    softmax,
    summarize_probe_rows,
    threshold_at_fpr,
    wilson_ci,
    EIGProbeEnv,
)
from mdl.q3.uncertainty import UncertaintyConfig, UncertaintyOPAL  # noqa: E402

# ---------------------------------------------------------------------------
# seed / protocol constants (new, disjoint from all Phase 0D and R1 seeds)
# ---------------------------------------------------------------------------
TRAIN_SEED = 3101
TRAIN_STEPS = 300
LABEL_SEED = 3201
STAGE2_MAP_SEED = 3203
VAL_POOL_SEEDS = (3301, 3302)
VAL_STREAM_SEEDS = (3311, 3312)
TEST_POOL_SEEDS = (3401, 3402, 3403)
TEST_STREAM_SEEDS = (3501, 3502, 3503)
FINAL_EVAL_SEED = 3414
ACTIVE_TRAIN_SEED = 3601
ACTIVE_TRAIN_STEPS = 900
ACTIVE_OBS_SEED = 3701
ACTIVE_OBS_PER_COMBO = 40
ACTIVE_VAL_SEEDS = (3801, 3802)
ACTIVE_TEST_SEEDS = (3901, 3902, 3903)
ACTIVE_TRIALS_PER_SEED = 300
TARGET_FPR = 0.05
BOOTSTRAP_SEED = 12345

DET_CATEGORIES = ("known", "slight", "noise", "novel_combo", "novel_color", "novel_shape")
NEG_CATEGORIES = ("known", "slight")
POS_CATEGORIES = ("noise", "novel_color", "novel_shape")
SCORE_NAMES = ("novelty_max", "energy", "entropy_softmax", "nearest_dispersion")
VAL_COUNTS = {"known": 60, "slight": 60, "noise": 60, "novel_combo": 90, "novel_color": 45, "novel_shape": 45}
TEST_COUNTS = {"known": 80, "slight": 80, "noise": 80, "novel_combo": 120, "novel_color": 60, "novel_shape": 60}
GRID_CONFIRM = (2, 3, 4)
GRID_TOL = (0.4, 0.5, 0.65)
GRID_WINDOW = (20, 30, 45)
ACTIVE_CS_GRID = (0.95, 0.99)
ACTIVE_ES_GRID = (1e-3, 1e-2)
ACTIVE_MAX_STEPS = 4
ACTIVE_ENTROPY_STOP = 1e-3


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def _specs() -> dict:
    return {
        "known": ObjectStreamSpec(combos=STAGE1_COMBOS),
        "slight": ObjectStreamSpec(
            combos=STAGE1_COMBOS, radii=VARIATION_RADII, color_jitter=12, noise_sigma=4.0
        ),
        "noise": ObjectStreamSpec(combos=STAGE1_COMBOS, color_jitter=45, noise_sigma=4.0),
        "novel_combo": ObjectStreamSpec(combos=(HELDOUT_COMBO,)),
        "novel_color": ObjectStreamSpec(combos=(("green", "circle"), ("green", "square"))),
        "novel_shape": ObjectStreamSpec(combos=(("red", "triangle"), ("blue", "triangle"))),
    }


def _build_det_pools(seeds, counts, tag: str) -> dict:
    specs = _specs()
    pools = {}
    for seed in seeds:
        for cat in DET_CATEGORIES:
            pools[(seed, cat)] = make_balanced_pool(specs[cat], seed, counts[cat], f"q3_{tag}_{cat}")
    return pools


# ---------------------------------------------------------------------------
# MDL toy: prequential predictive code length under a Gaussian prototype coder
# ---------------------------------------------------------------------------
def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + float(np.log(np.sum(np.exp(a - m))))


def mdl_nll_components(learner: UncertaintyOPAL, feat: ObjectFeatures) -> dict | None:
    """Prequential NLL (nats) of colour / shape under a Gaussian prototype mixture.

    Mixture components = OPAL prototype centres, weights = inner counts,
    isotropic bandwidth = 0.5 * tolerance (fixed design constant).  Higher =
    more bits to code the observation.  This is a toy prequential code-length
    diagnostic, not a full MDL comparison across model classes.
    """
    inner = learner.inner
    if len(inner.color_protos) == 0 or len(inner.shape_protos) == 0:
        return None
    out = {}
    for attr, protos, counts, tol in (
        ("color", inner.color_protos, inner.color_counts, inner.cfg.color_tol),
        ("shape", inner.shape_protos, inner.shape_counts, inner.cfg.shape_tol),
    ):
        x = np.asarray(getattr(feat, attr), dtype=np.float64)
        mu = protos.astype(np.float64)
        d = mu.shape[1]
        bw = 0.5 * float(tol)
        d2 = ((mu - x[None, :]) ** 2).sum(axis=1)
        w = counts.astype(np.float64) / counts.sum()
        logp_k = (
            np.log(np.maximum(w, 1e-300))
            - 0.5 * d * math.log(2.0 * math.pi * bw * bw)
            - 0.5 * d2 / (bw * bw)
        )
        out[attr] = float(-_logsumexp(logp_k))
    return out


# ---------------------------------------------------------------------------
# unknown-detection scores
# ---------------------------------------------------------------------------
def score_features(learner: UncertaintyOPAL, feat: ObjectFeatures) -> dict:
    inner = learner.inner
    a = inner.assign(feat)
    tc, ts = float(inner.cfg.color_tol), float(inner.cfg.shape_tol)
    if a["color_idx"] is None or a["shape_idx"] is None:
        return {"novelty_max": 1e6, "energy": 1e6, "entropy_softmax": 1e6, "nearest_dispersion": 0.0}
    dc = np.linalg.norm(inner.color_protos.astype(np.float64) - feat.color[None, :], axis=1) / tc
    ds = np.linalg.norm(inner.shape_protos.astype(np.float64) - feat.shape[None, :], axis=1) / ts
    rc_min, rs_min = float(dc.min()), float(ds.min())
    novelty = max(rc_min, rs_min)
    # soft-min energy: -log(0.5 exp(-rc^2/2) + 0.5 exp(-rs^2/2))
    energy = float(math.log(2.0) - np.logaddexp(-0.5 * rc_min * rc_min, -0.5 * rs_min * rs_min))
    hc = entropy(softmax(-0.5 * dc * dc))
    hs = entropy(softmax(-0.5 * ds * ds))
    ci, si = int(a["color_idx"]), int(a["shape_idx"])
    disp = max(
        learner.color_stats[ci].rms_dispersion / tc,
        learner.shape_stats[si].rms_dispersion / ts,
    )
    return {
        "novelty_max": float(novelty),
        "energy": energy,
        "entropy_softmax": float(hc + hs),
        "nearest_dispersion": float(disp),
    }


def _arrays(samples: list[dict]) -> dict:
    return {name: np.asarray([s[name] for s in samples], dtype=np.float64) for name in SCORE_NAMES}


def _det_scores_for(learner, pools, seeds, categories=DET_CATEGORIES):
    out = {}
    for seed in seeds:
        for cat in categories:
            pool = pools[(seed, cat)]
            out[(seed, cat)] = _arrays([score_features(learner, f) for f in pool.features])
    return out


# ---------------------------------------------------------------------------
# confidence calibration helpers
# ---------------------------------------------------------------------------
def _attr_eval(d: np.ndarray, tol: float, mapping: dict, true_name: str, T: float):
    z = -0.5 * (d / (T * tol)) ** 2
    p = softmax(z)
    pred_idx = int(np.argmin(d))
    pred_name = mapping.get(pred_idx)
    if pred_name is None:
        return False, 0.0, 1e-12
    same = [j for j, nm in mapping.items() if nm == pred_name]
    conf = float(sum(p[j] for j in same))
    true_ids = [j for j, nm in mapping.items() if nm == true_name]
    true_prob = float(sum(p[j] for j in true_ids)) if true_ids else 1e-12
    return bool(pred_name == true_name), conf, float(max(true_prob, 1e-12))


def _make_eval_items(learner: UncertaintyOPAL, pools, seeds, categories) -> list[dict]:
    inner = learner.inner
    items = []
    for seed in seeds:
        for cat in categories:
            pool = pools[(seed, cat)]
            for f, m in zip(pool.features, pool.meta):
                dc = np.linalg.norm(inner.color_protos.astype(np.float64) - f.color[None, :], axis=1)
                ds = np.linalg.norm(inner.shape_protos.astype(np.float64) - f.shape[None, :], axis=1)
                items.append(
                    {
                        "seed": seed,
                        "category": cat,
                        "dc": dc,
                        "ds": ds,
                        "tc": float(inner.cfg.color_tol),
                        "ts": float(inner.cfg.shape_tol),
                        "true_c": m["color"],
                        "true_s": m["shape"],
                    }
                )
    return items


def _eval_confidences(items, map_c, map_s, T):
    confs, corrs, nlls, cats = [], [], [], []
    for it in items:
        for attr, mapping in (("c", map_c), ("s", map_s)):
            ok, conf, tp = _attr_eval(it["d" + attr], it["t" + attr], mapping, it["true_" + attr], T)
            confs.append(conf)
            corrs.append(ok)
            nlls.append(-math.log(tp))
            cats.append(it["category"])
    return np.asarray(confs), np.asarray(corrs, dtype=bool), np.asarray(nlls, dtype=np.float64), np.asarray(cats)


def _map_prototypes(learner: UncertaintyOPAL, pool) -> tuple[dict, dict]:
    pc, ps = [], []
    for f in pool.features:
        a = learner.assign(f)
        pc.append(a["color_idx"] if a["color_idx"] is not None else -1)
        ps.append(a["shape_idx"] if a["shape_idx"] is not None else -1)
    mc = best_label_mapping(pc, [m["color"] for m in pool.meta])
    ms = best_label_mapping(ps, [m["shape"] for m in pool.meta])
    return mc, ms


# ---------------------------------------------------------------------------
# stream (scheduling) helpers
# ---------------------------------------------------------------------------
def build_stream_items(seed: int, n: int = 1200) -> tuple[list[dict], int]:
    stream = SchedulingStream(seed=seed, n=n)
    items = []
    missing = 0
    for i in range(n):
        frame, truth = stream.experience(i)
        f = single_object_features(frame)
        if f is None:
            missing += 1
            continue
        items.append({"index": i, "feat": f, "event_type": truth["event_type"]})
    return items, missing


def run_stream(base: UncertaintyOPAL, ucfg: UncertaintyConfig, items: list[dict], seed: int, track_nll: bool = False):
    learner = base.fresh_runtime(ucfg)
    decisions = []
    for i, it in enumerate(items):
        nll_before = None
        if track_nll and len(learner.inner.color_protos) > 0 and len(learner.inner.shape_protos) > 0:
            nll_before = mdl_nll_components(learner, it["feat"])
        res = learner.observe(it["feat"], step=i, raw_index=it["index"], source=f"sched:{seed}")
        d = {
            "i": i,
            "event_type": it["event_type"],
            "decision": res["decision"],
            "novelty": res["novelty"],
            "created_color": bool(res["created_color"]),
            "created_shape": bool(res["created_shape"]),
            "promoted": bool(res["promoted"]),
            "pending_count": int(res["pending_count"]),
        }
        if nll_before is not None:
            d["pre_color_nll"] = nll_before["color"]
            d["pre_shape_nll"] = nll_before["shape"]
        decisions.append(d)
    return learner, decisions


def _decision_counts(rows: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[r["decision"]] = out.get(r["decision"], 0) + 1
    return out


def stream_summary(learner: UncertaintyOPAL, decisions: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = {}
    for d in decisions:
        by_type.setdefault(d["event_type"], []).append(d)
    out = {"counts": {k: len(v) for k, v in by_type.items()}}
    noise = by_type.get("noise", [])
    false_events = sum(1 for d in noise if d["created_color"] or d["created_shape"])
    out["noise"] = {
        "n": len(noise),
        "false_promotion_events": int(false_events),
        "false_promotion_rate": (false_events / len(noise)) if noise else None,
        "created_color_protos": int(sum(1 for d in noise if d["created_color"])),
        "created_shape_protos": int(sum(1 for d in noise if d["created_shape"])),
        "decision_counts": _decision_counts(noise),
        "high_novelty_share": (sum(1 for d in noise if d["decision"] in ("pending_new", "pending_repeat", "promoted")) / len(noise)) if noise else None,
    }
    for et in ("known", "slight", "novel_combo", "novel_color", "novel_shape"):
        rows = by_type.get(et, [])
        pending_like = sum(1 for d in rows if d["decision"] in ("pending_new", "pending_repeat", "promoted"))
        out[et] = {
            "n": len(rows),
            "decision_counts": _decision_counts(rows),
            "pending_or_promoted_fraction": (pending_like / len(rows)) if rows else None,
            "pending_or_promoted_events": int(pending_like),
            "promotion_events": int(sum(1 for d in rows if d["decision"] == "promoted")),
            "created_color_protos": int(sum(1 for d in rows if d["created_color"])),
            "created_shape_protos": int(sum(1 for d in rows if d["created_shape"])),
        }
    out["novel_color_discovered"] = out["novel_color"]["created_color_protos"] > 0
    out["novel_shape_discovered"] = out["novel_shape"]["created_shape_protos"] > 0
    out["pending_remaining"] = int(len(getattr(learner, "pending", [])))
    out["ledger_summary"] = learner.ledger_summary() if hasattr(learner, "ledger_summary") else None
    out["counters"] = dict(getattr(learner, "counters", {}))
    return out


def final_concept_eval(learner, map_pool, eval_pool) -> dict:
    inner = getattr(learner, "inner", learner)
    pc, ps = [], []
    for f in map_pool.features:
        a = inner.assign(f)
        pc.append(a["color_idx"] if a["color_idx"] is not None else -1)
        ps.append(a["shape_idx"] if a["shape_idx"] is not None else -1)
    mc = best_label_mapping(pc, [m["color"] for m in map_pool.meta])
    ms = best_label_mapping(ps, [m["shape"] for m in map_pool.meta])
    ok_c, ok_s, ok_b = [], [], []
    for f, m in zip(eval_pool.features, eval_pool.meta):
        a = inner.assign(f)
        pcn = mc.get(a["color_idx"]) if a["color_idx"] is not None else None
        psn = ms.get(a["shape_idx"]) if a["shape_idx"] is not None else None
        ok_c.append(pcn == m["color"])
        ok_s.append(psn == m["shape"])
        ok_b.append((pcn == m["color"]) and (psn == m["shape"]))
    return {
        "n_map": len(map_pool),
        "n_eval": len(eval_pool),
        "color_acc": float(np.mean(ok_c)),
        "shape_acc": float(np.mean(ok_s)),
        "both_acc": float(np.mean(ok_b)),
        "final_color_protos": int(len(inner.color_protos)),
        "final_shape_protos": int(len(inner.shape_protos)),
        "mapping_color": {str(k): v for k, v in mc.items()},
        "mapping_shape": {str(k): v for k, v in ms.items()},
    }


def _run_always(base_inner, items: list[dict]):
    learner = copy.deepcopy(base_inner)
    decisions = []
    for i, it in enumerate(items):
        bc, bs = len(learner.color_protos), len(learner.shape_protos)
        learner.learn(it["feat"], None)
        decisions.append(
            {
                "i": i,
                "event_type": it["event_type"],
                "decision": "always_update",
                "novelty": float("nan"),
                "created_color": len(learner.color_protos) > bc,
                "created_shape": len(learner.shape_protos) > bs,
                "promoted": len(learner.color_protos) > bc or len(learner.shape_protos) > bs,
                "pending_count": 0,
            }
        )
    return learner, decisions


def _novel_nll_drop(decisions: list[dict]) -> dict:
    out = {}
    for event_type, flag, nll_key, label in (
        ("novel_color", "created_color", "pre_color_nll", "color"),
        ("novel_shape", "created_shape", "pre_shape_nll", "shape"),
    ):
        evs = [d for d in decisions if d["event_type"] == event_type]
        first = next((k for k, d in enumerate(evs) if d[flag]), None)
        rec = {"n_events": len(evs), "first_promotion_index_in_type": first, "attribute": label}
        if first is not None:
            before = [d[nll_key] for d in evs[:first] if nll_key in d]
            after = [d[nll_key] for d in evs[first + 1 :] if nll_key in d]
            rec.update(
                {
                    "n_before": len(before),
                    "n_after": len(after),
                    "mean_nll_before_nats": float(np.mean(before)) if before else None,
                    "mean_nll_after_nats": float(np.mean(after)) if after else None,
                }
            )
            if before and after:
                rec["nll_drop_nats"] = float(np.mean(before) - np.mean(after))
        out[event_type] = rec
    return out


def _select_grid(rows: list[dict]) -> tuple[dict, str]:
    valid = [r for r in rows if r["all_novel_discovered"]]
    rule = (
        "filter: all_novel_discovered (every validation seed creates >=1 new colour proto on novel_color "
        "and >=1 new shape proto on novel_shape AND final prototypes == 3 colour / 3 shape); "
        "sort: noise_false_events_total asc, mean_final_stage2_both_acc desc, mean_pending_remaining asc, "
        "then config tuple (confirm_count, pending_match_tol, confirm_window) lexicographic"
    )
    pool = valid if valid else rows
    if not valid:
        rule = "fallback (no config satisfied all_novel_discovered): " + rule.replace("filter: all_novel_discovered", "sort: all_novel_discovered desc")
    def key(r):
        return (
            0 if r["all_novel_discovered"] else 1,
            r["noise_false_events_total"],
            -r["mean_final_stage2_both_acc"],
            r["mean_pending_remaining"],
            r["config"]["confirm_count"],
            r["config"]["pending_match_tol"],
            r["config"]["confirm_window"],
        )
    chosen = sorted(pool, key=key)[0]
    return chosen["config"], rule


# ---------------------------------------------------------------------------
# active EIG probing helpers
# ---------------------------------------------------------------------------
def _active_rows_for_seed(env: EIGProbeEnv, seed: int, trials: int, cfg: ProbeConfig, policy: str) -> list[dict]:
    rows = []
    for i in range(trials):
        family = ("color_only", "shape_only", "both")[i % 3]
        rng = np.random.default_rng([seed, i, 777])
        rows.append(run_probe_trial(env, policy, family, rng, cfg))
    return rows


def _agg_probe(per_seed: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [p[k] for p in per_seed if p.get(k) is not None]
        out[k] = mean_std(vals)
    return out


# ---------------------------------------------------------------------------
# main experiment
# ---------------------------------------------------------------------------
def run_experiment(n_boot: int = 1000) -> dict:
    t_start = time.time()
    results: dict = {}

    # ---- 1. base learner on stage1 OPAL features (always-accept training) ----
    log("training base UncertaintyOPAL on stage1 (seed 3101, 300 steps)")
    train_cfg = UncertaintyConfig(known_threshold=float("inf"))
    base = UncertaintyOPAL(train_cfg, OpalConfig())
    train_stream = ConceptStream(
        TRAIN_SEED,
        [Segment("stage1_train", ObjectStreamSpec(combos=STAGE1_COMBOS), TRAIN_STEPS)],
        name="q3-train",
    )
    preq_records = []
    train_missing = 0
    for i in range(train_stream.length):
        frame, _ = train_stream.experience(i)
        f = single_object_features(frame)
        if f is None:
            train_missing += 1
            continue
        nll = mdl_nll_components(base, f)
        if nll is not None:
            preq_records.append({"i": i, "color": nll["color"], "shape": nll["shape"]})
        base.observe(f, step=i, raw_index=i, source=f"train:{TRAIN_SEED}")
    results["base_learner"] = {
        "train_seed": TRAIN_SEED,
        "train_steps": TRAIN_STEPS,
        "missing_features": train_missing,
        "prototype_counts": list(base.prototype_counts()),
        "inner_color_counts": base.inner.color_counts.tolist(),
        "inner_shape_counts": base.inner.shape_counts.tolist(),
        "prototype_table": base.prototype_table(),
        "ledger_summary_after_training": base.ledger_summary(),
        "memory_after_training": base.memory_report(),
        "opal_config": asdict(base.inner.cfg),
        "uncertainty_config_used_for_training": asdict(train_cfg),
    }
    # save / load / restore check
    ckpt = ROOT / "runs" / "q3" / "uncertainty_stage1_seed3101.pkl"
    base.save(ckpt)
    reloaded = UncertaintyOPAL.load(ckpt)
    probe_feat = single_object_features(train_stream.experience(0)[0])
    clone_a = base.clone()
    clone_b = reloaded.clone()
    res_a = clone_a.observe(probe_feat, step=5000, raw_index=9000, source="restore-check")
    res_b = clone_b.observe(probe_feat, step=5000, raw_index=9000, source="restore-check")
    results["base_learner"]["persistence"] = {
        "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_bytes": int(ckpt.stat().st_size),
        "reload_state_hash_equal": base.state_hash() == reloaded.state_hash(),
        "post_restore_next_decision_equal": res_a == res_b,
        "post_restore_state_hash_equal": clone_a.state_hash() == clone_b.state_hash(),
        "state_hash": base.state_hash(),
    }

    # ---- 2. evaluation pools ----
    log("building validation/test pools and label-mapping pools")
    val_pools = _build_det_pools(VAL_POOL_SEEDS, VAL_COUNTS, "val")
    test_pools = _build_det_pools(TEST_POOL_SEEDS, TEST_COUNTS, "test")
    specs = _specs()
    label_pool = make_balanced_pool(specs["known"], LABEL_SEED, 20, "q3_label")
    stage2_map_pool = make_balanced_pool(
        eval_pool_spec(("red", "blue", "green"), ("circle", "square", "triangle")),
        STAGE2_MAP_SEED,
        10,
        "q3_stage2_map",
    )
    final_eval_pool = make_balanced_pool(
        eval_pool_spec(("red", "blue", "green"), ("circle", "square", "triangle")),
        FINAL_EVAL_SEED,
        20,
        "q3_final_eval",
    )

    # ---- 3. unknown detection: AUROC + validation-frozen threshold + test ----
    log("detection evaluation (validation-frozen threshold, target FPR=%.2f)" % TARGET_FPR)
    map_c, map_s = _map_prototypes(base, label_pool)
    val_scores = _det_scores_for(base, val_pools, VAL_POOL_SEEDS)

    def _pooled_arrays(score_map, seeds, cats):
        return {name: np.concatenate([score_map[(s, c)][name] for s in seeds for c in cats]) for name in SCORE_NAMES}

    val_neg = _pooled_arrays(val_scores, VAL_POOL_SEEDS, NEG_CATEGORIES)
    val_pos = _pooled_arrays(val_scores, VAL_POOL_SEEDS, POS_CATEGORIES)
    val_all = {name: np.concatenate([val_neg[name], val_pos[name]]) for name in SCORE_NAMES}
    val_labels = np.concatenate([np.zeros(val_neg["novelty_max"].size, dtype=bool), np.ones(val_pos["novelty_max"].size, dtype=bool)])
    threshold = threshold_at_fpr(val_neg["novelty_max"], TARGET_FPR)
    val_detection = {
        "n_neg": int(val_neg["novelty_max"].size),
        "n_pos": int(val_pos["novelty_max"].size),
        "target_fpr": TARGET_FPR,
        "threshold_novelty_max": float(threshold),
        "achieved_val_fpr": float(np.mean(val_neg["novelty_max"] > threshold)),
        "auroc": {name: auroc(val_all[name], val_labels) for name in SCORE_NAMES},
        "threshold_metrics_primary": classification_metrics(val_all["novelty_max"], val_labels, threshold),
        "auroc_subtypes_novelty_max": {
            cat: auroc(
                np.concatenate([val_neg["novelty_max"], _pooled_arrays(val_scores, VAL_POOL_SEEDS, (cat,))["novelty_max"]]),
                np.concatenate([np.zeros(val_neg["novelty_max"].size, dtype=bool), np.ones(_pooled_arrays(val_scores, VAL_POOL_SEEDS, (cat,))["novelty_max"].size, dtype=bool)]),
            )
            for cat in POS_CATEGORIES + ("novel_combo",)
        },
    }

    test_scores = _det_scores_for(base, test_pools, TEST_POOL_SEEDS)
    per_seed_det = []
    pooled_parts = {cat: None for cat in DET_CATEGORIES}
    for seed in TEST_POOL_SEEDS:
        neg = _pooled_arrays(test_scores, (seed,), NEG_CATEGORIES)
        pos = _pooled_arrays(test_scores, (seed,), POS_CATEGORIES)
        all_s = {name: np.concatenate([neg[name], pos[name]]) for name in SCORE_NAMES}
        labels = np.concatenate([np.zeros(neg["novelty_max"].size, dtype=bool), np.ones(pos["novelty_max"].size, dtype=bool)])
        rec = {
            "seed": seed,
            "n_neg": int(neg["novelty_max"].size),
            "n_pos": int(pos["novelty_max"].size),
            "n_pos_by_category": {c: int(test_scores[(seed, c)]["novelty_max"].size) for c in POS_CATEGORIES},
            "n_neg_by_category": {c: int(test_scores[(seed, c)]["novelty_max"].size) for c in NEG_CATEGORIES},
            "auroc": {name: auroc(all_s[name], labels) for name in SCORE_NAMES},
            "threshold_metrics_primary": classification_metrics(all_s["novelty_max"], labels, threshold),
            "auroc_by_subtype_novelty_max": {},
            "threshold_metrics_by_subtype": {},
            "fpr_by_negative_category": {},
        }
        for cat in POS_CATEGORIES + ("novel_combo",):
            cs = test_scores[(seed, cat)]["novelty_max"]
            comb = np.concatenate([neg["novelty_max"], cs])
            lab = np.concatenate([np.zeros(neg["novelty_max"].size, dtype=bool), np.ones(cs.size, dtype=bool)])
            rec["auroc_by_subtype_novelty_max"][cat] = auroc(comb, lab)
            rec["threshold_metrics_by_subtype"][cat] = classification_metrics(comb, lab, threshold)
        for cat in NEG_CATEGORIES:
            cs = test_scores[(seed, cat)]["novelty_max"]
            k = int(np.sum(cs > threshold))
            rec["fpr_by_negative_category"][cat] = {
                "n": int(cs.size),
                "false_alarms": k,
                "fpr": k / cs.size,
                "fpr_ci95": wilson_ci(k, cs.size),
            }
        per_seed_det.append(rec)

    pooled_neg = _pooled_arrays(test_scores, TEST_POOL_SEEDS, NEG_CATEGORIES)
    pooled_pos = _pooled_arrays(test_scores, TEST_POOL_SEEDS, POS_CATEGORIES)
    pooled_all = {name: np.concatenate([pooled_neg[name], pooled_pos[name]]) for name in SCORE_NAMES}
    pooled_labels = np.concatenate([np.zeros(pooled_neg["novelty_max"].size, dtype=bool), np.ones(pooled_pos["novelty_max"].size, dtype=bool)])
    n_all = pooled_labels.size
    n_neg_pool = int(pooled_neg["novelty_max"].size)
    n_pos_pool = int(pooled_pos["novelty_max"].size)
    b_auroc = bootstrap_ci(lambda idx: auroc(pooled_all["novelty_max"][idx], pooled_labels[idx]), n_all, n_boot, seed=BOOTSTRAP_SEED)
    b_fpr = bootstrap_ci(lambda idx: float(np.mean(pooled_neg["novelty_max"][idx] > threshold)), n_neg_pool, n_boot, seed=BOOTSTRAP_SEED + 1)
    b_fnr = bootstrap_ci(lambda idx: float(np.mean(pooled_pos["novelty_max"][idx] <= threshold)), n_pos_pool, n_boot, seed=BOOTSTRAP_SEED + 2)
    det_test = {
        "per_seed": per_seed_det,
        "aggregate_across_seeds": {
            "auroc": {name: mean_std([r["auroc"][name] for r in per_seed_det]) for name in SCORE_NAMES},
            "tpr": mean_std([r["threshold_metrics_primary"]["tpr"] for r in per_seed_det]),
            "fnr": mean_std([r["threshold_metrics_primary"]["fnr"] for r in per_seed_det]),
            "fpr": mean_std([r["threshold_metrics_primary"]["fpr"] for r in per_seed_det]),
            "precision": mean_std([r["threshold_metrics_primary"]["precision"] for r in per_seed_det]),
            "accuracy": mean_std([r["threshold_metrics_primary"]["accuracy"] for r in per_seed_det]),
            "subtype_tpr_novelty_max": {
                cat: mean_std([r["threshold_metrics_by_subtype"][cat]["tpr"] for r in per_seed_det])
                for cat in POS_CATEGORIES + ("novel_combo",)
            },
            "subtype_auroc_novelty_max": {
                cat: mean_std([r["auroc_by_subtype_novelty_max"][cat] for r in per_seed_det])
                for cat in POS_CATEGORIES + ("novel_combo",)
            },
            "fpr_known_only": mean_std([r["fpr_by_negative_category"]["known"]["fpr"] for r in per_seed_det]),
            "fpr_slight_only": mean_std([r["fpr_by_negative_category"]["slight"]["fpr"] for r in per_seed_det]),
        },
        "pooled": {
            "n_neg": n_neg_pool,
            "n_pos": n_pos_pool,
            "auroc_novelty_max": auroc(pooled_all["novelty_max"], pooled_labels),
            "auroc_novelty_max_bootstrap_ci95": b_auroc,
            "threshold_metrics_primary": classification_metrics(pooled_all["novelty_max"], pooled_labels, threshold),
            "fpr_bootstrap_ci95": b_fpr,
            "fnr_bootstrap_ci95": b_fnr,
            "auroc_all_scores": {name: auroc(pooled_all[name], pooled_labels) for name in SCORE_NAMES},
            "threshold_metrics_by_subtype": {},
        },
    }
    for cat in POS_CATEGORIES + ("novel_combo",):
        cs = _pooled_arrays(test_scores, TEST_POOL_SEEDS, (cat,))["novelty_max"]
        comb = np.concatenate([pooled_neg["novelty_max"], cs])
        lab = np.concatenate([np.zeros(pooled_neg["novelty_max"].size, dtype=bool), np.ones(cs.size, dtype=bool)])
        det_test["pooled"]["threshold_metrics_by_subtype"][cat] = classification_metrics(comb, lab, threshold)
    results["detection"] = {
        "score_definitions": {
            "novelty_max": "max(nearest colour distance / color_tol, nearest shape distance / shape_tol) [PRIMARY; existing OPAL normalised novelty]",
            "energy": "log(2) - logaddexp(-0.5*r_c^2, -0.5*r_s^2) using nearest-prototype normalised distances (higher = more OOD)",
            "entropy_softmax": "H(softmax(-0.5*r_c^2 over colour protos)) + H(softmax(-0.5*r_s^2 over shape protos)); distance-based predictive entropy at T=1 (higher = more uncertain)",
            "nearest_dispersion": "max(rms Welford dispersion of nearest colour proto / color_tol, of nearest shape proto / shape_tol); epistemic dispersion score",
        },
        "label_definition": "negative (known) = known + slight; positive (unknown) = noise + novel_color + novel_shape; novel_combo (blue-square) reported separately (known attributes, unseen composition)",
        "validation": val_detection,
        "test": det_test,
    }
    log(
        "detection: threshold=%.4f val_auroc=%.4f test pooled AUROC=%.4f CI=[%.4f, %.4f]"
        % (
            threshold,
            val_detection["auroc"]["novelty_max"],
            det_test["pooled"]["auroc_novelty_max"],
            b_auroc["lo"],
            b_auroc["hi"],
        )
    )

    # ---- 4. confidence calibration (distance-softmax + temperature scaling) ----
    log("confidence calibration: temperature on validation, ECE/MCE on test")
    cal_cats = ("known", "slight", "noise")
    val_items = _make_eval_items(base, val_pools, VAL_POOL_SEEDS, cal_cats)
    test_items_by_seed = {seed: _make_eval_items(base, test_pools, (seed,), cal_cats) for seed in TEST_POOL_SEEDS}
    t_grid = np.unique(np.concatenate([np.geomspace(0.25, 4.0, 121), [1.0]]))
    val_nll_by_T = [(float(np.mean(_eval_confidences(val_items, map_c, map_s, float(T))[2])), float(T)) for T in t_grid]
    best_nll, T_star = min(val_nll_by_T, key=lambda x: (x[0], x[1]))
    vc1, vo1, vn1, _ = _eval_confidences(val_items, map_c, map_s, 1.0)
    vcs, vos, vns, _ = _eval_confidences(val_items, map_c, map_s, T_star)
    test_cal = {"per_seed": [], "T_grid_n": int(t_grid.size), "temperature": float(T_star)}
    pooled_conf_before, pooled_corr_before, pooled_conf_after, pooled_corr_after = [], [], [], []
    pooled_nll_before, pooled_nll_after = [], []
    per_seed_ece = []
    for seed in TEST_POOL_SEEDS:
        items = test_items_by_seed[seed]
        c1, o1, n1, cats = _eval_confidences(items, map_c, map_s, 1.0)
        cs, os_, ns, _ = _eval_confidences(items, map_c, map_s, T_star)
        e1 = ece_mce(c1, o1, 10, False)
        ea = ece_mce(cs, os_, 10, False)
        ea_adapt = ece_mce(cs, os_, 10, True)
        e1_adapt = ece_mce(c1, o1, 10, True)
        rec = {
            "seed": seed,
            "n_samples": len(items),
            "n_predictions": int(c1.size),
            "ece_before_T1": e1["ece"],
            "mce_before_T1": e1["mce"],
            "ece_after_temperature": ea["ece"],
            "mce_after_temperature": ea["mce"],
            "ece_before_T1_adaptive10": e1_adapt["ece"],
            "ece_after_temperature_adaptive10": ea_adapt["ece"],
            "accuracy_before": float(o1.mean()),
            "accuracy_after": float(os_.mean()),
            "nll_before": float(np.mean(n1)),
            "nll_after": float(np.mean(ns)),
            "subgroup_after": {},
            "bins_before_T1": e1["bins"],
            "bins_after_temperature": ea["bins"],
        }
        for cat in cal_cats:
            m = cats == cat
            rec["subgroup_after"][cat] = {
                "n_predictions": int(m.sum()),
                "accuracy": float(os_[m].mean()),
                "ece_equal_width10": ece_mce(cs[m], os_[m], 10, False)["ece"],
                "mce_equal_width10": ece_mce(cs[m], os_[m], 10, False)["mce"],
                "mean_confidence": float(cs[m].mean()),
            }
        test_cal["per_seed"].append(rec)
        per_seed_ece.append(rec)
        pooled_conf_before.append(c1)
        pooled_corr_before.append(o1)
        pooled_conf_after.append(cs)
        pooled_corr_after.append(os_)
        pooled_nll_before.append(n1)
        pooled_nll_after.append(ns)
    pc_b = np.concatenate(pooled_conf_before)
    po_b = np.concatenate(pooled_corr_before)
    pc_a = np.concatenate(pooled_conf_after)
    po_a = np.concatenate(pooled_corr_after)
    pn_b = np.concatenate(pooled_nll_before)
    pn_a = np.concatenate(pooled_nll_after)
    ece_after_boot = bootstrap_ci(lambda idx: ece_mce(pc_a[idx], po_a[idx], 10, False)["ece"], int(pc_a.size), n_boot, seed=BOOTSTRAP_SEED + 3)
    ece_before_boot = bootstrap_ci(lambda idx: ece_mce(pc_b[idx], po_b[idx], 10, False)["ece"], int(pc_b.size), n_boot, seed=BOOTSTRAP_SEED + 4)
    test_cal["pooled"] = {
        "n_samples": int(sum(len(test_items_by_seed[s]) for s in TEST_POOL_SEEDS)),
        "n_predictions": int(pc_a.size),
        "ece_before_T1": ece_mce(pc_b, po_b, 10, False)["ece"],
        "mce_before_T1": ece_mce(pc_b, po_b, 10, False)["mce"],
        "ece_after_temperature": ece_mce(pc_a, po_a, 10, False)["ece"],
        "mce_after_temperature": ece_mce(pc_a, po_a, 10, False)["mce"],
        "ece_after_temperature_adaptive10": ece_mce(pc_a, po_a, 10, True)["ece"],
        "ece_before_T1_bootstrap_ci95": ece_before_boot,
        "ece_after_temperature_bootstrap_ci95": ece_after_boot,
        "accuracy_before": float(po_b.mean()),
        "accuracy_after": float(po_a.mean()),
        "nll_before": float(np.mean(pn_b)),
        "nll_after": float(np.mean(pn_a)),
        "mean_confidence_before": float(pc_b.mean()),
        "mean_confidence_after": float(pc_a.mean()),
        "bins_before_T1": ece_mce(pc_b, po_b, 10, False)["bins"],
        "bins_after_temperature": ece_mce(pc_a, po_a, 10, False)["bins"],
        "note": "temperature scaling by NLL is ill-posed on separable validation data (accuracy 100%); T* hits the lower grid bound (see temperature_boundary_hit), so post-calibration ECE ~0 is a boundary solution",
    }
    test_cal["aggregate_across_seeds"] = {
        "ece_before_T1": mean_std([r["ece_before_T1"] for r in per_seed_ece]),
        "ece_after_temperature": mean_std([r["ece_after_temperature"] for r in per_seed_ece]),
        "mce_before_T1": mean_std([r["mce_before_T1"] for r in per_seed_ece]),
        "mce_after_temperature": mean_std([r["mce_after_temperature"] for r in per_seed_ece]),
        "accuracy_after": mean_std([r["accuracy_after"] for r in per_seed_ece]),
        "nll_after": mean_std([r["nll_after"] for r in per_seed_ece]),
    }
    extra_T = (0.01, 0.05, 0.10)
    extra_nll = {
        str(t): float(np.mean(_eval_confidences(val_items, map_c, map_s, float(t))[2])) for t in extra_T
    }
    results["ece"] = {
        "method": "distance-based softmax over attribute prototypes p(k|x)=softmax(-d_k^2/(2*(T*tol)^2)); one shared temperature T calibrated on validation by minimising NLL of the true attribute name; predicted name = frozen validation label mapping of nearest prototype; primary ECE uses 10 equal-width bins on [0,1] over pooled colour+shape predictions on known+slight+noise test pools; MCE = max bin gap; adaptive equal-mass 10-bin ECE reported as robustness check",
        "label_mapping_from_validation_pool": {
            "seed": LABEL_SEED,
            "color": {str(k): v for k, v in map_c.items()},
            "shape": {str(k): v for k, v in map_s.items()},
        },
        "temperature": float(T_star),
        "temperature_grid": {"low": 0.25, "high": 4.0, "n": int(t_grid.size), "spacing": "geomspace + 1.0"},
        "temperature_boundary_hit": bool(abs(float(T_star) - 0.25) < 1e-12),
        "validation": {
            "n_samples": len(val_items),
            "n_predictions": int(2 * len(val_items)),
            "nll_T1": float(np.mean(vn1)),
            "nll_T_tuned": float(np.mean(vns)),
            "nll_at_extra_T_below_grid": extra_nll,
            "ece_T1_equal_width10": ece_mce(vc1, vo1, 10, False)["ece"],
            "ece_T_tuned_equal_width10": ece_mce(vcs, vos, 10, False)["ece"],
            "accuracy_T1": float(vo1.mean()),
            "grid_min_nll": float(best_nll),
        },
        "test": test_cal,
    }
    log(
        "ECE: T*=%.3f test ECE before=%.4f after=%.4f (pooled)"
        % (T_star, test_cal["pooled"]["ece_before_T1"], test_cal["pooled"]["ece_after_temperature"])
    )

    # ---- 5. scheduling streams: validation grid -> frozen config -> test ----
    log("building scheduling streams (validation 3311/3312, test 3501/3502/3503)")
    val_stream_items = {}
    test_stream_items = {}
    stream_missing = {}
    for seed in VAL_STREAM_SEEDS:
        val_stream_items[seed], stream_missing[f"val:{seed}"] = build_stream_items(seed)
    for seed in TEST_STREAM_SEEDS:
        test_stream_items[seed], stream_missing[f"test:{seed}"] = build_stream_items(seed)

    log("grid search over confirm_count x pending_match_tol x confirm_window on validation streams")
    grid_rows = []
    for cc in GRID_CONFIRM:
        for pt in GRID_TOL:
            for cw in GRID_WINDOW:
                ucfg = UncertaintyConfig(
                    known_threshold=float(threshold), confirm_count=cc, pending_match_tol=pt, confirm_window=cw
                )
                per_seed_rows = []
                for seed in VAL_STREAM_SEEDS:
                    learner, decisions = run_stream(base, ucfg, val_stream_items[seed], seed)
                    s = stream_summary(learner, decisions)
                    fe = final_concept_eval(learner, stage2_map_pool, final_eval_pool)
                    per_seed_rows.append(
                        {
                            "seed": seed,
                            "noise_n": s["noise"]["n"],
                            "noise_false_events": s["noise"]["false_promotion_events"],
                            "noise_false_rate": s["noise"]["false_promotion_rate"],
                            "novel_color_discovered": s["novel_color_discovered"],
                            "novel_shape_discovered": s["novel_shape_discovered"],
                            "novel_color_created_protos": s["novel_color"]["created_color_protos"],
                            "novel_shape_created_protos": s["novel_shape"]["created_shape_protos"],
                            "final_color_protos": fe["final_color_protos"],
                            "final_shape_protos": fe["final_shape_protos"],
                            "final_stage2_both_acc": fe["both_acc"],
                            "pending_remaining": s["pending_remaining"],
                        }
                    )
                grid_rows.append(
                    {
                        "config": {
                            "known_threshold": float(threshold),
                            "confirm_count": cc,
                            "pending_match_tol": pt,
                            "confirm_window": cw,
                        },
                        "per_seed": per_seed_rows,
                        "noise_false_events_total": int(sum(r["noise_false_events"] for r in per_seed_rows)),
                        "all_novel_discovered": bool(
                            all(
                                r["novel_color_discovered"]
                                and r["novel_shape_discovered"]
                                and r["final_color_protos"] == 3
                                and r["final_shape_protos"] == 3
                                for r in per_seed_rows
                            )
                        ),
                        "mean_final_stage2_both_acc": float(np.mean([r["final_stage2_both_acc"] for r in per_seed_rows])),
                        "mean_pending_remaining": float(np.mean([r["pending_remaining"] for r in per_seed_rows])),
                    }
                )
    chosen_grid_cfg, selection_rule = _select_grid(grid_rows)
    selected_ucfg = UncertaintyConfig(
        known_threshold=float(chosen_grid_cfg["known_threshold"]),
        confirm_count=int(chosen_grid_cfg["confirm_count"]),
        pending_match_tol=float(chosen_grid_cfg["pending_match_tol"]),
        confirm_window=int(chosen_grid_cfg["confirm_window"]),
    )

    log("running frozen stream configuration on test streams")
    test_stream_results = []
    for seed in TEST_STREAM_SEEDS:
        learner, decisions = run_stream(base, selected_ucfg, test_stream_items[seed], seed, track_nll=True)
        s = stream_summary(learner, decisions)
        s["final_concepts"] = final_concept_eval(learner, stage2_map_pool, final_eval_pool)
        s["novel_nll"] = _novel_nll_drop(decisions)
        s["memory"] = learner.memory_report()
        s["prototype_table"] = learner.prototype_table()
        s["ledger_examples"] = learner.ledger_examples(3)
        s["seed"] = seed
        test_stream_results.append(s)

    log("running always-update OPAL control on test streams")
    always_results = []
    for seed in TEST_STREAM_SEEDS:
        inner_l, decisions = _run_always(base.inner, test_stream_items[seed])
        s = stream_summary(inner_l, decisions)  # inner has no pending/ledger
        s.pop("pending_remaining", None)
        s.pop("ledger_summary", None)
        s.pop("counters", None)
        s["final_concepts"] = final_concept_eval(inner_l, stage2_map_pool, final_eval_pool)
        s["memory"] = inner_l.stats()
        s["seed"] = seed
        always_results.append(s)

    def _stream_agg(rows: list[dict]) -> dict:
        out = {
            "noise_false_promotion_rate": mean_std([r["noise"]["false_promotion_rate"] for r in rows]),
            "noise_false_promotion_events": mean_std([r["noise"]["false_promotion_events"] for r in rows]),
            "noise_n": mean_std([r["noise"]["n"] for r in rows]),
            "noise_created_color_protos": mean_std([r["noise"]["created_color_protos"] for r in rows]),
            "noise_created_shape_protos": mean_std([r["noise"]["created_shape_protos"] for r in rows]),
            "novel_color_pending_or_promoted_fraction": mean_std([r["novel_color"]["pending_or_promoted_fraction"] for r in rows]),
            "novel_shape_pending_or_promoted_fraction": mean_std([r["novel_shape"]["pending_or_promoted_fraction"] for r in rows]),
            "known_pending_or_promoted_fraction": mean_std([r["known"]["pending_or_promoted_fraction"] for r in rows]),
            "slight_pending_or_promoted_fraction": mean_std([r["slight"]["pending_or_promoted_fraction"] for r in rows]),
            "final_stage2_color_acc": mean_std([r["final_concepts"]["color_acc"] for r in rows]),
            "final_stage2_shape_acc": mean_std([r["final_concepts"]["shape_acc"] for r in rows]),
            "final_stage2_both_acc": mean_std([r["final_concepts"]["both_acc"] for r in rows]),
            "final_color_protos": mean_std([r["final_concepts"]["final_color_protos"] for r in rows]),
            "final_shape_protos": mean_std([r["final_concepts"]["final_shape_protos"] for r in rows]),
            "pending_remaining": mean_std([r["pending_remaining"] for r in rows if "pending_remaining" in r]) if any("pending_remaining" in r for r in rows) else None,
            "novel_color_created_protos": mean_std([r["novel_color"]["created_color_protos"] for r in rows]),
            "novel_shape_created_protos": mean_std([r["novel_shape"]["created_shape_protos"] for r in rows]),
            "always_noise_created_color": mean_std([r["noise"]["created_color_protos"] for r in rows]),
            "always_noise_created_shape": mean_std([r["noise"]["created_shape_protos"] for r in rows]),
        }
        return out

    calibrated_agg = _stream_agg(test_stream_results)
    calibrated_agg["memory_total_pickle_bytes"] = mean_std([r["memory"]["total_pickle_bytes"] for r in test_stream_results])
    calibrated_agg["memory_tracked_total_bytes"] = mean_std([r["memory"]["tracked_total_bytes"] for r in test_stream_results])
    calibrated_agg["memory_ledger_entries"] = mean_std([r["memory"]["ledger_entries"] for r in test_stream_results])
    calibrated_agg["memory_ledger_bytes"] = mean_std([r["memory"]["ledger_bytes"] for r in test_stream_results])
    calibrated_agg["memory_pending_entries"] = mean_std([r["memory"]["pending_entries"] for r in test_stream_results])
    calibrated_agg["memory_pending_bytes"] = mean_std([r["memory"]["pending_bytes"] for r in test_stream_results])
    calibrated_agg["memory_history_entries"] = mean_std([r["memory"]["history_entries"] for r in test_stream_results])
    calibrated_agg["memory_history_bytes"] = mean_std([r["memory"]["history_bytes"] for r in test_stream_results])
    calibrated_agg["memory_welford_bytes"] = mean_std(
        [r["memory"]["welford_mean_bytes"] + r["memory"]["welford_m2_bytes"] for r in test_stream_results]
    )
    calibrated_agg["memory_inner_array_bytes"] = mean_std([r["memory"]["inner_array_bytes"] for r in test_stream_results])
    always_agg = _stream_agg(always_results)
    always_agg["memory_inner_array_bytes"] = mean_std([r["memory"]["state_bytes"] for r in always_results])

    # aggregate novel-concept NLL drop across test seeds
    nll_agg = {}
    for event_type in ("novel_color", "novel_shape"):
        recs = [r["novel_nll"][event_type] for r in test_stream_results]
        before = [x["mean_nll_before_nats"] for x in recs if x.get("mean_nll_before_nats") is not None]
        after = [x["mean_nll_after_nats"] for x in recs if x.get("mean_nll_after_nats") is not None]
        drops = [x["nll_drop_nats"] for x in recs if x.get("nll_drop_nats") is not None]
        nll_agg[event_type] = {
            "n_before": mean_std([x.get("n_before", 0) for x in recs]),
            "n_after": mean_std([x.get("n_after", 0) for x in recs]),
            "mean_nll_before_nats": mean_std(before),
            "mean_nll_after_nats": mean_std(after),
            "nll_drop_nats": mean_std(drops),
        }

    results["stream_scheduler"] = {
        "validation_grid": {
            "rule": selection_rule,
            "threshold_known_from_detection_validation": float(threshold),
            "grid": grid_rows,
            "chosen_config": chosen_grid_cfg,
        },
        "selected_config": asdict(selected_ucfg),
        "test": {
            "per_seed": test_stream_results,
            "aggregate": calibrated_agg,
            "novel_nll_drop": nll_agg,
        },
        "always_control": {
            "per_seed": always_results,
            "aggregate": always_agg,
            "note": "OPAL inner.learn on every stream event (no pending/confirmation, no calibration); same streams and features as calibrated method",
        },
        "stream_missing_features": stream_missing,
    }
    log(
        "stream selected %s; test noise false-promotion rate=%.4f; final stage2 both acc=%.4f"
        % (
            chosen_grid_cfg,
            calibrated_agg["noise_false_promotion_rate"]["mean"],
            calibrated_agg["final_stage2_both_acc"]["mean"],
        )
    )

    # ---- 6. active EIG probing (abstract attribute sensors, inference only) ----
    log("active EIG probing: training 3x3 UncertaintyOPAL (seed 3601) and building observation pools")
    active_train = UncertaintyOPAL(UncertaintyConfig(known_threshold=float("inf")), OpalConfig())
    active_stream = ConceptStream(
        ACTIVE_TRAIN_SEED,
        [Segment("all9", ObjectStreamSpec(combos=STAGE2_ALL_COMBOS), ACTIVE_TRAIN_STEPS)],
        name="q3-active-train",
    )
    for i in range(active_stream.length):
        frame, _ = active_stream.experience(i)
        f = single_object_features(frame)
        if f is not None:
            active_train.observe(f, step=i, raw_index=i, source=f"active-train:{ACTIVE_TRAIN_SEED}")
    obs_pool = make_balanced_pool(
        eval_pool_spec(("red", "blue", "green"), ("circle", "square", "triangle")),
        ACTIVE_OBS_SEED,
        ACTIVE_OBS_PER_COMBO,
        "q3_active_obs",
    )
    kc = len(active_train.inner.color_protos)
    ks = len(active_train.inner.shape_protos)
    color_values: list[list[np.ndarray]] = [[] for _ in range(kc)]
    shape_values: list[list[np.ndarray]] = [[] for _ in range(ks)]
    for f in obs_pool.features:
        a = active_train.assign(f)
        if a["color_idx"] is not None and a["shape_idx"] is not None:
            color_values[int(a["color_idx"])].append(f.color.copy())
            shape_values[int(a["shape_idx"])].append(f.shape.copy())
    bw_c = 0.5 * float(active_train.inner.cfg.color_tol)
    bw_s = 0.5 * float(active_train.inner.cfg.shape_tol)
    env = EIGProbeEnv(active_train.inner.color_protos, active_train.inner.shape_protos, color_values, shape_values, bw_c, bw_s)
    active_env_info = {
        "train_seed": ACTIVE_TRAIN_SEED,
        "train_steps": ACTIVE_TRAIN_STEPS,
        "color_prototypes": int(kc),
        "shape_prototypes": int(ks),
        "valid_colors": [int(x) for x in env.valid_colors],
        "valid_shapes": [int(x) for x in env.valid_shapes],
        "obs_pool_seed": ACTIVE_OBS_SEED,
        "obs_pool_per_combo": ACTIVE_OBS_PER_COMBO,
        "obs_pool_size": len(obs_pool),
        "color_pool_sizes": [len(v) for v in color_values],
        "shape_pool_sizes": [len(v) for v in shape_values],
        "color_alphabet_size": int(env.color_alphabet.shape[0]),
        "shape_alphabet_size": int(env.shape_alphabet.shape[0]),
        "color_bandwidth": float(bw_c),
        "shape_bandwidth": float(bw_s),
        "bandwidth_design": "bw = 0.5 * tolerance (same relative bandwidth as Phase 0D active.py); likelihood normalised over the finite observation alphabet V",
        "learning_updates_during_trials": 0,
        "prototypes_unchanged_during_trials": True,
        "trial_family_cycle": "i % 3 -> [color_only, shape_only, both] (balanced; 300 trials per seed per policy)",
        "action_space": ["probe_color", "probe_shape"],
        "note": "abstract attribute-probing sensors over rendered OPAL features, NOT world actions and NOT open-ended discovery; prototypes frozen inside trials",
    }

    log("active EIG: validation grid")
    active_grid_rows = []
    for cs in ACTIVE_CS_GRID:
        for es in ACTIVE_ES_GRID:
            cfg = ProbeConfig(
                max_steps=ACTIVE_MAX_STEPS, confidence_stop=cs, eig_stop=es, entropy_stop=ACTIVE_ENTROPY_STOP
            )
            per = []
            for seed in ACTIVE_VAL_SEEDS:
                rows = _active_rows_for_seed(env, seed, ACTIVE_TRIALS_PER_SEED, cfg, "eig_greedy")
                per.append(summarize_probe_rows(rows, cfg))
            active_grid_rows.append(
                {
                    "config": asdict(cfg),
                    "per_seed": [
                        {
                            "success_rate": p["success_rate"],
                            "mean_actions": p["mean_actions"],
                            "unresolved_rate": p["unresolved_rate"],
                        }
                        for p in per
                    ],
                    "mean_success_rate": float(np.mean([p["success_rate"] for p in per])),
                    "mean_actions": float(np.mean([p["mean_actions"] for p in per])),
                }
            )
    active_grid_rows_sorted = sorted(
        active_grid_rows,
        key=lambda r: (
            -r["mean_success_rate"],
            r["mean_actions"],
            -r["config"]["confidence_stop"],
            r["config"]["eig_stop"],
        ),
    )
    chosen_active_cfg_dict = active_grid_rows_sorted[0]["config"]
    chosen_active_cfg = ProbeConfig(**chosen_active_cfg_dict)
    active_selection_rule = (
        "validation seeds 3801/3802, 300 trials each, policy eig_greedy only; "
        "sort: mean_success_rate desc, mean_actions asc, confidence_stop desc, eig_stop asc"
    )

    log("active EIG: frozen config on test trials (seeds 3901/3902/3903, 300 trials each, 4 policies)")
    active_per_seed = []
    pooled_rows_by_policy: dict[str, list[dict]] = {p: [] for p in EIG_PROBE_POLICIES}
    for seed in ACTIVE_TEST_SEEDS:
        seed_rec = {"seed": seed, "policies": {}}
        for policy in EIG_PROBE_POLICIES:
            rows = _active_rows_for_seed(env, seed, ACTIVE_TRIALS_PER_SEED, chosen_active_cfg, policy)
            pooled_rows_by_policy[policy].extend(rows)
            seed_rec["policies"][policy] = summarize_probe_rows(rows, chosen_active_cfg)
        active_per_seed.append(seed_rec)
    probe_keys = [
        "mean_actions",
        "success_rate",
        "accuracy",
        "mean_final_confidence",
        "mean_final_entropy",
        "unresolved_rate",
        "exhausted_unresolved_rate",
        "unresolved_no_progress_rate",
        "invalid_exploration_rate",
        "low_value_action_rate",
        "info_positive_action_rate",
        "mean_eig_of_executed_actions",
    ]
    active_agg = {}
    for policy in EIG_PROBE_POLICIES:
        per = [r["policies"][policy] for r in active_per_seed]
        agg = _agg_probe(per, probe_keys)
        agg["mean_actions_by_family"] = {
            fam: mean_std([p["mean_actions_by_family"][fam] for p in per])
            for fam in ("color_only", "shape_only", "both")
        }
        pooled_rows = pooled_rows_by_policy[policy]
        acts = np.asarray([r["actions"] for r in pooled_rows], dtype=np.float64)
        succ = np.asarray([r["success"] for r in pooled_rows], dtype=np.float64)
        agg["pooled_trials"] = int(len(pooled_rows))
        agg["pooled_bootstrap_ci95"] = {
            "mean_actions": bootstrap_ci(lambda idx: float(acts[idx].mean()), len(acts), n_boot, seed=BOOTSTRAP_SEED + 10),
            "success_rate": bootstrap_ci(lambda idx: float(succ[idx].mean()), len(succ), n_boot, seed=BOOTSTRAP_SEED + 11),
        }
        active_agg[policy] = agg
    all_rows = [r for p in EIG_PROBE_POLICIES for r in pooled_rows_by_policy[p]]
    active_results = {
        "environment": active_env_info,
        "validation_grid": {
            "rule": active_selection_rule,
            "grid": active_grid_rows,
            "chosen_config": asdict(chosen_active_cfg),
        },
        "test": {
            "per_seed": active_per_seed,
            "aggregate_by_policy": active_agg,
            "eig_contrast_all_policies_pooled": eig_contrast(all_rows),
            "eig_contrast_eig_greedy_pooled": eig_contrast(pooled_rows_by_policy["eig_greedy"]),
            "eig_contrast_random_pooled": eig_contrast(pooled_rows_by_policy["random"]),
            "eig_contrast_fixed_pooled": eig_contrast(pooled_rows_by_policy["fixed"]),
            "eig_contrast_marginal_entropy_pooled": eig_contrast(pooled_rows_by_policy["marginal_entropy"]),
        },
        "definitions": {
            "eig": "EIG(a) = H(p_a) - E_x H(p_a(.|x)) = H(b_t) - E[H(b_{t+1}|a)] under the frozen prototype likelihood / finite observation alphabet; exact expected entropy reduction, no sampling approximation",
            "invalid_exploration_rate": "fraction of executed probe actions whose ex-ante EIG <= eig_zero_tol (1e-4); these are actions expected to yield no information",
            "low_value_action_rate": "fraction of executed actions whose ex-ante EIG <= the frozen eig_stop",
            "unresolved_no_progress_rate": "fraction of trials that end without (correct prediction and final confidence >= confidence_stop) and whose cumulative realised entropy drop is <= 0.01 nats",
            "exhausted_unresolved_rate": "fraction of trials that hit max_steps without success",
            "success_rate": "correct final MAP hypothesis AND final posterior confidence >= confidence_stop",
        },
    }
    results["active_eig"] = active_results
    log(
        "active: config=%s; mean actions eig=%.4f random=%.4f fixed=%.4f marginal=%.4f"
        % (
            chosen_active_cfg_dict,
            active_agg["eig_greedy"]["mean_actions"]["mean"],
            active_agg["random"]["mean_actions"]["mean"],
            active_agg["fixed"]["mean_actions"]["mean"],
            active_agg["marginal_entropy"]["mean_actions"]["mean"],
        )
    )

    # ---- 7. MDL toy: prequential code length during training ----
    early = [r for r in preq_records if r["i"] < 50]
    late = [r for r in preq_records if r["i"] >= TRAIN_STEPS - 50]
    results["mdl_toy"] = {
        "definition": "prequential NLL (nats) of colour / shape under a Gaussian prototype mixture coder (components = OPAL centres, weights = inner counts, isotropic bandwidth = 0.5*tolerance); computed BEFORE each training observe; toy diagnostic, not a full MDL comparison across model classes",
        "training_stream": {"seed": TRAIN_SEED, "steps": TRAIN_STEPS, "n_records": len(preq_records)},
        "early_window_i_lt_50": {
            "n": len(early),
            "color_nll_nats": mean_std([r["color"] for r in early]),
            "shape_nll_nats": mean_std([r["shape"] for r in early]),
        },
        "late_window_i_ge_250": {
            "n": len(late),
            "color_nll_nats": mean_std([r["color"] for r in late]),
            "shape_nll_nats": mean_std([r["shape"] for r in late]),
        },
        "novel_concept_nll_drop_on_test_streams": nll_agg,
        "novel_concept_definition": "for novel_color events: prequential colour NLL (mixture coder) before the first event that created a new colour prototype vs after it; analogously novel_shape / shape NLL",
    }

    results["protocol"] = {
        "format": "mdl-q3-calibration-v1",
        "representation": "Phase 0D OPAL frozen hand-engineered features: 3-dim median RGB colour + 64-dim pooled 8x8 silhouette, single object per frame; NOT the R2 learnable representation",
        "r2_representation_used": False,
        "seeds": {
            "train": TRAIN_SEED,
            "label_pool": LABEL_SEED,
            "stage2_map_pool": STAGE2_MAP_SEED,
            "val_pool": list(VAL_POOL_SEEDS),
            "val_stream": list(VAL_STREAM_SEEDS),
            "test_pool": list(TEST_POOL_SEEDS),
            "test_stream": list(TEST_STREAM_SEEDS),
            "final_eval_pool": FINAL_EVAL_SEED,
            "active_train": ACTIVE_TRAIN_SEED,
            "active_obs_pool": ACTIVE_OBS_SEED,
            "active_val": list(ACTIVE_VAL_SEEDS),
            "active_test": list(ACTIVE_TEST_SEEDS),
        },
        "seed_separation": "validation (3301/3302 pools, 3311/3312 streams, 3801/3802 trials) is disjoint from test (3401-3403 pools, 3501-3503 streams, 3901-3903 trials); all are new and disjoint from Phase 0D/R1 seeds used previously",
        "target_fpr": TARGET_FPR,
        "bootstrap": {"n_boot": int(n_boot), "seed": BOOTSTRAP_SEED, "ci": "percentile 95%"},
        "thresholds_frozen_before_test": True,
        "test_seeds_used_for_any_selection": False,
        "detection_counts_validation": VAL_COUNTS,
        "detection_counts_test": TEST_COUNTS,
        "n_boot": int(n_boot),
    }
    results["runtime_seconds"] = float(time.time() - t_start)

    # -- hand-written negative / caveat notes (facts verified against the run) --
    neg = [
        "nearest_dispersion (Welford dispersion of the nearest prototype) is not a useful OOD score here: AUROC is below chance (see detection pooled auroc_all_scores), because the prototypes have similar in-class dispersion.",
        "novel_combo (blue-square: both attributes known, unseen composition) is not flagged by attribute novelty; its AUROC vs known is below 0.5, as expected because this detector scores attribute distance, not composition novelty. Composition novelty is handled separately as a ledger/composition update.",
        "noise events (colour jitter 45, pixel sigma 4) can have novelty below the frozen threshold and are then accepted as known; only the fraction above threshold enters pending. This is a recall limitation, not a failure of the pending mechanism.",
        "Noise false-promotion rate is measured relative to noise events of one stream mix; the stream plan is random with weights (0.60 known, 0.12 slight, 0.08 noise, 0.06 novel_combo, 0.07 novel_color, 0.07 novel_shape). Different base rates would change absolute counts.",
        "Active EIG is an abstract two-sensor attribute-probing task (probe colour / probe shape) with a known candidate set and frozen prototypes; no world actions, no new-concept learning inside trials, no general optimal EIG policy, no multi-object/partial-observability setting.",
        "All results are on OPAL hand-engineered features. Nothing here was evaluated on the R2 learnable representation (encoder / R4 concepts).",
        "The candidate hypothesis space for the EIG experiment is finite and experimenter-provided (3 colours x 3 shapes); the Gaussian-kernel bandwidth is fixed at 0.5*tolerance and was not re-tuned for Q3.",
        "Temperature scaling by validation NLL hit the pre-registered grid lower bound T*=0.25 because validation accuracy is 100% (separable pools); ECE after calibration (~5e-5) is therefore a boundary solution. The uncalibrated T=1 ECE (~0.166) shows the base distance-softmax is strongly UNDER-confident (mean confidence 0.834 vs accuracy 1.0). Validation NLL at T=0.10/0.05/0.01 keeps decreasing, confirming the ill-posedness.",
        "In the active-probe environment eig_greedy and marginal_entropy chose identical actions on all validation and test trials; no advantage of full EIG over the cheaper marginal-entropy heuristic was demonstrated. Success rate is ~0.77 at the validation-selected confidence_stop=0.95 and max_steps=4 because the normalised kernel likelihood often leaves shape hypotheses with posterior confidence 0.5-0.9 after 4 probes; unresolved trials are mostly correct (accuracy ~0.96 > success ~0.77).",
        "Under the frozen test config (confirm_count=2) no unverified_hypothesis ledger entries occur, because the second matching observation immediately confirms the pending cluster; that ledger kind is implemented, unit-tested, and occurs under confirm_count >= 3.",
        "The always-update OPAL control also reaches 100% final stage2 accuracy despite creating 29 noise colour prototypes per stream; accuracy alone hides model pollution (consistent with Phase 0D).",
        "In the online scheduling stream, 0.8% of known and 10.1% of slight-variation events enter pending (validation-frozen threshold targets 5% FPR over the combined known+slight pool); most of those pending clusters expire unconfirmed and are recorded as rejected anomalies. The detection FPR on the slight-variation subgroup alone is ~8.1% (mean over seeds) vs ~0.3% on standard known samples.",
    ]
    results["negative_results_and_limitations"] = neg
    return results


def _print_summary(results: dict) -> None:
    det = results["detection"]
    print("\n=== Q3 SUMMARY (OPAL hand features only; NOT R2 representation) ===")
    print("threshold (validation, novelty_max, target FPR 0.05):", round(det["validation"]["threshold_novelty_max"], 4))
    print("validation AUROC novelty_max:", round(det["validation"]["auroc"]["novelty_max"], 4))
    print("test pooled AUROC novelty_max:", round(det["test"]["pooled"]["auroc_novelty_max"], 4), det["test"]["pooled"]["auroc_novelty_max_bootstrap_ci95"])
    for name in SCORE_NAMES:
        print("  score", name, "test pooled AUROC:", round(det["test"]["pooled"]["auroc_all_scores"][name], 4))
    tm = det["test"]["pooled"]["threshold_metrics_primary"]
    print("test threshold metrics primary: TPR", tm["tpr"], "FNR", tm["fnr"], "FPR", tm["fpr"], "precision", tm["precision"])
    print("test subtype TPR:", {k: round(v["mean"], 4) for k, v in det["test"]["aggregate_across_seeds"]["subtype_tpr_novelty_max"].items()})
    print("test subtype AUROC:", {k: round(v["mean"], 4) for k, v in det["test"]["aggregate_across_seeds"]["subtype_auroc_novelty_max"].items()})
    ece = results["ece"]
    print("temperature T*:", round(ece["temperature"], 4))
    print("test ECE before -> after:", round(ece["test"]["pooled"]["ece_before_T1"], 4), "->", round(ece["test"]["pooled"]["ece_after_temperature"], 4), ece["test"]["pooled"]["ece_after_temperature_bootstrap_ci95"])
    ss = results["stream_scheduler"]
    print("stream selected config:", ss["selected_config"])
    sa = ss["test"]["aggregate"]
    print("stream test noise false-promotion rate:", sa["noise_false_promotion_rate"], "created color/shape protos on noise:", sa["noise_created_color_protos"]["mean"], sa["noise_created_shape_protos"]["mean"])
    print("stream test final stage2 both_acc:", sa["final_stage2_both_acc"], "final protos:", sa["final_color_protos"]["mean"], sa["final_shape_protos"]["mean"])
    print("always control noise created color/shape:", ss["always_control"]["aggregate"]["always_noise_created_color"]["mean"], ss["always_control"]["aggregate"]["always_noise_created_shape"]["mean"], "final both_acc:", ss["always_control"]["aggregate"]["final_stage2_both_acc"]["mean"])
    print("stream memory total_pickle_bytes:", sa["memory_total_pickle_bytes"], "tracked:", sa["memory_tracked_total_bytes"])
    ae = results["active_eig"]
    print("active selected config:", ae["validation_grid"]["chosen_config"])
    for pol in EIG_PROBE_POLICIES:
        a = ae["test"]["aggregate_by_policy"][pol]
        print(
            "  policy", pol,
            "actions", round(a["mean_actions"]["mean"], 4), "+/-", round(a["mean_actions"]["std"], 4),
            "success", round(a["success_rate"]["mean"], 4),
            "invalid", round(a["invalid_exploration_rate"]["mean"], 4),
            "unresolved_no_progress", round(a["unresolved_no_progress_rate"]["mean"], 4),
        )
    print("runtime seconds:", round(results["runtime_seconds"], 2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Q3 calibration experiment on OPAL hand features")
    ap.add_argument("--out", default=str(ROOT / "runs" / "q3" / "q3_calibration_results.json"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    results = run_experiment(n_boot=args.bootstrap)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(results), ensure_ascii=False, indent=1), encoding="utf-8")
    _print_summary(results)
    log(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
