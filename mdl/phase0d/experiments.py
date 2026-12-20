"""Formal Phase 0D experiment runners (CPU-only, deterministic per seed)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

from .bench import process_memory_bytes, summarize_ns
from .eval import (
    build_continual_pools,
    build_eval_pools,
    evaluate_pool,
    evaluate_stage1,
    evaluate_stage2,
    evaluate_variation,
    filter_pool,
)
from .features import single_object_features
from .opal import FullRefitLearner, OnlinePrototypeLearner, OpalConfig
from .streams import (
    SCHED_EVENT_TYPES,
    SCHED_WARMUP,
    SchedulingStream,
    sched_warmup_stream,
    staged_stream,
)
from .scheduler import SchedulerConfig, SurpriseScheduledLearner

FORMAL_SEEDS = (101, 202, 303)
CHECK_STEPS = (30, 60, 120, 240, 450, 600, 750, 900, 1050, 1200)
STAGE_CHECK_STEPS = (600, 750, 1050, 1200)
RESUME_SPLIT = 600


def _now() -> int:
    return time.perf_counter_ns()


def checkpoint_eval(learner, step: int, pools: dict) -> dict:
    if step <= 750:
        return {"stage1": evaluate_stage1(learner, pools)}
    out = {"stage2": evaluate_stage2(learner, pools)}
    if step == 1200:
        out["variation"] = evaluate_variation(learner, pools)
    return out


def _learner_summary(learner) -> dict:
    return {
        "stats": learner.stats(),
        "prototype_counts": learner.prototype_counts(),
        "color_prototypes": int(len(learner.color_protos)),
        "shape_prototypes": int(len(learner.shape_protos)),
        "composition_cells": len(learner.composition),
    }


def run_incremental(seed: int, pools: dict, cfg: Optional[OpalConfig] = None) -> dict:
    """0D-2 mechanics: one experience at a time, per-step costs, learning curve."""
    cfg = cfg or OpalConfig()
    stream = staged_stream(seed)
    learner = OnlinePrototypeLearner(cfg)
    gen_ns, load_ns, infer_ns, update_ns, eval_ns = [], [], [], [], []
    checkpoints = []
    missing = 0
    mem_before = process_memory_bytes()
    loop_t0 = _now()
    for i in range(stream.length):
        t0 = _now()
        frame, truth = stream.experience(i)
        t1 = _now()
        gen_ns.append(t1 - t0)
        # In-memory handoff: the stream returns an array; no disk/loader cost.
        t2 = _now()
        load_ns.append(t2 - t1)
        feats = single_object_features(frame)
        t3 = _now()
        infer_ns.append(t3 - t2)
        if feats is None:
            missing += 1
        else:
            learner.learn(feats, frame)
            t4 = _now()
            update_ns.append(t4 - t3)
        if i + 1 in CHECK_STEPS:
            te0 = _now()
            ev = checkpoint_eval(learner, i + 1, pools)
            te1 = _now()
            eval_ns.append(te1 - te0)
            checkpoints.append(
                {
                    "step": i + 1,
                    "segment": truth["segment"],
                    "evals": ev,
                    "prototype_counts": learner.prototype_counts(),
                    "composition_cells": len(learner.composition),
                    "stats": learner.stats(),
                }
            )
    loop_wall_ns = _now() - loop_t0
    mem_after = process_memory_bytes()
    result = {
        "seed": seed,
        "learner": "OPAL_local",
        "config": asdict(cfg),
        "stream_length": stream.length,
        "segment_ends": stream.segment_end_indexes(),
        "missing_features": missing,
        "checkpoints": checkpoints,
        "timings": {
            "generation": summarize_ns(gen_ns),
            "data_loading": summarize_ns(load_ns),
            "inference_perception_assignment": summarize_ns(infer_ns),
            "learning_update": summarize_ns(update_ns),
            "evaluation": summarize_ns(eval_ns),
            "loop_wall_ms": round(loop_wall_ns / 1e6, 3),
        },
        "stats": learner.stats(),
        "state_hash": learner.state_hash(),
        "memory": {"before": mem_before, "after": mem_after},
    }
    return result


def run_local_vs_full(seed: int, pools: dict, cfg: Optional[OpalConfig] = None) -> dict:
    """0D-3: local (OPAL) vs full-refit control on exactly the same stream/frames/features."""
    cfg = cfg or OpalConfig()
    stream = staged_stream(seed)
    local = OnlinePrototypeLearner(cfg)
    full = FullRefitLearner(cfg)
    local_update_ns, full_update_ns, gen_ns, infer_ns, eval_ns = [], [], [], [], []
    checkpoints = []
    missing = 0
    mem_before = process_memory_bytes()
    loop_t0 = _now()
    for i in range(stream.length):
        t0 = _now()
        frame, truth = stream.experience(i)
        t1 = _now()
        gen_ns.append(t1 - t0)
        feats = single_object_features(frame)
        t2 = _now()
        infer_ns.append(t2 - t1)
        if feats is None:
            missing += 1
            continue
        t3 = _now()
        local.learn(feats, frame)
        t4 = _now()
        local_update_ns.append(t4 - t3)
        t5 = _now()
        full.learn(feats, frame)
        t6 = _now()
        full_update_ns.append(t6 - t5)
        if i + 1 in STAGE_CHECK_STEPS:
            te0 = _now()
            ev = checkpoint_eval(local, i + 1, pools)
            evf = checkpoint_eval(full, i + 1, pools)
            te1 = _now()
            eval_ns.append(te1 - te0)
            checkpoints.append(
                {
                    "step": i + 1,
                    "segment": truth["segment"],
                    "local": {**_learner_summary(local), "evals": ev},
                    "full_refit": {**_learner_summary(full), "evals": evf},
                }
            )
    loop_wall_ns = _now() - loop_t0
    mem_after = process_memory_bytes()
    return {
        "seed": seed,
        "stream_length": stream.length,
        "missing_features": missing,
        "config": asdict(cfg),
        "checkpoints": checkpoints,
        "timings": {
            "generation": summarize_ns(gen_ns),
            "inference_perception": summarize_ns(infer_ns),
            "local_learning_update": summarize_ns(local_update_ns),
            "full_refit_update": summarize_ns(full_update_ns),
            "evaluation": summarize_ns(eval_ns),
            "loop_wall_ms": round(loop_wall_ns / 1e6, 3),
        },
        "stats": {"local": local.stats(), "full_refit": full.stats()},
        "state_hashes": {"local": local.state_hash(), "full_refit": None},
        "memory": {"before": mem_before, "after": mem_after},
    }


def resume_check(seed: int, out_path: Optional[str | Path] = None, cfg: Optional[OpalConfig] = None) -> dict:
    """Save at RESUME_SPLIT, reload into a fresh learner, continue; compare final state hash."""
    cfg = cfg or OpalConfig()
    stream = staged_stream(seed)
    a = OnlinePrototypeLearner(cfg)
    b = OnlinePrototypeLearner(cfg)
    for i in range(stream.length):
        frame = stream.experience(i)[0]
        f = single_object_features(frame)
        if f is not None:
            a.learn(f, frame)
            if i < RESUME_SPLIT:
                b.learn(f, frame)
    state_path = Path(out_path) if out_path is not None else None
    if state_path is not None:
        b.save(state_path)
        b = OnlinePrototypeLearner.load(state_path)
        state_bytes = state_path.stat().st_size
    else:
        # in-memory pickle round-trip via a temporary file
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.pkl"
            b.save(p)
            b = OnlinePrototypeLearner.load(p)
            state_bytes = p.stat().st_size
    for i in range(RESUME_SPLIT, stream.length):
        frame = stream.experience(i)[0]
        f = single_object_features(frame)
        if f is not None:
            b.learn(f, frame)
    return {
        "seed": seed,
        "split_at": RESUME_SPLIT,
        "uninterrupted_state_hash": a.state_hash(),
        "resumed_state_hash": b.state_hash(),
        "hashes_equal": a.state_hash() == b.state_hash(),
        "state_file_bytes": int(state_bytes),
        "replay_entries_after_resume": len(b.replay),
    }


def replay_check(seed: int, index: int = 120) -> dict:
    import hashlib

    stream = staged_stream(seed)
    f1, t1 = stream.experience(index)
    f2, t2 = stream.experience(index)
    return {
        "index": index,
        "frames_byte_identical": bool(np.array_equal(f1, f2)),
        "frame_sha256": hashlib.sha256(f1.tobytes()).hexdigest(),
        "truth_equal": t1 == t2,
    }


def run_seed(seed: int, out_dir: str | Path, pools: Optional[dict] = None) -> dict:
    """Run 0D-2 + 0D-3 experiment for one seed and write result.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if pools is None:
        pools = build_eval_pools()
    inc = run_incremental(seed, pools)
    lvf = run_local_vs_full(seed, pools)
    res = resume_check(seed, out / f"state_at_{RESUME_SPLIT}.pkl")
    rep = replay_check(seed)
    result = {
        "format": "mdl-phase0d-v0.1",
        "seed": seed,
        "config": asdict(OpalConfig()),
        "protocol": {
            "check_steps": list(CHECK_STEPS),
            "stage_check_steps": list(STAGE_CHECK_STEPS),
            "resume_split": RESUME_SPLIT,
            "stream": "staged single-object stream: stage1 600 / novel_combo 150 / new_values 300 / slight_variation 150",
            "eval_probe_seeds": "mdl.phase0d.eval.POOL_SEEDS",
            "gpu_used": False,
        },
        "incremental": inc,
        "local_vs_full": lvf,
        "resume": res,
        "replay": rep,
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return result


SCHEDULER_SEEDS = (401, 402, 403)
SCHEDULER_POLICIES = ("always", "fixed", "multi_indicator")


def run_scheduler_seed(seed: int, pools: dict, sched_config: Optional[SchedulerConfig] = None) -> dict:
    """0D-4: compare always / fixed-threshold / multi-indicator on identical warmup+events."""
    cfg = OpalConfig()
    scfg = sched_config or SchedulerConfig()
    warm = sched_warmup_stream(seed)
    sstream = SchedulingStream(seed)
    learners = {
        p: SurpriseScheduledLearner(policy=p, config=cfg, sched_config=scfg) for p in SCHEDULER_POLICIES
    }
    # Shared warm-up: identical observations and identical local updates for every policy.
    warm_features = []
    for i in range(warm.length):
        frame, _ = warm.experience(i)
        f = single_object_features(frame)
        warm_features.append((frame, f))
    warmup_eval = {}
    for p, learner in learners.items():
        for frame, f in warm_features:
            if f is not None:
                learner.warmup(f, frame)
        ev = evaluate_stage1(learner, pools)
        warmup_eval[p] = {
            "prototype_counts": learner.prototype_counts(),
            "composition_cells": len(learner.composition),
            "color_acc": ev["color_acc"],
            "shape_acc": ev["shape_acc"],
            "both_acc": ev["both_acc"],
        }
    update_ns = {p: [] for p in SCHEDULER_POLICIES}
    gen_ns, infer_ns = [], []
    missing = 0
    records = {
        p: {
            "by_event": {et: {"n": 0, "triggered": 0, "new_proto_events": 0, "created_color": 0, "created_shape": 0, "mean_novelty": 0.0} for et in SCHED_EVENT_TYPES},
            "kind_counts": {},
        }
        for p in SCHEDULER_POLICIES
    }
    ind_sum = {et: 0.0 for et in SCHED_EVENT_TYPES}
    for i in range(sstream.length):
        t0 = _now()
        frame, truth = sstream.experience(i)
        t1 = _now()
        gen_ns.append(t1 - t0)
        f = single_object_features(frame)
        t2 = _now()
        infer_ns.append(t2 - t1)
        et = truth["event_type"]
        if f is None:
            missing += 1
            continue
        for p in SCHEDULER_POLICIES:
            t3 = _now()
            info = learners[p].observe(f, frame, i)
            t4 = _now()
            update_ns[p].append(t4 - t3)
            rec = records[p]["by_event"][et]
            rec["n"] += 1
            rec["triggered"] += int(info["triggered"])
            rec["new_proto_events"] += int(info["created_color"] or info["created_shape"])
            rec["created_color"] += int(info["created_color"])
            rec["created_shape"] += int(info["created_shape"])
            rec["mean_novelty"] += info["indicators"]["novelty"]
            ind_sum[et] += info["indicators"]["novelty"]
    # final evaluation is separate from learning time
    eval_ns = []
    final = {}
    for p, learner in learners.items():
        te0 = _now()
        ev2 = evaluate_stage2(learner, pools)
        evv = evaluate_variation(learner, pools)
        te1 = _now()
        eval_ns.append(te1 - te0)
        final[p] = {"stage2": ev2, "variation": evv, "stats": learner.stats()}
        for rec in records[p]["by_event"].values():
            if rec["n"]:
                rec["mean_novelty"] = round(rec["mean_novelty"] / rec["n"], 4)
        # merge scheduler-level kind counts
        for k, v in learner.kind_counts.items():
            records[p]["kind_counts"][k] = records[p]["kind_counts"].get(k, 0) + v
    out = {
        "seed": seed,
        "warmup": {"n": warm.length, "eval": warmup_eval},
        "scheduled": {
            "n": sstream.length,
            "missing_features": missing,
            "event_plan_counts": {et: sstream.plan.count(et) for et in SCHED_EVENT_TYPES},
            "schedule_seed": seed,
        },
        "config": {"opal": asdict(cfg), "scheduler": asdict(scfg)},
        "policies": {
            p: {
                "records": records[p],
                "final_eval": final[p],
                "update_timing": summarize_ns(update_ns[p]),
                "total_update_ms": round(sum(update_ns[p]) / 1e6, 3),
            }
            for p in SCHEDULER_POLICIES
        },
        "shared_timing": {
            "generation": summarize_ns(gen_ns),
            "inference": summarize_ns(infer_ns),
            "evaluation_total_ms": round(sum(eval_ns) / 1e6, 3),
        },
        "memory": process_memory_bytes(),
        "protocol": {
            "policies": list(SCHEDULER_POLICIES),
            "warmup_steps": SCHED_WARMUP,
            "scheduled_steps": sstream.length,
            "weights": "known .60 / slight .12 / noise .08 / novel_combo .06 / novel_color .07 / novel_shape .07",
            "gpu_used": False,
        },
    }
    return out


# ---------------------------------------------------------------------------
# 0D-6 Continual learning / forgetting (4 colours x 4 shapes, staged additions)
# ---------------------------------------------------------------------------
CONTINUAL_SEEDS = (601, 602, 603)
CONTINUAL_STAGE_STEPS = (400, 900, 1500, 1700)
CONT_V2_COMBOS = tuple((c, s) for c in ("red", "blue") for s in ("circle", "square"))
CONT_V2_STEP2 = (("green", "circle"), ("green", "square"), ("green", "triangle"), ("red", "triangle"), ("blue", "triangle"))
def _continual_segments():
    """Batch1 2x2 -> Batch2 (3x3 new-attribute combos) -> Batch3 (new yellow/diamond combos) -> Batch4 all 4x4."""
    import itertools

    from .streams import Segment, ObjectStreamSpec

    colors4 = ("red", "blue", "green", "yellow")
    shapes4 = ("circle", "square", "triangle", "diamond")
    all4 = tuple(itertools.product(colors4, shapes4))
    old2 = set(CONT_V2_COMBOS)
    new2 = set(CONT_V2_STEP2)
    # combos first appearing when yellow / diamond are added (16 - 9)
    new3 = tuple(c for c in all4 if c not in set(CONT_V2_STEP2) and c not in old2 and (c[0] == "yellow" or c[1] == "diamond"))
    return [
        Segment("batch1", ObjectStreamSpec(combos=CONT_V2_COMBOS), 400),
        Segment("batch2", ObjectStreamSpec(combos=CONT_V2_STEP2), 500),
        Segment("batch3", ObjectStreamSpec(combos=new3), 600),
        Segment("batch4", ObjectStreamSpec(combos=all4), 200),
    ], new3


from .streams import ConceptStream


def _cont_eval(learner, cpools: dict, stage: int) -> dict:
    """Evaluation at a stage boundary; never used for learner update."""
    if stage == 1:
        return {"vocab2": evaluate_pool(learner, cpools["cal_2"], cpools["test_2"], ["all"])}
    if stage == 2:
        test3 = cpools["test_3"]
        old = filter_pool(test3, lambda m: m["combo"] in CONT_V2_COMBOS)
        new = filter_pool(test3, lambda m: m["combo"] in CONT_V2_STEP2)
        return {
            "vocab3_all": evaluate_pool(learner, cpools["cal_3"], test3, ["all"]),
            "old_batch1_combos": evaluate_pool(learner, cpools["cal_3"], old, ["all"]),
            "new_batch2_combos": evaluate_pool(learner, cpools["cal_3"], new, ["all"]),
        }
    test4 = cpools["test_4"]
    old = filter_pool(test4, lambda m: m["combo"] in CONT_V2_COMBOS)
    mid = filter_pool(test4, lambda m: m["combo"] in CONT_V2_STEP2)
    # combos introduced at batch3: all vocabs4 combos not in vocab3 (i.e. yellow or diamond)
    new = filter_pool(test4, lambda m: m["combo"] not in set(CONT_V2_STEP2) and m["combo"] not in set(CONT_V2_COMBOS))
    return {
        "vocab4_all": evaluate_pool(learner, cpools["cal_4"], test4, ["all"]),
        "old_batch1_combos": evaluate_pool(learner, cpools["cal_4"], old, ["all"]),
        "new_batch2_combos": evaluate_pool(learner, cpools["cal_4"], mid, ["all"]),
        "new_batch3_combos": evaluate_pool(learner, cpools["cal_4"], new, ["all"]),
    }


def run_continual_seed(seed: int, cpools: Optional[dict] = None, cfg: Optional[OpalConfig] = None) -> dict:
    """0D-6: continual additions of new colours/shapes/similar concepts; local vs full refit."""
    cfg = cfg or OpalConfig()
    if cpools is None:
        cpools = build_continual_pools()
    segments, new3 = _continual_segments()
    stream = ConceptStream(seed, segments, name="continual")
    local = OnlinePrototypeLearner(cfg)
    full = FullRefitLearner(cfg)
    checkpoints = []
    local_update_ns, full_update_ns, gen_ns, infer_ns, eval_ns = [], [], [], [], []
    missing = 0
    for i in range(stream.length):
        t0 = _now()
        frame, truth = stream.experience(i)
        t1 = _now()
        gen_ns.append(t1 - t0)
        f = single_object_features(frame)
        t2 = _now()
        infer_ns.append(t2 - t1)
        if f is None:
            missing += 1
            continue
        t3 = _now()
        local.learn(f, frame)
        t4 = _now()
        local_update_ns.append(t4 - t3)
        t5 = _now()
        full.learn(f, frame)
        t6 = _now()
        full_update_ns.append(t6 - t5)
        if i + 1 in CONTINUAL_STAGE_STEPS:
            stage = CONTINUAL_STAGE_STEPS.index(i + 1) + 1
            te0 = _now()
            ev_local = _cont_eval(local, cpools, stage)
            ev_full = _cont_eval(full, cpools, stage)
            te1 = _now()
            eval_ns.append(te1 - te0)
            checkpoints.append(
                {
                    "step": i + 1,
                    "segment": truth["segment"],
                    "stage": stage,
                    "local": {"stats": local.stats(), "prototype_counts": local.prototype_counts(), "composition_cells": len(local.composition), "evals": ev_local},
                    "full_refit": {"stats": full.stats(), "prototype_counts": full.prototype_counts(), "composition_cells": len(full.composition), "evals": ev_full},
                }
            )
    return {
        "seed": seed,
        "stream_length": stream.length,
        "missing_features": missing,
        "segments": [{"name": s.name, "n": s.n} for s in segments],
        "config": asdict(cfg),
        "checkpoints": checkpoints,
        "timings": {
            "generation": summarize_ns(gen_ns),
            "inference": summarize_ns(infer_ns),
            "local_update": summarize_ns(local_update_ns),
            "full_refit_update": summarize_ns(full_update_ns),
            "evaluation": summarize_ns(eval_ns),
        },
        "stats": {"local": local.stats(), "full_refit": full.stats()},
        "gpu_used": False,
    }
