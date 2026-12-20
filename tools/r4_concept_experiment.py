"""R4: adaptive label-free concept learning on the R2 learned perception embeddings.

The concept stream is generated on demand from the world; only raw frames and
provenance keys reach the encoder/concept learner.  Oracle colour/shape names
are used exclusively in the evaluation report at phase boundaries.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.r1.concepts import ConceptConfig, ConceptLearner, cluster_purity, evaluate_concepts
from mdl.r1.perception import encode_frames, load_encoder_checkpoint, torch_available, choose_device
from mdl.r1.probes import build_probe_pools, render_probe_frame, R1_COLORS, R1_SHAPES
from mdl.evaluation.metrics import adjusted_rand_index, best_label_mapping, normalized_mutual_info

STREAM_PHASES = (
    ("p1", (("red", "circle"), ("red", "square"), ("blue", "circle"), ("blue", "square")), 240),
    ("p2", tuple((c, s) for c in ("red", "blue", "green") for s in ("circle", "square", "triangle")), 360),
    ("p3", tuple((c, s) for c in R1_COLORS for s in R1_SHAPES), 480),
    ("p4", tuple((c, s) for c in R1_COLORS for s in R1_SHAPES), 240),
)
CONCEPT_STREAM_SEEDS_FORMAL = (9411, 9422, 9433)
CONCEPT_STREAM_SEED_TUNING = 9400


def sample_concept_observation(seed: int, phase: str, index: int, combos: tuple) -> tuple[np.ndarray, dict]:
    """Deterministic raw observation for a concept stream index (no labels in frame)."""
    rng = random.Random(f"{seed}:{phase}:{index}")
    color, shape = combos[rng.randrange(len(combos))]
    radius = int(rng.choice((5, 7, 9)))
    angle = float(rng.choice((-20.0, 0.0, 20.0)))
    bg_name = str(rng.choice(("dark", "slate", "light")))
    frame, meta = render_probe_frame(
        color, shape, radius, rng=rng, angle=angle, bg_name=bg_name, noise_sigma=0.0
    )
    prov = {
        "regenerator": {"kind": "concept_stream", "seed": int(seed), "phase": phase, "index": int(index)},
        "source": "r4_concept_stream",
        "phase": phase,
        "index": int(index),
    }
    return frame, {"meta": meta, "provenance": prov}


def _make_stream(seed: int, total_scale: float = 1.0) -> list[dict]:
    out = []
    for phase, combos, n in STREAM_PHASES:
        nn = max(2, int(round(n * total_scale)))
        for i in range(nn):
            frame, info = sample_concept_observation(seed, phase, i, combos)
            out.append({"phase": phase, "frame": frame, "meta": info["meta"], "provenance": info["provenance"], "combos": combos})
    return out


def _seen_set(phase: str) -> set[str]:
    for name, combos, _ in STREAM_PHASES:
        if name == phase:
            return {f"{c}_{s}" for c, s in combos}
    raise KeyError(phase)


def _eval_phase(learner: ConceptLearner, pools: dict, probe_embs: dict, phase: str) -> dict:
    seen = _seen_set(phase)
    fit_pool = pools["probe_fit"]
    Xf = probe_embs["probe_fit"]
    fit_idx = [i for i, m in enumerate(fit_pool.meta) if m["combo"] in seen]
    rid = learner.assign_batch(Xf[fit_idx])
    mapping = best_label_mapping(rid.tolist(), [fit_pool.meta[i]["combo"] for i in fit_idx])
    out = {"n_prototypes": len(learner.protos), "n_expected": len(seen), "suites": {}}
    for suite in ("base", "position", "size", "rotation", "background", "noise", "occlusion"):
        pool = pools[suite]
        idx = [i for i, m in enumerate(pool.meta) if m["combo"] in seen]
        if not idx:
            continue
        embs = probe_embs[suite][idx]
        ids = learner.assign_batch(embs)
        metas = [pool.meta[i] for i in idx]
        combos = np.asarray([m["combo"] for m in metas])
        pred = np.asarray([mapping.get(int(c)) for c in ids], dtype=object)
        acc = float(np.mean(pred == combos))
        # derive colour/shape hits from named combo prediction (handle unmapped prototypes)
        pc, ps = [], []
        for p, m in zip(pred, metas):
            if isinstance(p, str) and "_" in p:
                a, b = p.split("_", 1)
            else:
                a, b = None, None
            pc.append(a == m["color"])
            ps.append(b == m["shape"])
        c_acc = float(np.mean(pc))
        s_acc = float(np.mean(ps))
        out["suites"][suite] = {
            "n": int(len(metas)),
            "both_acc": round(acc, 4),
            "color_acc": round(c_acc, 4),
            "shape_acc": round(s_acc, 4),
            "ari_combo": round(adjusted_rand_index(ids.tolist(), combos.tolist()), 4),
            "color_purity": round(cluster_purity(ids, np.asarray([m["color"] for m in metas])), 4),
            "shape_purity": round(cluster_purity(ids, np.asarray([m["shape"] for m in metas])), 4),
        }
    out["mapping"] = {str(k): v for k, v in sorted(mapping.items())}
    return out


def run_candidate(encoder, pools, probe_embs, stream: list[dict], cfg: ConceptConfig, device: str, seed: int, name: str, phases_scale=1.0) -> dict:
    learner = ConceptLearner(cfg)
    phase_results = {}
    obs_count = 0
    by_phase = {"p1": 0, "p2": 0, "p3": 0, "p4": 0}
    phase_order = []
    for item in stream:
        if item["phase"] not in by_phase:
            by_phase[item["phase"]] = 0
        by_phase[item["phase"]] += 1
    # encode all frames of the stream with the frozen perception encoder (no labels)
    frames = np.stack([it["frame"] for it in stream], axis=0)
    embs = encode_frames(encoder, frames, device=device, batch_size=128)
    for i, item in enumerate(stream):
        info = learner.observe(embs[i], provenance=f"{seed}:{item['phase']}:{item['provenance']['index']}")
        obs_count += 1
        if i == len(stream) - 1 or stream[i + 1]["phase"] != item["phase"]:
            ev = _eval_phase(learner, pools, probe_embs, item["phase"])
            ev.update({
                "phase": item["phase"],
                "observations_so_far": obs_count,
                "events_so_far": _event_counts(learner),
                "prototypes": [{"id": p["id"], "count": p["count"], "created_step": p["created_step"], "splits": p["splits"], "merges": p["merges"]} for p in learner.protos],
            })
            phase_results[item["phase"]] = ev
    return {
        "name": name,
        "seed": seed,
        "config": {**cfg.__dict__},
        "summary": learner.summary(),
        "event_counts": _event_counts(learner),
        "phase_results": phase_results,
        "final_events_tail": learner.events[-15:],
        "prototype_stats": {"count": len(learner.protos), "pending": len(learner.pending), "accepted_observations": int(sum(p["count"] for p in learner.protos))},
    }


def _event_counts(learner: ConceptLearner) -> dict:
    d = {}
    for e in learner.events:
        d[e["event"]] = d.get(e["event"], 0) + 1
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=str(ROOT / "runs/r1/perception_encoder.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs/r1/r4_concept_results.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CONCEPT_STREAM_SEEDS_FORMAL))
    ap.add_argument("--accept", type=float, default=0.30)
    ap.add_argument("--candidate-tol", type=float, default=0.20)
    ap.add_argument("--confirm-new", type=int, default=2)
    ap.add_argument("--confirm-split", type=int, default=3)
    ap.add_argument("--warn-fraction", type=float, default=0.72)
    ap.add_argument("--merge-threshold", type=float, default=0.06)
    ap.add_argument("--merge-min-count", type=int, default=3)
    ap.add_argument("--ema-alpha", type=float, default=0.05)
    ap.add_argument("--probe-offset", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if not torch_available():
        raise SystemExit("PyTorch required; use .venv Python")
    device = choose_device(args.device)
    encoder, ckpt = load_encoder_checkpoint(args.encoder, device=device)
    encoder.eval()
    pools = build_probe_pools(seed_offset=args.probe_offset)
    import torch
    with torch.no_grad():
        probe_embs = {name: encode_frames(encoder, pool.frames, device=device, batch_size=128) for name, pool in pools.items()}
    cfg = ConceptConfig(
        accept_threshold=args.accept,
        candidate_tol=args.candidate_tol,
        confirm_new=args.confirm_new,
        confirm_split=args.confirm_split,
        warn_fraction=args.warn_fraction,
        merge_threshold=args.merge_threshold,
        merge_min_count=args.merge_min_count,
        ema_alpha=args.ema_alpha,
    )
    ablations = {
        "adaptive": cfg,
        "immediate_no_merge": ConceptConfig(
            **{**cfg.__dict__, "confirm_new": 1, "confirm_split": 9999, "warn_fraction": 9.0, "merge_threshold": -1.0}
        ),
    }
    results = {"format": "mdl-phase0d-r1-r4-v0.1", "encoder": args.encoder, "encoder_summary": ckpt.get("summary"), "seeds": args.seeds, "probe_seed_offset": args.probe_offset, "runs": {}}
    for seed in args.seeds:
        stream = _make_stream(seed)
        results["runs"][str(seed)] = {}
        for name, c in ablations.items():
            res = run_candidate(encoder, pools, probe_embs, stream, c, device, seed, name)
            results["runs"][str(seed)][name] = res
            fin = res["phase_results"].get("p4", {})
            print(
                f"[r4] seed={seed} {name}: protos={res['prototype_stats']['count']} expected16 "
                f"base={fin.get('suites', {}).get('base', {}).get('both_acc')} "
                f"background={fin.get('suites', {}).get('background', {}).get('both_acc')} "
                f"events={res['event_counts']}",
                flush=True,
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r4] wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
