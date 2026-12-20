"""R6: provenance memory, raw-frame recovery, and evidence-based correction.

Mechanism validation on the prior real failure: Phase 0D seed 602 shape
over-segmentation (5 shape prototypes for 4 shapes).  Every observation is
stored as a lightweight provenance record; raw frames are kept as a bounded
anchor set or recovered deterministically from the stream seed.  After
training, recalled raw evidence is re-encoded and used to identify and merge
the duplicate shape prototypes.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.phase0d.experiments import _continual_segments
from mdl.phase0d.streams import ConceptStream
from mdl.phase0d.features import single_object_features
from mdl.phase0d.opal import OnlinePrototypeLearner, OpalConfig
from mdl.phase0d.eval import build_continual_pools, evaluate_pool
from mdl.r1.memory import ExperienceMemory, frame_hash


def main() -> int:
    t0 = time.perf_counter()
    segments, _ = _continual_segments()
    stream = ConceptStream(602, segments, name="continual")
    memory = ExperienceMemory(max_anchor_frames=48)

    def regen(params):
        fr, _ = stream.experience(int(params["index"]))
        return np.asarray(fr, dtype=np.uint8)

    memory.register_regenerator("continual_stream", regen)
    learner = OnlinePrototypeLearner(OpalConfig())
    record_ids, feats = [], []
    for i in range(stream.length):
        fr, tr = stream.experience(i)
        f = single_object_features(fr)
        if f is None:
            continue
        learner.learn(f, fr)
        rid = memory.add(
            {"regenerator": {"kind": "continual_stream", "seed": 602, "index": i}, "source": "continual_seed602", "index": i},
            fr,
            kind="observe",
        )
        record_ids.append(rid)
        feats.append(f)
    print("[r6] trained OPAL", learner.prototype_counts(), "memory", memory.summary(), flush=True)

    # Verify raw recovery for every record (anchors + deterministic regeneration).
    recovery_ok = 0
    recovery_fail = 0
    for rid in record_ids:
        try:
            raw = memory.get_raw(rid)  # internally verifies sha256 against the stored hash
            if frame_hash(raw) == memory.records[rid]["frame_sha256"]:
                recovery_ok += 1
            else:
                recovery_fail += 1
        except Exception:
            recovery_fail += 1
    print(f"[r6] raw recovery ok={recovery_ok} fail={recovery_fail}", flush=True)

    # Link final observations to learned prototypes (provenance -> concept).
    by_shape = defaultdict(list)
    for rid, f in zip(record_ids, feats):
        a = learner.assign(f)
        si = int(a["shape_idx"])
        ci = int(a["color_idx"])
        memory.link_concept(rid, 1000 + si, "shape_member")
        memory.link_concept(rid, 2000 + ci, "colour_member")
        by_shape[si].append((rid, f))

    # Evidence-based duplicate detection over shape prototypes.
    S = learner.shape_protos
    counts = learner.shape_counts
    n = len(S)
    pair = None
    best_d = None
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(S[i] - S[j]))
            if best_d is None or d < best_d:
                best_d, pair = d, (i, j)
    assert pair is not None and best_d is not None
    i, j = pair
    max_count = max(int(counts[i]), int(counts[j]))
    min_count = min(int(counts[i]), int(counts[j]))
    tol = float(learner.cfg.shape_tol)
    should_merge = bool(best_d < 0.75 * tol and min_count < 0.25 * max_count)

    # Recall raw evidence for both prototypes from memory (not from a lossy summary).
    recalled = []
    evidence_stats = {}
    for pid in (i, j):
        recs = memory.recall_concept(1000 + pid, k=24)
        embs = []
        for rec in recs:
            raw = memory.get_raw(rec["id"])
            f = single_object_features(raw)
            embs.append(f.shape)
        if embs:
            E = np.stack(embs)
            centroid = E.mean(axis=0)
            evidence_stats[pid] = {
                "recalled": len(recs),
                "centroid_norm": round(float(np.linalg.norm(centroid)), 4),
                "member_count": int(counts[pid]),
            }
            recalled.append((pid, centroid, recs))
    evidence_distance = None
    if len(recalled) == 2:
        evidence_distance = round(float(np.linalg.norm(recalled[0][1] - recalled[1][1])), 4)

    cpools = build_continual_pools()
    before = evaluate_pool(learner, cpools["cal_4"], cpools["test_4"], ["all"])
    before_n_comp = int(len(learner.composition))

    merged_info = None
    if should_merge:
        ca, cb = int(counts[i]), int(counts[j])
        new_proto = ((S[i] * ca + S[j] * cb) / (ca + cb)).astype(np.float32)
        keep = [k for k in range(n) if k != j]
        new_protos = S[keep].copy()
        new_counts = counts[keep].copy()
        pos_i = keep.index(i)
        new_protos[pos_i] = new_proto
        new_counts[pos_i] = ca + cb
        remap = {old: newi for newi, old in enumerate(keep)}
        remap[j] = remap[i]
        new_comp = set((ci, remap[si]) for (ci, si) in learner.composition)
        learner.shape_protos = new_protos
        learner.shape_counts = new_counts
        learner.composition = new_comp
        # mark the minority prototype's observed records as merge evidence / previous error evidence
        for rid, f in by_shape[j]:
            memory.tag(rid, "merge_evidence")
        merged_info = {
            "kept": int(i),
            "merged": int(j),
            "distance": round(float(best_d), 4),
            "shape_tol": tol,
            "counts": [int(counts[i]), int(counts[j])],
            "thresholds": {"distance_lt": round(0.75 * tol, 4), "minority_lt_fraction": 0.25},
            "evidence_centroid_distance": evidence_distance,
            "after_counts": int(ca + cb),
        }
    after = evaluate_pool(learner, cpools["cal_4"], cpools["test_4"], ["all"])
    print(
        f"[r6] duplicate pair {pair} dist={best_d:.3f} counts={counts.tolist()} should_merge={should_merge} "
        f"evidence_dist={evidence_distance} before={before['both_acc']} after={after['both_acc']}",
        flush=True,
    )

    # Persist memory + summary; reload and verify identity of provenance/anchors.
    store_dir = ROOT / "runs/r1/r6_memory_seed602"
    store_info = memory.save(store_dir)
    loaded = ExperienceMemory.load(store_dir)
    # On resume, the caller re-registers deterministic raw-frame regenerators.
    loaded.register_regenerator("continual_stream", regen)
    reload_ok = loaded.summary()["records"] == memory.summary()["records"] and loaded.summary()["anchor_frames"] == memory.summary()["anchor_frames"]
    sample_ids = record_ids[:: max(1, len(record_ids) // 12)][:12]
    reload_raw_ok = all(frame_hash(loaded.get_raw(rid)) == memory.records[rid]["frame_sha256"] for rid in sample_ids)
    jsonl_bytes = (store_dir / "records.jsonl").stat().st_size
    anchors_bytes = (store_dir / "anchors.npz").stat().st_size if (store_dir / "anchors.npz").exists() else 0

    result = {
        "format": "mdl-phase0d-r1-r6-v0.1",
        "case": "OPAL continual seed602 shape over-segmentation",
        "stream_length": stream.length,
        "learner": "mdl.phase0d.opal.OnlinePrototypeLearner(OpalConfig())",
        "memory": {
            **memory.summary(),
            "records_jsonl_bytes": jsonl_bytes,
            "anchors_npz_bytes": anchors_bytes,
            "raw_recovery_ok": recovery_ok,
            "raw_recovery_fail": recovery_fail,
            "loaded_records": loaded.summary()["records"],
            "loaded_anchor_frames": loaded.summary()["anchor_frames"],
            "reload_ok": bool(reload_ok),
            "reload_raw_sample_ok": bool(reload_raw_ok),
            "tags_after": loaded.summary()["tags"],
        },
        "before": {
            "shape_prototypes": int(len(S)),
            "colour_prototypes": int(len(learner.color_protos)),
            "composition_cells": before_n_comp,
            "color_acc": before["color_acc"],
            "shape_acc": before["shape_acc"],
            "both_acc": before["both_acc"],
        },
        "evidence": {
            "pairs": list(pair),
            "centroid_distance": round(float(best_d), 4),
            "counts": [int(c) for c in counts.tolist()],
            "per_prototype_recall": evidence_stats,
            "evidence_centroid_distance": evidence_distance,
        },
        "merge": merged_info,
        "after": {
            "shape_prototypes": int(len(learner.shape_protos)),
            "composition_cells": int(len(learner.composition)),
            "color_acc": after["color_acc"],
            "shape_acc": after["shape_acc"],
            "both_acc": after["both_acc"],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "note": "Mechanism validation on OPAL hand-crafted features; the R2 learned representation still fails shape concept formation (see CONCEPT-LEARNING.md).",
    }
    out = ROOT / "runs/r1/r6_memory_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r6] wrote", out, "elapsed", result["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
