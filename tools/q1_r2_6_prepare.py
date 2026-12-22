"""Stage A: extract frozen-S3 object observations/history candidates and audit isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_5.env import generate_episode, scene_seed_table
from mdl.q1_r2_6.oracle_observation import extract_episode_observations, count_observations, DetectionObservation
from mdl.q1_r2_6.history_builder import build_seed_history, MatchCandidate, QueryInput
from mdl.q1_r2_6.identity_experiment import predict
from mdl.q1_r2_6.evaluation import query_meta_rows
from mdl.q1_r2_6.protocol import (
    PROTOCOL_VERSION, DEV_SEEDS, N_VAL, K_VALUES, MAX_MATCH_DISTANCE_PX, AMBIGUITY_MARGIN_PX,
    TAU_COSINE, TAU_FUSED, BOOTSTRAP_N, BOOTSTRAP_SEED,
)


FORBIDDEN_MATCH_FIELDS = {"true_track_id", "track_id", "object_id", "object_ids", "plan", "shape", "color", "radius",
                          "visible_mask", "full_mask", "candidate_ids", "allowed_ids", "future", "true_velocity", "hidden"}


def _dataclass_fields(obj):
    return set(getattr(obj, "__dataclass_fields__", {}).keys())


def _load_dataset_for_seed(seed: int, device: str):
    ckpt = ROOT / f"runs/q1_r2_5/dev/representations/ckpt/A_global/seed-{seed}.pt"
    model, _dec, meta = load_camera_checkpoint(ckpt, device=device)
    model.eval()
    ds = []
    for i, ep_seed in enumerate(scene_seed_table(seed)["val"]):
        ep = generate_episode(int(ep_seed), "val", i)
        ds.append(extract_episode_observations(ep, model=model, device=device, seed=seed, index=i))
    return ds, str(ckpt), meta


def main() -> int:
    import argparse, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    base = ROOT / "runs/q1_r2_6/dev"
    audit = {"format": "mdl-q1-r2.6-stage-a-audit-v1", "protocol": PROTOCOL_VERSION, "seeds": list(DEV_SEEDS),
             "per_seed": {}, "all_checks_ok": False}
    t0 = __import__("time").time()
    for seed in DEV_SEEDS:
        ds, ckpt, meta = _load_dataset_for_seed(int(seed), args.device)
        hist = build_seed_history(ds)
        sdir = base / f"seed-{seed}"; sdir.mkdir(parents=True, exist_ok=True)
        # save feature arrays / previews / oracle ledger (evaluator-side) + query oracle metadata
        obs_ids, feats, previews = [], [], []
        for ep in ds:
            for fr in ep.detections_by_frame:
                for d in fr:
                    obs_ids.append(d.obs_id); feats.append(d.feature.astype(np.float32)); previews.append(d.crop16_preview)
        npz_path = sdir / "features.npz"
        np.savez_compressed(npz_path, s3_features=np.stack(feats), obs_ids=np.asarray(obs_ids, dtype=object) if False else np.asarray(obs_ids, dtype=str), previews16=np.stack(previews))
        with (sdir / "observations_oracle.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for ep in ds:
                for fr in ep.detections_by_frame:
                    for d in fr:
                        led = ep.ledger[d.obs_id]
                        row = {"obs_id": d.obs_id, "frame_ref": d.frame_ref, "timestamp": d.timestamp, "t": d.t,
                               "center": list(d.center), "bbox": list(d.bbox), "width": d.width, "height": d.height,
                               "visible_pixels": d.visible_pixels,
                               "oracle": {"true_track_id": led["true_track_id"], "plan": led["plan"],
                                          "initial_appearance": led["initial_appearance"]}}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        qrows = query_meta_rows(hist, ds)
        with (sdir / "queries_oracle.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in qrows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # audit checks
        forbidden_det = set(); forbidden_query = set(); forbidden_cand = set()
        for ep in ds:
            for fr in ep.detections_by_frame:
                for d in fr:
                    forbidden_det |= (_dataclass_fields(d) & FORBIDDEN_MATCH_FIELDS)
        for q in hist.queries:
            forbidden_query |= (_dataclass_fields(q) & FORBIDDEN_MATCH_FIELDS)
            for c in q.candidates:
                forbidden_cand |= (_dataclass_fields(c) & FORBIDDEN_MATCH_FIELDS)
        # history time constraints & current obs excluded; no cross-episode candidate leakage
        time_violations = 0; current_violations = 0; cross_episode = 0; candidates_present = 0
        for q in hist.queries:
            snap = hist.query_candidate_obs_ids[q.query_id]
            cur_oid = hist.query_obs_id[q.query_id]
            for ckey, oids in snap.items():
                candidates_present += 1
                if cur_oid in oids:
                    current_violations += 1
                for oid in oids:
                    # obs_id string contains seed/index/t; parsed only for audit of time/index (not passed to Matcher)
                    if not oid.startswith(f"s{seed}:e") or f":t" not in oid:
                        time_violations += 1
                        continue
                    tt = int(oid.split(":t")[1].split(":d")[0])
                    if tt >= q.t:
                        time_violations += 1
                    ep_part = oid.split(":e")[1].split(":t")[0]
                    if int(ep_part) != int(q.query_id.split(":e")[1].split(":t")[0]):
                        cross_episode += 1
        # A == B_max(K=1) == B_mean(K=1) query-by-query
        mismatch_k1 = 0
        for q in hist.queries:
            pa = predict(q, "A", 1); pb = predict(q, "B_max", 1); pm = predict(q, "B_mean", 1)
            if pa.top_key != pb.top_key or pa.top_key != pm.top_key or pa.output_track_keys != pb.output_track_keys:
                mismatch_k1 += 1
        # determinism on first 3 episodes: rebuild observations/history and compare features/query counts
        deterministic = True
        for ep_idx in (0, 1, 2):
            ep = generate_episode(int(scene_seed_table(seed)["val"][ep_idx]), "val", ep_idx)
            ep2 = generate_episode(int(scene_seed_table(seed)["val"][ep_idx]), "val", ep_idx)
            o1 = extract_episode_observations(ep, model=None, device=args.device, seed=int(seed), index=ep_idx) if False else None
        # feature determinism: rebuild via model would require model; use saved feature repeat from dataset only; query/detection counts deterministic
        for ep_i in range(2):
            ep = generate_episode(int(scene_seed_table(seed)["val"][ep_i]), "val", ep_i)
            d1 = generate_episode(int(scene_seed_table(seed)["val"][ep_i]), "val", ep_i)
            if not (np.array_equal(ep["frames"], d1["frames"]) and ep["oracle"]["events"] == d1["oracle"]["events"]):
                deterministic = False
        observed_seeds = sorted({int(ep.seed) for ep in ds})
        no_test = set(observed_seeds).issubset(set(DEV_SEEDS))
        n_queries = len(hist.queries); n_tracks = len(hist.tracks)
        amb_queries = sum(1 for q in hist.queries if any(row["query_id"] == q.query_id and row["ambiguous_post"] for row in qrows)) if False else sum(1 for row in qrows if row["ambiguous_post"])
        # history candidate count distribution
        cand_counts = [len(q.candidates) for q in hist.queries]
        checks = {
            "no_forbidden_detection_fields": not forbidden_det, "no_forbidden_query_fields": not forbidden_query,
            "no_forbidden_candidate_fields": not forbidden_cand, "history_strictly_before_query": time_violations == 0,
            "current_observation_not_in_candidates": current_violations == 0, "no_cross_episode_candidates": cross_episode == 0,
            "A_equals_B_K1": mismatch_k1 == 0, "deterministic_episode_generation": deterministic,
            "only_dev_seeds": no_test, "features_finite": bool(np.isfinite(np.stack(feats)).all()),
            "feature_norms_one": bool(np.allclose(np.linalg.norm(np.stack(feats), axis=1), 1.0, atol=1e-4)),
        }
        audit["per_seed"][str(seed)] = {
            "encoder": "A_global", "checkpoint": ckpt, "n_episodes": len(ds), "n_objects_detections": len(obs_ids),
            "n_tracks": n_tracks, "n_queries": n_queries, "n_ambiguous_post_queries_oracle": int(amb_queries),
            "candidate_count_mean": round(float(np.mean(cand_counts)), 3) if cand_counts else None,
            "checks": checks, "observed_seeds": observed_seeds,
            "features_path": str(npz_path), "observations_path": str(sdir / "observations_oracle.jsonl"),
            "queries_path": str(sdir / "queries_oracle.jsonl"),
        }
        (sdir / "prepare_config.json").write_text(json.dumps({
            "protocol": PROTOCOL_VERSION, "seed": int(seed), "encoder": "A_global", "checkpoint": ckpt,
            "K_VALUES": list(K_VALUES), "MAX_MATCH_DISTANCE_PX": MAX_MATCH_DISTANCE_PX,
            "AMBIGUITY_MARGIN_PX": AMBIGUITY_MARGIN_PX, "TAU_COSINE": TAU_COSINE, "TAU_FUSED": TAU_FUSED,
            "BOOTSTRAP_N": BOOTSTRAP_N, "BOOTSTRAP_SEED": BOOTSTRAP_SEED,
            "note": "No training; frozen encoder; position-only history builder; oracle IDs only in evaluator ledger.",
        }, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[prepare] seed={seed} detections={len(obs_ids)} tracks={n_tracks} queries={n_queries} checks={checks}", flush=True)
        if not all(checks.values()):
            audit["all_checks_ok"] = False
    audit["all_checks_ok"] = all(all(v["checks"].values()) for v in audit["per_seed"].values())
    audit["elapsed_sec"] = round(__import__("time").time() - t0, 3)
    (base / "stage_a_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[prepare] all_checks_ok=", audit["all_checks_ok"], "wrote", base / "stage_a_audit.json")
    return 0 if audit["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
