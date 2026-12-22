"""Train/evaluate Q1-R2.3 camera policies under the shared S3_SIL budget."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.evaluate import evaluate_encoder, evaluate_rep_only
from mdl.q1_r2_3.experience import generate_episode, summarize_bank
from mdl.q1_r2_3.model import OnlineCameraS3, load_camera_checkpoint
from mdl.q1_r2_3.probes import build_probe_pools
from mdl.q1_r2_3.protocol import (
    DEV_MODEL_SEEDS, DEV_PROBE_OFFSET, TEST_MODEL_SEEDS, TEST_PROBE_OFFSET,
    TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, PROTOCOL_VERSION, STRATEGIES,
)


def _history_summary(hist: list[dict]) -> dict:
    if not hist:
        return {}
    out = {"n_steps": len(hist), "first": hist[0], "last": hist[-1]}
    for k in ("loss", "rgb", "mask"):
        out[f"last20_{k}"] = round(float(np.mean([h[k] for h in hist[-20:]])), 5)
    out["curve_downsampled"] = [hist[i] for i in range(0, len(hist), max(1, len(hist) // 20))]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--policies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--model-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-curves", action="store_true")
    ap.add_argument("--skip-episode-eval", action="store_true")
    ap.add_argument("--save-datasets", action="store_true", help="Save the first C_random replicate's train/val/test camera experience as compressed NPZ for Task 3.")
    args = ap.parse_args()
    if any(p not in STRATEGIES for p in args.policies):
        raise SystemExit(f"policies must be subset of {STRATEGIES}")
    if args.stage == "dev":
        model_seeds = tuple(args.model_seeds or DEV_MODEL_SEEDS)
        eval_seeds = VAL_SEEDS; eval_split = "val"; probe_offset = DEV_PROBE_OFFSET
        default_out = ROOT / "runs/q1_r2_3/dev"
    else:
        model_seeds = tuple(args.model_seeds or TEST_MODEL_SEEDS)
        eval_seeds = TEST_SEEDS; eval_split = "test"; probe_offset = TEST_PROBE_OFFSET
        default_out = ROOT / "runs/q1_r2_3/test"
        gate_path = ROOT / "runs/q1_r2_3/dev/gate_task2.json"
        if not gate_path.exists() or not json.loads(gate_path.read_text(encoding="utf-8")).get("passed"):
            raise SystemExit("Task 2 development gate has not passed; formal Test is not allowed")
    if args.stage == "dev" and model_seeds != DEV_MODEL_SEEDS:
        # Allow explicit pilot seeds only when writing to a non-dev directory.
        if (Path(args.out) if args.out else default_out).resolve() == (ROOT / "runs/q1_r2_3/dev").resolve():
            raise SystemExit(f"dev requires frozen DEV_MODEL_SEEDS={list(DEV_MODEL_SEEDS)}")
    if args.stage == "test" and model_seeds != TEST_MODEL_SEEDS:
        raise SystemExit(f"test requires frozen TEST_MODEL_SEEDS={list(TEST_MODEL_SEEDS)}")
    out_dir = Path(args.out) if args.out else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch
    from mdl.r1.perception import choose_device
    device = choose_device(args.device)
    t0 = time.perf_counter()
    # Primary representation evaluation: a fixed, shape-independent 2.83x zoom
    # view (zoom=0.75 with the frozen 4x max mapping), oracle-centred only in
    # position for evaluation.  Training never sees probe frames or Oracle.
    pools = build_probe_pools(n_per_combo=10, seed_offset=probe_offset, view="zoomed", zoom=0.75)
    pools_default = build_probe_pools(n_per_combo=10, seed_offset=probe_offset, view="default")
    subset = {k: pools[k] for k in ("probe_fit", "base", "background", "size", "position")}
    run_meta = {
        "format": "mdl-q1-r2.3-policy-run-v1", "protocol": PROTOCOL_VERSION, "stage": args.stage,
        "policies": list(args.policies), "model_seeds": list(model_seeds),
        "train_scene_seeds": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)], "eval_scene_seeds": [min(eval_seeds), max(eval_seeds)],
        "probe_offset": probe_offset, "device": device, "torch": torch.__version__,
        "primary_eval_view": {"mode": "oracle_centered_fixed_zoom", "zoom": 0.75, "shape_independent": True},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "budget_per_model_replicate": {
            "train_episodes": len(TRAIN_SEEDS), "train_camera_action_slots": len(TRAIN_SEEDS) * 8,
            "train_observations": len(TRAIN_SEEDS) * 9, "val_episodes": len(VAL_SEEDS),
            "val_camera_action_slots": len(VAL_SEEDS) * 8, "val_observations": len(VAL_SEEDS) * 9,
            "test_episodes": len(TEST_SEEDS) if args.stage == "test" else 0,
            "test_observations": len(TEST_SEEDS) * 9 if args.stage == "test" else 0,
            "human_semantic_labels_training": 0, "external_pretrained_weights": 0,
            "simulated_experiences": 0, "gpu_augmented_observations": 0,
            "replay_samples_per_model": 900 * 64,
        },
        "runs": {},
    }
    for policy in args.policies:
        p_out = out_dir / policy
        p_out.mkdir(parents=True, exist_ok=True)
        dataset_dir = out_dir.parent / "datasets" if out_dir.name in ("dev", "test") else out_dir / "datasets"
        for seed_i, seed in enumerate(model_seeds):
            print(f"[r2.3-{args.stage}] policy={policy} seed={seed}: training 300 camera episodes...", flush=True)
            ts = time.perf_counter()
            cam = OnlineCameraS3(int(seed), policy, device=device)
            train_summary = cam.train(TRAIN_SEEDS, split="train", unseen_random=False)
            train_obs = summarize_bank(cam.episodes)
            if args.save_datasets and policy == "C_random" and seed_i == 0:
                dataset_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    dataset_dir / f"C_random_{args.stage}_train.npz",
                    frames=np.stack([ep["frames"] for ep in cam.episodes]).astype(np.uint8),
                    actions=np.asarray([[ [a["pan_x"], a["pan_y"], a["zoom"]] for a in ep["camera_actions"]] for ep in cam.episodes], dtype=np.float32),
                    states=np.asarray([[ [s["pan_x"], s["pan_y"], s["zoom"]] for s in ep["camera_states"]] for ep in cam.episodes], dtype=np.float32),
                    seeds=np.asarray([ep["seed"] for ep in cam.episodes], dtype=np.int64),
                )
            cam.save(p_out / f"seed-{seed}.pt", extra={
                "stage": args.stage, "policy": policy, "model_seed": int(seed),
                "train_scene_seed_range": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)],
            })
            # final representation metrics on independent evaluation probes
            ev = evaluate_encoder(cam.obj.model, pools, device)
            ev_default = evaluate_encoder(cam.obj.model, pools_default, device)
            rec = {
                "policy": policy, "model_seed": int(seed), "stage": args.stage,
                "train": train_summary, "train_observation_summary": train_obs,
                "history": _history_summary(cam.history),
                "metrics": ev["metrics"], "roll_feature_shuffle": ev["roll_feature_shuffle"],
                "metrics_default_view": ev_default["metrics"],
                "roll_feature_shuffle_default_view": ev_default["roll_feature_shuffle"],
                "checkpoint": str(p_out / f"seed-{seed}.pt"),
            }
            # checkpoint curves (encoder-only probe evaluation)
            if not args.skip_curves:
                curve = {}
                for step, _state in cam.snapshots.items():
                    m = cam.load_snapshot_encoder(step)
                    rep = evaluate_rep_only(m, subset, device)
                    curve[step] = {
                        "shape_base": rep["suites"]["base"]["shape_ba"],
                        "shape_background": rep["suites"]["background"]["shape_ba"],
                        "shape_size": rep["suites"]["size"]["shape_ba"],
                        "shape_position": rep["suites"]["position"]["shape_ba"],
                        "knn_shape_base": rep["suites"]["base"]["knn_shape_ba"],
                        "color_base": rep["suites"]["base"]["color_ba"],
                        "shape_pair_auroc": rep["geometry"]["shape_auroc_score_-cos"],
                        "kmeans_shape_ari": rep["geometry"]["kmeans4_shape_ari"],
                        "effective_rank": rep["embedding_stats"]["effective_rank_probe_fit"],
                    }
                    del m
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                rec["online_curve"] = curve
            # validation/test camera episodes for this trained policy (same budget every policy)
            if not args.skip_episode_eval:
                model, decoder, _ck = load_camera_checkpoint(p_out / f"seed-{seed}.pt", device=device)
                eps = []
                for scene_seed in eval_seeds:
                    eps.append(generate_episode(
                        int(scene_seed), eval_split, policy, model=model, decoder=decoder,
                        device=device, unseen_random=(policy == "C_random"),
                    ))
                rec["episode_eval_summary"] = summarize_bank(eps)
                if args.save_datasets and policy == "C_random" and seed_i == 0:
                    dataset_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        dataset_dir / f"C_random_{args.stage}_{eval_split}.npz",
                        frames=np.stack([ep["frames"] for ep in eps]).astype(np.uint8),
                        actions=np.asarray([[ [a["pan_x"], a["pan_y"], a["zoom"]] for a in ep["camera_actions"]] for ep in eps], dtype=np.float32),
                        states=np.asarray([[ [s["pan_x"], s["pan_y"], s["zoom"]] for s in ep["camera_states"]] for ep in eps], dtype=np.float32),
                        seeds=np.asarray([ep["seed"] for ep in eps], dtype=np.int64),
                    )
                del eps, model, decoder
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            rec["total_wall_sec"] = round(time.perf_counter() - ts, 3)
            path = p_out / f"seed-{seed}_metrics.json"
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
            run_meta["runs"][f"{policy}:{seed}"] = {
                "metrics_path": str(path), "checkpoint": str(p_out / f"seed-{seed}.pt"),
                "base_shape_ba": ev["metrics"]["suites"]["base"]["shape_ba"],
                "base_knn_shape_ba": ev["metrics"]["suites"]["base"]["knn_shape_ba"],
                "shape_auroc": ev["metrics"]["geometry"]["shape_auroc_score_-cos"],
                "kmeans_shape_ari": ev["metrics"]["geometry"]["kmeans4_shape_ari"],
                "total_wall_sec": rec["total_wall_sec"],
            }
            print(f"[r2.3-{args.stage}] {policy} seed={seed}: base_shape={ev['metrics']['suites']['base']['shape_ba']} "
                  f"knn={ev['metrics']['suites']['base']['knn_shape_ba']} auroc={ev['metrics']['geometry']['shape_auroc_score_-cos']} "
                  f"ari={ev['metrics']['geometry']['kmeans4_shape_ari']} wall={rec['total_wall_sec']}s", flush=True)
            run_meta["runs"][f"{policy}:{seed}"] = run_meta["runs"][f"{policy}:{seed}"]
            del cam
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    run_meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2.3] wrote", out_dir / "run_meta.json", "elapsed", run_meta["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
