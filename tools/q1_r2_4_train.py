"""Train/evaluate the five Q1-R2.4 observation strategies for one stage."""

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

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_4.efficiency import efficiency_summary
from mdl.q1_r2_4.evaluate import evaluate_encoder, evaluate_functional
from mdl.q1_r2_4.experience import budget_summary_r24, generate_episode_r24, scene_seed_table
from mdl.q1_r2_4.model import OnlineCameraS3R24
from mdl.q1_r2_4.probes import build_functional_pools, build_probe_views
from mdl.q1_r2_4.protocol import (
    STRATEGIES, DIAG_SEEDS, FORMAL_SEEDS, DIAG_PROBE_OFFSET, TEST_PROBE_OFFSET,
    PROBE_N_PER_COMBO, PROTOCOL_VERSION,
)


def _freeze_path() -> Path:
    return ROOT / "runs/q1_r2_4/stage1/FROZEN.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "test"], required=True)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--matched-zoom", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.stage == "stage1":
        seeds = tuple(args.seeds or DIAG_SEEDS); offsets = DIAG_PROBE_OFFSET
        default_out = ROOT / "runs/q1_r2_4/stage1"
        if seeds != DIAG_SEEDS:
            raise SystemExit(f"stage1 requires frozen diagnostic seeds {list(DIAG_SEEDS)}")
    else:
        seeds = tuple(args.seeds or FORMAL_SEEDS); offsets = TEST_PROBE_OFFSET
        default_out = ROOT / "runs/q1_r2_4/test"
        if seeds != FORMAL_SEEDS:
            raise SystemExit(f"formal Test requires frozen seeds {list(FORMAL_SEEDS)}")
        if not _freeze_path().exists():
            raise SystemExit("Q1-R2.4 stage1 freeze record missing; formal Test not allowed")
        frozen = json.loads(_freeze_path().read_text(encoding="utf-8"))
        frozen_zoom = frozen.get("matched_zoom")
        if frozen_zoom is None:
            raise SystemExit("frozen matched_zoom missing from FROZEN.json")
        if args.matched_zoom is None:
            args.matched_zoom = float(frozen_zoom)
        elif abs(float(args.matched_zoom) - float(frozen_zoom)) > 1e-9:
            raise SystemExit(f"--matched-zoom {args.matched_zoom} differs from frozen {frozen_zoom}")
    if any(s not in STRATEGIES for s in args.strategies):
        raise SystemExit(f"strategies must be subset of {STRATEGIES}")
    if "E_matched_zoom" in args.strategies:
        if args.matched_zoom is None:
            raise SystemExit("E_matched_zoom requires --matched-zoom from runs/q1_r2_4/stage1/matched_zoom.json")
        if not (0.0 <= float(args.matched_zoom) <= 1.0):
            raise SystemExit("matched_zoom must be within [0,1]")
    out_dir = Path(args.out) if args.out else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch
    from mdl.r1.perception import choose_device
    device = choose_device(args.device)
    t0 = time.perf_counter()
    pools_full, pools_canon = build_probe_views(n_per_combo=PROBE_N_PER_COMBO, seed_offset=offsets)
    func_fit, func_test = build_functional_pools(n_per_combo=PROBE_N_PER_COMBO, seed_offset=offsets)
    run_meta = {
        "format": "mdl-q1-r2.4-run-v1", "protocol": PROTOCOL_VERSION, "stage": args.stage,
        "strategies": list(args.strategies), "seeds": list(seeds),
        "probe_offset": offsets, "device": device, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "matched_zoom": args.matched_zoom if "E_matched_zoom" in args.strategies else None,
        "budget_per_run": {
            "train_episodes": 300, "train_camera_action_slots": 2400, "train_observations": 2700,
            "val_episodes": 100, "val_camera_action_slots": 800, "val_observations": 900,
            "test_episodes": 120 if args.stage == "test" else 0,
            "test_camera_action_slots": 960 if args.stage == "test" else 0,
            "test_observations": 1080 if args.stage == "test" else 0,
            "human_semantic_labels_training": 0, "external_pretrained_weights": 0,
            "simulated_experiences": 0, "gpu_augmented_observations": 0, "replay_samples_per_model": 57600,
        },
        "runs": {},
    }
    for strategy in args.strategies:
        s_out = out_dir / strategy; s_out.mkdir(parents=True, exist_ok=True)
        mz = args.matched_zoom if strategy == "E_matched_zoom" else None
        for seed in seeds:
            print(f"[r2.4-{args.stage}] {strategy} seed={seed}: training 300 episodes...", flush=True)
            ts = time.perf_counter()
            cam = OnlineCameraS3R24(int(seed), strategy, matched_zoom=mz, device=device)
            train_summary = cam.train()
            train_eff = efficiency_summary(cam.episodes)
            ckpt_path = s_out / f"seed-{seed}.pt"
            cam.save(ckpt_path, extra={"stage": args.stage, "strategy": strategy, "seed": int(seed), "matched_zoom": mz})
            model, decoder, _ck = load_camera_checkpoint(ckpt_path, device=device)
            ev_full = evaluate_encoder(model, pools_full, device)
            ev_canon = evaluate_encoder(model, pools_canon, device)
            ev_func = evaluate_functional(model, func_fit, func_test, device)
            episode_results = {}
            ep_splits = ["val", "test"] if args.stage == "test" else ["val"]
            for split in ep_splits:
                ep_seeds = scene_seed_table(seed)[split]
                eps = []
                for idx, ep_seed in enumerate(ep_seeds):
                    eps.append(generate_episode_r24(
                        int(ep_seed), split, idx, strategy,
                        model=model if strategy in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                        decoder=decoder if strategy in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                        device=device, matched_zoom=mz,
                    ))
                episode_results[split] = {
                    "budget": budget_summary_r24(eps), "efficiency": efficiency_summary(eps),
                }
                del eps
            rec = {
                "strategy": strategy, "run_seed": int(seed), "stage": args.stage, "matched_zoom": mz,
                "train": train_summary, "train_efficiency": train_eff,
                "probe_full": ev_full, "probe_canonical": ev_canon,
                "functional": ev_func, "episode_evaluation": episode_results,
                "checkpoint": str(ckpt_path),
                "total_wall_sec": round(time.perf_counter() - ts, 3),
            }
            rec_path = s_out / f"seed-{seed}_metrics.json"
            rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
            run_meta["runs"][f"{strategy}:{seed}"] = {
                "metrics_path": str(rec_path), "checkpoint": str(ckpt_path),
                "full_base_shape_ba": ev_full["metrics"]["suites"]["base"]["shape_ba"],
                "canonical_base_shape_ba": ev_canon["metrics"]["suites"]["base"]["shape_ba"],
                "full_5nn_shape_ba": ev_full["metrics"]["suites"]["base"]["knn_shape_ba"],
                "canonical_5nn_shape_ba": ev_canon["metrics"]["suites"]["base"]["knn_shape_ba"],
                "full_auroc": ev_full["metrics"]["geometry"]["shape_auroc_score_-cos"],
                "canonical_auroc": ev_canon["metrics"]["geometry"]["shape_auroc_score_-cos"],
                "full_ari": ev_full["metrics"]["geometry"]["kmeans4_shape_ari"],
                "canonical_ari": ev_canon["metrics"]["geometry"]["kmeans4_shape_ari"],
                "functional_roll_ba": ev_func["roll_class_balanced_accuracy"],
                "total_wall_sec": rec["total_wall_sec"],
            }
            print(f"[r2.4-{args.stage}] {strategy} seed={seed}: full_base={ev_full['metrics']['suites']['base']['shape_ba']} "
                  f"canon_base={ev_canon['metrics']['suites']['base']['shape_ba']} "
                  f"full_5nn={ev_full['metrics']['suites']['base']['knn_shape_ba']} "
                  f"canon_auroc={ev_canon['metrics']['geometry']['shape_auroc_score_-cos']} "
                  f"func_roll={ev_func['roll_class_balanced_accuracy']} wall={rec['total_wall_sec']}s", flush=True)
            del model, decoder, cam
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    run_meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    meta_path = out_dir / "run_meta.json"
    if meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        if prev.get("stage") == args.stage and prev.get("probe_offset") == offsets:
            merged = dict(prev)
            merged["runs"] = dict(prev.get("runs", {})); merged["runs"].update(run_meta["runs"])
            merged["strategies"] = list(dict.fromkeys(list(prev.get("strategies", [])) + list(run_meta["strategies"])))
            merged["matched_zoom"] = run_meta.get("matched_zoom", prev.get("matched_zoom"))
            merged["elapsed_sec"] = round(float(prev.get("elapsed_sec", 0.0)) + run_meta["elapsed_sec"], 3)
            run_meta = merged
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2.4] wrote", out_dir / "run_meta.json", "elapsed", run_meta["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
