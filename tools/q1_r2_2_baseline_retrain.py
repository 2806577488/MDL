"""Independent retraining check for Q1-R2.1 D_online S3_SIL (does not overwrite originals)."""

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

from mdl.q1.eval import evaluate_representation, shuffle_ablation_score
from mdl.q1.experience import generate_q1_bank
from mdl.q1.probes import build_q1_probe_pools
from mdl.q1.train import Q1TrainConfig, train_online
from mdl.q1_r2_2.conditions import condition_bank
from mdl.q1_r2_2.evaluate import episode_pool, evaluate_pools
from mdl.r1.perception import encode_frames
from mdl.q1_r2_2.evaluate import save_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1101, 1102, 1103, 1104, 1105])
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_2/baseline_retrain.json"))
    args = ap.parse_args()
    out_path = Path(args.out)
    ckpt_dir = out_path.parent / "baseline_retrain_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_bank = condition_bank(generate_q1_bank("train"), "A_full_scene")
    test_bank = generate_q1_bank("test")
    pools = {k: v for k, v in build_q1_probe_pools(n_per_combo=10, seed_offset=0).items()}
    pools["episode_test"] = episode_pool(test_bank, "A_full_scene", name="episode_test")
    result = {
        "format": "mdl-q1-r2.2-baseline-retrain-v1",
        "candidate": "S3_SIL",
        "mode": "online_3steps_per_episode_900_total",
        "n_train_episodes": len(train_bank),
        "seeds": {},
    }
    for seed in args.seeds:
        t0 = time.perf_counter()
        cfg = Q1TrainConfig(candidate="S3_SIL", seed=int(seed), steps=900, device=args.device)
        trainer, hist, summary, snapshots = train_online(cfg, train_bank, steps_per_episode=3, checkpoint_every=60)
        ev = evaluate_pools(trainer.model, pools, args.device)
        elapsed = round(time.perf_counter() - t0, 3)
        trainer.save(ckpt_dir / f"seed-{seed}.pt", extra={"purpose": "Q1-R2.2 independent baseline retraining check", "seed": int(seed)})
        saved = json.loads((ROOT / f"runs/q1/formal/S3_SIL/seed-{seed}/metrics_D.json").read_text(encoding="utf-8"))
        diffs = []
        max_diff = 0.0
        for suite, block in saved["metrics"]["suites"].items():
            if suite not in ev["metrics"]["suites"]:
                continue
            for key, val in block.items():
                new = ev["metrics"]["suites"][suite].get(key)
                if isinstance(val, (int, float)) and isinstance(new, (int, float)):
                    d = abs(float(val) - float(new))
                    max_diff = max(max_diff, d)
                    if d > 1e-4 + 1e-9:
                        diffs.append((suite, key, val, new))
        rec = {
            "seed": int(seed),
            "train_summary": summary,
            "elapsed_eval_sec": elapsed,
            "metrics": ev["metrics"],
            "roll_feature_shuffle": ev["roll_feature_shuffle"],
            "saved_metrics_comparison": {"max_abs_diff": round(max_diff, 8), "n_different_gt_1e-4": len(diffs), "differences": diffs[:20]},
            "checkpoint": str(ckpt_dir / f"seed-{seed}.pt"),
        }
        result["seeds"][str(seed)] = rec
        print(f"[retrain] seed={seed} base_shape={ev['metrics']['suites']['base']['shape_ba']} "
              f"max_diff_vs_saved={max_diff:.6f} diffs={len(diffs)} elapsed={elapsed}s", flush=True)
        del trainer
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    vals = [r["metrics"]["suites"]["base"]["shape_ba"] for r in result["seeds"].values()]
    result["all_fail_g1_base_lt_50"] = all(v < 0.50 for v in vals)
    result["base_shape_values"] = vals
    result["base_shape_mean"] = round(float(np.mean(vals)), 4)
    save_json(out_path, result)
    print("[retrain] wrote", out_path, "base values", vals, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
