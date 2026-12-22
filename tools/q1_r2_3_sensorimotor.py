"""Train/evaluate Task 3 sensorimotor predictor on saved C_random experiences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.protocol import DEV_MODEL_SEEDS, TEST_MODEL_SEEDS, PROTOCOL_VERSION
from mdl.q1_r2_3.sensorimotor import (
    evaluate_sensorimotor, load_camera_dataset, save_sensorimotor, task3_gate,
    train_sensorimotor, transitions_from_dataset,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--datasets", default=str(ROOT / "runs/q1_r2_3/datasets"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    datasets = Path(args.datasets)
    out_dir = Path(args.out) if args.out else ROOT / f"runs/q1_r2_3/sensorimotor_{args.stage}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        seeds = tuple(args.seeds or DEV_MODEL_SEEDS)
        train_path, eval_path = datasets / "C_random_dev_train.npz", datasets / "C_random_dev_val.npz"
    else:
        gate2_path = ROOT / "runs/q1_r2_3/dev/gate_task2.json"
        if not gate2_path.exists() or not json.loads(gate2_path.read_text(encoding="utf-8")).get("passed"):
            raise SystemExit("Task 2 development gate has not passed; formal Test of the phase is not allowed")
        gate_path = ROOT / "runs/q1_r2_3/dev/gate_task3.json"
        if not gate_path.exists() or not json.loads(gate_path.read_text(encoding="utf-8")).get("passed"):
            raise SystemExit("Task 3 development gate has not passed; formal Test not allowed")
        seeds = tuple(args.seeds or TEST_MODEL_SEEDS)
        train_path, eval_path = datasets / "C_random_test_train.npz", datasets / "C_random_test_test.npz"
    if not train_path.exists() or not eval_path.exists():
        raise SystemExit(f"C_random datasets missing: {train_path} / {eval_path}; run Task 2 train with --save-datasets first")
    train_tr = transitions_from_dataset(load_camera_dataset(train_path))
    eval_tr = transitions_from_dataset(load_camera_dataset(eval_path))
    result = {
        "format": "mdl-q1-r2.3-sensorimotor-run-v1", "protocol": PROTOCOL_VERSION, "stage": args.stage,
        "seeds": list(seeds), "steps": int(args.steps),
        "train_data": {
            "path": str(train_path), "episodes": int(load_camera_dataset(train_path)["frames"].shape[0]),
            "transitions": len(train_tr["frame"]), "observed_actions": "C_random training amplitudes",
            "features": "visible RGB frames + camera_action + camera_state_sensor only; no oracle",
        },
        "eval_data": {
            "path": str(eval_path), "episodes": int(load_camera_dataset(eval_path)["frames"].shape[0]),
            "transitions": len(eval_tr["frame"]), "observed_actions": "unseen action amplitudes 0.125/0.375/0.625/0.875; unseen scene seeds",
        },
        "runs": {},
    }
    for seed in seeds:
        print(f"[sensorimotor-{args.stage}] seed={seed} training {args.steps} steps...", flush=True)
        model, summary = train_sensorimotor(train_tr, seed=int(seed), steps=int(args.steps), device=args.device)
        ev_train = evaluate_sensorimotor(model, train_tr, args.device)
        ev_eval = evaluate_sensorimotor(model, eval_tr, args.device)
        path = out_dir / f"seed-{seed}.pt"
        save_sensorimotor(model, path, extra={"stage": args.stage, "seed": int(seed), "steps": int(args.steps)})
        rec = {"summary": summary, "train_metrics": ev_train, "eval_metrics": ev_eval, "checkpoint": str(path)}
        result["runs"][str(seed)] = rec
        print(f"[sensorimotor-{args.stage}] seed={seed} eval improvement={ev_eval['mse_improvement_over_copy']} "
              f"state_mae={ev_eval['camera_state_mae']} change_corr={ev_eval['change_magnitude_corr']} "
              f"sign_acc={ev_eval['delta_sign_accuracy']} elapsed={summary['elapsed_sec']}", flush=True)
    keys = ("mse_improvement_over_copy", "camera_state_mae", "change_magnitude_corr", "delta_sign_accuracy", "next_frame_mse", "copy_current_frame_mse")
    mean = {}
    for k in keys:
        vals = [rec["eval_metrics"][k] for rec in result["runs"].values() if rec["eval_metrics"][k] is not None]
        mean[k] = round(float(np.mean(vals)), 5) if vals else None
    result["aggregate_eval"] = mean
    result["gate"] = task3_gate({**mean, "mse_improvement_over_copy": mean["mse_improvement_over_copy"]})
    (out_dir / "run_meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    if args.stage == "dev" and tuple(seeds) == DEV_MODEL_SEEDS:
        gate = {"gate": "Task3_dev", "passed": result["gate"]["passed"], "checks": result["gate"]["checks"],
                "aggregate_eval": mean, "seeds": list(seeds), "steps": int(args.steps), "protocol": PROTOCOL_VERSION,
                "exploratory": len(seeds) != 5}
        (ROOT / "runs/q1_r2_3/dev/gate_task3.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[sensorimotor]", args.stage, "aggregate", mean, "gate", result["gate"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
