"""Aggregate Q1-R2.3 dev results and compute frozen Task 2 stage gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.evaluate import mean_seed_metrics
from mdl.q1_r2_3.gate_r23 import gate_task2_result
from mdl.q1_r2_3.protocol import DEV_MODEL_SEEDS, PROTOCOL_VERSION, STRATEGIES


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", default=str(ROOT / "runs/q1_r2_3/dev"))
    args = ap.parse_args()
    dev = Path(args.dev_dir)
    meta = _load(dev / "run_meta.json")
    summary = {
        "format": "mdl-q1-r2.3-summary-v1", "protocol": PROTOCOL_VERSION, "stage": "dev",
        "primary_eval_view": meta.get("primary_eval_view"),
        "budget_per_model_replicate": meta.get("budget_per_model_replicate"),
        "policies": {}, "gate_task2": None,
    }
    primary_aggs = {}; default_aggs = {}; per_seed_primary = {}
    for policy in STRATEGIES:
        recs = []
        for seed in meta["model_seeds"]:
            run = meta["runs"].get(f"{policy}:{seed}")
            if run is None:
                continue
            r = _load(run["metrics_path"])
            recs.append({"seed": int(seed), "metrics": r["metrics"], "metrics_default_view": r["metrics_default_view"],
                         "train": r["train"], "train_observation_summary": r["train_observation_summary"],
                         "episode_eval_summary": r.get("episode_eval_summary"), "online_curve": r.get("online_curve")})
        if not recs:
            continue
        agg_primary = mean_seed_metrics([r["metrics"] for r in recs])
        agg_default = mean_seed_metrics([r["metrics_default_view"] for r in recs])
        primary_aggs[policy] = agg_primary; default_aggs[policy] = agg_default
        per_seed_primary[policy] = {str(r["seed"]): r["metrics"]["suites"]["base"]["shape_ba"] for r in recs}
        summary["policies"][policy] = {
            "n_model_seeds": len(recs),
            "per_seed_base_shape_ba_primary": per_seed_primary[policy],
            "aggregate_primary": agg_primary,
            "aggregate_default_view": agg_default,
            "train_observation_summary_mean": None,
            "per_seed": [{k: r[k] for k in ("seed", "train_observation_summary", "episode_eval_summary")} for r in recs],
        }
    # Gate requires all four primary policies with the frozen five dev seeds.
    if all(p in primary_aggs and len(per_seed_primary[p]) == len(DEV_MODEL_SEEDS) for p in STRATEGIES):
        gate = gate_task2_result(primary_aggs["D_uncertainty"], per_seed_primary["D_uncertainty"],
                                 {p: primary_aggs[p] for p in ("A_fixed", "B_preset", "C_random")})
        gate.update({
            "gate": "Task2_dev", "protocol": PROTOCOL_VERSION, "seeds": list(DEV_MODEL_SEEDS),
            "policy": "D_uncertainty", "primary_eval_view": meta.get("primary_eval_view"),
            "baselines_base_shape_ba": {p: primary_aggs[p]["suites"]["base"]["shape_ba"] for p in STRATEGIES},
        })
        summary["gate_task2"] = gate
        (dev / "gate_task2.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        # Convenience copies of the full aggregates for reports/other tools.
        (dev / "aggregates.json").write_text(json.dumps({
            "primary": primary_aggs, "default_view": default_aggs,
            "per_seed_base_shape_ba_primary": per_seed_primary, "gate_task2": gate,
        }, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (dev / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[aggregate] wrote", dev / "summary.json")
    for p in STRATEGIES:
        if p in primary_aggs:
            a = primary_aggs[p]; print(p, "primary base_shape", a["suites"]["base"]["shape_ba"], "knn", a["suites"]["base"]["knn_shape_ba"],
                                       "auroc", a["geometry"]["shape_auroc_score_-cos"], "ari", a["geometry"]["kmeans4_shape_ari"],
                                       "default_base", default_aggs[p]["suites"]["base"]["shape_ba"])
    if summary["gate_task2"]:
        print("[aggregate] TASK2 GATE", summary["gate_task2"]["passed"], summary["gate_task2"]["checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
