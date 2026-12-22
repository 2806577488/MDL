"""Evaluate Q1-R2.5 A/B/C/D candidates on multi-object validation episodes."""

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
from mdl.q1_r2_5.evaluation import evaluate_method_on_seed
from mdl.q1_r2_5.protocol import DIAG_SEEDS, FORMAL_SEEDS, PROTOCOL_VERSION
from mdl.q1_r2_5.slot_model import SlotReplayTrainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--methods", nargs="+", default=["A_global", "B_ctf1", "C_oracle", "D_slots"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = tuple(args.seeds or (DIAG_SEEDS if args.stage == "dev" else FORMAL_SEEDS))
    expected = DIAG_SEEDS if args.stage == "dev" else FORMAL_SEEDS
    if seeds != expected:
        raise SystemExit(f"seeds must be frozen {expected}")
    if args.stage == "test" and not (ROOT / "runs/q1_r2_5/dev/FROZEN.json").exists():
        raise SystemExit("Q1-R2.5 Stage B FROZEN missing; Test evaluation not allowed")
    base = Path(args.out) if args.out else ROOT / f"runs/q1_r2_5/{args.stage}"
    ckroot = base / "representations/ckpt"
    outroot = base / "eval"; outroot.mkdir(parents=True, exist_ok=True)
    import torch
    t0 = time.perf_counter()
    summary = {"format": "mdl-q1-r2.5-eval-summary-v1", "protocol": PROTOCOL_VERSION, "stage": args.stage,
               "seeds": list(seeds), "methods": {}}
    for method in args.methods:
        per_seed = []
        for seed in seeds:
            print(f"[r2.5-eval] {method} seed={seed} ...", flush=True)
            ts = time.perf_counter()
            model = decoder = None; C_model = None
            if method in ("A_global", "B_ctf1"):
                model, decoder, _ = load_camera_checkpoint(ckroot / "A_global" / f"seed-{seed}.pt", device=args.device)
            elif method == "C_oracle":
                C_model, _, _ = load_camera_checkpoint(ckroot / "C_oracle" / f"seed-{seed}.pt", device=args.device)
            elif method == "D_slots":
                model, meta = SlotReplayTrainer.load(ckroot / "D_slots" / f"seed-{seed}.pt", device=args.device)
            elif method == "D_motion":
                model, decoder, _ = load_camera_checkpoint(ckroot / "A_global" / f"seed-{seed}.pt", device=args.device)
                from mdl.q1_r2_5.motion_model import MotionObjectnessTrainer
                C_model, _ = MotionObjectnessTrainer.load(ckroot / "D_motion" / f"seed-{seed}.pt", device=args.device)
            else:
                raise SystemExit(f"unknown method {method}")
            rec = evaluate_method_on_seed(method, model, decoder, int(seed), "val", args.device, C_model=C_model)
            rec["wall_sec"] = round(time.perf_counter() - ts, 3)
            out = outroot / method / f"seed-{seed}.json"; out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
            per_seed.append(rec)
            print(f"[r2.5-eval] {method} seed={seed}: region recall={rec['region']['object_recall_iou050']} iou={rec['region']['mean_best_iou']} "
                  f"rank1={rec['identity_d_or_global']['rank1']} auroc={rec['identity_d_or_global']['auroc']} "
                  f"hard_rank1={rec['identity_d_or_global']['hard_rank1']} recovery={rec['tracking']['history_recovery_rate']} "
                  f"amb_forced={rec['tracking']['ambiguous_forced_stable_singleton_rate']} wall={rec['wall_sec']}s", flush=True)
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        # compact two-seed mean for quick inspection
        def mn(path, sub=None):
            vals = []
            for r in per_seed:
                x = r
                for p in path: x = x[p]
                if x is not None: vals.append(float(x))
            return round(float(np.mean(vals)), 4) if vals else None
        summary["methods"][method] = {
            "per_seed_json": [str(outroot / method / f"seed-{s}.json") for s in seeds],
            "region_recall": mn(["region", "object_recall_iou050"]), "region_iou": mn(["region", "mean_best_iou"]),
            "region_pixel_ari": mn(["region", "pixel_cluster_ari_mean"]),
            "rank1": mn(["identity_d_or_global", "rank1"]), "auroc": mn(["identity_d_or_global", "auroc"]),
            "hard_rank1": mn(["identity_d_or_global", "hard_rank1"]), "hard_auroc": mn(["identity_d_or_global", "hard_auroc"]),
            "identity_coverage": mn(["identity_d_or_global", "coverage"]),
            "id_switch_rate": mn(["tracking", "id_switch_rate"]),
            "history_recovery": mn(["tracking", "history_recovery_rate"]),
            "appearance_only_recovery": mn(["tracking", "appearance_only_recovery_rate"]),
            "clean_stable_coverage": mn(["tracking", "stable_clear_coverage"]),
            "wrong_confident_clear": mn(["tracking", "wrong_confident_stable_clear_rate"]),
            "ambiguous_forced_stable": mn(["tracking", "ambiguous_forced_stable_singleton_rate"]),
            "ambiguous_candidate_retention": mn(["tracking", "ambiguous_candidate_retention_rate"]),
            "raw_rank1": mn(["identity_raw_pixel_oracle_crop", "rank1"]),
            "raw_auroc": mn(["identity_raw_pixel_oracle_crop", "auroc"]),
        }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    (outroot / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2.5-eval] wrote", outroot / "summary.json", "elapsed", summary["elapsed_sec"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
