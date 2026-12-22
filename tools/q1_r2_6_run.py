"""Stage B: run A/B/C identity diagnostics on dev seeds 2601/2602 validation only."""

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
from mdl.q1_r2_5.env import generate_episode, scene_seed_table
from mdl.q1_r2_6.oracle_observation import extract_episode_observations
from mdl.q1_r2_6.history_builder import build_seed_history
from mdl.q1_r2_6.identity_experiment import predict_all
from mdl.q1_r2_6.evaluation import evaluate_seed
from mdl.q1_r2_6.metrics import summarize_records
from mdl.q1_r2_6.protocol import PROTOCOL_VERSION, DEV_SEEDS


def _load_dataset(seed: int, device: str):
    ckpt = ROOT / f"runs/q1_r2_5/dev/representations/ckpt/A_global/seed-{seed}.pt"
    model, _dec, _meta = load_camera_checkpoint(ckpt, device=device)
    model.eval()
    ds = []
    for i, ep_seed in enumerate(scene_seed_table(seed)["val"]):
        ep = generate_episode(int(ep_seed), "val", i)
        ds.append(extract_episode_observations(ep, model=model, device=device, seed=seed, index=i))
    return ds, str(ckpt)


def main() -> int:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    base = ROOT / "runs/q1_r2_6/dev"
    audit_path = base / "stage_a_audit.json"
    if not audit_path.exists():
        raise SystemExit("Stage A audit missing; run q1_r2_6_prepare.py first")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("all_checks_ok"):
        raise SystemExit("Stage A audit not passed; Stage B run refused")
    t0 = time.time()
    for seed in DEV_SEEDS:
        ds, ckpt = _load_dataset(int(seed), args.device)
        hist = build_seed_history(ds)
        preds = predict_all(hist.queries)
        pred_dicts = [p.as_dict() for p in preds]
        out = evaluate_seed(ds, hist, pred_dicts, seed=int(seed))
        sdir = base / f"seed-{seed}"; sdir.mkdir(parents=True, exist_ok=True)
        with (sdir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for p in pred_dicts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        with (sdir / "query_eval.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in out["records"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (sdir / "track_quality.json").write_text(json.dumps(out["track_quality"], ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        summary = summarize_records(out["records"])
        metrics = {"format": "mdl-q1-r2.6-seed-metrics-v1", "protocol": PROTOCOL_VERSION, "seed": int(seed),
                   "encoder": "A_global", "checkpoint": ckpt, "n_queries": len(hist.queries),
                   "n_tracks": len(hist.tracks), "n_predictions": len(pred_dicts),
                   "methods": summary, "track_quality_summary": {k: v for k, v in out["track_quality"].items() if k != "per_episode"}}
        (sdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[run] seed={seed} queries={len(hist.queries)} predictions={len(pred_dicts)} "
              f"track_quality={metrics['track_quality_summary']['track_global_purity']}/"
              f"{metrics['track_quality_summary']['mixed_track_rate']} "
              f"A_rank1={summary['A']['primary_endpoint']['rank1']} "
              f"BmaxK6={summary['B_max_K6']['primary_endpoint']['rank1']} "
              f"CK6={summary['C_K6']['primary_endpoint']['rank1']}", flush=True)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    (base / "run_meta.json").write_text(json.dumps({"protocol": PROTOCOL_VERSION, "seeds": list(DEV_SEEDS),
                                                    "encoder": "A_global", "elapsed_sec": round(time.time() - t0, 3),
                                                    "note": "No training; diagnostic only; dev seeds 2601/2602 validation; no test seeds."},
                                                   ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[run] done elapsed", round(time.time() - t0, 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
