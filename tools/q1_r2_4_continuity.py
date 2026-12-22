"""Supplementary post-freeze object-instance continuity on formal Test encoders."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_4.continuity import build_continuity_probes, continuity_metrics
from mdl.q1_r2_4.protocol import STRATEGIES, FORMAL_SEEDS
from mdl.r1.perception import encode_frames
from mdl.q1_r2_2.stats import summarize


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default=str(ROOT / "runs/q1_r2_4/test"))
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_4/test/continuity.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    td = Path(args.test_dir)
    probes = build_continuity_probes(seed=48001, n_per_combo=4, views=3)
    print("continuity probe frames", probes["frames"].shape, "instances", len(set(m["instance_id"] for m in probes["meta"])))
    all_out = {"format": "mdl-q1-r2.4-continuity-v1", "note": "supplementary post-freeze evaluation; not used for thresholds/verdicts",
               "probe": {"n_frames": int(len(probes["meta"])), "n_instances": len(set(m["instance_id"] for m in probes["meta"])),
                         "views_per_instance": 3, "view_changes": "backgrounds all six; zoom 0.35/0.65/0.9; pan jitter"},
               "strategies": {}}
    for st in STRATEGIES:
        vals = []
        per_seed = {}
        for seed in FORMAL_SEEDS:
            ckpt = td / st / f"seed-{seed}.pt"
            model, _, _ = load_camera_checkpoint(ckpt, device=args.device)
            emb = encode_frames(model, probes["frames"], device=args.device, batch_size=128)
            m = continuity_metrics(emb, probes["meta"]); per_seed[str(seed)] = m; vals.append(m["top1_same_instance"])
        all_out["strategies"][st] = {
            "top1_same_instance_mean": round(float(np.mean(vals)), 4),
            "top1_same_instance_ci": summarize(vals),
            "hard_distractor_mean": round(float(np.mean([per_seed[str(s)]["top1_same_instance_hard_distractors"] for s in FORMAL_SEEDS])), 4),
            "chance": per_seed[str(FORMAL_SEEDS[0])]["top1_chance"],
            "per_seed": per_seed,
        }
        print(st, "top1_same_instance", all_out["strategies"][st]["top1_same_instance_mean"],
              "ci", all_out["strategies"][st]["top1_same_instance_ci"]["ci95_low"], all_out["strategies"][st]["top1_same_instance_ci"]["ci95_high"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
