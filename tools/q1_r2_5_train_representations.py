"""Train Q1-R2.5 representation baselines A/C and the D slot candidate under one budget."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q1_r2_5.global_train import GlobalS3Trainer, OracleCropS3Trainer
from mdl.q1_r2_5.protocol import DIAG_SEEDS, FORMAL_SEEDS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--methods", nargs="+", default=["A_global", "C_oracle", "D_slots"], choices=["A_global", "C_oracle", "D_slots", "D_motion"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = tuple(args.seeds or (DIAG_SEEDS if args.stage == "dev" else FORMAL_SEEDS))
    expected = DIAG_SEEDS if args.stage == "dev" else FORMAL_SEEDS
    if seeds != expected:
        raise SystemExit(f"seeds must be the frozen set {expected}")
    out = Path(args.out) if args.out else ROOT / f"runs/q1_r2_5/{args.stage}/representations"
    if args.stage == "test" and not (ROOT / "runs/q1_r2_5/dev/FROZEN.json").exists():
        raise SystemExit("Q1-R2.5 Stage B FROZEN record missing; formal Test is not allowed")
    out.mkdir(parents=True, exist_ok=True)
    import torch
    meta = {"format": "mdl-q1-r2.5-representation-train-v1", "stage": args.stage, "seeds": list(seeds),
            "methods": list(args.methods), "device": args.device, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "runs": {}}
    t0 = time.perf_counter()
    for method in args.methods:
        md = out / "ckpt" / method; md.mkdir(parents=True, exist_ok=True)
        mm = out / "train_metrics" / method; mm.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            print(f"[r2.5-train] {method} seed={seed} ...", flush=True)
            ts = time.perf_counter()
            if method == "A_global":
                trainer = GlobalS3Trainer(seed, device=args.device)
            elif method == "C_oracle":
                trainer = OracleCropS3Trainer(seed, device=args.device)
            elif method == "D_motion":
                from mdl.q1_r2_5.motion_model import MotionObjectnessTrainer
                trainer = MotionObjectnessTrainer(seed, device=args.device)
            else:
                from mdl.q1_r2_5.slot_model import SlotReplayTrainer
                trainer = SlotReplayTrainer(seed, device=args.device)
            summary = trainer.train()
            ckpt = md / f"seed-{seed}.pt"
            trainer.save(ckpt, extra={"stage": args.stage, "seed": int(seed), "method": method})
            rec = {"method": method, "seed": int(seed), "stage": args.stage, "checkpoint": str(ckpt),
                   "summary": summary, "wall_sec": round(time.perf_counter() - ts, 3)}
            (mm / f"seed-{seed}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
            meta["runs"][f"{method}:{seed}"] = rec
            print(f"[r2.5-train] {method} seed={seed} done: updates={summary.get('updates')} "
                  f"first_loss={summary.get('first_loss')} last_loss={summary.get('last_loss')} wall={rec['wall_sec']}s", flush=True)
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2.5-train] wrote", out / "run_meta.json", "elapsed", meta["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
