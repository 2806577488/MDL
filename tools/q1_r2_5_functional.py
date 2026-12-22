"""Functional task 3: state prediction from D object states + actions on held-out scenes.

Readout is evaluation-only (fit on dev seed 2601 validation objects, test on seed
2602 validation scenes). Model encoders/proposals are frozen; no representation
training uses these labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_5.env import generate_episode, scene_seed_table
from mdl.q1_r2_5.evaluation import extract_candidates, _greedy_iou_match
from mdl.q1_r2_5.motion_model import MotionObjectnessTrainer
from mdl.q1_r2_5.protocol import DIAG_SEEDS, MATCH_IOU_THRESHOLD, N_OBS, OBJECT_MIN_VISIBLE_PIXELS


def _state_vec(st):
    return np.asarray([st["cx"] / 80.0, st["cy"] / 80.0, st["w"] / 80.0, st["h"] / 80.0, st["area"] / 6400.0], dtype=np.float32)


def collect(seed: int, model, decoder, prop, device: str):
    rows = []
    for ep_i, ep_seed in enumerate(scene_seed_table(seed)["val"]):
        ep = generate_episode(int(ep_seed), "val", ep_i)
        recs = []
        for t in range(N_OBS):
            frame = ep["frames"][t]; truth = ep["oracle"]["truth"][t]["objects"]
            gt = [o for o in truth if int(o["visible_pixels"]) >= OBJECT_MIN_VISIBLE_PIXELS]
            cands, _labels = extract_candidates("D_motion", frame, model, decoder, device, C_model=prop)
            matches = _greedy_iou_match([o["visible_mask"] for o in gt], [c["mask"] for c in cands], MATCH_IOU_THRESHOLD)
            rec = {}
            for gi, o in enumerate(gt):
                ci = matches.get(gi)
                if ci is not None:
                    rec[gi] = _state_vec(cands[ci]["state"])
            recs.append(rec)
        for t in range(N_OBS - 1):
            a = ep["actions"][t]["control"]
            act = np.asarray([float(a[0]) / 1.0, float(a[1]) / 1.0, float(a[2]) / 15.0], dtype=np.float32)
            for gi, s0 in recs[t].items():
                if gi not in recs[t + 1]: continue
                s1 = recs[t + 1][gi]
                rows.append({"x": np.concatenate([s0, act]), "delta": s1 - s0, "seed": int(seed), "plan": ep["oracle"]["plan"]})
    return rows


def main() -> int:
    base = ROOT / "runs/q1_r2_5/dev"
    model, decoder, _ = load_camera_checkpoint(base / "representations/ckpt/A_global/seed-2601.pt", device="cuda")
    prop, _ = MotionObjectnessTrainer.load(base / "representations/ckpt/D_motion/seed-2601.pt", device="cuda")
    rows = []
    for seed in DIAG_SEEDS:
        # use each seed's matched D encoder (A encoder) and its motion model for its own scenes
        model_s, decoder_s, _ = load_camera_checkpoint(base / "representations/ckpt/A_global" / f"seed-{seed}.pt", device="cuda")
        prop_s, _ = MotionObjectnessTrainer.load(base / "representations/ckpt/D_motion" / f"seed-{seed}.pt", device="cuda")
        rows.extend(collect(seed, model_s, decoder_s, prop_s, "cuda"))
    fit = [r for r in rows if r["seed"] == DIAG_SEEDS[0]]
    test = [r for r in rows if r["seed"] == DIAG_SEEDS[1]]
    Xf = np.stack([r["x"] for r in fit]); Yf = np.stack([r["delta"] for r in fit])
    Xt = np.stack([r["x"] for r in test]); Yt = np.stack([r["delta"] for r in test])
    # ridge linear readout with intercept; only evaluator fitted
    Xfa = np.concatenate([Xf, np.ones((len(Xf), 1), dtype=np.float32)], axis=1)
    A = Xfa.T @ Xfa + 1e-2 * np.eye(Xfa.shape[1], dtype=np.float32); A[-1, -1] -= 1e-2
    beta = np.linalg.solve(A, Xfa.T @ Yf)
    Xta = np.concatenate([Xt, np.ones((len(Xt), 1), dtype=np.float32)], axis=1)
    pred = Xta @ beta
    rmse = np.sqrt(np.mean((pred - Yt) ** 2, axis=0))
    pers = np.sqrt(np.mean(Yt ** 2, axis=0))
    out = {
        "format": "mdl-q1-r2.5-functional-v1", "task": "D state delta prediction from current object state + action (ridge readout, frozen encoder/proposals)",
        "fit": {"seed": DIAG_SEEDS[0], "n_examples": len(fit)}, "test": {"seed": DIAG_SEEDS[1], "n_examples": len(test)},
        "features": ["cx/80", "cy/80", "w/80", "h/80", "area/6400", "action_dx", "action_dy", "action_dtheta/15"],
        "target": ["d_cx/80", "d_cy/80", "d_w/80", "d_h/80", "d_area/6400"],
        "rmse_five_state_dims": [round(float(v), 5) for v in rmse],
        "rmse_mean_over_five_dims": round(float(rmse.mean()), 5),
        "persistence_rmse_mean": round(float(pers.mean()), 5),
        "persistence_rmse_five_dims": [round(float(v), 5) for v in pers],
        "relative_improvement": round(float((pers.mean() - rmse.mean()) / max(pers.mean(), 1e-8)), 4),
        "note": "Readout fitted on dev seed2601 validation objects, tested on independent seed2602 validation scenes; oracle only matches candidates to objects for evaluation; no model training on labels.",
    }
    out_path = base / "eval" / "functional_state_prediction.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
