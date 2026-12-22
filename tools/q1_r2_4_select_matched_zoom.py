"""Select E's fixed matched zoom using only Stage1 validation observations of D."""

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
from mdl.q1_r2_4.experience import generate_episode_r24, scene_seed_table
from mdl.q1_r2_4.protocol import DIAG_SEEDS, DIAG_PROBE_OFFSET, MATCHED_ZOOM_GRID, PROTOCOL_VERSION


def _visible_values(episodes):
    vals = []
    zoom_vals = []
    for ep in episodes:
        for tr in ep["oracle"]["truth"]:
            v = int(tr["r24"]["object_visible_pixels"])
            if v > 0:
                vals.append(v)
            zoom_vals.append(float(tr["r24"]["camera_true_state"]["zoom"]))
    a = np.asarray(vals, dtype=np.float64)
    return vals, a, np.asarray(zoom_vals, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", default=str(ROOT / "runs/q1_r2_4/stage1"))
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_4/stage1/matched_zoom.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    stage1 = Path(args.stage1_dir)
    d_vals = []; d_zoom = []; d_frames = 0; d_visible_frames = 0
    for seed in DIAG_SEEDS:
        ckpt = stage1 / "D_combo" / f"seed-{seed}.pt"
        if not ckpt.exists():
            raise SystemExit(f"missing D stage1 checkpoint {ckpt}")
        model, decoder, _ = load_camera_checkpoint(ckpt, device=args.device)
        val_seeds = scene_seed_table(seed)["val"]
        for idx, ep_seed in enumerate(val_seeds):
            ep = generate_episode_r24(int(ep_seed), "val", idx, "D_combo", model=model, decoder=decoder, device=args.device)
            for tr in ep["oracle"]["truth"]:
                d_frames += 1
                v = int(tr["r24"]["object_visible_pixels"]); d_zoom.append(float(tr["r24"]["camera_true_state"]["zoom"]))
                if v > 0:
                    d_vals.append(v); d_visible_frames += 1
    d_arr = np.asarray(d_vals, dtype=np.float64); d_zoom_arr = np.asarray(d_zoom, dtype=np.float64)
    d_median = float(np.median(d_arr)); d_mean = float(np.mean(d_arr))
    grid = []
    for z in MATCHED_ZOOM_GRID:
        vals = []; frames = 0; vis_frames = 0
        for seed in DIAG_SEEDS:
            val_seeds = scene_seed_table(seed)["val"]
            for idx, ep_seed in enumerate(val_seeds):
                ep = generate_episode_r24(int(ep_seed), "val", idx, "E_matched_zoom", matched_zoom=float(z))
                for tr in ep["oracle"]["truth"]:
                    frames += 1
                    v = int(tr["r24"]["object_visible_pixels"])
                    if v > 0:
                        vals.append(v); vis_frames += 1
        arr = np.asarray(vals, dtype=np.float64)
        med = float(np.median(arr)) if len(arr) else 0.0
        grid.append({
            "zoom": float(z), "e_median_visible_px": round(med, 4),
            "e_mean_visible_px": round(float(np.mean(arr)), 4) if len(arr) else None,
            "e_visible_frames": int(vis_frames), "e_total_frames": int(frames),
            "e_visible_rate": round(vis_frames / max(frames, 1), 4),
            "abs_diff_from_d_median": round(abs(med - d_median), 4),
        })
    best = min(grid, key=lambda r: (r["abs_diff_from_d_median"], r["zoom"]))
    result = {
        "format": "mdl-q1-r2.4-matched-zoom-v1", "protocol": PROTOCOL_VERSION,
        "selection_seed_set": "stage1 validation only (DIAG_SEEDS 2401,2402; val seed blocks)",
        "selection_split": "val", "test_used": False,
        "metric": "median visible_object_pixels over frames with visible_object_pixels>0",
        "d_visible_values": {"median": round(d_median, 4), "mean": round(d_mean, 4),
                             "visible_frames": d_visible_frames, "total_frames": d_frames,
                             "visible_rate": round(d_visible_frames / max(d_frames, 1), 4),
                             "zoom_median": round(float(np.median(d_zoom_arr)), 4),
                             "zoom_mean": round(float(np.mean(d_zoom_arr)), 4)},
        "grid": grid, "matched_zoom": float(best["zoom"]), "best": best,
        "selection_cost_observations": {
            "d_validation_observations_for_selection": d_frames,
            "e_candidate_validation_renders": sum(r["e_total_frames"] for r in grid),
            "note": "Extra validation-only renders for selecting E; never used for training or Test and counted separately.",
        },
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[matched-zoom] D median visible px=", round(d_median, 3), "selected z=", result["matched_zoom"],
          "E median=", best["e_median_visible_px"], "absdiff=", best["abs_diff_from_d_median"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
