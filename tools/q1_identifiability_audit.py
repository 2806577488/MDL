"""Q1 pre-training identifiability audit: shape visual/behavioral distinguishability."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.world import COLOR_RGB, SHAPES, World, WorldObject, BG_RGB
from mdl.r1.probes import render_probe_frame
from mdl.r1.perception import encode_raw_pixel_downsample, ridge_probe_fit, ridge_probe_predict
from mdl.q1.experience import NEW_BG, UNSEEN_BG
from mdl.q1.env import Q1Env, Q1_ACTION_NAMES, ROLL_PX

COLORS = ("red", "blue", "green", "yellow")
SHAPES4 = tuple(SHAPES)


def crop16(frame: np.ndarray) -> np.ndarray:
    border = np.concatenate([frame[:2].reshape(-1, 3), frame[-2:].reshape(-1, 3), frame[:, :2].reshape(-1, 3), frame[:, -2:].reshape(-1, 3)], axis=0)
    bg = np.median(border.astype(np.float32), axis=0)
    diff = np.abs(frame.astype(np.float32) - bg[None, None, :]).max(axis=2)
    ys, xs = np.where(diff > 25.0)
    if len(ys) < 4:
        return np.asarray(Image.fromarray(frame).resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel() / 255.0
    crop = frame[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    im = Image.fromarray(crop).resize((16, 16), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32).ravel() / 255.0


def make_frames(seed: int, n_per_combo: int, *, radii=(5, 7, 9), bg_mode="standard", edge=False, angles=(0.0,)):
    rng = random.Random(seed)
    frames, shapes, colors = [], [], []
    for color in COLORS:
        for shape in SHAPES4:
            for k in range(n_per_combo):
                if bg_mode == "standard":
                    bgn, bgrgb = rng.choice(("dark", "slate", "light")), None
                elif bg_mode == "novel":
                    bgn = rng.choice(tuple(NEW_BG)); bgrgb = NEW_BG[bgn]
                else:
                    bgn = rng.choice(tuple(UNSEEN_BG)); bgrgb = UNSEEN_BG[bgn]
                fr, m = render_probe_frame(color, shape, int(rng.choice(radii)), rng=rng, bg_name=bgn, bg_rgb=bgrgb, angle=float(rng.choice(angles)), edge_position=edge)
                frames.append(fr); shapes.append(shape); colors.append(color)
    return np.stack(frames), np.asarray(shapes), np.asarray(colors)


def shape_acc(train_X, train_y, test_X, test_y, classes)->float:
    p = ridge_probe_fit(train_X, train_y, classes, lam=1.0)
    pred = ridge_probe_predict(p, test_X)
    acc = []
    for c in classes:
        mask = test_y == c
        if mask.any(): acc.append(float((pred[mask] == c).mean()))
    return float(np.mean(acc))


def main() -> int:
    out = {}
    # ---- visual identifiability ----
    Xf_raw, yf, cf = make_frames(25001, 10)
    Xt_raw, yt, ct = make_frames(25002, 10)
    classes = sorted(set(yf))
    raw_full = shape_acc(encode_raw_pixel_downsample(Xf_raw, 16), yf, encode_raw_pixel_downsample(Xt_raw, 16), yt, classes)
    crop_fit = np.stack([crop16(f) for f in Xf_raw])
    crop_test = np.stack([crop16(f) for f in Xt_raw])
    crop_acc = shape_acc(crop_fit, yf, crop_test, yt, classes)
    cond = {"base": {"fullframe_16x16_shape_bal_acc": round(raw_full, 4), "oracle_crop_16x16_shape_bal_acc": round(crop_acc, 4)}}
    for name, kw in {
        "position": dict(edge=True), "size": dict(radii=(4, 6, 8, 10, 11)),
        "background_novel": dict(bg_mode="novel"), "rotation_20": dict(angles=(-20.0, 20.0)),
    }.items():
        Xc, yc, _ = make_frames(25003 + len(cond), 10, **kw)
        crop_c = np.stack([crop16(f) for f in Xc])
        cond[name] = {
            "fullframe_16x16_shape_bal_acc": round(shape_acc(encode_raw_pixel_downsample(Xf_raw, 16), yf, encode_raw_pixel_downsample(Xc, 16), yc, classes), 4),
            "oracle_crop_16x16_shape_bal_acc": round(shape_acc(crop_fit, yf, crop_c, yc, classes), 4),
        }
    out["visual_identifiability"] = cond
    # mask geometry differences at same center/radius
    from mdl.world import shape_mask
    ious = {}
    for i, a in enumerate(SHAPES4):
        for b in SHAPES4[i + 1:]:
            ma = shape_mask(a, 7, 40.0, 40.0); mb = shape_mask(b, 7, 40.0, 40.0)
            ious[f"{a}_{b}"] = round(float((ma & mb).sum() / max(1, (ma | mb).sum())), 4)
    out["mask_iou_radius7_center"] = ious
    # ---- behavioral identifiability ----
    actions = {name: i for i, name in enumerate(Q1_ACTION_NAMES)}
    behavior = {}
    for action_name in ("rotate", "grow", "shrink", "push", "roll", "grasp", "noop", "right"):
        rows = {}
        for shape in SHAPES4:
            obj = WorldObject(track_id=1, shape=shape, color="red", radius=7, x=40.0, y=40.0, rgb=tuple(COLOR_RGB["red"]), angle=0.0)
            world = World(objects=[obj], fx=35.0, fy=40.0, attached=1, bg_name="dark", bg_rgb=BG_RGB["dark"])
            env = Q1Env(world, episode_id="audit", step_index=0)
            before_frame = env.render()
            before = env.truth()
            res = env.step(actions[action_name])
            after = env.truth()
            o0, o1 = before["objects"][0], after["objects"][0]
            diff = np.abs(res["frame"].astype(np.int16) - before_frame.astype(np.int16)).max(axis=2) > 3
            rows[shape] = {
                "outcome": res["events"].get("outcome"),
                "success": bool(res["events"].get("success")),
                "dx": round(float(o1["x"] - o0["x"]), 3),
                "dy": round(float(o1["y"] - o0["y"]), 3),
                "dradius": int(o1["radius"] - o0["radius"]),
                "dangle": round(float(o1["angle"] - o0["angle"]), 2),
                "changed_pixels": int(diff.sum()),
            }
        behavior[action_name] = rows
    out["behavioral_identifiability"] = behavior
    # summarize distinct-action-effect signatures across the four shapes
    summary = {}
    for action_name, rows in behavior.items():
        outs = {shape: (r["outcome"], r["success"]) for shape, r in rows.items()}
        numeric_keys = ["dx", "dy", "dradius", "dangle", "changed_pixels"]
        sigs = {}
        for shape, r in rows.items():
            sigs[shape] = tuple(round(float(r[k]), 2) for k in numeric_keys)
        summary[action_name] = {
            "discrete_outcomes_identical_across_shapes": len(set(outs.values())) == 1,
            "distinct_visible_effect_signatures": len(set(sigs.values())),
            "roll_dx": {s: r["dx"] for s, r in rows.items()} if action_name == "roll" else None,
            "changed_pixels": {s: r["changed_pixels"] for s, r in rows.items()},
        }
    out["behavior_summary"] = summary
    out["note"] = ("Supervised oracle-crop classifier is an upper-bound identifiability check, NOT a learner result. "
                   "Roll is the additive Q1 action primitive introduced after the audit: shape-dependent visible displacement is 6/4/3/2 px for circle/diamond/triangle/square.")
    path = ROOT / "runs/q1/identifiability_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"visual": cond, "behavior_summary": summary}, ensure_ascii=False, indent=2))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
