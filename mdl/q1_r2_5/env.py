"""Fixed-camera, continuous 2-3 object experience for Q1-R2.5.

Only the evaluator reads oracle fields. Learner-facing data are frames, low-
level global-impulse actions, fixed camera/time sensors, references/timestamps.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..world import BG_RGB, COLOR_RGB
from ..q1_r2_3.experience import NEW_BG, UNSEEN_BG
from .protocol import (
    EVENT_PLANS, N_STEPS, N_OBS, OBS_SIZE, MAX_OBJECTS, ACTION_BANK,
    DIAG_SEEDS, FORMAL_SEEDS, SEED_BLOCK, TRAIN_OFFSET, VAL_OFFSET, TEST_OFFSET,
    N_TRAIN, N_VAL, N_TEST,
)

SHAPES = ("circle", "square", "triangle", "diamond")
COLORS = ("red", "blue", "green", "yellow")

_BG_ALL = {**BG_RGB, **NEW_BG, **UNSEEN_BG}
_BASE_BG = ("dark", "slate", "light")
_NOVEL_BG = ("teal", "sand", "plum", "rust", "navy")
_FULL_AREA_CACHE: dict[tuple, int] = {}


def scene_seed_table(run_seed: int) -> dict[str, tuple[int, ...]]:
    base = int(run_seed) * SEED_BLOCK
    return {
        "train": tuple(base + TRAIN_OFFSET + i for i in range(N_TRAIN)),
        "val": tuple(base + VAL_OFFSET + i for i in range(N_VAL)),
        "test": tuple(base + TEST_OFFSET + i for i in range(N_TEST)),
    }


def _mask_formula(shape: str, dx: np.ndarray, dy: np.ndarray, r: float, angle: float) -> np.ndarray:
    dx = dx.astype(np.float32); dy = dy.astype(np.float32)
    if angle % 360.0 != 0.0:
        rad = math.radians(float(angle)); c, s = math.cos(rad), math.sin(rad)
        dx, dy = dx * c + dy * s, -dx * s + dy * c
    r = float(r)
    if shape == "circle":
        return dx * dx + dy * dy <= r * r
    if shape == "square":
        half = 0.886 * r
        return (np.abs(dx) <= half) & (np.abs(dy) <= half)
    if shape == "triangle":
        top, bottom = -1.1 * r, 1.1 * r
        t = (dy - top) / (bottom - top)
        return (dy >= top) & (dy <= bottom) & (np.abs(dx) <= 1.25 * r * t + 0.01)
    if shape == "diamond":
        return np.abs(dx) + np.abs(dy) <= 1.18 * r
    raise ValueError(shape)


_XS = np.arange(OBS_SIZE, dtype=np.float32)
_YS = np.arange(OBS_SIZE, dtype=np.float32)
_XX, _YY = np.meshgrid(_XS, _YS)


def object_mask(shape: str, radius: float, x: float, y: float, angle: float) -> np.ndarray:
    return _mask_formula(shape, _XX - float(x), _YY - float(y), float(radius), float(angle))


def full_shape_area(shape: str, radius: float, angle: float) -> int:
    key = (shape, round(float(radius), 3), round(float(angle) % 360.0, 2))
    if key not in _FULL_AREA_CACHE:
        rr = int(math.ceil(float(radius) * 1.8)) + 2
        g = np.arange(-rr, rr + 1, dtype=np.float32)
        gx, gy = np.meshgrid(g, g)
        _FULL_AREA_CACHE[key] = int(_mask_formula(shape, gx, gy, radius, angle).sum())
    return _FULL_AREA_CACHE[key]


@dataclass
class ObjState:
    track_id: int
    shape: str
    color: str
    radius: float
    x: float
    y: float
    angle: float
    vx: float
    vy: float
    omega: float
    rgb: tuple[int, int, int]

    def copy(self) -> "ObjState":
        return ObjState(**self.__dict__)


def _sample_appearance(rng: random.Random, n: int, plan: str) -> list[tuple[str, str, float]]:
    if plan in ("crossing", "ambiguous_swap"):
        # identical twin appearance: the only discriminative evidence is trajectory/history.
        s = rng.choice(SHAPES); c = rng.choice(COLORS); r = 6.0
        return [(s, c, r), (s, c, r)]
    base = (rng.choice(SHAPES), rng.choice(COLORS), float(rng.choice((4, 5, 6, 7))))
    out = [base]
    for _ in range(1, n):
        u = rng.random()
        if u < 0.35:
            out.append(base)
        elif u < 0.70:
            s0, c0, r0 = rng.choice(out)
            if rng.random() < 0.5:
                out.append((s0, rng.choice(COLORS), float(rng.choice((4, 5, 6, 7)))))
            else:
                out.append((rng.choice(SHAPES), c0, float(rng.choice((4, 5, 6, 7)))))
        else:
            out.append((rng.choice(SHAPES), rng.choice(COLORS), float(rng.choice((4, 5, 6, 7)))))
    return out


def _layer_actions(rng: random.Random, plan: str) -> list[dict]:
    actions = []
    for t in range(N_STEPS):
        if plan in ("crossing", "leave_return", "ambiguous_swap"):
            ctl = (0.0, 0.0, 0.0)
        else:
            ctl = ACTION_BANK[rng.randrange(len(ACTION_BANK))]
        actions.append({"type": "global_impulse", "control": [float(ctl[0]), float(ctl[1]), float(ctl[2])]})
    return actions


def _bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _paint_rect(img: np.ndarray, rect) -> np.ndarray:
    x0, y0, x1, y1 = rect
    m = np.zeros((OBS_SIZE, OBS_SIZE), dtype=bool)
    xa, xb = max(0, int(x0)), min(OBS_SIZE, int(x1)); ya, yb = max(0, int(y0)), min(OBS_SIZE, int(y1))
    if xb > xa and yb > ya:
        m[ya:yb, xa:xb] = True
    return m


def _render(objects: list[ObjState], bg_rgb, occluder_rects) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]]:
    img = np.empty((OBS_SIZE, OBS_SIZE, 3), dtype=np.uint8)
    img[:] = np.asarray(bg_rgb, dtype=np.uint8)[None, None, :]
    full_masks = [object_mask(o.shape, o.radius, o.x, o.y, o.angle) for o in objects]
    occ_mask = np.zeros((OBS_SIZE, OBS_SIZE), dtype=bool)
    for i, o in enumerate(objects):
        img[full_masks[i]] = np.asarray(o.rgb, dtype=np.uint8)
    for rect in occluder_rects:
        m = _paint_rect(img, rect); occ_mask |= m
    if occ_mask.any():
        img[occ_mask] = np.array([96, 100, 108], dtype=np.uint8)
    vis_masks = []
    for i in range(len(objects)):
        covered = occ_mask.copy()
        for j in range(i + 1, len(objects)):
            covered |= full_masks[j]
        vis_masks.append(full_masks[i] & ~covered)
    return img, full_masks, occ_mask, vis_masks


def _occluder_for_object(o: ObjState, *, full: bool, half: bool = False):
    if full:
        return (int(o.x - o.radius - 2), int(o.y - o.radius - 2), int(o.x + o.radius + 3), int(o.y + o.radius + 3))
    if half:
        return (int(o.x - o.radius - 2), int(o.y - o.radius - 2), int(o.x + o.radius * 0.15 + 1), int(o.y + o.radius + 3))
    return None


def generate_episode(seed: int, split: str, index: int, *, episode_id: str | None = None,
                     swap_ambiguous: bool = True) -> dict:
    """Deterministic multi-object episode. Oracle is in a separate dict; see learner_view."""
    rng = random.Random(int(seed))
    plan = EVENT_PLANS[int(index) % len(EVENT_PLANS)]
    eid = episode_id or f"r25-{split}-{int(seed)}-{int(index)}"
    n = 2 if plan in ("crossing", "ambiguous_swap") else (3 if plan == "multi_motion" else rng.choice((2, 2, 3)))
    appearances = _sample_appearance(rng, n, plan)
    initial_objects_record = None
    objects: list[ObjState] = []
    # initial positions with separation (crossing uses explicit lanes later)
    if plan == "crossing":
        lanes = [((10.0, 30.0), (5.0, 1.1)), ((70.0, 50.0), (-5.0, -1.1))]
        for i, ((x, y), (vx, vy)) in enumerate(lanes):
            s, c, r = appearances[i]
            objects.append(ObjState(i, s, c, r, x, y, 0.0, vx, vy, 0.0, tuple(int(v) for v in COLOR_RGB[c])))
    else:
        for i, (s, c, r) in enumerate(appearances):
            for _try in range(200):
                x = rng.uniform(r + 5.0, OBS_SIZE - r - 5.0); y = rng.uniform(r + 5.0, OBS_SIZE - r - 5.0)
                if all((x - o.x) ** 2 + (y - o.y) ** 2 > (r + o.radius + 4.0) ** 2 for o in objects):
                    break
            speed = rng.uniform(0.6, 1.8); direction = rng.uniform(0, 2 * math.pi)
            vx, vy = speed * math.cos(direction), speed * math.sin(direction)
            angle = 0.0 if plan == "ambiguous_swap" else float(rng.choice((0.0, 30.0, 60.0, 90.0)))
            omega = float(rng.choice((-15.0, 15.0))) if plan in ("rotate_scale", "multi_motion") and i == 0 else 0.0
            if plan == "ambiguous_swap":
                angle = 0.0; r = 6.0; s, c, r = appearances[i]
            objects.append(ObjState(i, s, c, r, float(x), float(y), angle, float(vx), float(vy), omega, tuple(int(v) for v in COLOR_RGB[c])))
    if initial_objects_record is None:
        initial_objects_record = [{"track_id": o.track_id, "shape": o.shape, "color": o.color,
                                   "radius": float(o.radius), "rgb": list(o.rgb)} for o in objects]
    # background palette: standard early train, all palette later; background_change plan switches.
    if plan == "background_change":
        bg_name = rng.choice(_BASE_BG) if split == "train" and int(index) < 240 else rng.choice(tuple(_BG_ALL.keys()))
        new_bg_name = rng.choice([b for b in tuple(_NOVEL_BG) + ("rust", "navy") if b != bg_name])
        bg_rgb = tuple(int(v) for v in _BG_ALL[bg_name]); bg_change_rgb = tuple(int(v) for v in _BG_ALL[new_bg_name])
    else:
        pool = _BASE_BG if split == "train" and int(index) < 240 else tuple(_BG_ALL.keys())
        bg_name = rng.choice(pool); bg_rgb = tuple(int(v) for v in _BG_ALL[bg_name]); bg_change_rgb = None
    actions = _layer_actions(rng, plan)
    # hidden swap requires identical appearance; only used in ambiguous plan.
    if plan == "ambiguous_swap":
        actions = [{"type": "global_impulse", "control": [0.0, 0.0, 0.0]} for _ in range(N_STEPS)]
    frames = []; truths = []; frame_occluders = []; event_tags = []; saved_leave = None
    # initial render/truth fields filled by helper below
    def snapshot(t: int, objects: list[ObjState], bg: tuple, occ_rects: list, prev_vis: bool | None = None):
        img, full_masks, occ_mask, vis_masks = _render(objects, bg, occ_rects)
        frame_occluders.append(list(occ_rects))
        objs_truth = []
        for i, o in enumerate(objects):
            vis_mask = vis_masks[i]; vis_px = int(vis_mask.sum()); in_view = int(full_masks[i].sum())
            full_px = max(int(full_shape_area(o.shape, o.radius, o.angle)), in_view, vis_px)
            bbox = _bbox(vis_mask); full_bbox = _bbox(full_masks[i])
            cx_vis = float(np.where(vis_mask)[1].mean()) if vis_px else None
            cy_vis = float(np.where(vis_mask)[0].mean()) if vis_px else None
            offscreen = bool(o.x < -0.01 or o.x >= OBS_SIZE + 0.01 or o.y < -0.01 or o.y >= OBS_SIZE + 0.01)
            candidate_ids = [0, 1] if (plan == "ambiguous_swap" and t >= 2) else [o.track_id]
            objs_truth.append({
                "track_id": int(o.track_id), "shape": o.shape, "color": o.color, "radius": float(o.radius),
                "x": round(float(o.x), 4), "y": round(float(o.y), 4), "angle": round(float(o.angle) % 360.0, 3),
                "vx": round(float(o.vx), 4), "vy": round(float(o.vy), 4), "omega": round(float(o.omega), 3),
                "full_pixels": int(full_px), "in_view_pixels": int(in_view), "visible_pixels": int(vis_px),
                "visible_fraction": round(float(vis_px / max(full_px, 1)), 5), "bbox": bbox, "full_bbox": full_bbox,
                "visible_center": [round(cx_vis, 3), round(cy_vis, 3)] if cx_vis is not None else None,
                "offscreen": offscreen, "ambiguous": bool(plan == "ambiguous_swap" and t >= 2),
                "candidate_ids": candidate_ids, "visible_mask": vis_mask, "full_mask_in_view": full_masks[i],
                "occluded_pixels": int(max(0, in_view - vis_px - sum(1 for _ in []) )),
            })
        return {
            "t": t, "objects": objs_truth, "bg_name": bg_name if bg_change_rgb is None or bg != bg_change_rgb else new_bg_name,
            "bg_rgb": list(int(v) for v in bg), "occluder_rects": [list(map(int, r)) for r in occ_rects],
            "camera_true_state": {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "fixed": True},
        }, img
    def relation_truth(objects, objs_truth):
        rels = []
        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                a, b = objects[i], objects[j]
                rels.append({
                    "pair": [int(a.track_id), int(b.track_id)],
                    "center_distance_px": round(float(math.hypot(a.x - b.x, a.y - b.y)), 3),
                    "dx": round(float(b.x - a.x), 3), "dy": round(float(b.y - a.y), 3),
                    "mask_overlap_pixels": int((objs_truth[i]["visible_mask"] & objs_truth[j]["visible_mask"]).sum()),
                    "full_mask_overlap_pixels": int((objs_truth[i]["full_mask_in_view"] & objs_truth[j]["full_mask_in_view"]).sum()),
                    "same_appearance": bool((a.shape, a.color, round(a.radius, 3)) == (b.shape, b.color, round(b.radius, 3))),
                })
        return rels
    # build frame 0, then transitions
    bg_cur = bg_rgb
    occ0 = []
    tr0, img0 = snapshot(0, objects, bg_cur, occ0)
    tr0["relations"] = relation_truth(objects, tr0["objects"])
    truths.append(tr0); frames.append(img0)
    prev_visible_ids = {o.track_id for o, tr in zip(objects, tr0["objects"]) if tr["visible_pixels"] > 0}
    prev_pos = [(o.x, o.y, o.radius, o.angle) for o in objects]
    events_all = []
    for t in range(N_STEPS):
        ctl = actions[t]["control"]; ax, ay, atheta = float(ctl[0]), float(ctl[1]), float(ctl[2])
        new_t = t + 1
        # advance objects (bounce unless explicit lanes/leave plan)
        for i, o in enumerate(objects):
            if plan in ("crossing",):
                o.x += o.vx + ax; o.y += o.vy + ay
            elif plan == "leave_return" and i == 0 and new_t in (2, 3):
                if new_t == 2:
                    saved_leave = (o.x, o.y)
                o.x = -15.0; o.y = -15.0
            elif plan == "leave_return" and i == 0 and new_t == 4:
                if saved_leave is not None:
                    o.x = saved_leave[0] + 3.0 * o.vx; o.y = saved_leave[1] + 3.0 * o.vy
                else:
                    o.x += 3.0 * o.vx; o.y += 3.0 * o.vy
            else:
                nx = o.x + o.vx + ax; ny = o.y + o.vy + ay
                lo_x, hi_x = o.radius + 1.0, OBS_SIZE - o.radius - 1.0
                lo_y, hi_y = o.radius + 1.0, OBS_SIZE - o.radius - 1.0
                if nx < lo_x or nx > hi_x:
                    o.vx = -o.vx; nx = max(lo_x, min(hi_x, nx))
                if ny < lo_y or ny > hi_y:
                    o.vy = -o.vy; ny = max(lo_y, min(hi_y, ny))
                o.x, o.y = nx, ny
            o.angle = (o.angle + o.omega + atheta) % 360.0
            # resize event at transition 3->4 for selected object(s)
            if new_t == 4 and plan in ("rotate_scale", "multi_motion"):
                idx = 0 if plan == "rotate_scale" else 1
                if i == idx and o.radius < 8.0:
                    o.radius += 1.0
        # hidden identity swap during ambiguous full occlusion
        if plan == "ambiguous_swap" and swap_ambiguous and new_t == 3:
            ids = [objects[0].track_id, objects[1].track_id]
            objects[0].track_id, objects[1].track_id = ids[1], ids[0]
        # background change at t=4 for plan background_change
        if plan == "background_change" and new_t == 4 and bg_change_rgb is not None:
            bg_cur = bg_change_rgb
        # occluders for this new frame
        occ_rects = []
        if plan == "partial_occlusion" and new_t in (2, 3, 4):
            occ_rects.append(_occluder_for_object(objects[0], full=False, half=True))
        elif plan == "full_occlusion" and new_t in (2, 3, 4):
            occ_rects.append(_occluder_for_object(objects[0], full=True))
        elif plan == "ambiguous_swap" and new_t in (2, 3, 4, 5):
            x0 = int(min(o.x - o.radius for o in objects) - 4); y0 = int(min(o.y - o.radius for o in objects) - 4)
            x1 = int(max(o.x + o.radius for o in objects) + 5); y1 = int(max(o.y + o.radius for o in objects) + 5)
            occ_rects.append((x0, y0, x1, y1))
        tr, img = snapshot(new_t, objects, bg_cur, [r for r in occ_rects if r is not None])
        tr["relations"] = relation_truth(objects, tr["objects"])
        # event tags derived from visible change + plan; never model input
        tags = {"step": new_t, "movement": True}
        cur_vis = {o.track_id for o, x in zip(objects, tr["objects"]) if x["visible_pixels"] > 0}
        if any(abs(o.angle - (prev_pos[i][3] if i < len(prev_pos) else o.angle)) > 1e-6 for i, o in enumerate(objects)):
            tags["rotation"] = True
        if any(i < len(prev_pos) and abs(o.radius - prev_pos[i][2]) > 1e-6 for i, o in enumerate(objects)):
            tags["resize"] = True
        if plan == "partial_occlusion" and new_t in (2, 3, 4):
            tags["partial_occlusion"] = True
        if plan == "full_occlusion" and new_t in (2, 3, 4):
            tags["full_occlusion"] = True
        if plan == "leave_return" and new_t in (2, 3):
            tags["offscreen"] = True
        if plan == "leave_return" and new_t == 4:
            tags["reappear"] = True
        if plan == "full_occlusion" and new_t == 5:
            tags["reappear"] = True
        if plan == "ambiguous_swap" and new_t == 6:
            tags["reappear"] = True
        if plan == "background_change" and new_t == 4:
            tags["background_change"] = True
        if plan == "crossing":
            tags["crossing"] = True
        if plan == "ambiguous_swap" and new_t >= 2:
            tags["ambiguous"] = True
        if plan == "ambiguous_swap" and new_t == 3:
            tags["ambiguous_swap_occurred"] = True
        if any((i != j) and bool(tr["objects"][i]["visible_mask"].any()) and bool(tr["objects"][j]["visible_mask"].any()) and tr["objects"][i]["visible_pixels"] + tr["objects"][j]["visible_pixels"] > 0 for i in range(len(objects)) for j in range(len(objects))):
            pass
        if any(prev_pos[i][0] < 0 or prev_pos[i][1] < 0 for i in range(len(prev_pos))):
            pass
        tags["visible_ids"] = sorted(int(x) for x in cur_vis)
        events_all.append(tags)
        truths.append(tr); frames.append(img)
        prev_pos = [(o.x, o.y, o.radius, o.angle) for o in objects]
        prev_visible_ids = cur_vis
    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    obs_meta = {
        "episode_id": eid, "seed": int(seed), "split": split, "index": int(index), "n_steps": N_STEPS,
        "n_objects_true": n,
    }
    refs = [f"{eid}#frame-{t:03d}" for t in range(N_STEPS + 1)]
    timestamps = [int(seed) * 100 + t for t in range(N_STEPS + 1)]
    sensors = [{"camera": {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "fixed": True}, "time_step": t} for t in range(N_STEPS + 1)]
    learner = {
        "episode_id": eid, "seed": int(seed), "split": split, "index": int(index), "n_steps": N_STEPS,
        "frames": frames_arr, "actions": actions, "sensors": sensors,
        "observation_references": refs, "observation_timestamps": timestamps,
    }
    oracle = {
        "episode_id": eid, "seed": int(seed), "split": split, "index": int(index), "plan": plan,
        "n_objects_true": n, "objects_initial": initial_objects_record,
        "truth": truths, "events": events_all, "ambiguous_episode": bool(plan == "ambiguous_swap"),
        "frames_count": N_STEPS + 1, "instruction": "Oracle only for evaluator; never model input",
    }
    return {"learner": learner, "oracle": oracle, "frames": frames_arr, "actions": actions, "sensors": sensors,
            "observation_references": refs, "observation_timestamps": timestamps, "episode_id": eid}


LEARNER_FORBIDDEN_KEYS = {
    "oracle", "truth", "track_id", "object_id", "plan", "ambiguous", "candidate_ids", "visible_mask",
    "bbox", "shape", "color", "radius", "n_objects_true", "events",
}


def learner_view(ep: dict) -> dict:
    """Only learner-visible fields; never copies oracle."""
    lv = ep["learner"]
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else (dict(v) if isinstance(v, dict) else v))
        for k, v in lv.items() if k not in LEARNER_FORBIDDEN_KEYS
    }


def _all_keys(obj):
    if isinstance(obj, dict):
        out = set(obj.keys())
        for v in obj.values(): out |= _all_keys(v)
        return out
    if isinstance(obj, (list, tuple)):
        out = set()
        for v in obj: out |= _all_keys(v)
        return out
    return set()


def budget_summary(episodes: list[dict]) -> dict:
    n = len(episodes); acts = sum(len(ep["actions"]) for ep in episodes); frames = sum(len(ep["frames"]) for ep in episodes)
    return {"episodes": n, "actions": acts, "observations": frames,
            "actions_per_episode": sorted(set(len(ep["actions"]) for ep in episodes)),
            "observations_per_episode": sorted(set(len(ep["frames"]) for ep in episodes)),
            "objects_total": int(sum(ep["oracle"]["n_objects_true"] for ep in episodes))}


def replay_exact(ep: dict) -> bool:
    rep = generate_episode(ep["oracle"]["seed"], ep["oracle"]["split"], ep["oracle"]["index"], episode_id=ep["episode_id"])
    return bool(np.array_equal(rep["frames"], ep["frames"]) and rep["actions"] == ep["actions"]
                and rep["observation_references"] == ep["observation_references"])
