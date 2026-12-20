"""Q1-R2.1 unified continuous episode experience stream (300/100/120 episodes).

Budget (fixed before training): each episode has 8 actions and 9 observations
(1 initial + 8 follow-up).  Learner-visible fields never include shape/color/
track_id/position truth; those live only under ``oracle``.  No frame PNGs are
written: all observations are rendered on demand in memory.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np

from ..world import (
    ALL_COMBOS,
    BG_RGB,
    CANVAS,
    COLOR_RGB,
    TRAIN_COMBOS,
    World,
    WorldObject,
    center_bounds,
    clamp,
)
from .env import Q1Env, Q1_ACTION_NAMES, N_Q1_ACTIONS, ROLL_PX, visible_event

Q1_SEED_RANGES = {"train": (20000, 20300), "val": (21000, 21100), "test": (22000, 22120)}
Q1_TRAIN_SEEDS = tuple(range(*Q1_SEED_RANGES["train"]))
Q1_VAL_SEEDS = tuple(range(*Q1_SEED_RANGES["val"]))
Q1_TEST_SEEDS = tuple(range(*Q1_SEED_RANGES["test"]))
N_STEPS = 8
START_ATTACHED_PROB = 0.35
NEW_BG = {"teal": (22, 86, 92), "sand": (196, 176, 132), "plum": (92, 34, 82)}
UNSEEN_BG = {"rust": (140, 90, 60), "navy": (30, 50, 110)}
Q1_TRAIN_EPISODES = 300
Q1_VAL_EPISODES = 100
Q1_TEST_EPISODES = 120


def _bg_pairs(names):
    return [(n, tuple(BG_RGB[n])) for n in names]


def _bg_pool(split: str, seed: int):
    if split == "train" and seed - Q1_SEED_RANGES["train"][0] < 240:
        return _bg_pairs(("dark", "slate", "light"))
    return _bg_pairs(("dark", "slate", "light")) + [(k, v) for k, v in NEW_BG.items()]


def q1_action(holding: bool, rng: random.Random) -> int:
    """Hold-aware exploration policy. Uses only the visible holding sensor + RNG."""
    if holding:
        table = [
            ("left", 0.035), ("right", 0.035), ("up", 0.035), ("down", 0.035),
            ("grow", 0.13), ("shrink", 0.13), ("rotate", 0.20), ("roll", 0.24),
            ("push", 0.05), ("grasp", 0.08), ("noop", 0.03),
        ]
    else:
        table = [
            ("left", 0.0425), ("right", 0.0425), ("up", 0.0425), ("down", 0.0425),
            ("grasp", 0.35), ("roll", 0.30), ("push", 0.08), ("rotate", 0.04),
            ("grow", 0.02), ("shrink", 0.02), ("noop", 0.02),
        ]
    names = [a for a, _ in table]
    weights = [w for _, w in table]
    name = rng.choices(names, weights=weights, k=1)[0]
    return Q1_ACTION_NAMES.index(name)


def q1_episode(seed: int, split: str, n_steps: int = N_STEPS) -> dict:
    rng = random.Random(int(seed))
    combos = TRAIN_COMBOS if split == "train" else ALL_COMBOS
    shape, color = combos[rng.randrange(len(combos))]
    radius = int(rng.choice((5, 7, 9)))
    angle = float(rng.choice((0.0, 30.0, 60.0, 90.0)))
    lo, hi = center_bounds(radius)
    x = float(rng.uniform(lo, hi))
    y = float(rng.uniform(lo, hi))
    attached = bool(rng.random() < START_ATTACHED_PROB)
    theta = rng.uniform(0.0, 2.0 * 3.141592653589793)
    dist = rng.uniform(max(1.0, 0.6 * radius), radius + 2.0)
    fx = float(clamp(x + dist * np.cos(theta), 0.0, CANVAS - 1.0))
    fy = float(clamp(y + dist * np.sin(theta), 0.0, CANVAS - 1.0))
    bg_pool = _bg_pool(split, int(seed))
    bg_name, bg_rgb = rng.choice(bg_pool)
    lighting_on = bool(rng.random() < 0.25)
    lighting = float(rng.uniform(0.70, 1.25)) if lighting_on else 1.0
    light_bias = float(rng.uniform(-12.0, 12.0)) if lighting_on else 0.0
    occ_on = bool(rng.random() < 0.25)
    occ_start = int(rng.randint(1, max(1, n_steps - 2))) if occ_on else None
    occ_dur = int(rng.choice((2, 3))) if occ_on else 0
    occ_side = 1 if rng.random() < 0.5 else -1

    obj = WorldObject(
        track_id=1, shape=shape, color=color, radius=radius, x=x, y=y,
        rgb=tuple(int(c) for c in COLOR_RGB[color]), angle=angle,
    )
    world = World(
        objects=[obj], fx=fx, fy=fy, attached=1 if attached else None,
        bg_name=str(bg_name), bg_rgb=tuple(int(c) for c in bg_rgb),
    )
    env = Q1Env(world, episode_id=f"{split}-{seed}", step_index=0, lighting=lighting, light_bias=light_bias)
    frames = [env.render().copy()]
    sensors = [env.sensors().copy()]
    actions = []
    visible_events = []
    full_events = []
    backgrounds = [env.background()["name"]]
    background_rgb = [list(env.background()["rgb"])]
    external_changes = []
    oracle_truth = [env.truth()]
    occ_rect = None
    occ_active = False

    for t in range(n_steps):
        before = env.sensors().copy()
        holding = bool(before[2] > 0.5)
        action = q1_action(holding, rng)
        # external view/occlusion events BEFORE the action (except at t=0)
        if t >= 1 and len(bg_pool) > 1 and rng.random() < 0.22:
            cur = env.background()
            choices = [p for p in bg_pool if p[0] != cur["name"]]
            if choices:
                nb = rng.choice(choices)
                env.set_background(nb)
                external_changes.append({"type": "background", "before_step": t, "from": cur["name"], "to": nb[0]})
        if occ_on and t == occ_start and not occ_active:
            o = env.world.objects[0]
            w = max(1.5, 0.36 * o.radius)
            x0 = o.x + occ_side * 0.18 * o.radius
            x1 = o.x + occ_side * (0.18 * o.radius + 2.0 * w)
            xa, xb = sorted((x0, x1))
            ya, yb = o.y - 1.35 * o.radius, o.y + 1.35 * o.radius
            occ_rect = (
                int(max(0, min(79, round(xa)))), int(max(0, min(79, round(ya)))),
                int(max(0, min(80, round(xb)))), int(max(0, min(80, round(yb)))),
                (152, 126, 94),
            )
            env.add_occluder(*occ_rect)
            occ_active = True
            external_changes.append({"type": "occluder_on", "before_step": t, "rect": list(occ_rect[:4])})
        elif occ_active and occ_start is not None and t >= occ_start + occ_dur:
            env.clear_occluders()
            occ_active = False
            external_changes.append({"type": "occluder_off", "before_step": t})
        res = env.step(action)
        actions.append(int(action))
        visible_events.append(visible_event(res["events"]))
        full_events.append(res["events"])
        frames.append(np.asarray(res["frame"], dtype=np.uint8).copy())
        sensors.append(np.asarray(res["sensors"], dtype=np.float32).copy())
        backgrounds.append(env.background()["name"])
        background_rgb.append(list(env.background()["rgb"]))
        oracle_truth.append(env.truth())

    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    sensors_arr = np.stack(sensors, axis=0).astype(np.float32)
    return {
        "episode_id": env.episode_id,
        "seed": int(seed),
        "split": split,
        "n_steps": n_steps,
        "initial_frame": frames_arr[0],
        "frames": frames_arr,
        "actions": actions,
        "sensors": sensors_arr,
        "events": visible_events,
        "backgrounds": backgrounds,
        "background_rgb": background_rgb,
        "external_changes": external_changes,
        "oracle": {
            "initial_truth": oracle_truth[0],
            "truth": oracle_truth,
            "full_events": full_events,
            "shape": shape,
            "color": color,
            "combo": f"{color}_{shape}",
            "radius": radius,
            "angle": angle,
            "lighting": {"enabled": lighting_on, "factor": lighting, "bias": light_bias},
            "occlusion": {"enabled": occ_on, "start_step": occ_start, "duration": occ_dur, "side": occ_side},
            "roll_px": float(ROLL_PX[shape]),
            "heldout_combo": bool((shape, color) not in set(TRAIN_COMBOS)),
        },
    }


def generate_q1_bank(split: str) -> list[dict]:
    if split == "train":
        seeds = Q1_TRAIN_SEEDS
    elif split == "val":
        seeds = Q1_VAL_SEEDS
    elif split == "test":
        seeds = Q1_TEST_SEEDS
    else:
        raise ValueError(split)
    return [q1_episode(s, split) for s in seeds]


def learner_view(ep: dict) -> dict:
    """Only learner-visible keys; drops oracle completely."""
    keys = ("episode_id", "seed", "split", "n_steps", "initial_frame", "frames", "actions", "sensors", "events", "backgrounds", "background_rgb", "external_changes")
    return {k: ep[k] for k in keys if k in ep}


def flatten_bank(bank: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Flatten every observation of every episode with oracle metadata (evaluation only)."""
    frames, meta = [], []
    for ep in bank:
        o = ep["oracle"]
        for t in range(len(ep["frames"])):
            frames.append(ep["frames"][t])
            meta.append({
                "episode_id": ep["episode_id"], "step": t, "shape": o["shape"], "color": o["color"],
                "combo": o["combo"], "radius": o["radius"], "angle": o["angle"], "split": ep["split"],
                "heldout_combo": o["heldout_combo"], "roll_px": o["roll_px"],
                "held": bool(ep["sensors"][t][2] > 0.5),
            })
    return np.stack(frames, axis=0).astype(np.uint8), meta


def budget_summary(bank: list[dict]) -> dict:
    n = len(bank)
    actions = sum(len(ep["actions"]) for ep in bank)
    frames = sum(len(ep["frames"]) for ep in bank)
    return {
        "episodes": n,
        "actions_executed": actions,
        "initial_observations": n,
        "followup_observations": frames - n,
        "total_observations": frames,
        "actions_per_episode": sorted(set(len(ep["actions"]) for ep in bank)),
    }


def summarize_q1_bank(bank: list[dict]) -> dict:
    action_counts = Counter()
    outcome_counts = Counter()
    roll_px = Counter()
    shapes = Counter()
    colors = Counter()
    combos = Counter()
    radii = Counter()
    angles = Counter()
    bg_counts = Counter()
    heldout_frames = 0
    occ_episodes = 0
    light_episodes = 0
    bg_changes = 0
    initial_attached = 0
    total_actions = 0
    for ep in bank:
        o = ep["oracle"]
        shapes[o["shape"]] += 1
        colors[o["color"]] += 1
        combos[o["combo"]] += 1
        radii[o["radius"]] += 1
        angles[o["angle"]] += 1
        heldout_frames += sum(1 for m in o["truth"] if False)  # truth doesn't carry combo flag; add below frames
        occ_episodes += int(o["occlusion"]["enabled"])
        light_episodes += int(o["lighting"]["enabled"])
        bg_changes += sum(1 for e in ep["external_changes"] if e["type"] == "background")
        initial_attached += int(o["initial_truth"]["attached"] is not None)
        for t, a in enumerate(ep["actions"]):
            action_counts[Q1_ACTION_NAMES[a]] += 1
            total_actions += 1
            visible = ep["events"][t]
            outcome_counts[visible.get("outcome", "missing")] += 1
            if visible.get("action_name") == "roll" and visible.get("roll", {}).get("result") == "rolled":
                roll_px[str(abs(round(float(visible["roll"].get("dx", 0.0)), 3)))] += 1
        for name in ep["backgrounds"]:
            bg_counts[name] += 1
        heldout_frames += len(ep["frames"]) if o["heldout_combo"] else 0
    return {
        "budget": budget_summary(bank),
        "action_counts": dict(action_counts),
        "outcome_counts": dict(outcome_counts),
        "roll_success_px_counts": dict(roll_px),
        "oracle_coverage": {
            "shape_counts": dict(shapes), "color_counts": dict(colors),
            "combo_counts": dict(combos), "n_combos": len(combos),
            "radii": dict(radii), "angles": dict(angles),
        },
        "backgrounds_observed": dict(bg_counts),
        "external_events": {"background_changes": bg_changes, "occluded_episodes": occ_episodes, "lighting_episodes": light_episodes},
        "initial_attached_count": initial_attached,
        "heldout_combo_frame_count": heldout_frames,
        "n_actions": total_actions,
    }
