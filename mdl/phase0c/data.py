"""Phase 0C datasets.

Three layers, all built on the frozen Phase 0A/0B world:

* ``generate_base_v2``: the very same seed-20261220 scenes as the v0.1 base
  run, with one added visible sensor: ``holding`` (gripper proprioception).
  Frames are expected to be byte-identical to the v0.1 run.
* ``generate_interventions``: minimal-pair branches from identical initial
  states.  Branches differ only in the first action; the remaining action
  sequence is shared.  Pairing is visible metadata, state differences are
  oracle-only.
* ``generate_g2_suite``: held-out transfer probes (new backgrounds, pixel
  noise, unseen sizes, rotated shapes, occlusion, novel shapes/colours).
  These are evaluation-only; they never enter training.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from ..generate import (
    GenConfig,
    _build_world,
    _episode_truth,
    _make_script,
    _meaning_truth,
    _one_hot,
    _place_effector_for_contact,
    _read_jsonl,
    _relation_truth,
    _write_jsonl,
    generate_dataset,
)
from ..world import (
    ACTION_NAMES,
    BG_RGB,
    CANVAS,
    COLOR_RGB,
    COLORS,
    EXTENT_FACTOR,
    GAP,
    GRASP,
    GROW,
    HELDOUT_COMBOS,
    LEFT,
    N_ACTIONS,
    NOOP,
    RIGHT,
    SHAPES,
    SIZE_RADII,
    SHRINK,
    TRAIN_COMBOS,
    UP,
    DOWN,
    World,
    WorldObject,
    center_bounds,
)
from . import PHASE0C_FORMAT

# ---------------------------------------------------------------------------
# New appearance factors used only by G2 transfer suites.
# ---------------------------------------------------------------------------
NOVEL_BG_RGB = {
    "teal": (22, 86, 92),
    "sand": (196, 176, 132),
    "plum": (92, 34, 82),
}
NOVEL_COLOR_RGB = {
    "purple": (150, 62, 180),
    "cyan": (50, 180, 196),
    "orange": (238, 132, 40),
    "magenta": (212, 70, 140),
}
NOVEL_SHAPES = ("cross", "hexagon")
G2_SUITES = (
    "g2_bg",
    "g2_noise",
    "g2_size",
    "g2_rotation",
    "g2_occlusion",
    "g2_novel_shape",
    "g2_novel_color",
)
ROTATION_ANGLES = (
    15, 30, 45, 60, 75, 105, 120, 135, 150, 165, 195, 210, 225, 240, 255, 285, 300, 315, 330, 345,
)
NOISE_SIGMA = 8.0
OCCLUDER_RGB = (152, 126, 94)


def _jitter(rgb, amount, rng):
    return tuple(max(0, min(255, c + rng.randint(-amount, amount))) for c in rgb)


def _extend_truth(row: dict, world: World, suite: str) -> dict:
    row["suite"] = suite
    for od, o in zip(row["objects"], world.objects):
        od["angle"] = round(float(o.angle), 2)
    if world.occluders:
        row["occluders"] = [
            {"bbox": [int(x0), int(y0), int(x1), int(y1)], "rgb": list(rgb)}
            for x0, y0, x1, y1, rgb in world.occluders
        ]
    return row


def simulate_episode(
    world: World,
    ep_id: str,
    split: str,
    actions: list[int],
    suite: str,
    unseen: set,
    include_holding: bool = True,
) -> dict:
    """Roll a world through a given action list and record visible + truth rows."""
    w = world.clone()
    frames: list[np.ndarray] = [w.render()]
    obj_truth = [_extend_truth(_episode_truth(w, ep_id, split, 0, unseen), w, suite)]
    rel_truth = [_relation_truth(w, ep_id, split, 0)]
    rel_truth[0]["suite"] = suite
    meaning: list[dict] = []
    transitions: list[dict] = []
    for t, a in enumerate(actions):
        before = w
        after = w.clone()
        events = after.step(a)
        frames.append(after.render())
        meaning.append(_meaning_truth(before, after, events, ep_id, split, t))
        meaning[-1]["suite"] = suite
        obj_truth.append(_extend_truth(_episode_truth(after, ep_id, split, t + 1, unseen), after, suite))
        rel_truth.append(_relation_truth(after, ep_id, split, t + 1))
        rel_truth[-1]["suite"] = suite
        sensors = {"effector": before.effector_sensor()}
        next_sensors = {"effector": after.effector_sensor()}
        if include_holding:
            sensors["holding"] = int(before.attached is not None)
            next_sensors["holding"] = int(after.attached is not None)
        transitions.append(
            {
                "episode_id": ep_id,
                "step": t,
                "observation": f"frames/{ep_id}/{t:03d}.png",
                "action": _one_hot(a),
                "next_observation": f"frames/{ep_id}/{t + 1:03d}.png",
                "sensors": sensors,
                "next_sensors": next_sensors,
            }
        )
        w = after
    return {
        "episode_id": ep_id,
        "split": split,
        "suite": suite,
        "frames": frames,
        "transitions": transitions,
        "object_truth": obj_truth,
        "relation_truth": rel_truth,
        "meaning_truth": meaning,
    }


def _save_frames(frames: list[np.ndarray], fdir: Path) -> None:
    fdir.mkdir(parents=True, exist_ok=True)
    for t, frame in enumerate(frames):
        Image.fromarray(frame, mode="RGB").save(fdir / f"{t:03d}.png", format="PNG", optimize=False)


def _phase0c_spec(episode_counts: dict, suite: str | None = None) -> dict:
    spec = {
        "format": PHASE0C_FORMAT,
        "canvas": [CANVAS, CANVAS, 3],
        "pixel_encoding": "RGB uint8 PNG",
        "action_space": N_ACTIONS,
        "action_encoding": "one_hot",
        "observation": {
            "frame": "path relative to the split directory",
            "sensors": {
                "effector": "normalised x,y in [0,1]",
                "holding": "0/1 gripper state proprioception (not an object label)",
            },
        },
        "episode_counts": episode_counts,
    }
    if suite is not None:
        spec["suite"] = suite
    return spec


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Base v2: same scenes as v0.1 + visible holding sensor
# ---------------------------------------------------------------------------
def generate_base_v2(
    out_dir: str | Path,
    cfg: Optional[GenConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    cfg = cfg or GenConfig(seed=20261220, n_train=500, n_val=100, n_test=120)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory not empty: {out}")
    summary = generate_dataset(out, cfg, progress=progress, include_holding=True)
    return summary


# ---------------------------------------------------------------------------
# Paired intervention groups (G3 training + test)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InterventionConfig:
    seed: int = 201001
    n_train: int = 300
    n_val: int = 60
    n_test: int = 100
    steps: int = 5
    branch_prefixes: tuple = ("itr", "iva", "ite")


_CONTACT_PAIRS = (
    (GRASP, NOOP),
    (NOOP, GRASP),
    (GRASP, LEFT),
    (GRASP, RIGHT),
    (GRASP, UP),
    (GRASP, DOWN),
    (GRASP, GROW),
    (GRASP, SHRINK),
)
_HOLDING_PAIRS = (
    (GROW, SHRINK),
    (SHRINK, GROW),
    (GROW, NOOP),
    (NOOP, GROW),
    (SHRINK, NOOP),
    (NOOP, SHRINK),
    (LEFT, RIGHT),
    (RIGHT, LEFT),
    (UP, DOWN),
    (DOWN, UP),
    (GRASP, NOOP),
    (NOOP, GRASP),
    (LEFT, NOOP),
    (NOOP, LEFT),
    (RIGHT, NOOP),
    (NOOP, RIGHT),
    (UP, NOOP),
    (NOOP, UP),
    (DOWN, NOOP),
    (NOOP, DOWN),
)
_CONT_POOL = (NOOP, LEFT, RIGHT, UP, DOWN, GROW, SHRINK)
_CONT_WEIGHTS = (0.20, 0.16, 0.16, 0.13, 0.13, 0.11, 0.11)


def _run_valid(world: World, actions: list[int]):
    """Simulate and return frames only if every step stays inside the legal state set."""
    w = world.clone()
    frames = [w.render()]
    for a in actions:
        w.step(a)
        if not w.is_valid_state():
            return None
        frames.append(w.render())
    return frames


def make_intervention_group(
    split: str, index: int, rng: random.Random, cfg: InterventionConfig
) -> dict:
    """Find two minimal-pair branches from the same initial state."""
    gen_cfg = GenConfig(seed=cfg.seed)
    for _attempt in range(400):
        # Use only training-combination appearances for interventions, so G3
        # isolates action/state dynamics from the G1 held-out-combo test.
        world, _ = _build_world("val", rng, gen_cfg)
        target = rng.choice(world.objects)
        _place_effector_for_contact(world, target, rng)
        family = rng.choice(("contact", "holding"))
        if family == "holding":
            ev = world.step(GRASP)
            if world.attached != target.track_id:
                world.attached = target.track_id
        pairs = _CONTACT_PAIRS if family == "contact" else _HOLDING_PAIRS
        a1, a2 = rng.choice(pairs)
        cont = rng.choices(_CONT_POOL, weights=_CONT_WEIGHTS, k=cfg.steps - 1)
        actions = [[a1] + list(cont), [a2] + list(cont)]
        f0 = _run_valid(world, actions[0])
        f1 = _run_valid(world, actions[1])
        if f0 is None or f1 is None:
            continue
        if not any((f0[t] != f1[t]).any() for t in range(1, cfg.steps + 1)):
            continue
        prefix = {"train": "itr", "val": "iva", "test": "ite"}[split]
        group_id = f"ig-{split}-{index:04d}"
        ep_ids = [f"{prefix}-g{index:04d}-b0", f"{prefix}-g{index:04d}-b1"]
        episodes = []
        for b, ep_id in enumerate(ep_ids):
            episodes.append(
                simulate_episode(
                    world, ep_id, split, actions[b], "intervention", set(HELDOUT_COMBOS)
                )
            )
        # Oracle-only record of the true branch divergence at every step.
        diff_steps = []
        for t in range(cfg.steps + 1):
            pix = int((episodes[0]["frames"][t] != episodes[1]["frames"][t]).any(axis=2).sum())
            o0 = episodes[0]["object_truth"][t]["objects"]
            o1 = episodes[1]["object_truth"][t]["objects"]
            obj_diff = []
            for x, y in zip(o0, o1):
                dx = round(y["position"][0] - x["position"][0], 6)
                dy = round(y["position"][1] - x["position"][1], 6)
                dr = y["radius"] - x["radius"]
                if abs(dx) + abs(dy) > 1e-9 or dr != 0:
                    obj_diff.append(
                        {"track_id": x["track_id"], "position_delta": [dx, dy], "radius_delta": dr}
                    )
            diff_steps.append(
                {
                    "step": t,
                    "pixel_diff_count": pix,
                    "object_state_differences": obj_diff,
                    "attached": [
                        episodes[0]["object_truth"][t]["attached"],
                        episodes[1]["object_truth"][t]["attached"],
                    ],
                }
            )
        group_truth = {
            "group_id": group_id,
            "split": split,
            "family": family,
            "target_track": target.track_id,
            "initial_attached": world.attached,
            "branch_episode_ids": ep_ids,
            "branch_actions": actions,
            "pivot_step": 0,
            "differs_only_at_pivot": actions[0][1:] == actions[1][1:] and actions[0][0] != actions[1][0],
            "step_differences": diff_steps,
        }
        return {
            "group_id": group_id,
            "split": split,
            "episodes": episodes,
            "truth": group_truth,
            "first_actions": [a1, a2],
        }
    raise RuntimeError(f"could not build intervention group {split}/{index}")


def generate_interventions(
    out_dir: str | Path,
    cfg: Optional[InterventionConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    cfg = cfg or InterventionConfig()
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory not empty: {out}")
    visible = out / "visible"
    oracle = out / "oracle"
    visible.mkdir(parents=True)
    oracle.mkdir(parents=True)
    t0 = time.time()
    counts = {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test}
    summary = {"format": PHASE0C_FORMAT, "kind": "interventions", "config": asdict(cfg), "splits": {}}
    all_groups: list[dict] = []
    for split in ("train", "val", "test"):
        rng = random.Random(f"{cfg.seed}:phase0c:intervention:{split}")
        split_dir = visible / split
        (split_dir / "frames").mkdir(parents=True)
        trans: list[dict] = []
        obj: list[dict] = []
        rel: list[dict] = []
        meaning: list[dict] = []
        groups_idx: list[dict] = []
        group_truth: list[dict] = []
        action_counts = [0] * N_ACTIONS
        families = {"contact": 0, "holding": 0}
        for gi in range(counts[split]):
            g = make_intervention_group(split, gi, rng, cfg)
            families[g["truth"]["family"]] += 1
            groups_idx.append(
                {
                    "group_id": g["group_id"],
                    "split": split,
                    "episode_ids": g["truth"]["branch_episode_ids"],
                    "pivot_step": 0,
                }
            )
            group_truth.append(g["truth"])
            for ep in g["episodes"]:
                _save_frames(ep["frames"], split_dir / "frames" / ep["episode_id"])
                trans.extend(ep["transitions"])
                obj.extend(ep["object_truth"])
                rel.extend(ep["relation_truth"])
                meaning.extend(ep["meaning_truth"])
                for row in ep["transitions"]:
                    action_counts[row["action"].index(1)] += 1
            if progress and ((gi + 1) % 50 == 0 or gi + 1 == counts[split]):
                progress(f"[interventions] {split}: {gi + 1}/{counts[split]} groups")
        _write_jsonl(split_dir / "transitions.jsonl", trans)
        _write_jsonl(oracle / f"object_truth.{split}.jsonl", obj)
        _write_jsonl(oracle / f"relation_truth.{split}.jsonl", rel)
        _write_jsonl(oracle / f"meaning_truth.{split}.jsonl", meaning)
        _write_jsonl(oracle / f"intervention_truth.{split}.jsonl", group_truth)
        _write_jsonl(visible / f"groups.{split}.jsonl", groups_idx)
        all_groups.extend(group_truth)
        summary["splits"][split] = {
            "groups": counts[split],
            "episodes": 2 * counts[split],
            "transitions": len(trans),
            "frames": len(trans) + 2 * counts[split],
            "families": families,
            "action_counts": {ACTION_NAMES[i]: action_counts[i] for i in range(N_ACTIONS)},
        }
    for name in ("object_truth", "relation_truth", "meaning_truth"):
        rows = []
        for split in ("train", "val", "test"):
            rows.extend(_read_jsonl(oracle / f"{name}.{split}.jsonl"))
        _write_jsonl(oracle / f"{name}.jsonl", rows)
    _write_jsonl(oracle / "intervention_truth.jsonl", all_groups)
    _write_json(visible / "spec.json", _phase0c_spec(counts, suite="interventions"))
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    _write_json(out / "run_manifest.json", summary)
    return summary


# ---------------------------------------------------------------------------
# G2 transfer suites
# ---------------------------------------------------------------------------
def _build_g2_world(suite: str, rng: random.Random) -> World:
    n_weights = (0.20, 0.45, 0.35)
    n_override = None
    center_lo, center_hi = None, None
    if suite == "g2_bg":
        shapes, colors = SHAPES, COLORS
        color_rgb = COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(NOVEL_BG_RGB), NOVEL_BG_RGB
        angles = (0.0,)
    elif suite == "g2_noise":
        shapes, colors = SHAPES, COLORS
        color_rgb = COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = (0.0,)
    elif suite == "g2_size":
        shapes, colors = SHAPES, COLORS
        color_rgb = COLOR_RGB
        radii = (3, 12, 13)
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = (0.0,)
        n_weights = (0.45, 0.55, 0.0)
    elif suite == "g2_rotation":
        # Square-family shapes are ambiguous under arbitrary rotation (a square
        # rotated 45 degrees is the canonical "diamond"), so this suite uses
        # rotation-invariant circle and triangle.
        shapes, colors = ("circle", "triangle"), COLORS
        color_rgb = COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = ROTATION_ANGLES
        n_override = 1
        center_lo, center_hi = 32.0, 48.0
    elif suite == "g2_occlusion":
        shapes, colors = SHAPES, COLORS
        color_rgb = COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = (0.0,)
    elif suite == "g2_novel_shape":
        shapes, colors = NOVEL_SHAPES, COLORS
        color_rgb = COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = (0.0,)
    elif suite == "g2_novel_color":
        shapes, colors = SHAPES, tuple(NOVEL_COLOR_RGB)
        color_rgb = NOVEL_COLOR_RGB
        radii = SIZE_RADII
        bg_names, bg_rgb = tuple(BG_RGB), BG_RGB
        angles = (0.0,)
    else:
        raise ValueError(suite)

    n = n_override if n_override is not None else rng.choices([1, 2, 3], weights=n_weights, k=1)[0]
    bg_name = rng.choice(bg_names)
    for _attempt in range(600):
        objs: list[WorldObject] = []
        placed_ok = True
        for i in range(n):
            shape = rng.choice(shapes)
            color = rng.choice(colors)
            radius = rng.choice(radii)
            angle = rng.choice(angles)
            rgb = _jitter(color_rgb[color], 8, rng)
            obj = WorldObject(
                track_id=i + 1,
                shape=shape,
                color=color,
                radius=radius,
                x=0.0,
                y=0.0,
                rgb=rgb,
                angle=float(angle),
            )
            if center_lo is not None:
                obj.x = rng.uniform(center_lo, center_hi)
                obj.y = rng.uniform(center_lo, center_hi)
                objs.append(obj)
                continue
            lo, hi = center_bounds(radius)
            ok = False
            for _ in range(600):
                x, y = rng.uniform(lo, hi), rng.uniform(lo, hi)
                if all(
                    math.hypot(x - o.x, y - o.y)
                    >= EXTENT_FACTOR * (radius + o.radius) + GAP
                    for o in objs
                ):
                    obj.x, obj.y = x, y
                    objs.append(obj)
                    ok = True
                    break
            if not ok:
                placed_ok = False
                break
        if not placed_ok:
            continue
        bg_rgb_val = _jitter(bg_rgb[bg_name], 4, rng)
        world = World(
            objects=objs,
            fx=CANVAS / 2,
            fy=CANVAS / 2,
            attached=None,
            bg_name=bg_name,
            bg_rgb=bg_rgb_val,
        )
        break
    else:
        raise RuntimeError(f"could not place G2 objects for {suite}")

    if suite == "g2_occlusion":
        target = rng.choice(world.objects)
        r = target.radius
        oc_rgb = _jitter(OCCLUDER_RGB, 5, rng)
        if rng.random() < 0.5:
            # vertical bar through (near) the object centre
            wbar = max(2, int(round(0.55 * r)))
            x0 = int(max(3, min(CANVAS - 4 - wbar, round(target.x - wbar / 2 + rng.uniform(-0.15, 0.15) * r))))
            y0 = int(max(3, math.floor(target.y - 1.25 * r)))
            y1 = int(min(CANVAS - 3, math.ceil(target.y + 1.25 * r)))
            rect = (x0, y0, x0 + wbar, y1, oc_rgb)
        else:
            hbar = max(2, int(round(0.55 * r)))
            y0 = int(max(3, min(CANVAS - 4 - hbar, round(target.y - hbar / 2 + rng.uniform(-0.15, 0.15) * r))))
            x0 = int(max(3, math.floor(target.x - 1.25 * r)))
            x1 = int(min(CANVAS - 3, math.ceil(target.x + 1.25 * r)))
            rect = (x0, y0, x1, y0 + hbar, oc_rgb)
        world.occluders.append(rect)
    return world


def _add_noise(frames: list[np.ndarray], seed: int, sigma: float = NOISE_SIGMA) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for f in frames:
        noise = rng.normal(0.0, sigma, size=f.shape)
        out.append(np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8))
    return out


def generate_g2_suite(
    out_dir: str | Path,
    suite: str,
    cfg: Optional[GenConfig] = None,
    n_scenes: int = 24,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    if suite not in G2_SUITES:
        raise ValueError(suite)
    cfg = cfg or GenConfig(seed=20261220)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory not empty: {out}")
    rng = random.Random(f"{cfg.seed}:phase0c:g2:{suite}")
    visible = out / "visible"
    oracle = out / "oracle"
    split_dir = visible / "test"
    (split_dir / "frames").mkdir(parents=True)
    oracle.mkdir(parents=True)
    t0 = time.time()
    trans: list[dict] = []
    obj: list[dict] = []
    rel: list[dict] = []
    meaning: list[dict] = []
    unseen = set() if suite in ("g2_novel_shape", "g2_novel_color") else set(HELDOUT_COMBOS)
    for i in range(n_scenes):
        world = _build_g2_world(suite, rng)
        _T, actions = _make_script(world, rng, cfg)
        ep = simulate_episode(world, f"{suite[:6]}-e{i:04d}", "test", actions, suite, unseen)
        if suite == "g2_noise":
            ep["frames"] = _add_noise(ep["frames"], seed=cfg.seed * 1000 + i, sigma=NOISE_SIGMA)
        _save_frames(ep["frames"], split_dir / "frames" / ep["episode_id"])
        trans.extend(ep["transitions"])
        obj.extend(ep["object_truth"])
        rel.extend(ep["relation_truth"])
        meaning.extend(ep["meaning_truth"])
        if progress and ((i + 1) % 12 == 0 or i + 1 == n_scenes):
            progress(f"[g2:{suite}] {i + 1}/{n_scenes} scenes")
    _write_jsonl(split_dir / "transitions.jsonl", trans)
    _write_jsonl(oracle / "object_truth.jsonl", obj)
    _write_jsonl(oracle / "relation_truth.jsonl", rel)
    _write_jsonl(oracle / "meaning_truth.jsonl", meaning)
    _write_json(visible / "spec.json", _phase0c_spec({"test": n_scenes}, suite=suite))
    summary = {
        "format": PHASE0C_FORMAT,
        "kind": "g2_suite",
        "suite": suite,
        "seed": cfg.seed,
        "n_scenes": n_scenes,
        "transitions": len(trans),
        "frames": sum(1 for _ in (split_dir / "frames").rglob("*.png")),
        "objects": sum(len(r["objects"]) for r in obj),
        "elapsed_sec": round(time.time() - t0, 2),
        "note": "Evaluation-only transfer suite; never used for training or model selection.",
    }
    _write_json(out / "run_manifest.json", summary)
    return summary


def object_class_counts(rows: list[dict], key: str) -> dict:
    counts: dict = {}
    for r in rows:
        for o in r["objects"]:
            counts[o[key]] = counts.get(o[key], 0) + 1
    return counts
