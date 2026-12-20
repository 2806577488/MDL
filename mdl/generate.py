"""Deterministic MDL experience generator.

Writes two trees under a run directory:

    <run>/visible/{train,val,test}/frames/<episode>/<step>.png
    <run>/visible/{train,val,test}/transitions.jsonl
    <run>/visible/spec.json
    <run>/oracle/{object_truth,relation_truth,meaning_truth,concept_truth}.jsonl
    <run>/oracle/legend.json
    <run>/run_manifest.json

The learner process is only ever handed ``<run>/visible``.  The oracle tree is
read only by ``mdl.evaluation`` and by this generator.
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

from . import FORMAT_VERSION
from .world import (
    ACTION_NAMES,
    BG_RGB,
    CANVAS,
    COLOR_RGB,
    COLORS,
    EFFECTOR_REACH,
    EXTENT_FACTOR,
    GAP,
    GRASP,
    GROW,
    HELDOUT_COMBOS,
    MAX_RADIUS,
    MIN_RADIUS,
    N_ACTIONS,
    NOOP,
    SHAPES,
    SIZE_RADII,
    SHRINK,
    TRAIN_COMBOS,
    World,
    WorldObject,
    center_bounds,
)

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class GenConfig:
    seed: int = 20261220
    n_train: int = 500
    n_val: int = 100
    n_test: int = 120
    steps_min: int = 12
    steps_max: int = 18
    passive_prob: float = 0.15
    color_jitter: int = 8
    bg_jitter: int = 4
    place_retries: int = 600


def _jitter(rgb: tuple[int, int, int], amount: int, rng: random.Random) -> tuple[int, int, int]:
    return tuple(max(0, min(255, c + rng.randint(-amount, amount))) for c in rgb)  # type: ignore[return-value]


def _sample_combos(split: str, n: int, rng: random.Random) -> list[tuple[str, str]]:
    if split == "test":
        combos = [rng.choice(HELDOUT_COMBOS)]
        for _ in range(n - 1):
            if rng.random() < 0.25:
                combos.append(rng.choice(HELDOUT_COMBOS))
            else:
                combos.append(rng.choice(TRAIN_COMBOS))
        return combos
    return [rng.choice(TRAIN_COMBOS) for _ in range(n)]


def _place_objects(objs: list[WorldObject], rng: random.Random) -> bool:
    placed: list[WorldObject] = []
    for obj in objs:
        lo, hi = center_bounds(obj.radius)
        ok = False
        for _ in range(500):
            x = rng.uniform(lo, hi)
            y = rng.uniform(lo, hi)
            if all(
                math.hypot(x - o.x, y - o.y) >= EXTENT_FACTOR * (obj.radius + o.radius) + GAP
                for o in placed
            ):
                obj.x, obj.y = x, y
                placed.append(obj)
                ok = True
                break
        if not ok:
            return False
    return True


def _build_world(
    split: str, rng: random.Random, cfg: GenConfig
) -> tuple[World, list[tuple[str, str]]]:
    n = rng.choices([1, 2, 3], weights=[0.20, 0.45, 0.35], k=1)[0]
    combos = _sample_combos(split, n, rng)
    radii = [rng.choice(SIZE_RADII) for _ in range(n)]
    bg_name = rng.choice(tuple(BG_RGB))
    for attempt in range(cfg.place_retries):
        objs = [
            WorldObject(
                track_id=i + 1,
                shape=combos[i][0],
                color=combos[i][1],
                radius=radii[i],
                x=0.0,
                y=0.0,
                rgb=_jitter(COLOR_RGB[combos[i][1]], cfg.color_jitter, rng),
            )
            for i in range(n)
        ]
        if _place_objects(objs, rng):
            bg_rgb = _jitter(BG_RGB[bg_name], cfg.bg_jitter, rng)
            world = World(
                objects=objs,
                fx=CANVAS / 2,
                fy=CANVAS / 2,
                attached=None,
                bg_name=bg_name,
                bg_rgb=bg_rgb,  # type: ignore[arg-type]
            )
            return world, combos
    # Extremely unlikely: fall back to a smaller, guaranteed-placeable episode.
    return _build_world(split, rng, cfg)


def _place_effector_for_contact(world: World, target: WorldObject, rng: random.Random) -> None:
    reach = target.radius + EFFECTOR_REACH
    for _ in range(200):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(0.35 * reach, reach - 0.05)
        fx = min(max(target.x + dist * math.cos(angle), 0.0), CANVAS - 1.0)
        fy = min(max(target.y + dist * math.sin(angle), 0.0), CANVAS - 1.0)
        if math.hypot(target.x - fx, target.y - fy) <= reach - 0.01:
            world.fx, world.fy = fx, fy
            return
    world.fx, world.fy = target.x, target.y


def _valid_carry_moves(sim: World, rng: random.Random) -> list[int]:
    from .world import DOWN, LEFT, MOVE_DELTAS, RIGHT, UP

    tid = sim.attached
    assert tid is not None
    before = sim.get(tid)
    bx, by = before.x, before.y
    valid = []
    for a in (LEFT, RIGHT, UP, DOWN):
        nxt = sim.clone()
        nxt.step(a)
        o = nxt.get(tid)
        moved = abs(o.x - bx) + abs(o.y - by) > 1e-9
        if moved and nxt.is_valid_state():
            valid.append(a)
    return valid


def _make_script(world: World, rng: random.Random, cfg: GenConfig) -> tuple[int, list[int]]:
    """Scripted behaviour policy (generator-side, hidden from the learner)."""
    from .world import DOWN, LEFT, MOVE_DELTAS, RIGHT, UP

    T = rng.randint(cfg.steps_min, cfg.steps_max)
    passive = rng.random() < cfg.passive_prob
    if passive:
        pool = [NOOP, NOOP, LEFT, RIGHT, UP, DOWN]
        return T, [rng.choice(pool) for _ in range(T)]

    target = rng.choice(world.objects)
    _place_effector_for_contact(world, target, rng)
    sim = world.clone()
    actions: list[int] = []

    for _ in range(rng.randint(1, 2)):
        sim.step(NOOP)
        actions.append(NOOP)

    ev = sim.step(GRASP)
    actions.append(GRASP)
    if ev.get("grasp", {}).get("result") != "attached":
        # Fallback: put the effector exactly on the target and try again.
        sim.fx, sim.fy = target.x, target.y
        sim.attached = target.track_id
    tid = sim.attached
    assert tid is not None

    for _ in range(rng.randint(2, 4)):
        valid = _valid_carry_moves(sim, rng)
        if not valid:
            break
        a = rng.choice(valid)
        sim.step(a)
        actions.append(a)

    if rng.random() < 0.7:
        valid = []
        for a in (GROW, SHRINK):
            nxt = sim.clone()
            nxt.step(a)
            if nxt.get(tid).radius != sim.get(tid).radius:
                valid.append(a)
        if valid:
            a = rng.choice(valid)
            sim.step(a)
            actions.append(a)

    for _ in range(rng.randint(0, 2)):
        valid = _valid_carry_moves(sim, rng)
        if not valid:
            break
        a = rng.choice(valid)
        sim.step(a)
        actions.append(a)

    # Release, when we still have room in the episode budget.
    if len(actions) < T and sim.attached is not None:
        sim.step(GRASP)
        actions.append(GRASP)

    # Pad with object-neutral actions (hand not holding anything anymore).
    pool = [NOOP, NOOP, LEFT, RIGHT, UP, DOWN]
    while len(actions) < T:
        a = rng.choice(pool)
        sim.step(a)
        actions.append(a)
    actions = actions[:T]
    assert len(actions) == T
    return T, actions


def _episode_truth(world: World, ep_id: str, split: str, step: int, unseen: set) -> dict:
    return {
        "episode_id": ep_id,
        "split": split,
        "step": step,
        "background": {"name": world.bg_name, "rgb": list(world.bg_rgb)},
        "effector": world.effector_sensor(),
        "attached": world.attached,
        "objects": world.object_truth(unseen),
    }


def _relation_truth(world: World, ep_id: str, split: str, step: int) -> dict:
    return {
        "episode_id": ep_id,
        "split": split,
        "step": step,
        "relations": world.relation_truth(),
    }


def _meaning_truth(
    before: World,
    after: World,
    events: dict,
    ep_id: str,
    split: str,
    step: int,
) -> dict:
    bpos = {o.track_id: (o.x, o.y, o.radius) for o in before.objects}
    moved = []
    resized = []
    for o in after.objects:
        bx, by, br = bpos[o.track_id]
        dx, dy = round(o.x - bx, 4), round(o.y - by, 4)
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            moved.append({"track_id": o.track_id, "delta_px": [dx, dy]})
        if o.radius != br:
            resized.append({"track_id": o.track_id, "from_radius": br, "to_radius": o.radius})

    a = events["action_id"]
    if a == NOOP:
        outcome = "noop"
    elif "effector_delta" in events and a not in (NOOP,):
        if moved:
            outcome = "carry_object"
        elif abs(events["effector_delta"][0]) + abs(events["effector_delta"][1]) > 1e-9:
            outcome = "move_effector"
        else:
            outcome = "blocked_at_wall"
    elif a == GRASP:
        r = events.get("grasp", {}).get("result", "missed")
        outcome = {"attached": "attach", "released": "release", "missed": "grasp_missed"}[r]
    else:
        r = events.get("resize")
        if isinstance(r, dict):
            outcome = "grow" if r["to"] > r["from"] else "shrink"
        elif r == "blocked":
            outcome = "resize_blocked"
        else:
            outcome = "resize_no_object_held"

    return {
        "episode_id": ep_id,
        "split": split,
        "step": step,
        "action_id": a,
        "action_name": ACTION_NAMES[a],
        "effector_delta_px": [
            round(after.fx - before.fx, 4),
            round(after.fy - before.fy, 4),
        ],
        "attached_before": before.attached,
        "attached_after": after.attached,
        "grasp": events.get("grasp"),
        "moved": moved,
        "resized": resized,
        "outcome": outcome,
    }


def _one_hot(a: int) -> list[int]:
    return [1 if i == a else 0 for i in range(N_ACTIONS)]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _episode_prefix(split: str) -> str:
    return {"train": "trn", "val": "val", "test": "tst"}[split]


def make_episode(
    split: str,
    index: int,
    rng: random.Random,
    cfg: GenConfig,
    include_holding: bool = False,
) -> dict:
    """Generate one episode in memory (used by the writer and by tests)."""
    world, combos = _build_world(split, rng, cfg)
    unseen = set(HELDOUT_COMBOS)
    T, actions = _make_script(world, rng, cfg)
    ep_id = f"{_episode_prefix(split)}-e{index:04d}"

    frames: list[np.ndarray] = []
    object_truth: list[dict] = []
    relation_truth: list[dict] = []
    meaning_truth: list[dict] = []
    transitions: list[dict] = []

    w = world.clone()
    frames.append(w.render())
    object_truth.append(_episode_truth(w, ep_id, split, 0, unseen))
    relation_truth.append(_relation_truth(w, ep_id, split, 0))
    for t, a in enumerate(actions):
        before = w
        after = w.clone()
        events = after.step(a)
        frames.append(after.render())
        meaning_truth.append(_meaning_truth(before, after, events, ep_id, split, t))
        object_truth.append(_episode_truth(after, ep_id, split, t + 1, unseen))
        relation_truth.append(_relation_truth(after, ep_id, split, t + 1))
        sensors = {"effector": before.effector_sensor()}
        next_sensors = {"effector": after.effector_sensor()}
        if include_holding:
            # Proprioception: does the gripper currently hold an object?
            # (0/1; no object identity, colour or shape information.)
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
        "combos": combos,
        "frames": frames,
        "transitions": transitions,
        "object_truth": object_truth,
        "relation_truth": relation_truth,
        "meaning_truth": meaning_truth,
    }


def _visible_spec(cfg: GenConfig, include_holding: bool = False) -> dict:
    sensors = {"effector": "normalised x,y in [0,1]"}
    if include_holding:
        sensors["holding"] = "0/1 gripper state proprioception (not an object label)"
    return {
        "format": "mdl-phase0c-v0.1" if include_holding else FORMAT_VERSION,
        "canvas": [CANVAS, CANVAS, 3],
        "pixel_encoding": "RGB uint8 PNG",
        "action_space": N_ACTIONS,
        "action_encoding": "one_hot",
        "observation": {
            "frame": "path relative to the split directory",
            "sensors": sensors,
        },
        "episode_counts": {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test},
    }


def _concept_truth(cfg: GenConfig) -> list[dict]:
    rows = []
    for split in SPLITS:
        if split == "train":
            excluded = [list(c) for c in HELDOUT_COMBOS]
        elif split == "test":
            excluded = [list(c) for c in HELDOUT_COMBOS]
        else:
            excluded = [list(c) for c in HELDOUT_COMBOS]
        rows.append(
            {
                "split": split,
                "shapes": list(SHAPES),
                "colors": list(COLORS),
                "size_radii_initial": list(SIZE_RADII),
                "radius_range_after_actions": [MIN_RADIUS, MAX_RADIUS],
                "combinations_in_data": [list(c) for c in (TRAIN_COMBOS if split != "test" else sorted(set(TRAIN_COMBOS) | set(HELDOUT_COMBOS)))],
                "held_out_combinations_not_in_train": excluded,
                "rule": "train/val use only combos outside held_out_combinations_not_in_train; every test episode contains >=1 held-out combo object.",
            }
        )
    return rows


def _legend() -> dict:
    return {
        "shapes": list(SHAPES),
        "colors_rgb": {k: list(v) for k, v in COLOR_RGB.items()},
        "size_radii": list(SIZE_RADII),
        "action_names": list(ACTION_NAMES),
        "backgrounds_rgb": {k: list(v) for k, v in BG_RGB.items()},
        "relations": ["contact_effector", "holding", "adjacent"],
        "notes": "Oracle-only legend. Never pass this file to a learner.",
    }


def generate_dataset(
    out_dir: str | Path,
    cfg: Optional[GenConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
    include_holding: bool = False,
) -> dict:
    """Generate visible data + oracle for all splits. Returns a small summary."""
    cfg = cfg or GenConfig()
    out = Path(out_dir)
    for sub in ("visible", "oracle"):
        if (out / sub).exists():
            raise FileExistsError(f"{out / sub} already exists; pass a fresh output directory")
    visible = out / "visible"
    oracle = out / "oracle"
    (visible).mkdir(parents=True)
    oracle.mkdir(parents=True)
    t0 = time.time()
    summary: dict = {
        "format": FORMAT_VERSION,
        "phase0c_format": "mdl-phase0c-v0.1" if include_holding else None,
        "include_holding": bool(include_holding),
        "config": asdict(cfg),
        "splits": {},
    }
    counts = {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test}
    for split in SPLITS:
        rng = random.Random(f"{cfg.seed}:{split}")
        split_dir = visible / split
        (split_dir / "frames").mkdir(parents=True)
        ep_count = counts[split]
        all_transitions: list[dict] = []
        all_obj: list[dict] = []
        all_rel: list[dict] = []
        all_meaning: list[dict] = []
        n_steps = 0
        for i in range(ep_count):
            ep = make_episode(split, i, rng, cfg, include_holding=include_holding)
            ep_id = ep["episode_id"]
            fdir = split_dir / "frames" / ep_id
            fdir.mkdir(parents=True)
            for t, frame in enumerate(ep["frames"]):
                Image.fromarray(frame, mode="RGB").save(
                    fdir / f"{t:03d}.png", format="PNG", optimize=False
                )
            all_transitions.extend(ep["transitions"])
            all_obj.extend(ep["object_truth"])
            all_rel.extend(ep["relation_truth"])
            all_meaning.extend(ep["meaning_truth"])
            n_steps += len(ep["transitions"])
            if progress and ((i + 1) % 100 == 0 or i + 1 == ep_count):
                progress(f"[generate] {split}: {i + 1}/{ep_count} episodes")
        _write_jsonl(split_dir / "transitions.jsonl", all_transitions)
        _write_jsonl(oracle / f"object_truth.{split}.jsonl", all_obj)
        _write_jsonl(oracle / f"relation_truth.{split}.jsonl", all_rel)
        _write_jsonl(oracle / f"meaning_truth.{split}.jsonl", all_meaning)
        summary["splits"][split] = {
            "episodes": ep_count,
            "transitions": n_steps,
            "frames": n_steps + ep_count,
        }
        if progress:
            progress(
                f"[generate] {split}: {ep_count} episodes, {n_steps} transitions, {n_steps + ep_count} frames"
            )

    # Docs-style oracle file names: concatenated across splits.
    for name in ("object_truth", "relation_truth", "meaning_truth"):
        rows: list[dict] = []
        for split in SPLITS:
            rows.extend(_read_jsonl(oracle / f"{name}.{split}.jsonl"))
        _write_jsonl(oracle / f"{name}.jsonl", rows)
    _write_jsonl(oracle / "concept_truth.jsonl", _concept_truth(cfg))
    (oracle / "legend.json").write_text(
        json.dumps(_legend(), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    (visible / "spec.json").write_text(
        json.dumps(_visible_spec(cfg, include_holding), ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["files_note"] = "oracle/*.jsonl are concatenated across splits; *.split.jsonl are per-split."
    (out / "run_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    return summary


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="MDL deterministic experience generator")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--train", type=int, default=500)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--test", type=int, default=120)
    args = ap.parse_args()
    cfg = GenConfig(seed=args.seed, n_train=args.train, n_val=args.val, n_test=args.test)
    s = generate_dataset(args.out, cfg, progress=print)
    print(json.dumps(s["splits"], indent=2))
