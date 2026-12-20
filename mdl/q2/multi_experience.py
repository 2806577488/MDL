"""Q2 (P2): multi-object interactive experience preparation.

PREPARATION ONLY.  This module prepares data / interfaces for a future
relational learner.  It does **not** train or evaluate a relational learner and
must not be cited as evidence that relational or causal learning succeeded.
Q2 data is deliberately separate from the Q1 single-object train/val/test
interaction budget (see ``docs/q1_r2_1/Q2-EXPERIENCE-PREP.md``).

Everything is built on the unchanged :class:`mdl.world.World` and
:class:`mdl.r1.env.InteractiveEnv`:

* scenes contain 2-3 standard objects (4 shapes x 4 colours, radii 5/7/9,
  angles 0/30) placed without overlap and inside the per-radius legal bounds;
* the agent-visible policy is the R1 hold-aware random exploration policy and
  consumes only the visible ``holding`` sensor plus a seeded RNG;
* object track identity, geometry, shape/colour/radius/angle, spatial
  relations, contact/separation proxy events, occlusion fractions and
  attribution live **only** under ``oracle``; ``learner_view`` drops them;
* paired interventions share one initial state but every branch is a real
  rollout whose initial and follow-up observations and actions are counted.

Reality of the underlying world (do not over-claim):

* effector-object reach contact, grasp/release, carry, push (4 px, nearest
  object within ``radius + 3``), grow/shrink, rotate, background changes and
  rectangular occluders really exist;
* there is **no** gravity, support, stacking, collision response between two
  objects, object-object pushing or force feedback;
* "adjacent" (called the contact proxy here) is the existing geometric rule of
  ``World.relation_truth``: extent gap ``d - 1.3*(r_a+r_b) <= 4`` px.  A
  "separation" / "contact_onset" is only a change of that geometric flag;
* ``World.step`` carry moves do not collision-check against other objects, so
  a carry can create a state violating the minimum-gap placement rule.  This is
  recorded in oracle ``state_valid`` / ``relations[...]["state_valid"]`` and is
  never hidden or edited away.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from ..r1.env import InteractiveEnv, N_R1_ACTIONS, R1_ACTION_NAMES
from ..r1.experience import hold_aware_action
from ..world import (
    ALL_COMBOS,
    BG_RGB,
    CANVAS,
    COLORS,
    COLOR_RGB,
    EFFECTOR_REACH,
    EXTENT_FACTOR,
    GAP,
    GROW,
    SHAPES,
    SIZE_RADII,
    World,
    WorldObject,
    center_bounds,
    clamp,
    shape_mask,
)

# ---------------------------------------------------------------------------
# Constants / schemas
# ---------------------------------------------------------------------------
Q2_SCHEMA = "mdl-q2-multi-experience-v1"
Q2_ORACLE_SCHEMA = "mdl-q2-oracle-v1"
Q2_PAIRED_SCHEMA = "mdl-q2-paired-intervention-v1"

# Learner-facing top-level keys.  Nothing here carries object identity,
# semantic attributes or relation truth.
Q2_LEARNER_KEYS = (
    "schema",
    "episode_id",
    "pair_id",
    "name",
    "seed",
    "n_steps",
    "initial_frame",
    "frames",
    "actions",
    "sensors",
    "events",
    "backgrounds",
    "background_rgb",
    "external_changes",
)

DEFAULT_BACKGROUNDS = ("dark", "slate", "light")
OCCLUDER_RGB = (152, 126, 94)
# The existing geometric "adjacent" rule of World.relation_truth.
ADJACENCY_GAP_PX = 4.0
# Placement rule: pairs in a "spread" scene start at least this extent gap apart.
SPREAD_MIN_GAP_PX = 8.0
# RNG stream suffixes (independent of the scene RNG stream).
_ACTION_STREAM = "q2-actions"
_EVENT_STREAM = "q2-events"

_EPS = 1e-9


def _as_prob(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}") from exc
    if not (math.isfinite(out) and 0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    return out


def _background_pairs(backgrounds: Any) -> list[tuple[str, tuple[int, int, int]]]:
    """Normalize background specs to ``(name, rgb)`` pairs (mirrors R1 rules)."""
    if backgrounds is None:
        backgrounds = DEFAULT_BACKGROUNDS
    if isinstance(backgrounds, str):
        backgrounds = (backgrounds,)
    out: list[tuple[str, tuple[int, int, int]]] = []
    for spec in backgrounds:
        if isinstance(spec, str):
            if spec not in BG_RGB:
                raise ValueError(
                    f"unknown background name {spec!r}; expected one of {tuple(BG_RGB)}"
                )
            out.append((spec, tuple(int(c) for c in BG_RGB[spec])))
            continue
        if isinstance(spec, (bytes, bytearray)):
            raise ValueError(f"invalid background specification: {spec!r}")
        try:
            items = tuple(spec)
        except TypeError as exc:
            raise ValueError(f"invalid background specification: {spec!r}") from exc
        if len(items) == 2 and isinstance(items[0], str) and items[0]:
            try:
                rgb = tuple(int(c) for c in items[1])
            except TypeError as exc:
                raise ValueError(f"invalid background rgb: {spec!r}") from exc
            if len(rgb) != 3 or any(not (0 <= c <= 255) for c in rgb):
                raise ValueError(f"invalid background rgb: {spec!r}")
            out.append((str(items[0]), rgb))  # type: ignore[arg-type]
        elif len(items) == 3:
            try:
                rgb = tuple(int(c) for c in items)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid background rgb: {spec!r}") from exc
            if any(not (0 <= c <= 255) for c in rgb):
                raise ValueError(f"invalid background rgb: {spec!r}")
            out.append((f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", rgb))  # type: ignore[arg-type]
        else:
            raise ValueError(f"invalid background specification: {spec!r}")
    if not out:
        raise ValueError("backgrounds must contain at least one background")
    return out


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------
def _build_scene(
    seed: int,
    n_objects: Optional[int] = None,
    layout: str = "mixed",
    start_attached_prob: float = 0.2,
    backgrounds: Any = None,
    near_effector_prob: float = 0.75,
    angle_choices: Sequence[float] = (0.0, 30.0),
    episode_id: Optional[str] = None,
) -> tuple[InteractiveEnv, dict]:
    """Deterministically build a 2-3 object scene; returns ``(env, scene_meta)``."""
    seed = int(seed)
    rng = random.Random(seed)  # scene stream only
    if n_objects is None:
        n_objects = 2 if rng.random() < 0.5 else 3
    if (
        isinstance(n_objects, bool)
        or not isinstance(n_objects, (int, np.integer))
        or not (2 <= int(n_objects) <= 3)
    ):
        raise ValueError(f"n_objects must be 2 or 3, got {n_objects!r}")
    n_objects = int(n_objects)
    if layout not in ("mixed", "near", "spread"):
        raise ValueError(f"layout must be 'mixed', 'near' or 'spread', got {layout!r}")
    p_attached = _as_prob(start_attached_prob, "start_attached_prob")
    p_near = _as_prob(near_effector_prob, "near_effector_prob")
    angle_opts = tuple(float(a) % 360.0 for a in angle_choices)
    if not angle_opts:
        raise ValueError("angle_choices must not be empty")
    bg_pairs = _background_pairs(backgrounds)

    resolved_layout = layout
    if layout == "mixed":
        resolved_layout = "near" if rng.random() < 0.5 else "spread"

    descriptors: list[dict] = []
    for _ in range(n_objects):
        shape = rng.choice(SHAPES)
        color = rng.choice(COLORS)
        radius = int(rng.choice(SIZE_RADII))
        angle = float(rng.choice(angle_opts))
        descriptors.append(
            {"shape": shape, "color": color, "radius": radius, "angle": angle}
        )

    placed: list[dict] = []
    for desc in descriptors:
        radius = int(desc["radius"])
        lo, hi = center_bounds(radius)
        req_gap = SPREAD_MIN_GAP_PX if resolved_layout == "spread" else GAP
        chosen: Optional[tuple[float, float]] = None
        for attempt in range(400):
            if resolved_layout == "near" and placed and attempt < 160:
                anchor = placed[rng.randrange(len(placed))]
                # Target extent gap inside [GAP+0.06, adjacency-0.06]: valid
                # (>= GAP) but adjacent under the World threshold (<= 4 px).
                gap_target = GAP + rng.uniform(0.06, ADJACENCY_GAP_PX - GAP - 0.06)
                dist = EXTENT_FACTOR * (radius + int(anchor["radius"])) + gap_target
                theta = rng.uniform(0.0, 2.0 * math.pi)
                cx = float(anchor["x"]) + dist * math.cos(theta)
                cy = float(anchor["y"]) + dist * math.sin(theta)
            else:
                cx = rng.uniform(lo, hi)
                cy = rng.uniform(lo, hi)
            if not (lo <= cx <= hi and lo <= cy <= hi):
                continue
            ok = True
            for prev in placed:
                need = EXTENT_FACTOR * (radius + int(prev["radius"])) + req_gap
                if math.hypot(cx - float(prev["x"]), cy - float(prev["y"])) < need - _EPS:
                    ok = False
                    break
            if ok:
                chosen = (float(cx), float(cy))
                break
        if chosen is None:  # pragma: no cover - deterministic fallback should never happen
            raise RuntimeError(
                f"could not place object {len(placed)} for seed={seed}, layout={layout!r}"
            )
        placed.append(dict(desc, x=chosen[0], y=chosen[1]))

    objects = [
        WorldObject(
            track_id=index + 1,
            shape=str(d["shape"]),
            color=str(d["color"]),
            radius=int(d["radius"]),
            x=float(d["x"]),
            y=float(d["y"]),
            rgb=tuple(int(c) for c in COLOR_RGB[str(d["color"])]),
            angle=float(d["angle"]),
        )
        for index, d in enumerate(placed)
    ]
    bg_name, bg_rgb = rng.choice(bg_pairs)

    attached_bool = bool(rng.random() < p_attached)
    if attached_bool or rng.random() < p_near:
        focus = objects[rng.randrange(len(objects))]
        theta = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(max(1.0, 0.6 * focus.radius), focus.radius + 2.0)
        fx = float(clamp(focus.x + dist * math.cos(theta), 0.0, CANVAS - 1.0))
        fy = float(clamp(focus.y + dist * math.sin(theta), 0.0, CANVAS - 1.0))
        attached = int(focus.track_id) if attached_bool else None
    else:
        fx = float(rng.uniform(0.0, CANVAS - 1.0))
        fy = float(rng.uniform(0.0, CANVAS - 1.0))
        attached = None

    world = World(
        objects=objects,
        fx=fx,
        fy=fy,
        attached=attached,
        bg_name=str(bg_name),
        bg_rgb=tuple(int(c) for c in bg_rgb),
    )
    if not world.is_valid_state():  # pragma: no cover - construction invariant
        raise RuntimeError(f"constructed invalid multi-object scene for seed={seed}")
    resolved_id = f"q2-ep-{seed}" if episode_id is None else str(episode_id)
    env = InteractiveEnv(world, episode_id=resolved_id, step_index=0)
    meta = {
        "seed": seed,
        "layout": resolved_layout,
        "requested_layout": layout,
        "n_objects": n_objects,
    }
    return env, meta


def make_multi_object_env(
    seed: int,
    n_objects: Optional[int] = None,
    *,
    episode_id: Optional[str] = None,
    layout: str = "mixed",
    start_attached_prob: float = 0.2,
    backgrounds: Any = None,
    near_effector_prob: float = 0.75,
    angle_choices: Sequence[float] = (0.0, 30.0),
) -> InteractiveEnv:
    """Build a deterministic 2-3 object :class:`InteractiveEnv` scene.

    ``n_objects=None`` chooses 2 or 3 from the scene RNG.  ``layout='near'``
    biases later objects to start in the geometric adjacency band (extent gap
    in ``(3.06, 3.94)`` px), ``'spread'`` keeps every pair at least
    ``SPREAD_MIN_GAP_PX`` apart, ``'mixed'`` picks near/spread per episode.
    In every case placement is legal: inside per-radius ``center_bounds`` and
    with extent gap ``>= GAP``.  ``track_id``/shape/colour/radius/rgb/angle
    are set here and are oracle-side information.
    """
    env, _meta = _build_scene(
        seed,
        n_objects=n_objects,
        layout=layout,
        start_attached_prob=start_attached_prob,
        backgrounds=backgrounds,
        near_effector_prob=near_effector_prob,
        angle_choices=angle_choices,
        episode_id=episode_id,
    )
    return env


def make_controlled_pair_env(episode_id: str = "q2-pair-demo-source") -> InteractiveEnv:
    """Hand-specified valid 2-object scene for the paired-intervention demo.

    Object 1 (circle, red,  r=5) is at (31.75, 40.0); object 2 (square, blue,
    r=5) is at (48.25, 40.0).  Centre distance 16.5 px => extent gap 3.5 px,
    i.e. adjacent under the World rule and a legal placement (>= GAP=3).
    The effector is at (41.25, 40.0): within push range of object 2 only
    (7.0 <= 5+3), so ``push`` moves object 2 +4 px in x away from object 1,
    changing the extent gap to 7.5 px (separation).  ``noop`` leaves the
    adjacency intact.  This scene is a controlled probe for data plumbing; it
    is not a relation-learning result.
    """
    objects = [
        WorldObject(
            track_id=1,
            shape="circle",
            color="red",
            radius=5,
            x=31.75,
            y=40.0,
            rgb=tuple(int(c) for c in COLOR_RGB["red"]),
            angle=0.0,
        ),
        WorldObject(
            track_id=2,
            shape="square",
            color="blue",
            radius=5,
            x=48.25,
            y=40.0,
            rgb=tuple(int(c) for c in COLOR_RGB["blue"]),
            angle=0.0,
        ),
    ]
    world = World(
        objects=objects,
        fx=41.25,
        fy=40.0,
        attached=None,
        bg_name="dark",
        bg_rgb=tuple(int(c) for c in BG_RGB["dark"]),
    )
    if not world.is_valid_state():  # pragma: no cover - fixed constants
        raise RuntimeError("controlled pair scene is invalid")
    return InteractiveEnv(world, episode_id=episode_id, step_index=0)


# ---------------------------------------------------------------------------
# Learner-visible event whitelist
# ---------------------------------------------------------------------------
def visible_event(events: Mapping[str, Any]) -> dict:
    """Whitelist the learner-visible part of a full R1/World event dict.

    Full events contain ``track_id`` and absolute coordinates / radii; those
    are stripped.  What remains is the action control id/name, outcome,
    success flag, step index, effector displacement (already visible in the
    position sensors), holding booleans (already in the holding sensor) and
    the action's result label plus the displacement of a successful push.
    """
    out: dict[str, Any] = {}
    for key in ("action_id", "action_name", "outcome", "success", "step_index"):
        if key in events:
            value = events[key]
            if key in ("action_id", "step_index"):
                out[key] = int(value)
            elif key == "success":
                out[key] = bool(value)
            else:
                out[key] = value
    if "effector_delta" in events:
        delta = events["effector_delta"]
        out["effector_delta"] = [float(delta[0]), float(delta[1])]
    out["holding_before"] = events.get("attached_before") is not None
    out["holding_after"] = events.get("attached_after") is not None
    grasp = events.get("grasp")
    if isinstance(grasp, Mapping):
        out["grasp"] = {"result": grasp.get("result")}
    push = events.get("push")
    if isinstance(push, Mapping):
        item: dict[str, Any] = {"result": push.get("result")}
        if push.get("result") == "moved":
            item["dx"] = float(push.get("dx", 0.0))
            item["dy"] = float(push.get("dy", 0.0))
        out["push"] = item
    resize = events.get("resize")
    if isinstance(resize, Mapping):
        result = "grown" if int(events.get("action_id", -1)) == GROW else "shrunk"
        out["resize"] = {"result": result}
    elif resize is not None:
        out["resize"] = {"result": str(resize)}
    rotate = events.get("rotate")
    if isinstance(rotate, Mapping):
        out["rotate"] = {"result": rotate.get("result")}
    return out


# ---------------------------------------------------------------------------
# Oracle-only relation / occlusion / attribution truth
# ---------------------------------------------------------------------------
def relation_truth(truth_snapshot: Mapping[str, Any]) -> dict:
    """Compute oracle-only spatial relations from one ``InteractiveEnv.truth()``.

    Definitions (all in world pixels, canvas y grows downwards):

    * ``dx_px = x_b - x_a``, ``dy_px = y_b - y_a``;
      ``b_relative_to_a.horizontal`` is ``right``/``left``/``same_x`` and
      ``vertical`` is ``below``/``above``/``same_y`` (2-D image geometry only;
      it is not support/height);
    * ``extent_gap_px = distance - 1.3 * (radius_a + radius_b)``;
    * ``min_gap_ok``: extent gap >= ``GAP`` (3 px), the World placement rule;
    * ``adjacent``: extent gap <= ``ADJACENCY_GAP_PX`` (4 px) -- the geometric
      contact proxy copied from ``World.relation_truth`` ("adjacent").  It is
      not a physical collision/force;
    * effector contact: centre distance <= ``radius + EFFECTOR_REACH`` (2.5 px),
      the same reach rule World uses for grasp/contact.  This is a reach
      contact, not force feedback either;
    * ``state_valid`` mirrors ``World.is_valid_state`` (bounds + min gap).
    """
    objects = sorted(
        truth_snapshot.get("objects", []), key=lambda o: int(o["track_id"])
    )
    fx = float(truth_snapshot["effector"]["x"])
    fy = float(truth_snapshot["effector"]["y"])
    state_valid = bool(0.0 <= fx <= CANVAS - 1.0 and 0.0 <= fy <= CANVAS - 1.0)
    for obj in objects:
        radius = int(obj["radius"])
        lo, hi = center_bounds(radius)
        x, y = float(obj["x"]), float(obj["y"])
        if not (lo <= x <= hi and lo <= y <= hi):
            state_valid = False

    pairs: list[dict] = []
    for i, a in enumerate(objects):
        ax, ay = float(a["x"]), float(a["y"])
        for b in objects[i + 1 :]:
            bx, by = float(b["x"]), float(b["y"])
            dx = bx - ax
            dy = by - ay
            dist = math.hypot(dx, dy)
            gap = dist - EXTENT_FACTOR * (int(a["radius"]) + int(b["radius"]))
            adjacent = bool(gap <= ADJACENCY_GAP_PX + _EPS)
            min_gap_ok = bool(gap >= GAP - _EPS)
            if not min_gap_ok:
                state_valid = False
            horizontal = "right" if dx > _EPS else ("left" if dx < -_EPS else "same_x")
            vertical = "below" if dy > _EPS else ("above" if dy < -_EPS else "same_y")
            pairs.append(
                {
                    "a": int(a["track_id"]),
                    "b": int(b["track_id"]),
                    "dx_px": round(dx, 6),
                    "dy_px": round(dy, 6),
                    "distance_px": round(dist, 6),
                    "extent_gap_px": round(gap, 6),
                    "b_relative_to_a": {
                        "horizontal": horizontal,
                        "vertical": vertical,
                    },
                    "adjacent": adjacent,
                    "min_gap_ok": min_gap_ok,
                }
            )

    effector_contacts: list[dict] = []
    for obj in objects:
        dist = math.hypot(float(obj["x"]) - fx, float(obj["y"]) - fy)
        effector_contacts.append(
            {
                "track_id": int(obj["track_id"]),
                "distance_px": round(dist, 6),
                "contact": bool(dist <= float(obj["radius"]) + EFFECTOR_REACH),
            }
        )
    holding = [] if truth_snapshot.get("attached") is None else [int(truth_snapshot["attached"])]
    return {
        "pairs": pairs,
        "effector_contacts": effector_contacts,
        "holding": holding,
        "n_adjacent_pairs": int(sum(1 for p in pairs if p["adjacent"])),
        "n_effector_contacts": int(sum(1 for e in effector_contacts if e["contact"])),
        "state_valid": bool(state_valid),
    }


def occlusion_truth(truth_snapshot: Mapping[str, Any]) -> dict:
    """Oracle-only per-object occlusion of one ``truth()`` snapshot.

    For every object the rendered silhouette (``world.shape_mask`` at the
    truth coordinates) is intersected with the union of the occluder
    rectangles.  Reports pixel counts, ``occluded_fraction`` and partial/full
    flags.  Which object is occluded and by how much is truth: it lives only
    under ``oracle``, never in learner-visible fields.
    """
    occluders = list(truth_snapshot.get("occluders", []))
    occluder_mask = np.zeros((CANVAS, CANVAS), dtype=bool)
    for rect in occluders:
        x0, y0, x1, y1 = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        occluder_mask[y0:y1, x0:x1] = True
    entries: list[dict] = []
    for obj in sorted(
        truth_snapshot.get("objects", []), key=lambda o: int(o["track_id"])
    ):
        mask = shape_mask(
            str(obj["shape"]),
            float(obj["radius"]),
            float(obj["x"]),
            float(obj["y"]),
            float(obj.get("angle", 0.0)),
        )
        total = int(mask.sum())
        covered = int((mask & occluder_mask).sum())
        fraction = round(covered / float(total), 6) if total else 0.0
        entries.append(
            {
                "track_id": int(obj["track_id"]),
                "total_pixels": total,
                "occluded_pixels": covered,
                "occluded_fraction": fraction,
                "any_occlusion": bool(covered > 0),
                "partially_occluded": bool(0 < covered < total),
                "fully_occluded": bool(total > 0 and covered == total),
            }
        )
    return {
        "n_occluders": len(occluders),
        "n_occluded_objects": int(sum(1 for e in entries if e["any_occlusion"])),
        "objects": entries,
    }


def attribution_from_truth(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict:
    """Oracle-only attribution: which object changed, and how, across a step.

    Purely a state-difference description (not a causal model).
    """
    before_objs = {int(o["track_id"]): o for o in before.get("objects", [])}
    after_objs = {int(o["track_id"]): o for o in after.get("objects", [])}
    common = sorted(set(before_objs) & set(after_objs))
    moved: list[dict] = []
    resized: list[dict] = []
    rotated: list[dict] = []
    for tid in common:
        o1, o2 = before_objs[tid], after_objs[tid]
        dx = float(o2["x"]) - float(o1["x"])
        dy = float(o2["y"]) - float(o1["y"])
        if abs(dx) > _EPS or abs(dy) > _EPS:
            moved.append(
                {
                    "track_id": int(tid),
                    "dx_px": round(dx, 6),
                    "dy_px": round(dy, 6),
                    "distance_px": round(math.hypot(dx, dy), 6),
                }
            )
        if int(o2["radius"]) != int(o1["radius"]):
            resized.append(
                {
                    "track_id": int(tid),
                    "from": int(o1["radius"]),
                    "to": int(o2["radius"]),
                }
            )
        if abs(float(o2["angle"]) - float(o1["angle"])) > _EPS:
            rotated.append(
                {
                    "track_id": int(tid),
                    "from": float(o1["angle"]),
                    "to": float(o2["angle"]),
                }
            )
    return {
        "moved": moved,
        "resized": resized,
        "rotated": rotated,
        "appeared": sorted(set(after_objs) - set(before_objs)),
        "disappeared": sorted(set(before_objs) - set(after_objs)),
        "held_before": None
        if before.get("attached") is None
        else int(before["attached"]),
        "held_after": None
        if after.get("attached") is None
        else int(after["attached"]),
    }


def _transition_kind(was: bool, now: bool) -> str:
    if now and not was:
        return "contact_onset"
    if was and not now:
        return "separation"
    if was and now:
        return "contact_persisted"
    return "remained_separated"


def relation_transition_events(before_rel: Mapping[str, Any], after_rel: Mapping[str, Any]) -> dict:
    """Oracle-only contact/separation proxy events between two observations.

    ``contact`` here means the geometric adjacency / effector-reach rule
    documented in :func:`relation_truth`; there is no collision physics.
    """
    before_pairs = {(int(p["a"]), int(p["b"])): p for p in before_rel["pairs"]}
    after_pairs = {(int(p["a"]), int(p["b"])): p for p in after_rel["pairs"]}
    pair_events: list[dict] = []
    for key in sorted(set(before_pairs) & set(after_pairs)):
        was = bool(before_pairs[key]["adjacent"])
        now = bool(after_pairs[key]["adjacent"])
        pair_events.append(
            {
                "pair": [int(key[0]), int(key[1])],
                "from": "adjacent" if was else "separated",
                "to": "adjacent" if now else "separated",
                "event": _transition_kind(was, now),
                "distance_before_px": before_pairs[key]["distance_px"],
                "distance_after_px": after_pairs[key]["distance_px"],
                "extent_gap_before_px": before_pairs[key]["extent_gap_px"],
                "extent_gap_after_px": after_pairs[key]["extent_gap_px"],
            }
        )
    before_eff = {int(e["track_id"]): bool(e["contact"]) for e in before_rel["effector_contacts"]}
    after_eff = {int(e["track_id"]): bool(e["contact"]) for e in after_rel["effector_contacts"]}
    effector_events: list[dict] = []
    for tid in sorted(set(before_eff) & set(after_eff)):
        was, now = before_eff[tid], after_eff[tid]
        effector_events.append(
            {
                "track_id": int(tid),
                "from": "contact" if was else "separated",
                "to": "contact" if now else "separated",
                "event": _transition_kind(was, now),
            }
        )
    before_hold = set(int(x) for x in before_rel.get("holding", []))
    after_hold = set(int(x) for x in after_rel.get("holding", []))
    holding_changes = [
        {"track_id": int(tid), "event": "grasped"} for tid in sorted(after_hold - before_hold)
    ] + [
        {"track_id": int(tid), "event": "released"} for tid in sorted(before_hold - after_hold)
    ]
    return {
        "pairs": pair_events,
        "effector": effector_events,
        "holding_changes": holding_changes,
        "pairs_added": [
            [int(a), int(b)] for a, b in sorted(set(after_pairs) - set(before_pairs))
        ],
        "pairs_removed": [
            [int(a), int(b)] for a, b in sorted(set(before_pairs) - set(after_pairs))
        ],
    }


# ---------------------------------------------------------------------------
# Occluder geometry helper
# ---------------------------------------------------------------------------
def _occluder_rect(obj: WorldObject, mode: str) -> tuple[int, int, int, int]:
    """Axis-aligned occluder covering the full silhouette or its right half."""
    r = float(obj.radius)
    if mode == "full":
        x0 = math.floor(obj.x - 1.45 * r - 1.0)
        x1 = math.ceil(obj.x + 1.45 * r + 1.0)
    else:
        x0 = math.floor(obj.x)
        x1 = math.ceil(obj.x + 1.45 * r + 1.0)
    y0 = math.floor(obj.y - 1.45 * r - 1.0)
    y1 = math.ceil(obj.y + 1.45 * r + 1.0)
    x0 = max(0, min(CANVAS - 1, int(x0)))
    y0 = max(0, min(CANVAS - 1, int(y0)))
    x1 = max(x0 + 1, min(CANVAS, int(x1)))
    y1 = max(y0 + 1, min(CANVAS, int(y1)))
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Episode generation
# ---------------------------------------------------------------------------
def generate_multi_episode(
    seed: int,
    n_steps: int = 8,
    episode_id: Optional[str] = None,
    n_objects: Optional[int] = None,
    *,
    layout: str = "mixed",
    backgrounds: Any = None,
    bg_change_prob: float = 0.3,
    occluder_prob: float = 0.5,
    full_occlusion_prob: float = 0.35,
    start_attached_prob: float = 0.2,
    near_effector_prob: float = 0.75,
) -> dict:
    """Generate one deterministic multi-object interactive experience episode.

    The policy is the R1 hold-aware random exploration policy: it consumes only
    ``sensors[t][2]`` (holding) and a seeded RNG stream.  External appearance
    events (background switches, occluder on/off) are scheduled **before**
    middle observation ``t`` (``1 <= t <= n_steps-1``) and are not agent
    actions; they never change ``step_index`` or holding.  See the module
    docstring and the Q2 report for the status of every capability.

    Returns learner-facing keys (:data:`Q2_LEARNER_KEYS`) plus an ``oracle``
    sidecar with full state, relation truth, occlusion truth, attribution,
    relation events and detection of any min-gap invalidity caused by carry.
    """
    seed = int(seed)
    if (
        isinstance(n_steps, bool)
        or not isinstance(n_steps, (int, np.integer))
        or int(n_steps) < 0
    ):
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}")
    n_steps = int(n_steps)
    p_bg = _as_prob(bg_change_prob, "bg_change_prob")
    p_occ = _as_prob(occluder_prob, "occluder_prob")
    p_full = _as_prob(full_occlusion_prob, "full_occlusion_prob")
    bg_pairs = _background_pairs(backgrounds)
    resolved_id = f"q2-ep-{seed}" if episode_id is None else str(episode_id)

    env, meta = _build_scene(
        seed,
        n_objects=n_objects,
        layout=layout,
        start_attached_prob=start_attached_prob,
        backgrounds=bg_pairs,
        near_effector_prob=near_effector_prob,
        episode_id=resolved_id,
    )
    initial_state = env.state_dict()

    action_rng = random.Random(f"{seed}:{_ACTION_STREAM}")
    event_rng = random.Random(f"{seed}:{_EVENT_STREAM}")

    # -- occlusion plan (oracle-side target; learner only sees the rectangle) --
    occ_plan: Optional[dict] = None
    if n_steps >= 4 and event_rng.random() < p_occ:
        target_index = int(event_rng.randrange(len(env.world.objects)))
        target_id = int(env.world.objects[target_index].track_id)
        start = int(event_rng.randint(1, max(1, n_steps - 3)))
        max_dur = n_steps - 1 - start
        if max_dur >= 1:
            dur = min(int(event_rng.choice((2, 3))), max_dur)
            mode = "full" if event_rng.random() < p_full else "partial"
            occ_plan = {
                "target_track_id": target_id,
                "start_step": int(start),
                "duration": int(dur),
                "end_step": int(start + dur),
                "mode": mode,
            }

    frames: list[np.ndarray] = [np.asarray(env.render(), dtype=np.uint8).copy()]
    sensors: list[np.ndarray] = [np.asarray(env.sensors(), dtype=np.float32).copy()]
    truth: list[dict] = [env.truth()]
    relations: list[dict] = [relation_truth(truth[0])]
    occlusions: list[dict] = [occlusion_truth(truth[0])]
    backgrounds: list[str] = [str(env.world.bg_name)]
    background_rgb: list[list[int]] = [[int(c) for c in env.world.bg_rgb]]
    actions: list[int] = []
    events: list[dict] = []
    full_events: list[dict] = []
    externals: list[dict] = []
    attributions: list[dict] = []
    relation_events: list[dict] = []

    for t in range(n_steps):
        changed = False
        if t >= 1 and len(bg_pairs) > 1 and event_rng.random() < p_bg:
            cur_name = str(env.world.bg_name)
            cur_rgb = tuple(int(c) for c in env.world.bg_rgb)
            options = [p for p in bg_pairs if p[0] != cur_name and tuple(p[1]) != cur_rgb]
            if options:
                new_name, new_rgb = event_rng.choice(options)
                env.set_background((new_name, new_rgb))
                externals.append(
                    {
                        "kind": "background",
                        "before_step": int(t),
                        "from": cur_name,
                        "to": str(new_name),
                    }
                )
                changed = True
        if occ_plan is not None and t == occ_plan["start_step"]:
            target = env.world.get(int(occ_plan["target_track_id"]))
            rect = _occluder_rect(target, str(occ_plan["mode"]))
            env.add_occluder(rect[0], rect[1], rect[2], rect[3], OCCLUDER_RGB)
            occ_plan["rect"] = [int(v) for v in rect]
            occ_plan["rgb"] = [int(c) for c in OCCLUDER_RGB]
            externals.append(
                {
                    "kind": "occluder_added",
                    "before_step": int(t),
                    "rect": [int(v) for v in rect],
                    "fill": [int(c) for c in OCCLUDER_RGB],
                }
            )
            changed = True
        elif occ_plan is not None and t == occ_plan["end_step"]:
            env.clear_occluders()
            externals.append({"kind": "occluder_removed", "before_step": int(t)})
            changed = True

        if changed:
            frames[t] = np.asarray(env.render(), dtype=np.uint8).copy()
            sensors[t] = np.asarray(env.sensors(), dtype=np.float32).copy()
            truth[t] = env.truth()
            relations[t] = relation_truth(truth[t])
            occlusions[t] = occlusion_truth(truth[t])
            backgrounds[t] = str(env.world.bg_name)
            background_rgb[t] = [int(c) for c in env.world.bg_rgb]

        # Hold-aware exploration: ONLY the visible holding sensor + RNG.
        holding = bool(float(sensors[t][2]) > 0.5)
        action = int(hold_aware_action(holding, action_rng))
        result = env.step(action)
        actions.append(action)
        full_events.append(result["events"])
        events.append(visible_event(result["events"]))
        frames.append(np.asarray(result["frame"], dtype=np.uint8).copy())
        sensors.append(np.asarray(result["sensors"], dtype=np.float32).copy())
        truth.append(env.truth())
        relations.append(relation_truth(truth[-1]))
        occlusions.append(occlusion_truth(truth[-1]))
        backgrounds.append(str(env.world.bg_name))
        background_rgb.append([int(c) for c in env.world.bg_rgb])
        attributions.append(attribution_from_truth(truth[t], truth[t + 1]))
        relation_events.append(relation_transition_events(relations[t], relations[t + 1]))

    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    sensors_arr = np.stack(sensors, axis=0).astype(np.float32)
    oracle = {
        "schema": Q2_ORACLE_SCHEMA,
        "seed": seed,
        "scene": {
            "layout": meta["layout"],
            "requested_layout": meta["requested_layout"],
            "n_objects_initial": int(meta["n_objects"]),
            "initial_state_valid": bool(relations[0]["state_valid"]),
        },
        "initial_state": initial_state,
        "initial_truth": truth[0],
        "final_truth": truth[-1],
        "truth": truth,
        "relations": relations,
        "relation_events": relation_events,
        "occlusion": occlusions,
        "occlusion_plan": occ_plan,
        "attribution": attributions,
        "events_full": full_events,
        "state_valid": [bool(r["state_valid"]) for r in relations],
    }
    return {
        "schema": Q2_SCHEMA,
        "episode_id": resolved_id,
        "seed": seed,
        "n_steps": n_steps,
        "initial_frame": frames_arr[0].copy(),
        "frames": frames_arr,
        "actions": actions,
        "sensors": sensors_arr,
        "events": events,
        "backgrounds": backgrounds,
        "background_rgb": background_rgb,
        "external_changes": externals,
        "oracle": oracle,
    }


# ---------------------------------------------------------------------------
# Paired intervention (shared initial state, several real branches)
# ---------------------------------------------------------------------------
def _normalize_branch_specs(branches: Any) -> list[tuple[str, list[int]]]:
    specs: list[tuple[str, list[int]]] = []
    if isinstance(branches, Mapping):
        raw = list(branches.items())
    else:
        raw = list(branches)
    for index, item in enumerate(raw):
        if isinstance(item, Mapping) and "actions" in item:
            name = str(item.get("name", f"branch-{index}"))
            acts = item["actions"]
        elif isinstance(item, tuple) and len(item) == 2:
            name, acts = str(item[0]), item[1]
        else:
            raise TypeError(
                "each branch must be {'name', 'actions'} or a (name, actions) pair"
            )
        if not name:
            raise ValueError("branch names must be non-empty")
        if isinstance(acts, (str, bytes)) or not isinstance(acts, Sequence):
            raise TypeError(f"branch {name!r} actions must be a sequence of ints")
        clean: list[int] = []
        for a in acts:
            if (
                isinstance(a, bool)
                or not isinstance(a, (int, np.integer))
                or not (0 <= int(a) < N_R1_ACTIONS)
            ):
                raise ValueError(
                    f"branch {name!r} has invalid action {a!r}; expected int in 0..{N_R1_ACTIONS - 1}"
                )
            clean.append(int(a))
        specs.append((name, clean))
    names = [n for n, _ in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"branch names must be unique, got {names!r}")
    return specs


def _rollout_branch(
    env: InteractiveEnv,
    actions: Sequence[int],
    *,
    episode_id: str,
    pair_id: str,
    name: str,
) -> dict:
    """Run one real branch from an already-cloned env (no free copies)."""
    actions = [int(a) for a in actions]
    initial_state = env.state_dict()
    frames: list[np.ndarray] = [np.asarray(env.render(), dtype=np.uint8).copy()]
    sensors: list[np.ndarray] = [np.asarray(env.sensors(), dtype=np.float32).copy()]
    truth: list[dict] = [env.truth()]
    relations: list[dict] = [relation_truth(truth[0])]
    occlusions: list[dict] = [occlusion_truth(truth[0])]
    bg_name = str(env.world.bg_name)
    bg_rgb = [int(c) for c in env.world.bg_rgb]
    backgrounds: list[str] = [bg_name]
    background_rgb: list[list[int]] = [bg_rgb]
    events: list[dict] = []
    full_events: list[dict] = []
    attributions: list[dict] = []
    relation_events: list[dict] = []
    for t, action in enumerate(actions):
        result = env.step(action)
        full_events.append(result["events"])
        events.append(visible_event(result["events"]))
        frames.append(np.asarray(result["frame"], dtype=np.uint8).copy())
        sensors.append(np.asarray(result["sensors"], dtype=np.float32).copy())
        truth.append(env.truth())
        relations.append(relation_truth(truth[-1]))
        occlusions.append(occlusion_truth(truth[-1]))
        backgrounds.append(str(env.world.bg_name))
        background_rgb.append([int(c) for c in env.world.bg_rgb])
        attributions.append(attribution_from_truth(truth[t], truth[t + 1]))
        relation_events.append(relation_transition_events(relations[t], relations[t + 1]))
    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    sensors_arr = np.stack(sensors, axis=0).astype(np.float32)
    n_steps = len(actions)
    return {
        "schema": Q2_SCHEMA,
        "episode_id": str(episode_id),
        "pair_id": str(pair_id),
        "name": str(name),
        "seed": None,
        "n_steps": n_steps,
        "initial_frame": frames_arr[0].copy(),
        "frames": frames_arr,
        "actions": actions,
        "sensors": sensors_arr,
        "events": events,
        "backgrounds": backgrounds,
        "background_rgb": background_rgb,
        "external_changes": [],
        "oracle": {
            "schema": Q2_ORACLE_SCHEMA,
            "seed": None,
            "scene": {
                "layout": "paired",
                "requested_layout": "paired",
                "n_objects_initial": int(len(truth[0]["objects"])),
                "initial_state_valid": bool(relations[0]["state_valid"]),
            },
            "initial_state": initial_state,
            "initial_truth": truth[0],
            "final_truth": truth[-1],
            "truth": truth,
            "relations": relations,
            "relation_events": relation_events,
            "occlusion": occlusions,
            "occlusion_plan": None,
            "attribution": attributions,
            "events_full": full_events,
            "state_valid": [bool(r["state_valid"]) for r in relations],
        },
    }


def run_paired_intervention(
    initial_env: InteractiveEnv,
    branches: Any,
    pair_id: str = "q2-pair",
) -> dict:
    """Roll out >=2 action branches from clones of one shared initial state.

    ``branches`` is a list of ``{"name": str, "actions": [action ids]}`` or a
    mapping ``{name: actions}``.  The ``initial_env`` is not modified.  Every
    branch is a complete real rollout with its own initial observation,
    follow-up observations, sensors, visible events and oracle truth; the
    shared initial state is copied but each branch's observations/actions are
    counted separately by :func:`paired_budget` (copies are not free).

    No external appearance events are injected in paired rollouts, so action
    effects are isolated from background/occluder changes.
    """
    if not isinstance(initial_env, InteractiveEnv):
        raise TypeError("initial_env must be an mdl.r1.env.InteractiveEnv")
    specs = _normalize_branch_specs(branches)
    if len(specs) < 2:
        raise ValueError("paired intervention needs at least two branches")
    pair_id = str(pair_id)
    initial_frame = np.asarray(initial_env.render(), dtype=np.uint8).copy()
    initial_sensors = np.asarray(initial_env.sensors(), dtype=np.float32).copy()
    initial_truth = initial_env.truth()
    initial_state = initial_env.state_dict()
    out_branches: list[dict] = []
    for name, acts in specs:
        env = initial_env.clone()
        out_branches.append(
            _rollout_branch(
                env,
                acts,
                episode_id=f"{pair_id}:{name}",
                pair_id=pair_id,
                name=name,
            )
        )
    return {
        "schema": Q2_PAIRED_SCHEMA,
        "pair_id": pair_id,
        "n_branches": len(out_branches),
        "initial_frame": initial_frame,
        "initial_sensors": initial_sensors,
        "branches": out_branches,
        "oracle": {
            "shared_initial_state": initial_state,
            "shared_initial_truth": initial_truth,
            "shared_initial_state_valid": bool(initial_env.world.is_valid_state()),
        },
    }


paired_intervention = run_paired_intervention


# ---------------------------------------------------------------------------
# Learner view (oracle drop)
# ---------------------------------------------------------------------------
def learner_view(item: Mapping[str, Any]) -> dict:
    """Return only learner-facing fields; ``oracle`` is dropped everywhere.

    Works for a single episode, a paired-intervention dict (recurses into
    ``branches``) and nothing else.
    """
    if isinstance(item, Mapping) and "branches" in item and "pair_id" in item:
        out: dict[str, Any] = {
            "schema": item.get("schema"),
            "pair_id": item.get("pair_id"),
            "n_branches": int(item.get("n_branches", len(item["branches"]))),
            "branches": [learner_view(b) for b in item["branches"]],
        }
        if "initial_frame" in item:
            out["initial_frame"] = item["initial_frame"]
        if "initial_sensors" in item:
            out["initial_sensors"] = item["initial_sensors"]
        return out
    return {k: item[k] for k in Q2_LEARNER_KEYS if k in item}


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------
def _initial_state_hashes(items: Sequence[Mapping[str, Any]]) -> Optional[int]:
    hashes = set()
    for item in items:
        oracle = item.get("oracle")
        if not isinstance(oracle, Mapping) or "initial_state" not in oracle:
            return None
        state = oracle["initial_state"]
        blob = json.dumps(state, sort_keys=True, default=str).encode("utf-8")
        hashes.add(hashlib.sha256(blob).hexdigest())
    return len(hashes)


def _budget(items: Sequence[Mapping[str, Any]], kind: str) -> dict:
    """Count actual recorded observations/actions; one initial observation per rollout."""
    rows: list[dict] = []
    per_key = "per_branch" if kind == "branch" else "per_episode"
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"{kind} items must be mappings")
        for needed in ("actions", "frames", "sensors"):
            if needed not in item:
                raise ValueError(f"{kind} item is missing {needed!r}")
        n_actions = len(item["actions"])
        n_frames = len(item["frames"])
        n_sensors = len(item["sensors"])
        if n_frames != n_actions + 1 or n_sensors != n_actions + 1:
            raise ValueError(
                f"{kind} item has inconsistent lengths: actions={n_actions}, "
                f"frames={n_frames}, sensors={n_sensors}"
            )
        initial = 1 if n_frames >= 1 else 0
        follow = n_frames - initial
        row: dict[str, Any] = {
            "episodes": 1,
            "actions": int(n_actions),
            "initial_observations": int(initial),
            "followup_observations": int(follow),
            "total_observations": int(n_frames),
        }
        if kind == "branch":
            row = {
                "pair_id": item.get("pair_id"),
                "name": item.get("name", f"branch-{index}"),
                "episode_id": item.get("episode_id"),
                **row,
            }
        else:
            row = {"episode_id": item.get("episode_id", f"episode-{index}"), **row}
        rows.append(row)

    histogram = Counter(r["actions"] for r in rows)
    actions_list = [r["actions"] for r in rows]
    out: dict[str, Any] = {
        "episodes": len(rows),
        "actions": int(sum(r["actions"] for r in rows)),
        "initial_observations": int(sum(r["initial_observations"] for r in rows)),
        "followup_observations": int(sum(r["followup_observations"] for r in rows)),
        "total_observations": int(sum(r["total_observations"] for r in rows)),
        "actions_per_episode": {
            "min": min(actions_list) if actions_list else 0,
            "max": max(actions_list) if actions_list else 0,
            "histogram": {str(k): int(histogram[k]) for k in sorted(histogram)},
        },
        "unique_initial_states": _initial_state_hashes(items),
        per_key: rows,
    }
    if kind == "branch":
        out["n_branches"] = len(rows)
        out["accounting"] = (
            "every branch is one independently executed rollout; its initial "
            "and follow-up observations and actions are all counted"
        )
    return out


def _collect_rollouts(obj: Any) -> list[Mapping[str, Any]]:
    raw = [obj] if isinstance(obj, Mapping) else list(obj)
    items: list[Mapping[str, Any]] = []
    for entry in raw:
        if isinstance(entry, Mapping) and "branches" in entry:
            items.extend(list(entry["branches"]))
        else:
            items.append(entry)
    return items


def episode_budget(episodes: Any) -> dict:
    """Budget of episodes (or paired branches, which are episode-shaped).

    Keys: ``episodes``, ``actions``, ``initial_observations``,
    ``followup_observations``, ``total_observations``; plus per-episode rows.
    Passing a paired-intervention dict counts each of its branches as an
    episode (same as :func:`paired_budget`).
    """
    return _budget(_collect_rollouts(episodes), "episode")


def paired_budget(branches: Any) -> dict:
    """Per-branch budget for paired interventions.

    Accepts a paired dict (``{"branches": [...]}``), a list of branch dicts,
    or a list of paired dicts.  Each branch is counted as one rollout:
    ``episodes`` counts branches, ``initial_observations`` counts one initial
    observation per branch (even if the initial state/frame is shared), and
    ``followup_observations`` counts the branch's actual post-action
    observations.  ``unique_initial_states`` reports how many distinct
    initial states those branches came from, so shared state is visible but
    never deducted from the budget.
    """
    return _budget(_collect_rollouts(branches), "branch")


# ---------------------------------------------------------------------------
# Summary (coverage; oracle-side report, never learner input)
# ---------------------------------------------------------------------------
def summarize_episodes(episodes: Iterable[Mapping[str, Any]] = (), pairs: Iterable[Mapping[str, Any]] = ()) -> dict:
    """Aggregate coverage/budget/outcome statistics of prepared Q2 data.

    ``coverage`` statistics are computed over the independent ``episodes``
    only.  ``pairs`` are summarised under ``paired`` and every branch is
    counted under ``budget.paired_branches`` / ``budget.combined``.  This is
    an oracle-side report for freezing a future budget; it is not a
    relation-learning result.
    """
    episodes = list(episodes)
    pairs = list(pairs)
    branches: list[Mapping[str, Any]] = []
    for pair in pairs:
        branches.extend(list(pair["branches"]))

    action_counts: Counter = Counter()
    outcome_counts: Counter = Counter()
    outcome_by_action: dict[str, Counter] = defaultdict(Counter)
    success_n = failure_n = 0

    shape_counts: Counter = Counter()
    color_counts: Counter = Counter()
    combo_counts: Counter = Counter()
    radius_counts: Counter = Counter()
    angle_counts: Counter = Counter()
    layout_counts: Counter = Counter()
    n_obj_initial_counts: Counter = Counter()
    total_initial_objects = 0

    pair_obs = adjacent_obs = effector_contact_obs = holding_obs = 0
    left_right_counts: Counter = Counter()
    above_below_counts: Counter = Counter()
    pair_event_counts: Counter = Counter(
        contact_onset=0, separation=0, contact_persisted=0, remained_separated=0
    )
    effector_event_counts: Counter = Counter(
        contact_onset=0, separation=0, contact_persisted=0, remained_separated=0
    )
    episodes_with_adjacent = episodes_with_onset = episodes_with_separation = 0
    state_valid_observations = state_invalid_observations = 0
    episodes_with_invalid_state = 0

    occl_added = occl_removed = 0
    episodes_with_occlusion = episodes_with_full_occlusion = 0
    occluded_object_obs = partially_occluded_object_obs = fully_occluded_object_obs = 0
    max_occluded_fraction = 0.0

    bg_changes = 0
    episodes_with_bg_change = 0
    bg_obs_counts: Counter = Counter()

    for ep in episodes:
        oracle = ep["oracle"]
        initial_objects = oracle["initial_truth"]["objects"]
        n_obj_initial_counts[str(len(initial_objects))] += 1
        total_initial_objects += len(initial_objects)
        layout_counts[str(oracle["scene"]["layout"])] += 1
        for obj in initial_objects:
            shape_counts[str(obj["shape"])] += 1
            color_counts[str(obj["color"])] += 1
            combo_counts[f'{obj["shape"]}|{obj["color"]}'] += 1
            radius_counts[str(int(obj["radius"]))] += 1
            angle_counts[f'{float(obj["angle"]):.1f}'] += 1

        for t, action in enumerate(ep["actions"]):
            ev = ep["events"][t]
            name = str(R1_ACTION_NAMES[int(action)])
            action_counts[name] += 1
            outcome = str(ev.get("outcome", "missing"))
            outcome_counts[outcome] += 1
            outcome_by_action[name][outcome] += 1
            if ev.get("success"):
                success_n += 1
            else:
                failure_n += 1

        ep_adjacent = ep_onset = ep_separation = False
        ep_occlusion = ep_full_occ = False
        ep_has_invalid = False
        ep_bg_change = False
        for rel, occ in zip(oracle["relations"], oracle["occlusion"]):
            if rel["state_valid"]:
                state_valid_observations += 1
            else:
                state_invalid_observations += 1
                ep_has_invalid = True
            if rel["holding"]:
                holding_obs += 1
            for p in rel["pairs"]:
                pair_obs += 1
                if p["adjacent"]:
                    adjacent_obs += 1
                    ep_adjacent = True
                direction = p["b_relative_to_a"]
                left_right_counts[str(direction["horizontal"])] += 1
                above_below_counts[str(direction["vertical"])] += 1
            for e in rel["effector_contacts"]:
                if e["contact"]:
                    effector_contact_obs += 1
            for e in occ["objects"]:
                fraction = float(e["occluded_fraction"])
                if fraction > max_occluded_fraction:
                    max_occluded_fraction = fraction
                if e["any_occlusion"]:
                    occluded_object_obs += 1
                    if e["fully_occluded"]:
                        fully_occluded_object_obs += 1
                        ep_full_occ = True
                    elif e["partially_occluded"]:
                        partially_occluded_object_obs += 1

        for re in oracle["relation_events"]:
            for pe in re["pairs"]:
                event = str(pe["event"])
                pair_event_counts[event] += 1
                if event == "contact_onset":
                    ep_onset = True
                elif event == "separation":
                    ep_separation = True
            for ee in re["effector"]:
                effector_event_counts[str(ee["event"])] += 1

        for change in ep["external_changes"]:
            kind = str(change["kind"])
            if kind == "background":
                bg_changes += 1
                ep_bg_change = True
            elif kind == "occluder_added":
                occl_added += 1
                ep_occlusion = True
            elif kind == "occluder_removed":
                occl_removed += 1
        for name in ep["backgrounds"]:
            bg_obs_counts[str(name)] += 1

        episodes_with_adjacent += int(ep_adjacent)
        episodes_with_onset += int(ep_onset)
        episodes_with_separation += int(ep_separation)
        episodes_with_invalid_state += int(ep_has_invalid)
        episodes_with_occlusion += int(ep_occlusion)
        episodes_with_full_occlusion += int(ep_full_occ)
        episodes_with_bg_change += int(ep_bg_change)

    total_actions = sum(action_counts.values())
    standard_combos = [f"{s}|{c}" for s in SHAPES for c in COLORS]
    missing_combos = [combo for combo in standard_combos if combo_counts.get(combo, 0) == 0]

    # -- paired interventions summary --------------------------------------
    pair_entries: list[dict] = []
    for pair in pairs:
        bs = list(pair["branches"])
        names = [b.get("name") for b in bs]
        if bs:
            first_frames_equal = all(
                np.array_equal(bs[0]["frames"][0], b["frames"][0]) for b in bs[1:]
            )
            first_sensors_equal = all(
                np.array_equal(bs[0]["sensors"][0], b["sensors"][0]) for b in bs[1:]
            )
            first_states_equal = all(
                b["oracle"]["initial_state"] == bs[0]["oracle"]["initial_state"]
                for b in bs[1:]
            )
            first_truth_equal = all(
                b["oracle"]["initial_truth"] == bs[0]["oracle"]["initial_truth"]
                for b in bs[1:]
            )
        else:  # pragma: no cover - run_paired_intervention enforces >= 2
            first_frames_equal = first_sensors_equal = False
            first_states_equal = first_truth_equal = False
        first_actions = [int(b["actions"][0]) if b["actions"] else None for b in bs]
        min_steps = min((len(b["actions"]) for b in bs), default=0)
        frame_div: dict[str, int] = {}
        rel_div: dict[str, int] = {}
        for t in range(1, min_steps + 1):
            frame_div[str(t)] = int(
                sum(1 for b in bs[1:] if not np.array_equal(b["frames"][t], bs[0]["frames"][t]))
            )
            rel_div[str(t)] = int(
                sum(1 for b in bs[1:] if b["oracle"]["relations"][t] != bs[0]["oracle"]["relations"][t])
            )
        pair_entries.append(
            {
                "pair_id": pair.get("pair_id"),
                "branch_names": names,
                "n_branches": len(bs),
                "first_actions": first_actions,
                "first_actions_differ": len(set(first_actions)) > 1,
                "initial_frames_identical": bool(first_frames_equal),
                "initial_sensors_identical": bool(first_sensors_equal),
                "initial_states_identical": bool(first_states_equal),
                "initial_truths_identical": bool(first_truth_equal),
                "frame_divergence_counts_by_step": frame_div,
                "relation_divergence_counts_by_step": rel_div,
                "any_frame_divergence": bool(any(v > 0 for v in frame_div.values())),
                "any_relation_divergence": bool(any(v > 0 for v in rel_div.values())),
            }
        )
    paired_stats = {
        "n_pairs": len(pair_entries),
        "n_branches": len(branches),
        "pairs_with_frame_divergence": int(
            sum(1 for e in pair_entries if e["any_frame_divergence"])
        ),
        "pairs_with_relation_divergence": int(
            sum(1 for e in pair_entries if e["any_relation_divergence"])
        ),
        "entries": pair_entries,
    }

    return {
        "schema": "mdl-q2-summary-v1",
        "purpose": (
            "Q2 data-preparation summary only; no relational learner was "
            "trained or evaluated and this is not a relation-learning result"
        ),
        "coverage_scope": (
            "independent episodes only; paired branches are summarised under "
            "'paired' and counted in budget.paired_branches / budget.combined"
        ),
        "budget": {
            "episodes": _budget(episodes, "episode"),
            "paired_branches": _budget(branches, "branch"),
            "combined": _budget(list(episodes) + branches, "episode"),
        },
        "actions": {
            "count": int(total_actions),
            "action_counts": {name: int(action_counts.get(name, 0)) for name in R1_ACTION_NAMES},
            "outcome_counts": {k: int(v) for k, v in sorted(outcome_counts.items())},
            "outcome_by_action": {
                name: {k: int(v) for k, v in sorted(outcome_by_action[name].items())}
                for name in R1_ACTION_NAMES
                if outcome_by_action.get(name)
            },
            "success_count": int(success_n),
            "failure_count": int(failure_n),
            "success_rate": round(success_n / total_actions, 6) if total_actions else 0.0,
        },
        "objects": {
            "total_initial_objects": int(total_initial_objects),
            "n_objects_initial_counts": dict(sorted(n_obj_initial_counts.items())),
            "shape_counts": {k: int(shape_counts.get(k, 0)) for k in SHAPES},
            "color_counts": {k: int(color_counts.get(k, 0)) for k in COLORS},
            "combo_counts": {k: int(combo_counts.get(k, 0)) for k in standard_combos},
            "radii_counts": {
                str(int(k)): int(radius_counts.get(str(int(k)), 0)) for k in SIZE_RADII
            },
            "angles_counts": {k: int(v) for k, v in sorted(angle_counts.items())},
            "distinct_combos": len(combo_counts),
            "n_standard_combos": len(ALL_COMBOS),
            "standard_combos_missing": missing_combos,
            "layouts": dict(sorted(layout_counts.items())),
        },
        "relations": {
            "basis": (
                "oracle-only; adjacent = extent gap <= 4 px geometric proxy "
                "(World.relation_truth); NOT physical contact/force; "
                "effector contact = reach <= radius + 2.5 px"
            ),
            "object_pair_observations": int(pair_obs),
            "adjacent_pair_observations": int(adjacent_obs),
            "episodes_with_adjacent_pair": int(episodes_with_adjacent),
            "episodes_with_contact_onset": int(episodes_with_onset),
            "episodes_with_separation": int(episodes_with_separation),
            "pair_event_counts": {k: int(v) for k, v in pair_event_counts.items()},
            "effector_contact_observations": int(effector_contact_obs),
            "holding_observations": int(holding_obs),
            "effector_event_counts": {k: int(v) for k, v in effector_event_counts.items()},
            "left_right_counts": {k: int(v) for k, v in sorted(left_right_counts.items())},
            "above_below_counts": {k: int(v) for k, v in sorted(above_below_counts.items())},
            "state_valid_observations": int(state_valid_observations),
            "state_invalid_observations": int(state_invalid_observations),
            "episodes_with_invalid_state": int(episodes_with_invalid_state),
        },
        "occlusion": {
            "episodes_with_occlusion": int(episodes_with_occlusion),
            "occluder_added_events": int(occl_added),
            "occluder_removed_events": int(occl_removed),
            "occluded_object_observations": int(occluded_object_obs),
            "partially_occluded_object_observations": int(partially_occluded_object_obs),
            "fully_occluded_object_observations": int(fully_occluded_object_obs),
            "episodes_with_fully_occluded_object": int(episodes_with_full_occlusion),
            "max_occluded_fraction": round(float(max_occluded_fraction), 6),
        },
        "external": {
            "background_changes": int(bg_changes),
            "episodes_with_background_change": int(episodes_with_bg_change),
            "background_observations": {k: int(v) for k, v in sorted(bg_obs_counts.items())},
        },
        "paired": paired_stats,
    }


# ---------------------------------------------------------------------------
# Forward replay / consistency checks
# ---------------------------------------------------------------------------
def check_episode_consistency(episode: Mapping[str, Any]) -> dict:
    """Replay one episode from ``oracle.initial_state`` and compare everything.

    Rebuilds the env, applies recorded learner-visible external events
    (background / occluder add / occluder remove) at their ``before_step``,
    then compares frames, sensors, oracle truth, relation truth, occlusion
    truth, full+visible events, attribution and relation events.
    """
    actions = list(episode["actions"])
    events = list(episode["events"])
    frames = list(episode["frames"])
    sensors = list(episode["sensors"])
    oracle = episode["oracle"]
    truth = list(oracle["truth"])
    relations = list(oracle["relations"])
    occlusions = list(oracle["occlusion"])
    attributions = list(oracle["attribution"])
    rel_events = list(oracle["relation_events"])
    full_events = list(oracle["events_full"])
    n = len(actions)

    issues: list[str] = []
    lengths_ok = bool(
        len(frames) == n + 1
        and len(sensors) == n + 1
        and len(events) == n
        and len(truth) == n + 1
        and len(relations) == n + 1
        and len(occlusions) == n + 1
        and len(attributions) == n
        and len(rel_events) == n
        and len(full_events) == n
        and len(episode.get("backgrounds", [])) == n + 1
        and len(episode.get("background_rgb", [])) == n + 1
    )
    if not lengths_ok:
        issues.append("length mismatch between frames/sensors/events/oracle truth")

    changes: dict[int, list[dict]] = {}
    for change in episode.get("external_changes", []):
        t = int(change.get("before_step", -1))
        changes.setdefault(t, []).append(change)
        if not (0 <= t <= max(n - 1, 0)) or (n == 0 and t != 0):
            issues.append(f"external change before_step={t} outside 0..{n - 1}")

    frames_equal = sensors_equal = events_equal = visible_equal = True
    truth_equal = relations_equal = occlusion_equal = attribution_equal = True
    rel_events_equal = full_events_equal = True
    n_obs_checked = n_transitions_checked = 0
    if lengths_ok:
        env = InteractiveEnv.from_state_dict(oracle["initial_state"])
        for t in range(n + 1):
            for change in changes.get(t, []):
                kind = str(change.get("kind"))
                if kind == "background":
                    rgb = episode["background_rgb"][t]
                    env.set_background((str(change.get("to")), tuple(int(c) for c in rgb)))
                elif kind == "occluder_added":
                    rect = change["rect"]
                    env.add_occluder(
                        int(rect[0]),
                        int(rect[1]),
                        int(rect[2]),
                        int(rect[3]),
                        tuple(int(c) for c in change["fill"]),
                    )
                elif kind == "occluder_removed":
                    env.clear_occluders()
                else:
                    issues.append(f"unknown external change kind {kind!r}")
            n_obs_checked += 1
            if not np.array_equal(env.render(), frames[t]):
                frames_equal = False
                issues.append(f"frame mismatch at observation {t}")
            if not np.array_equal(env.sensors(), sensors[t]):
                sensors_equal = False
                issues.append(f"sensors mismatch at observation {t}")
            replayed_truth = env.truth()
            if replayed_truth != truth[t]:
                truth_equal = False
                issues.append(f"oracle truth mismatch at observation {t}")
            if relation_truth(replayed_truth) != relations[t]:
                relations_equal = False
                issues.append(f"relation truth mismatch at observation {t}")
            if occlusion_truth(replayed_truth) != occlusions[t]:
                occlusion_equal = False
                issues.append(f"occlusion truth mismatch at observation {t}")
            if t == n:
                break
            out = env.step(actions[t])
            n_transitions_checked += 1
            if out["events"] != full_events[t]:
                full_events_equal = False
                issues.append(f"full events mismatch at step {t}")
            if visible_event(out["events"]) != events[t]:
                visible_equal = False
                issues.append(f"visible events mismatch at step {t}")
            if attribution_from_truth(truth[t], truth[t + 1]) != attributions[t]:
                attribution_equal = False
                issues.append(f"attribution mismatch at step {t}")
            if relation_transition_events(relations[t], relations[t + 1]) != rel_events[t]:
                rel_events_equal = False
                issues.append(f"relation events mismatch at step {t}")

    ok = bool(
        lengths_ok
        and frames_equal
        and sensors_equal
        and events_equal
        and visible_equal
        and truth_equal
        and relations_equal
        and occlusion_equal
        and attribution_equal
        and rel_events_equal
        and full_events_equal
        and not issues
    )
    return {
        "ok": ok,
        "n_steps": int(n),
        "n_observations_checked": int(n_obs_checked),
        "n_transitions_checked": int(n_transitions_checked),
        "lengths_ok": bool(lengths_ok),
        "frames_equal": bool(frames_equal),
        "sensors_equal": bool(sensors_equal),
        "events_equal": bool(events_equal),
        "visible_events_equal": bool(visible_equal),
        "oracle_truth_equal": bool(truth_equal),
        "relations_equal": bool(relations_equal),
        "occlusion_equal": bool(occlusion_equal),
        "attribution_equal": bool(attribution_equal),
        "relation_events_equal": bool(rel_events_equal),
        "full_events_equal": bool(full_events_equal),
        "n_issues": len(issues),
        "first_mismatch": issues[0] if issues else None,
    }


def check_pair_consistency(pair: Mapping[str, Any]) -> dict:
    """Replay every branch of a paired intervention and verify shared start."""
    branches = list(pair["branches"])
    per_branch = [check_episode_consistency(b) for b in branches]
    if branches:
        first_frame = branches[0]["frames"][0]
        first_sensors = branches[0]["sensors"][0]
        first_truth = branches[0]["oracle"]["initial_truth"]
        first_state = branches[0]["oracle"]["initial_state"]
        init_frames_equal = all(
            np.array_equal(first_frame, b["frames"][0]) for b in branches[1:]
        )
        init_sensors_equal = all(
            np.array_equal(first_sensors, b["sensors"][0]) for b in branches[1:]
        )
        init_truth_equal = all(
            first_truth == b["oracle"]["initial_truth"] for b in branches[1:]
        )
        init_state_equal = all(
            first_state == b["oracle"]["initial_state"] for b in branches[1:]
        )
    else:  # pragma: no cover
        init_frames_equal = init_sensors_equal = init_truth_equal = init_state_equal = False
    names = [b.get("name") for b in branches]
    names_unique = len(set(names)) == len(names)
    ok = bool(
        len(branches) >= 2
        and all(r["ok"] for r in per_branch)
        and init_frames_equal
        and init_sensors_equal
        and init_truth_equal
        and init_state_equal
        and names_unique
    )
    return {
        "ok": ok,
        "n_branches": len(branches),
        "per_branch": per_branch,
        "first_mismatch": next(
            (r.get("first_mismatch") or "branch replay mismatch" for r in per_branch if not r["ok"]),
            None,
        ),
        "initial_frames_equal": bool(init_frames_equal),
        "initial_sensors_equal": bool(init_sensors_equal),
        "initial_truths_equal": bool(init_truth_equal),
        "initial_states_equal": bool(init_state_equal),
        "branch_names_unique": bool(names_unique),
    }


# ---------------------------------------------------------------------------
# Serialization helpers (JSON-friendly; no PNG/frames are written to disk)
# ---------------------------------------------------------------------------
def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy arrays/scalars and tuples to plain JSON types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def episode_to_serializable(episode: Mapping[str, Any]) -> dict:
    """Return a JSON-friendly dict copy (frames/sensors become nested lists)."""
    return to_jsonable(episode)


def episode_from_serializable(data: Mapping[str, Any]) -> dict:
    """Inverse of :func:`episode_to_serializable` (restores numpy frame/sensor arrays)."""
    out = copy.deepcopy(dict(data))
    if "frames" in out:
        out["frames"] = np.asarray(out["frames"], dtype=np.uint8)
    if "initial_frame" in out:
        out["initial_frame"] = np.asarray(out["initial_frame"], dtype=np.uint8)
    if "sensors" in out:
        out["sensors"] = np.asarray(out["sensors"], dtype=np.float32)
    return out


def paired_from_serializable(data: Mapping[str, Any]) -> dict:
    """Inverse of ``to_jsonable`` for a paired-intervention dict."""
    out = copy.deepcopy(dict(data))
    if "initial_frame" in out:
        out["initial_frame"] = np.asarray(out["initial_frame"], dtype=np.uint8)
    if "initial_sensors" in out:
        out["initial_sensors"] = np.asarray(out["initial_sensors"], dtype=np.float32)
    out["branches"] = [episode_from_serializable(b) for b in out.get("branches", [])]
    return out
