"""R3: interactive continuous-experience environment on top of the 2-D world.

This module is additive: it wraps (never edits) :mod:`mdl.world`.
``InteractiveEnv`` keeps the eight original world actions bit-for-bit
unchanged and adds two extended actions:

===== ======= ================================================================
 id   name    effect
===== ======= ================================================================
 0-7  ...     delegated verbatim to ``World.step`` (noop..shrink)
 8    push    push the nearest object in reach 4 px along effector->object
 9    rotate  rotate the held object by +30 degrees (mod 360)
===== ======= ================================================================

Failures are ordinary observations, not exceptions: a missed grasp, a blocked
push or a grow/shrink without a held object are recorded in ``events`` and
leave the world unchanged (where applicable).  Invalid / out-of-range actions
raise ``ValueError`` and leave the environment unchanged.

The only learner-visible state is what ``render()`` and ``sensors()`` return:
an 80x80x3 uint8 RGB frame and ``[fx/79, fy/79, holding(0/1)]``.  ``truth()``
is oracle-only and must never be fed to a learner.
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from ..world import (
    BG_RGB,
    CANVAS,
    COLORS,
    COLOR_RGB,
    EXTENT_FACTOR,
    GAP,
    GRASP,
    GROW,
    MAX_RADIUS,
    MIN_RADIUS,
    MOVE_DELTAS,
    N_ACTIONS,
    NOOP,
    SHAPES,
    SIZE_RADII,
    SHRINK,
    World,
    WorldObject,
    center_bounds,
    clamp,
)

# ---------------------------------------------------------------------------
# R3 action space
# ---------------------------------------------------------------------------
R1_ACTION_NAMES = (
    "noop",
    "left",
    "right",
    "up",
    "down",
    "grasp",
    "grow",
    "shrink",
    "push",
    "rotate",
)
N_R1_ACTIONS = len(R1_ACTION_NAMES)

PUSH = 8
ROTATE = 9

# Extended-action constants (pure additions; world.py is untouched).
PUSH_DISTANCE = 4.0
PUSH_RANGE_PAD = 3.0
ROTATE_STEP = 30.0

STATE_SCHEMA = "mdl-r1-env-state-v1"


# ---------------------------------------------------------------------------
# Small validation / normalisation helpers
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _normalize_rgb(rgb: Any) -> tuple[int, int, int]:
    """Validate an (r, g, b) triple of ints in 0..255."""
    if isinstance(rgb, (str, bytes)):
        raise ValueError(f"rgb must be a 3-tuple of ints, got {rgb!r}")
    try:
        values = tuple(rgb)
    except TypeError as exc:
        raise ValueError(f"rgb must be a 3-tuple of ints, got {rgb!r}") from exc
    if len(values) != 3:
        raise ValueError(f"rgb must have exactly 3 channels, got {rgb!r}")
    out: list[int] = []
    for c in values:
        if not _is_int(c):
            raise ValueError(f"rgb channels must be integers in 0..255, got {rgb!r}")
        ci = int(c)
        if not 0 <= ci <= 255:
            raise ValueError(f"rgb channels must be integers in 0..255, got {rgb!r}")
        out.append(ci)
    return (out[0], out[1], out[2])


def normalize_background(spec: Any) -> tuple[str, tuple[int, int, int]]:
    """Return ``(name, rgb)`` for a background specification.

    Accepted forms:

    * a name in ``BG_RGB`` (``"dark"``, ``"slate"``, ``"light"``);
    * a bare ``(r, g, b)`` tuple -> name ``"rgb(r,g,b)"``;
    * a ``(name, (r, g, b))`` pair -> custom / novel named background.

    Anything else raises ``ValueError``.
    """
    if isinstance(spec, str):
        if spec not in BG_RGB:
            raise ValueError(
                f"unknown background name {spec!r}; expected one of {tuple(BG_RGB)}"
            )
        return spec, tuple(int(c) for c in BG_RGB[spec])  # type: ignore[return-value]
    if isinstance(spec, (bytes, bytearray)):
        raise ValueError(f"invalid background specification: {spec!r}")
    try:
        items = tuple(spec)
    except TypeError as exc:
        raise ValueError(f"invalid background specification: {spec!r}") from exc
    if len(items) == 3:
        rgb = _normalize_rgb(items)
        return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", rgb
    if len(items) == 2 and isinstance(items[0], str) and items[0]:
        rgb = _normalize_rgb(items[1])
        return str(items[0]), rgb
    raise ValueError(f"invalid background specification: {spec!r}")


def _background_payload(
    name: str, rgb: Sequence[int]
) -> dict[str, Any]:
    return {"name": str(name), "rgb": [int(c) for c in rgb]}


def _normalize_occluder(rect: Any) -> tuple[int, int, int, int, tuple[int, int, int]]:
    if isinstance(rect, (str, bytes)):
        raise ValueError(f"invalid occluder specification: {rect!r}")
    try:
        items = tuple(rect)
    except TypeError as exc:
        raise ValueError(f"invalid occluder specification: {rect!r}") from exc
    if len(items) != 5:
        raise ValueError(
            "occluder must be (x0, y0, x1, y1, rgb) with x1/y1 exclusive"
        )
    x0, y0, x1, y1 = items[:4]
    for v in (x0, y0, x1, y1):
        if not _is_int(v):
            raise ValueError(f"occluder coordinates must be integers, got {rect!r}")
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    if not (0 <= x0 < x1 <= CANVAS and 0 <= y0 < y1 <= CANVAS):
        raise ValueError(
            f"occluder must satisfy 0 <= x0 < x1 <= {CANVAS}, "
            f"0 <= y0 < y1 <= {CANVAS}; got {rect!r}"
        )
    rgb = _normalize_rgb(items[4])
    return (x0, y0, x1, y1, rgb)


def _jitter_rgb(
    rgb: Sequence[int], amount: int, rng: random.Random
) -> tuple[int, int, int]:
    if not amount:
        return tuple(int(c) for c in rgb)  # type: ignore[return-value]
    out = [max(0, min(255, int(c) + rng.randint(-int(amount), int(amount)))) for c in rgb]
    return (out[0], out[1], out[2])


def _validate_prob(value: Any, name: str) -> float:
    try:
        p = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}") from exc
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    return p


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class InteractiveEnv:
    """A stateful, cloneable R3 interactive environment around ``World``.

    Parameters
    ----------
    world:
        The underlying :class:`mdl.world.World` (kept in ``self.world``).
        The env mutates this world in place; call :meth:`clone` to branch.
    episode_id / step_index:
        Bookkeeping metadata.  ``step_index`` is incremented by one for every
        accepted agent action (external appearance events do not change it).
    """

    def __init__(
        self,
        world: World,
        episode_id: str = "episode",
        step_index: int = 0,
    ):
        if not isinstance(world, World):
            raise TypeError("world must be a mdl.world.World instance")
        self.world = world
        self.episode_id = str(episode_id)
        self.step_index = int(step_index)
        highest = max((int(o.track_id) for o in world.objects), default=0)
        self._next_track_id = max(highest + 1, 1)

    # -- construction -----------------------------------------------------
    @classmethod
    def make_single_object(
        cls,
        seed: int,
        episode_id: Optional[str] = None,
        *,
        start_attached_prob: float = 0.5,
        backgrounds: Optional[Iterable[Any]] = None,
        color_jitter: int = 0,
        bg_jitter: int = 0,
        radii: Iterable[int] = SIZE_RADII,
        angles: Iterable[float] = (0.0, 30.0),
    ) -> "InteractiveEnv":
        """Deterministically build a one-object demo/data-generation episode.

        Random draws come from ``random.Random(seed)`` only.  The object uses
        the four standard colours x four standard shapes x the default radii
        ``(5, 7, 9)``, an angle from ``angles`` (default 0 or 30 degrees), and
        one of ``backgrounds`` (default the three standard ``BG_RGB`` names).
        ``rgb`` is exactly ``COLOR_RGB[color]`` unless ``color_jitter > 0``.
        The effector is placed near the object so grasp/push are in reach;
        initial attachment is drawn with probability ``start_attached_prob``.
        """
        rng = random.Random(int(seed))
        radii_t = tuple(int(r) for r in radii)
        angles_t = tuple(float(a) % 360.0 for a in angles)
        if not radii_t:
            raise ValueError("radii must not be empty")
        for r in radii_t:
            if not (MIN_RADIUS <= r <= MAX_RADIUS):
                raise ValueError(f"radii must be in {MIN_RADIUS}..{MAX_RADIUS}, got {r!r}")
        if not angles_t:
            raise ValueError("angles must not be empty")
        p_attached = _validate_prob(start_attached_prob, "start_attached_prob")
        if backgrounds is None:
            bg_pairs = [(name, tuple(int(c) for c in BG_RGB[name])) for name in BG_RGB]
        else:
            bg_pairs = [normalize_background(b) for b in backgrounds]
        if not bg_pairs:
            raise ValueError("backgrounds must not be empty")

        color = rng.choice(COLORS)
        shape = rng.choice(SHAPES)
        radius = int(rng.choice(radii_t))
        angle = float(rng.choice(angles_t))
        lo, hi = center_bounds(radius)
        x = float(rng.uniform(lo, hi))
        y = float(rng.uniform(lo, hi))
        bg_name, bg_rgb = rng.choice(bg_pairs)
        obj_rgb = _jitter_rgb(COLOR_RGB[color], int(color_jitter), rng)
        bg_rgb = _jitter_rgb(bg_rgb, int(bg_jitter), rng)

        # Always consume this draw so later draws do not depend on the value.
        attached = bool(rng.random() < p_attached)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(max(1.0, 0.6 * radius), radius + 2.0)
        fx = clamp(x + dist * math.cos(theta), 0.0, float(CANVAS - 1))
        fy = clamp(y + dist * math.sin(theta), 0.0, float(CANVAS - 1))

        world = World(
            objects=[
                WorldObject(
                    track_id=1,
                    shape=shape,
                    color=color,
                    radius=radius,
                    x=x,
                    y=y,
                    rgb=obj_rgb,
                    angle=angle,
                )
            ],
            fx=float(fx),
            fy=float(fy),
            attached=1 if attached else None,
            bg_name=str(bg_name),
            bg_rgb=tuple(int(c) for c in bg_rgb),
        )
        resolved_id = f"episode-{int(seed)}" if episode_id is None else str(episode_id)
        return cls(world, episode_id=resolved_id, step_index=0)

    def clone(self) -> "InteractiveEnv":
        """Deep copy (world + metadata), e.g. for paired counterfactual branches."""
        other = InteractiveEnv(
            self.world.clone(),
            episode_id=self.episode_id,
            step_index=self.step_index,
        )
        other._next_track_id = self._next_track_id
        return other

    # -- observation ------------------------------------------------------
    def render(self) -> np.ndarray:
        """Render the current state (always via ``World.render``)."""
        return self.world.render()

    def sensors(self) -> np.ndarray:
        """Learner-visible sensors: [fx/79, fy/79, holding(0/1)], float32 (3,)."""
        holding = 1.0 if self.world.attached is not None else 0.0
        return np.array(
            [
                self.world.fx / float(CANVAS - 1),
                self.world.fy / float(CANVAS - 1),
                holding,
            ],
            dtype=np.float32,
        )

    def truth(self) -> dict:
        """ORACLE-ONLY full state description.  Never feed this to a learner."""
        w = self.world
        objects = []
        for o in w.objects:
            objects.append(
                {
                    "track_id": int(o.track_id),
                    "shape": o.shape,
                    "color": o.color,
                    "radius": int(o.radius),
                    "x": round(float(o.x), 6),
                    "y": round(float(o.y), 6),
                    "position": [
                        round(float(o.x) / float(CANVAS - 1), 6),
                        round(float(o.y) / float(CANVAS - 1), 6),
                    ],
                    "angle": round(float(o.angle), 6),
                    "rgb": [int(c) for c in o.rgb],
                }
            )
        return {
            "episode_id": self.episode_id,
            "step_index": int(self.step_index),
            "objects": objects,
            "attached": None if w.attached is None else int(w.attached),
            "holding": w.attached is not None,
            "effector": {
                "x": round(float(w.fx), 6),
                "y": round(float(w.fy), 6),
                "position": [
                    round(float(w.fx) / float(CANVAS - 1), 6),
                    round(float(w.fy) / float(CANVAS - 1), 6),
                ],
            },
            "bg_name": str(w.bg_name),
            "bg_rgb": [int(c) for c in w.bg_rgb],
            "occluders": [
                [int(x0), int(y0), int(x1), int(y1), [int(c) for c in rgb]]
                for x0, y0, x1, y1, rgb in w.occluders
            ],
        }

    def background(self) -> dict:
        """Current external appearance condition: ``{"name", "rgb"}``."""
        return _background_payload(self.world.bg_name, self.world.bg_rgb)

    # -- serialisation ----------------------------------------------------
    def state_dict(self) -> dict:
        """JSON-friendly full state; ``from_state_dict`` restores an equal env."""
        w = self.world
        return {
            "schema": STATE_SCHEMA,
            "episode_id": self.episode_id,
            "step_index": int(self.step_index),
            "next_track_id": int(self._next_track_id),
            "effector": [float(w.fx), float(w.fy)],
            "attached": None if w.attached is None else int(w.attached),
            "bg_name": str(w.bg_name),
            "bg_rgb": [int(c) for c in w.bg_rgb],
            "objects": [
                {
                    "track_id": int(o.track_id),
                    "shape": str(o.shape),
                    "color": str(o.color),
                    "radius": int(o.radius),
                    "x": float(o.x),
                    "y": float(o.y),
                    "rgb": [int(c) for c in o.rgb],
                    "angle": float(o.angle),
                }
                for o in w.objects
            ],
            "occluders": [
                [int(x0), int(y0), int(x1), int(y1), [int(c) for c in rgb]]
                for x0, y0, x1, y1, rgb in w.occluders
            ],
        }

    to_dict = state_dict

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "InteractiveEnv":
        """Rebuild an env from ``state_dict()`` output (e.g. for replay)."""
        objects = [
            WorldObject(
                track_id=int(o["track_id"]),
                shape=str(o["shape"]),
                color=str(o["color"]),
                radius=int(o["radius"]),
                x=float(o["x"]),
                y=float(o["y"]),
                rgb=_normalize_rgb(o["rgb"]),
                angle=float(o.get("angle", 0.0)),
            )
            for o in state["objects"]
        ]
        fx, fy = state["effector"]
        attached = state.get("attached")
        world = World(
            objects=objects,
            fx=float(fx),
            fy=float(fy),
            attached=None if attached is None else int(attached),
            bg_name=str(state.get("bg_name", "dark")),
            bg_rgb=_normalize_rgb(state.get("bg_rgb", BG_RGB["dark"])),
            occluders=[_normalize_occluder(r) for r in state.get("occluders", [])],
        )
        env = cls(
            world,
            episode_id=str(state.get("episode_id", "episode")),
            step_index=int(state.get("step_index", 0)),
        )
        if "next_track_id" in state:
            env._next_track_id = max(int(state["next_track_id"]), env._next_track_id)
        return env

    from_dict = from_state_dict

    # -- dynamics ---------------------------------------------------------
    def step(self, action: int) -> dict:
        """Apply one action; return ``{"frame", "sensors", "events"}``.

        Invalid / adversarial actions raise ``ValueError`` without changing
        state.  Action failures (missed grasp, blocked push, no held object,
        ...) are normal outcomes recorded in ``events["outcome"]`` /
        ``events["success"]``.
        """
        if not _is_int(action) or not (0 <= int(action) < N_R1_ACTIONS):
            raise ValueError(
                f"action must be an integer in 0..{N_R1_ACTIONS - 1}, got {action!r}"
            )
        action = int(action)
        before_step = self.step_index
        old_attached = self.world.attached
        if action < N_ACTIONS:
            events = self.world.step(action)
        elif action == PUSH:
            events = self._push()
        else:  # ROTATE
            events = self._rotate()
        events.setdefault("action_id", action)
        events.setdefault("action_name", R1_ACTION_NAMES[action])
        events.setdefault("attached_before", old_attached)
        events.setdefault("attached_after", self.world.attached)
        outcome, success = self._classify(action, events)
        events["outcome"] = outcome
        events["success"] = bool(success)
        events["step_index"] = int(before_step)
        self.step_index = before_step + 1
        return {"frame": self.render(), "sensors": self.sensors(), "events": events}

    def _push(self) -> dict:
        """Extended action 8 (see module docstring / task spec)."""
        events: dict[str, Any] = {
            "action_id": PUSH,
            "action_name": "push",
            "effector_delta": [0.0, 0.0],
        }
        if self.world.attached is not None:
            events["push"] = {
                "track_id": int(self.world.attached),
                "result": "busy_holding",
                "reason": "holding",
            }
            return events
        fx, fy = float(self.world.fx), float(self.world.fy)
        best: Optional[WorldObject] = None
        best_d = float("inf")
        for o in self.world.objects:
            d = math.hypot(o.x - fx, o.y - fy)
            if d <= o.radius + PUSH_RANGE_PAD and d < best_d:
                best, best_d = o, d
        if best is None:
            events["push"] = {
                "track_id": None,
                "result": "missed",
                "reason": "no_object_in_range",
            }
            return events

        o = best
        if best_d > 1e-12:
            ux, uy = (o.x - fx) / best_d, (o.y - fy) / best_d
        else:  # effector exactly at the centre: deterministic +x direction
            ux, uy = 1.0, 0.0
        old_x, old_y = float(o.x), float(o.y)
        tx = old_x + PUSH_DISTANCE * ux
        ty = old_y + PUSH_DISTANCE * uy
        info: dict[str, Any] = {
            "track_id": int(o.track_id),
            "result": "blocked",
            "reason": None,
            "from": [old_x, old_y],
            "to": [old_x, old_y],
            "attempted_to": [float(tx), float(ty)],
            "dx": 0.0,
            "dy": 0.0,
            "effector_distance": float(best_d),
        }
        lo, hi = center_bounds(o.radius)
        if not (lo - 1e-9 <= tx <= hi + 1e-9 and lo - 1e-9 <= ty <= hi + 1e-9):
            info["reason"] = "boundary"
            events["push"] = info
            return events
        tx = clamp(tx, lo, hi)
        ty = clamp(ty, lo, hi)
        for other in self.world.objects:
            if other is o:
                continue
            need = EXTENT_FACTOR * (o.radius + other.radius) + GAP
            if math.hypot(tx - other.x, ty - other.y) < need - 1e-9:
                info["reason"] = "overlap"
                events["push"] = info
                return events

        o.x, o.y = float(tx), float(ty)
        info.update(
            result="moved",
            reason=None,
            to=[float(o.x), float(o.y)],
            dx=float(o.x - old_x),
            dy=float(o.y - old_y),
        )
        events["push"] = info
        return events

    def _rotate(self) -> dict:
        """Extended action 9: rotate the held object by +30 degrees."""
        events: dict[str, Any] = {
            "action_id": ROTATE,
            "action_name": "rotate",
            "effector_delta": [0.0, 0.0],
        }
        if self.world.attached is None:
            events["rotate"] = {
                "track_id": None,
                "result": "no_object_held",
                "from_angle": None,
                "to_angle": None,
            }
            return events
        o = self.world.get(self.world.attached)
        old_angle = float(o.angle)
        new_angle = float((old_angle + ROTATE_STEP) % 360.0)
        o.angle = new_angle
        events["rotate"] = {
            "track_id": int(o.track_id),
            "result": "rotated",
            "from_angle": old_angle,
            "to_angle": new_angle,
        }
        return events

    @staticmethod
    def _classify(action: int, events: Mapping[str, Any]) -> tuple[str, bool]:
        """Reduce an event dict to ``(outcome, success)``."""
        if action == NOOP:
            return "noop", True
        if action in MOVE_DELTAS:
            delta = events.get("effector_delta", [0.0, 0.0])
            moved = any(abs(float(v)) > 1e-12 for v in delta)
            return ("moved", True) if moved else ("blocked", False)
        if action == GRASP:
            result = str(events["grasp"]["result"])
            return result, result in ("attached", "released")
        if action in (GROW, SHRINK):
            resize = events["resize"]
            if isinstance(resize, dict):
                return ("grown" if action == GROW else "shrunk"), True
            return str(resize), False
        if action == PUSH:
            result = str(events["push"]["result"])
            return result, result == "moved"
        result = str(events["rotate"]["result"])
        return result, result == "rotated"

    # -- external appearance / scene events -------------------------------
    def set_background(self, bg: Any) -> None:
        """Change the background appearance only (no object identity change).

        ``bg`` may be a ``BG_RGB`` name, an ``(r, g, b)`` tuple, or a
        ``(name, (r, g, b))`` pair for a novel named background.
        """
        name, rgb = normalize_background(bg)
        self.world.bg_name = name
        self.world.bg_rgb = rgb

    def add_occluder(
        self, x0: int, y0: int, x1: int, y1: int, rgb: Any
    ) -> None:
        """Append an occluding rectangle (pixel rect, x1/y1 exclusive)."""
        rect = _normalize_occluder((x0, y0, x1, y1, rgb))
        self.world.occluders.append(rect)

    def set_occluders(self, occluders: Iterable[Any]) -> None:
        """Replace all occluders atomically (validated before assignment)."""
        rects = [_normalize_occluder(r) for r in occluders]
        self.world.occluders = rects

    def clear_occluders(self) -> None:
        self.world.occluders = []

    def spawn_object(
        self,
        color: str,
        shape: str,
        radius: int,
        x: float,
        y: float,
        angle: float = 0.0,
        track_id: Optional[int] = None,
    ) -> Optional[int]:
        """Spawn an object; return its track_id, or ``None`` when invalid.

        Invalid means: unknown colour/shape, radius outside
        ``MIN_RADIUS..MAX_RADIUS``, non-finite coordinates, centre outside the
        radius-specific ``center_bounds``, overlap with an existing object, or
        a duplicate / invalid explicit ``track_id``.  On ``None`` the state is
        left untouched.
        """
        if not isinstance(color, str) or color not in COLOR_RGB:
            return None
        if not isinstance(shape, str) or shape not in SHAPES:
            return None
        if not _is_int(radius) or not (MIN_RADIUS <= int(radius) <= MAX_RADIUS):
            return None
        radius = int(radius)
        for v in (x, y, angle):
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                return None
            if not math.isfinite(float(v)):
                return None
        x, y, angle = float(x), float(y), float(angle) % 360.0
        lo, hi = center_bounds(radius)
        if not (lo <= x <= hi and lo <= y <= hi):
            return None
        for other in self.world.objects:
            need = EXTENT_FACTOR * (radius + other.radius) + GAP
            if math.hypot(x - other.x, y - other.y) < need - 1e-9:
                return None
        if track_id is None:
            tid = int(self._next_track_id)
        else:
            if not _is_int(track_id) or int(track_id) < 0:
                return None
            tid = int(track_id)
            if any(int(o.track_id) == tid for o in self.world.objects):
                return None
        obj = WorldObject(
            track_id=tid,
            shape=shape,
            color=color,
            radius=radius,
            x=x,
            y=y,
            rgb=tuple(int(c) for c in COLOR_RGB[color]),
            angle=angle,
        )
        self.world.objects.append(obj)
        self._next_track_id = max(int(self._next_track_id), tid + 1)
        return tid

    def remove_object(self, track_id: int) -> bool:
        """Remove an object; releases ``attached`` if it was the held object."""
        if not _is_int(track_id):
            return False
        tid = int(track_id)
        for i, o in enumerate(self.world.objects):
            if int(o.track_id) == tid:
                del self.world.objects[i]
                if self.world.attached == tid:
                    self.world.attached = None
                return True
        return False


# ---------------------------------------------------------------------------
# Paired counterfactual intervention (shared initial state, two action tapes)
# ---------------------------------------------------------------------------
def paired_intervention(
    initial: InteractiveEnv,
    actions_a: Sequence[int],
    actions_b: Sequence[int],
) -> dict:
    """Roll out two action sequences from clones of the same initial env.

    The env does not know which branch is "treatment".  Returned structure::

        {
          "initial_frame": uint8 (80,80,3),  # byte-identical to both frames[0]
          "initial_sensors": float32 (3,),
          "initial_truth": dict,
          "actions_a": [...], "actions_b": [...],
          "a": branch, "b": branch,
          "branches": [branch_a, branch_b],
        }

    Each branch is ``{"name", "actions", "frames", "sensors", "events",
    "truth"}`` with ``len(frames) == len(sensors) == len(truth) ==
    len(actions) + 1`` and ``len(events) == len(actions)``.  The ``initial``
    env itself is not modified.
    """
    actions_a = list(actions_a)
    actions_b = list(actions_b)
    initial_frame = initial.render()
    initial_sensors = initial.sensors()
    initial_truth = initial.truth()

    def _rollout(name: str, actions: list) -> dict:
        env = initial.clone()
        frames = [env.render()]
        sensors = [env.sensors()]
        truth = [env.truth()]
        events: list[dict] = []
        for a in actions:
            out = env.step(a)
            frames.append(out["frame"])
            sensors.append(out["sensors"])
            events.append(out["events"])
            truth.append(env.truth())
        return {
            "name": name,
            "actions": list(actions),
            "frames": frames,
            "sensors": sensors,
            "events": events,
            "truth": truth,
        }

    branch_a = _rollout("a", actions_a)
    branch_b = _rollout("b", actions_b)
    return {
        "initial_frame": initial_frame,
        "initial_sensors": initial_sensors,
        "initial_truth": initial_truth,
        "actions_a": list(actions_a),
        "actions_b": list(actions_b),
        "a": branch_a,
        "b": branch_b,
        "branches": [branch_a, branch_b],
    }


__all__ = [
    "R1_ACTION_NAMES",
    "N_R1_ACTIONS",
    "PUSH",
    "ROTATE",
    "PUSH_DISTANCE",
    "PUSH_RANGE_PAD",
    "ROTATE_STEP",
    "STATE_SCHEMA",
    "InteractiveEnv",
    "normalize_background",
    "paired_intervention",
]
