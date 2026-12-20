"""Deterministic toy world used to *generate* experience (oracle side).

Everything in this module is hidden from the learner except what the generator
explicitly writes into the visible dataset.  In particular the action names,
shape/colour vocabulary and the reward/physics rules never appear in
``visible/``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

CANVAS = 80
SHAPES = ("circle", "square", "triangle", "diamond")
COLOR_RGB = {
    "red": (214, 54, 54),
    "blue": (52, 92, 214),
    "green": (52, 160, 84),
    "yellow": (226, 192, 60),
}
COLORS = tuple(COLOR_RGB)
SIZE_RADII = (5, 7, 9)
MIN_RADIUS, MAX_RADIUS = 4, 11
EFFECTOR_SPEED = 2
EFFECTOR_REACH = 2.5
GAP = 3.0
EXTENT_FACTOR = 1.3
BG_RGB = {
    "dark": (24, 26, 32),
    "slate": (92, 96, 110),
    "light": (236, 234, 226),
}

# Visible control signals are one-hot vectors.  The names below live only in
# the oracle legend.
ACTION_NAMES = ("noop", "left", "right", "up", "down", "grasp", "grow", "shrink")
NOOP, LEFT, RIGHT, UP, DOWN, GRASP, GROW, SHRINK = range(8)
N_ACTIONS = len(ACTION_NAMES)
MOVE_DELTAS = {
    LEFT: (-EFFECTOR_SPEED, 0),
    RIGHT: (EFFECTOR_SPEED, 0),
    UP: (0, -EFFECTOR_SPEED),
    DOWN: (0, EFFECTOR_SPEED),
}

ALL_COMBOS = tuple((s, c) for s in SHAPES for c in COLORS)
# Each held-out shape and colour still appears in training, but these four
# shape-colour combinations never do.
HELDOUT_COMBOS = (
    ("circle", "blue"),
    ("square", "red"),
    ("triangle", "yellow"),
    ("diamond", "green"),
)
TRAIN_COMBOS = tuple(c for c in ALL_COMBOS if c not in HELDOUT_COMBOS)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def center_bounds(radius: int) -> tuple[float, float]:
    """Allowed interval for an object's centre coordinate on either axis."""
    e = EXTENT_FACTOR * radius + 2.0
    return e, CANVAS - 1 - e


@dataclass
class WorldObject:
    track_id: int
    shape: str
    color: str
    radius: int
    x: float
    y: float
    rgb: tuple[int, int, int] = (0, 0, 0)
    # Phase 0C optional rendering attribute (degrees).  Zero keeps v0.1 output
    # bit-for-bit identical; physics does not depend on orientation.
    angle: float = 0.0


def _grid():
    if _grid.cache is None:
        ys, xs = np.mgrid[0:CANVAS, 0:CANVAS]
        _grid.cache = (xs.astype(np.float32), ys.astype(np.float32))
    return _grid.cache


_grid.cache = None


def shape_mask(
    shape: str, radius: float, cx: float, cy: float, angle: float = 0.0
) -> np.ndarray:
    """Binary silhouette of a shape.  Pure function of geometry, no randomness."""
    xs, ys = _grid()
    dx = xs - cx
    dy = ys - cy
    r = float(radius)
    if angle % 360.0 != 0.0:
        # Rotate image coordinates into the object's local frame.
        rad = math.radians(float(angle))
        c, s = math.cos(rad), math.sin(rad)
        dx, dy = dx * c + dy * s, -dx * s + dy * c
    if shape == "circle":
        return dx * dx + dy * dy <= r * r
    if shape == "square":
        half = 0.886 * r
        return (np.abs(dx) <= half) & (np.abs(dy) <= half)
    if shape == "triangle":
        top = -1.1 * r
        bottom = 1.1 * r
        t = (dy - top) / (bottom - top)
        halfw = 1.25 * r
        return (dy >= top) & (dy <= bottom) & (np.abs(dx) <= halfw * t + 0.01)
    if shape == "diamond":
        return np.abs(dx) + np.abs(dy) <= 1.18 * r
    if shape == "cross":
        ax, ay = np.abs(dx), np.abs(dy)
        arm, thick = 1.05 * r, 0.36 * r
        return ((ax <= thick) & (ay <= arm)) | ((ay <= thick) & (ax <= arm))
    if shape == "hexagon":
        R = 1.08 * r
        ay = np.abs(dy)
        return (ay <= 0.8660254 * R) & (np.abs(dx) <= R - ay / 1.7320508)
    raise ValueError(f"unknown shape: {shape!r}")


@dataclass
class World:
    """A stateful 2-D world.

    The effector is a point (its position is exposed as a sensor).  Actions
    move it; ``grasp`` toggles attachment to a contacted object; while attached,
    linear moves carry the object; ``grow``/``shrink`` resize the held object.
    Objects do not move on their own and never appear or disappear in v0.
    """

    objects: list[WorldObject] = field(default_factory=list)
    fx: float = 0.0
    fy: float = 0.0
    attached: Optional[int] = None
    bg_name: str = "dark"
    bg_rgb: tuple[int, int, int] = BG_RGB["dark"]
    # Optional occluding rectangles drawn on top of objects (Phase 0C G2).
    # Each entry is (x0, y0, x1, y1, (r, g, b)), with x1/y1 exclusive.
    occluders: list[tuple[int, int, int, int, tuple[int, int, int]]] = field(
        default_factory=list
    )

    def clone(self) -> "World":
        return copy.deepcopy(self)

    def get(self, track_id: int) -> WorldObject:
        for o in self.objects:
            if o.track_id == track_id:
                return o
        raise KeyError(track_id)

    # -- geometry ---------------------------------------------------------
    def in_bounds(self, o: WorldObject) -> bool:
        lo, hi = center_bounds(o.radius)
        return lo <= o.x <= hi and lo <= o.y <= hi

    def fits_resize(self, target: WorldObject, new_radius: int) -> bool:
        if not (MIN_RADIUS <= new_radius <= MAX_RADIUS):
            return False
        lo, hi = center_bounds(new_radius)
        if not (lo <= target.x <= hi and lo <= target.y <= hi):
            return False
        for other in self.objects:
            if other is target:
                continue
            need = EXTENT_FACTOR * (new_radius + other.radius) + GAP
            if math.hypot(target.x - other.x, target.y - other.y) < need:
                return False
        return True

    def is_valid_state(self) -> bool:
        """No overlap, all objects inside their margins, effector in canvas."""
        if not (0 <= self.fx <= CANVAS - 1 and 0 <= self.fy <= CANVAS - 1):
            return False
        for i, a in enumerate(self.objects):
            if not self.in_bounds(a):
                return False
            for b in self.objects[i + 1 :]:
                need = EXTENT_FACTOR * (a.radius + b.radius) + GAP
                if math.hypot(a.x - b.x, a.y - b.y) < need - 1e-9:
                    return False
        return True

    # -- dynamics ---------------------------------------------------------
    def step(self, action: int) -> dict:
        if action not in range(N_ACTIONS):
            raise ValueError(f"action must be in 0..{N_ACTIONS - 1}")
        events: dict = {"action_id": action, "action_name": ACTION_NAMES[action]}
        old_attached = self.attached

        if action in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[action]
            old_fx, old_fy = self.fx, self.fy
            self.fx = clamp(self.fx + dx, 0.0, CANVAS - 1.0)
            self.fy = clamp(self.fy + dy, 0.0, CANVAS - 1.0)
            actual = (self.fx - old_fx, self.fy - old_fy)
            events["effector_delta"] = [actual[0], actual[1]]
            if self.attached is not None:
                o = self.get(self.attached)
                lo, hi = center_bounds(o.radius)
                nx = clamp(o.x + actual[0], lo, hi)
                ny = clamp(o.y + actual[1], lo, hi)
                actual_obj = (nx - o.x, ny - o.y)
                o.x, o.y = nx, ny
                events["carried"] = [self.attached, actual_obj[0], actual_obj[1]]
        elif action == GRASP:
            if self.attached is None:
                cands = [
                    o
                    for o in self.objects
                    if math.hypot(o.x - self.fx, o.y - self.fy)
                    <= o.radius + EFFECTOR_REACH
                ]
                if cands:
                    o = min(cands, key=lambda q: math.hypot(q.x - self.fx, q.y - self.fy))
                    self.attached = o.track_id
                    events["grasp"] = {"track_id": o.track_id, "result": "attached"}
                else:
                    events["grasp"] = {"track_id": None, "result": "missed"}
            else:
                tid = self.attached
                self.attached = None
                events["grasp"] = {"track_id": tid, "result": "released"}
        elif action in (GROW, SHRINK):
            if self.attached is None:
                events["resize"] = "no_object_held"
            else:
                o = self.get(self.attached)
                nr = o.radius + (1 if action == GROW else -1)
                if self.fits_resize(o, nr):
                    old_r = o.radius
                    o.radius = nr
                    events["resize"] = {"track_id": o.track_id, "from": old_r, "to": nr}
                else:
                    events["resize"] = "blocked"
        else:  # NOOP
            events["effector_delta"] = [0.0, 0.0]

        events["attached_before"] = old_attached
        events["attached_after"] = self.attached
        return events

    # -- rendering / truth ------------------------------------------------
    def render(self) -> np.ndarray:
        img = np.empty((CANVAS, CANVAS, 3), dtype=np.uint8)
        img[:, :] = self.bg_rgb
        xs, ys = _grid()
        for o in self.objects:
            m = shape_mask(o.shape, o.radius, o.x, o.y, o.angle)
            img[m] = o.rgb
        for x0, y0, x1, y1, rgb in self.occluders:
            img[y0:y1, x0:x1] = rgb
        return img

    def effector_sensor(self) -> list[float]:
        return [round(self.fx / (CANVAS - 1), 6), round(self.fy / (CANVAS - 1), 6)]

    def object_truth(self, unseen_combos: set[tuple[str, str]]) -> list[dict]:
        out = []
        for o in self.objects:
            out.append(
                {
                    "track_id": o.track_id,
                    "shape": o.shape,
                    "color": o.color,
                    "radius": o.radius,
                    "position": [
                        round(o.x / (CANVAS - 1), 6),
                        round(o.y / (CANVAS - 1), 6),
                    ],
                    "rgb": list(o.rgb),
                    "combo_unseen_in_train": (o.shape, o.color) in unseen_combos,
                }
            )
        return out

    def relation_truth(self) -> list[dict]:
        rels: list[dict] = []
        for o in self.objects:
            d = math.hypot(o.x - self.fx, o.y - self.fy)
            if d <= o.radius + EFFECTOR_REACH:
                rels.append({"type": "contact_effector", "target": o.track_id})
            if self.attached == o.track_id:
                rels.append({"type": "holding", "target": o.track_id})
        for i, a in enumerate(self.objects):
            for b in self.objects[i + 1 :]:
                d = math.hypot(a.x - b.x, a.y - b.y)
                # "adjacent": visual gap between the two extents <= 4 px.
                gap = d - EXTENT_FACTOR * (a.radius + b.radius)
                if gap <= 4.0:
                    rels.append(
                        {
                            "type": "adjacent",
                            "source": a.track_id,
                            "target": b.track_id,
                            "extent_gap_px": round(gap, 3),
                        }
                    )
        return rels


def contact_snapshot(world: World) -> list[tuple[int, float]]:
    return [
        (o.track_id, math.hypot(o.x - world.fx, o.y - world.fy))
        for o in world.objects
    ]
