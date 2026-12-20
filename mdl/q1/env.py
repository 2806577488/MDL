"""Q1 shape-identifiability interaction extension.

Adds one additive action to the preserved R3 InteractiveEnv:
  id 10 "roll": a generic nudge whose visible displacement depends on the
  object's silhouette (circle 6 px, diamond 4, triangle 3, square 2 by default;
  tries +x then -x, otherwise blocked).  Nothing in the learner-visible signals
  names the shape; the displacement is simply an observable action result.

This primitive is introduced only after the identifiability audit found that
the old R3 actions gave shape almost no behavioural consequence other than
rotation rendering.  All old actions and World physics remain untouched.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..r1.env import InteractiveEnv, R1_ACTION_NAMES, N_R1_ACTIONS
from ..world import CANVAS, World, center_bounds, clamp

ROLL = 10
Q1_ACTION_NAMES = tuple(R1_ACTION_NAMES) + ("roll",)
N_Q1_ACTIONS = len(Q1_ACTION_NAMES)
ROLL_PX = {"circle": 6.0, "diamond": 4.0, "triangle": 3.0, "square": 2.0}


class Q1Env(InteractiveEnv):
    def __init__(self, world: World, episode_id: str = "q1-episode", step_index: int = 0, lighting: float = 1.0, light_bias: float = 0.0):
        super().__init__(world, episode_id=episode_id, step_index=step_index)
        self.lighting = float(lighting)
        self.light_bias = float(light_bias)

    def clone(self) -> "Q1Env":
        other = Q1Env(self.world.clone(), episode_id=self.episode_id, step_index=self.step_index, lighting=self.lighting, light_bias=self.light_bias)
        other._next_track_id = self._next_track_id
        return other

    def render(self) -> np.ndarray:
        base = self.world.render()
        if self.lighting == 1.0 and self.light_bias == 0.0:
            return base
        arr = base.astype(np.float32) * self.lighting + self.light_bias
        return np.clip(arr, 0, 255).astype(np.uint8)

    def _roll(self) -> dict:
        events: dict = {"action_id": ROLL, "action_name": "roll", "roll": {"result": "missed"}}
        if not self.world.objects:
            return events
        eff = (self.world.fx, self.world.fy)
        o = min(self.world.objects, key=lambda q: (q.x - eff[0]) ** 2 + (q.y - eff[1]) ** 2)
        dx_abs = float(ROLL_PX.get(o.shape, 2.0))
        lo, hi = center_bounds(o.radius)
        chosen = None
        for sign in (1.0, -1.0):
            nx = float(clamp(o.x + sign * dx_abs, lo, hi))
            actual = nx - o.x
            if abs(actual) < 1e-6:
                continue
            if o.track_id == self.world.attached:
                nfx = self.world.fx + actual
                if not (0.0 <= nfx <= CANVAS - 1):
                    continue
            # avoid moving into another object
            ok = True
            for other in self.world.objects:
                if other is o:
                    continue
                from ..world import EXTENT_FACTOR, GAP
                if ((nx - other.x) ** 2 + (o.y - other.y) ** 2) ** 0.5 < EXTENT_FACTOR * (o.radius + other.radius) + GAP - 1e-9:
                    ok = False
                    break
            if ok:
                chosen = (nx, actual)
                break
        if chosen is None:
            events["roll"] = {"result": "blocked"}
            return events
        nx, actual = chosen
        o.x = nx
        if o.track_id == self.world.attached:
            self.world.fx = float(clamp(self.world.fx + actual, 0.0, CANVAS - 1))
        events["roll"] = {"result": "rolled", "dx": float(actual)}
        return events

    def step(self, action: int) -> dict:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not (0 <= int(action) < N_Q1_ACTIONS):
            raise ValueError(f"action must be an integer in 0..{N_Q1_ACTIONS - 1}, got {action!r}")
        action = int(action)
        if action != ROLL:
            return super().step(action)
        before_step = self.step_index
        old_attached = self.world.attached
        events = self._roll()
        events.setdefault("action_id", ROLL)
        events.setdefault("action_name", "roll")
        events.setdefault("attached_before", old_attached)
        events.setdefault("attached_after", self.world.attached)
        result = events.get("roll", {}).get("result")
        events["outcome"] = result
        events["success"] = bool(result == "rolled")
        events["step_index"] = int(before_step)
        self.step_index = before_step + 1
        return {"frame": self.render(), "sensors": self.sensors(), "events": events}


def visible_event(events: dict) -> dict:
    """Whitelist learner-visible interaction result; never leak track_id/shape/color."""
    out = {k: events[k] for k in ("action_id", "action_name", "outcome", "success", "step_index") if k in events}
    if "roll" in events:
        r = events["roll"]
        out["roll"] = {"result": r.get("result")}
        if r.get("result") == "rolled":
            out["roll"]["dx"] = float(r.get("dx", 0.0))
    return out
