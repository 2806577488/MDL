"""Tests for R3: InteractiveEnv (mdl/r1/env.py) and continuous experience streams (mdl/r1/experience.py)."""

from __future__ import annotations

import copy
import json
import math
import random
import unittest
from pathlib import Path

import numpy as np

from mdl.r1 import experience as exp
from mdl.r1.env import (
    N_R1_ACTIONS,
    PUSH,
    R1_ACTION_NAMES,
    ROTATE,
    InteractiveEnv,
    paired_intervention,
)
from mdl.world import (
    BG_RGB,
    CANVAS,
    COLORS,
    COLOR_RGB,
    EXTENT_FACTOR,
    GAP,
    SHAPES,
    SIZE_RADII,
    World,
    WorldObject,
    center_bounds,
)


def make_env(
    *,
    attached: bool = False,
    shape: str = "circle",
    color: str = "red",
    radius: int = 7,
    x: float = 45.0,
    y: float = 40.0,
    fx: float = 37.0,
    fy: float = 40.0,
    angle: float = 0.0,
    bg: str = "dark",
    extra_objects: tuple = (),
    step_index: int = 0,
) -> InteractiveEnv:
    obj = WorldObject(
        track_id=1,
        shape=shape,
        color=color,
        radius=radius,
        x=x,
        y=y,
        rgb=COLOR_RGB[color],
        angle=angle,
    )
    world = World(
        objects=[obj, *extra_objects],
        fx=fx,
        fy=fy,
        attached=1 if attached else None,
        bg_name=bg,
        bg_rgb=BG_RGB[bg],
    )
    return InteractiveEnv(world, episode_id="unit-test", step_index=step_index)


def _without_step(state: dict) -> dict:
    out = copy.deepcopy(state)
    out.pop("step_index", None)
    return out


def _truth_no_step(truth: dict) -> dict:
    return {k: v for k, v in truth.items() if k != "step_index"}


def _walk_items(obj, path=""):
    """Yield (key_or_None, value, path) for a nested dict/list structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v, f"{path}/{k}"
            yield from _walk_items(v, f"{path}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_items(v, f"{path}[{i}]")


class ActionSpaceAndDynamicsTests(unittest.TestCase):
    def test_action_space_constants(self):
        self.assertEqual(
            tuple(R1_ACTION_NAMES),
            (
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
            ),
        )
        self.assertEqual(N_R1_ACTIONS, 10)
        self.assertEqual((PUSH, ROTATE), (8, 9))
        self.assertEqual(R1_ACTION_NAMES[PUSH], "push")
        self.assertEqual(R1_ACTION_NAMES[ROTATE], "rotate")

    def test_step_return_contract_and_step_index(self):
        env = make_env(step_index=3)
        out = env.step(0)
        self.assertEqual(set(out.keys()), {"frame", "sensors", "events"})
        frame = out["frame"]
        self.assertIsInstance(frame, np.ndarray)
        self.assertEqual(frame.shape, (80, 80, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertTrue(np.array_equal(frame, env.render()))
        sensors = out["sensors"]
        self.assertEqual(sensors.shape, (3,))
        self.assertEqual(sensors.dtype, np.float32)
        self.assertAlmostEqual(float(sensors[0]), 37.0 / 79.0, places=6)
        self.assertAlmostEqual(float(sensors[1]), 40.0 / 79.0, places=6)
        self.assertEqual(float(sensors[2]), 0.0)
        ev = out["events"]
        self.assertEqual(ev["action_id"], 0)
        self.assertEqual(ev["action_name"], "noop")
        self.assertEqual(ev["outcome"], "noop")
        self.assertTrue(ev["success"])
        self.assertIsNone(ev["attached_before"])
        self.assertIsNone(ev["attached_after"])
        self.assertEqual(ev["step_index"], 3)
        self.assertEqual(env.step_index, 4)
        out2 = env.step(1)
        self.assertEqual(out2["events"]["step_index"], 4)
        self.assertEqual(env.step_index, 5)
        self.assertEqual(env.truth()["step_index"], 5)

    def test_grasp_carry_release_and_holding_sensor(self):
        env = make_env()
        self.assertEqual(float(env.sensors()[2]), 0.0)
        out = env.step(5)  # grasp
        self.assertEqual(out["events"]["grasp"], {"track_id": 1, "result": "attached"})
        self.assertEqual(out["events"]["outcome"], "attached")
        self.assertTrue(out["events"]["success"])
        self.assertEqual(out["events"]["attached_before"], None)
        self.assertEqual(out["events"]["attached_after"], 1)
        self.assertEqual(float(out["sensors"][2]), 1.0)
        self.assertEqual(float(env.sensors()[2]), 1.0)
        self.assertEqual(env.truth()["attached"], 1)

        out = env.step(2)  # right, carrying the held object
        self.assertEqual(env.world.fx, 39.0)
        self.assertAlmostEqual(env.world.get(1).x, 47.0)
        self.assertEqual(out["events"]["outcome"], "moved")
        self.assertTrue(out["events"]["success"])
        self.assertEqual(out["events"]["carried"][0], 1)
        self.assertAlmostEqual(out["events"]["carried"][1], 2.0)
        self.assertAlmostEqual(out["events"]["carried"][2], 0.0)
        truth_obj = env.truth()["objects"][0]
        self.assertAlmostEqual(truth_obj["x"], 47.0)
        self.assertAlmostEqual(truth_obj["y"], 40.0)
        self.assertEqual(float(env.sensors()[2]), 1.0)

        out = env.step(5)  # release
        self.assertEqual(out["events"]["grasp"], {"track_id": 1, "result": "released"})
        self.assertEqual(out["events"]["outcome"], "released")
        self.assertTrue(out["events"]["success"])
        self.assertIsNone(out["events"]["attached_after"])
        self.assertEqual(float(out["sensors"][2]), 0.0)
        self.assertIsNone(env.truth()["attached"])

        # Released: a later move no longer carries the object.
        env.step(2)
        self.assertEqual(env.world.fx, 41.0)
        self.assertAlmostEqual(env.world.get(1).x, 47.0)

    def test_same_seed_sequence_is_deterministic(self):
        e1 = InteractiveEnv.make_single_object(7)
        e2 = InteractiveEnv.make_single_object(7)
        self.assertTrue(np.array_equal(e1.render(), e2.render()))
        self.assertTrue(np.array_equal(e1.sensors(), e2.sensors()))
        self.assertEqual(e1.state_dict(), e2.state_dict())
        for a in (0, 1, 2, 5, 6, 9, 8, 3, 4, 5, 7, 9):
            o1 = e1.step(a)
            o2 = e2.step(a)
            self.assertTrue(np.array_equal(o1["frame"], o2["frame"]))
            self.assertTrue(np.array_equal(o1["sensors"], o2["sensors"]))
            self.assertEqual(o1["events"], o2["events"])
        self.assertEqual(e1.state_dict(), e2.state_dict())

    def test_invalid_actions_raise_and_leave_state_unchanged(self):
        env = make_env()
        before = copy.deepcopy(env.state_dict())
        frame = env.render()
        for bad in (10, -1, 100, 1.0, "push", None, True, False, [8], 8.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    env.step(bad)
                self.assertEqual(env.state_dict(), before)
                self.assertTrue(np.array_equal(env.render(), frame))
                self.assertEqual(env.step_index, 0)
        # numpy integer action ids are accepted like plain ints.
        out = env.step(np.int64(0))
        self.assertEqual(out["events"]["action_name"], "noop")


class ExtendedActionTests(unittest.TestCase):
    def test_push_moves_object_4px_along_effector_to_object_direction(self):
        env = make_env()
        before = env.render()
        out = env.step(PUSH)
        ev = out["events"]
        self.assertEqual(ev["action_id"], 8)
        self.assertEqual(ev["action_name"], "push")
        p = ev["push"]
        self.assertEqual(p["result"], "moved")
        self.assertEqual(p["track_id"], 1)
        self.assertIsNone(p["reason"])
        self.assertAlmostEqual(env.world.get(1).x, 49.0)
        self.assertAlmostEqual(env.world.get(1).y, 40.0)
        self.assertAlmostEqual(p["dx"], 4.0)
        self.assertAlmostEqual(p["dy"], 0.0)
        self.assertEqual(ev["outcome"], "moved")
        self.assertTrue(ev["success"])
        self.assertIsNone(env.world.attached)
        # The effector itself does not move on push.
        self.assertEqual(env.world.fx, 37.0)
        self.assertEqual(env.world.fy, 40.0)
        self.assertFalse(np.array_equal(before, out["frame"]))
        self.assertTrue(np.array_equal(out["frame"], env.render()))
        self.assertTrue(env.world.is_valid_state())

    def test_push_moves_along_diagonal_direction(self):
        # Effector below-left of the object: push moves along the diagonal.
        env = make_env(x=44.0, y=47.0, fx=40.0, fy=40.0)
        o = env.world.get(1)
        d = math.hypot(o.x - env.world.fx, o.y - env.world.fy)
        self.assertLessEqual(d, o.radius + 3.0)
        out = env.step(PUSH)
        self.assertEqual(out["events"]["push"]["result"], "moved")
        self.assertAlmostEqual(o.x, 44.0 + 4.0 * (44.0 - 40.0) / d)
        self.assertAlmostEqual(o.y, 47.0 + 4.0 * (47.0 - 40.0) / d)
        self.assertAlmostEqual(math.hypot(o.x - 44.0, o.y - 47.0), 4.0)

    def test_push_missed_when_no_object_in_range(self):
        env = make_env(fx=10.0, fy=10.0)
        before = env.render()
        truth0 = env.truth()
        out = env.step(PUSH)
        ev = out["events"]
        self.assertEqual(ev["push"]["result"], "missed")
        self.assertIsNone(ev["push"]["track_id"])
        self.assertEqual(ev["outcome"], "missed")
        self.assertFalse(ev["success"])
        self.assertEqual(ev["action_id"], 8)
        self.assertTrue(np.array_equal(before, out["frame"]))
        self.assertEqual(_truth_no_step(env.truth()), _truth_no_step(truth0))

    def test_push_blocked_by_boundary(self):
        lo, hi = center_bounds(7)
        env = make_env(x=hi, y=40.0, fx=60.0, fy=40.0)
        self.assertTrue(env.world.is_valid_state())
        before = env.render()
        truth0 = env.truth()
        out = env.step(PUSH)
        p = out["events"]["push"]
        self.assertEqual(p["result"], "blocked")
        self.assertEqual(p["reason"], "boundary")
        self.assertEqual(p["track_id"], 1)
        self.assertEqual(out["events"]["outcome"], "blocked")
        self.assertFalse(out["events"]["success"])
        self.assertEqual(env.world.get(1).x, hi)
        self.assertTrue(np.array_equal(before, out["frame"]))
        self.assertEqual(_truth_no_step(env.truth()), _truth_no_step(truth0))

    def test_push_blocked_by_overlap_with_other_object(self):
        other = WorldObject(
            track_id=2,
            shape="circle",
            color="blue",
            radius=5,
            x=49.0,
            y=40.0,
            rgb=COLOR_RGB["blue"],
        )
        env = make_env(
            radius=5, x=30.0, y=40.0, fx=25.0, fy=40.0, extra_objects=(other,)
        )
        self.assertTrue(env.world.is_valid_state())
        # Pushing object 1 by +4 would leave a 15 px centre distance, below the
        # required 1.3*(5+5)+3 = 16 px.
        need = EXTENT_FACTOR * (5 + 5) + GAP
        self.assertLess(19.0 - 4.0, need)
        self.assertGreaterEqual(19.0, need)
        before = env.render()
        out = env.step(PUSH)
        p = out["events"]["push"]
        self.assertEqual(p["result"], "blocked")
        self.assertEqual(p["reason"], "overlap")
        self.assertEqual(p["track_id"], 1)
        self.assertEqual(env.world.get(1).x, 30.0)
        self.assertEqual(env.world.get(2).x, 49.0)
        self.assertTrue(np.array_equal(before, out["frame"]))
        self.assertFalse(out["events"]["success"])

    def test_push_busy_holding_is_recorded_and_state_unchanged(self):
        env = make_env(attached=True)
        before_state = env.state_dict()
        before_frame = env.render()
        out = env.step(PUSH)
        ev = out["events"]
        self.assertEqual(ev["push"]["result"], "busy_holding")
        self.assertEqual(ev["push"]["track_id"], 1)
        self.assertEqual(ev["outcome"], "busy_holding")
        self.assertFalse(ev["success"])
        self.assertEqual(ev["action_name"], "push")
        self.assertEqual(ev["attached_before"], 1)
        self.assertEqual(ev["attached_after"], 1)
        self.assertEqual(_without_step(env.state_dict()), _without_step(before_state))
        self.assertTrue(np.array_equal(before_frame, out["frame"]))

    def test_push_selects_nearest_object_in_range(self):
        near = WorldObject(
            track_id=1, shape="circle", color="red", radius=4,
            x=46.8, y=40.0, rgb=COLOR_RGB["red"],
        )
        farther = WorldObject(
            track_id=2, shape="circle", color="blue", radius=4,
            x=33.3, y=40.0, rgb=COLOR_RGB["blue"],
        )
        world = World(
            objects=[near, farther], fx=40.0, fy=40.0, attached=None,
            bg_name="dark", bg_rgb=BG_RGB["dark"],
        )
        env = InteractiveEnv(world, episode_id="nearest")
        self.assertTrue(world.is_valid_state())
        self.assertLess(abs(33.3 - 40.0), abs(46.8 - 40.0))
        out = env.step(PUSH)
        p = out["events"]["push"]
        self.assertEqual(p["result"], "moved")
        self.assertEqual(p["track_id"], 2)
        self.assertAlmostEqual(farther.x, 29.3)
        self.assertEqual(near.x, 46.8)

    def test_rotate_without_object_held_fails_cleanly(self):
        env = make_env()
        before = env.render()
        truth0 = env.truth()
        out = env.step(ROTATE)
        ev = out["events"]
        self.assertEqual(ev["action_id"], 9)
        self.assertEqual(ev["action_name"], "rotate")
        self.assertEqual(ev["rotate"]["result"], "no_object_held")
        self.assertIsNone(ev["rotate"]["track_id"])
        self.assertEqual(ev["outcome"], "no_object_held")
        self.assertFalse(ev["success"])
        self.assertTrue(np.array_equal(before, out["frame"]))
        self.assertEqual(_truth_no_step(env.truth()), _truth_no_step(truth0))

    def test_rotate_with_held_object_adds_30_degrees_and_wraps(self):
        env = make_env(attached=True, shape="square", angle=0.0)
        before = env.render()
        out = env.step(ROTATE)
        ev = out["events"]
        r = ev["rotate"]
        self.assertEqual(r["result"], "rotated")
        self.assertEqual(r["track_id"], 1)
        self.assertEqual(r["from_angle"], 0.0)
        self.assertEqual(r["to_angle"], 30.0)
        self.assertEqual(ev["outcome"], "rotated")
        self.assertTrue(ev["success"])
        self.assertEqual(env.world.get(1).angle, 30.0)
        self.assertEqual(env.truth()["objects"][0]["angle"], 30.0)
        self.assertFalse(np.array_equal(before, out["frame"]))
        self.assertEqual(env.world.attached, 1)
        self.assertEqual(float(out["sensors"][2]), 1.0)
        # Identity fields are untouched by rotation.
        obj = env.world.get(1)
        self.assertEqual((obj.track_id, obj.shape, obj.color, obj.radius), (1, "square", "red", 7))

        env.step(ROTATE)
        self.assertEqual(env.world.get(1).angle, 60.0)
        env.world.get(1).angle = 330.0
        out = env.step(ROTATE)
        self.assertEqual(out["events"]["rotate"]["from_angle"], 330.0)
        self.assertEqual(out["events"]["rotate"]["to_angle"], 0.0)
        self.assertEqual(env.world.get(1).angle, 0.0)

    def test_grow_shrink_only_work_when_holding(self):
        env = make_env()  # object near but not attached
        truth0 = env.truth()
        for action in (6, 7):
            with self.subTest(action=action):
                before = env.render()
                out = env.step(action)
                ev = out["events"]
                self.assertEqual(ev["resize"], "no_object_held")
                self.assertEqual(ev["outcome"], "no_object_held")
                self.assertFalse(ev["success"])
                self.assertEqual(env.world.get(1).radius, 7)
                self.assertTrue(np.array_equal(before, out["frame"]))
                self.assertEqual(_truth_no_step(env.truth()), _truth_no_step(truth0))

        held = make_env(attached=True, radius=7)
        out = held.step(6)
        self.assertEqual(out["events"]["resize"], {"track_id": 1, "from": 7, "to": 8})
        self.assertEqual(out["events"]["outcome"], "grown")
        self.assertTrue(out["events"]["success"])
        self.assertEqual(held.world.get(1).radius, 8)
        out = held.step(7)
        self.assertEqual(out["events"]["resize"], {"track_id": 1, "from": 8, "to": 7})
        self.assertEqual(out["events"]["outcome"], "shrunk")
        self.assertTrue(out["events"]["success"])
        self.assertEqual(held.world.get(1).radius, 7)

    def test_shrink_blocked_at_min_radius(self):
        env = make_env(attached=True, radius=4)
        before = env.render()
        out = env.step(7)
        self.assertEqual(out["events"]["resize"], "blocked")
        self.assertEqual(out["events"]["outcome"], "blocked")
        self.assertFalse(out["events"]["success"])
        self.assertEqual(env.world.get(1).radius, 4)
        self.assertTrue(np.array_equal(before, out["frame"]))

    def test_grow_blocked_when_new_radius_does_not_fit_bounds(self):
        env = make_env(attached=True, radius=9, x=65.0, y=40.0, fx=58.0, fy=40.0)
        self.assertTrue(env.world.is_valid_state())
        # radius 9 fits up to x=65.3; radius 10 only up to x=64.
        self.assertGreater(65.0, center_bounds(10)[1])
        before = env.render()
        out = env.step(6)
        self.assertEqual(out["events"]["resize"], "blocked")
        self.assertEqual(out["events"]["outcome"], "blocked")
        self.assertFalse(out["events"]["success"])
        self.assertEqual(env.world.get(1).radius, 9)
        self.assertTrue(np.array_equal(before, out["frame"]))


class AppearanceAndExternalEventTests(unittest.TestCase):
    def test_set_background_changes_frame_not_object_identity(self):
        env = make_env()
        f0 = env.render()
        t0 = env.truth()
        s0 = env.sensors()
        env.set_background("light")
        f1 = env.render()
        t1 = env.truth()
        self.assertFalse(np.array_equal(f0, f1))
        self.assertTrue(np.array_equal(f1[0, 0], np.array(BG_RGB["light"], dtype=np.uint8)))
        self.assertEqual(t1["objects"], t0["objects"])
        self.assertEqual(t1["attached"], t0["attached"])
        self.assertEqual(t1["effector"], t0["effector"])
        self.assertEqual(t1["step_index"], t0["step_index"])
        self.assertEqual(t1["bg_name"], "light")
        self.assertEqual(t1["bg_rgb"], list(BG_RGB["light"]))
        self.assertTrue(np.array_equal(env.sensors(), s0))
        self.assertTrue(np.array_equal(f1, env.world.render()))
        # Other named backgrounds as well.
        env.set_background("slate")
        self.assertEqual(env.truth()["bg_name"], "slate")
        self.assertTrue(np.array_equal(env.render()[0, 0], np.array(BG_RGB["slate"], dtype=np.uint8)))

    def test_set_background_rgb_tuple_and_named_pair(self):
        env = make_env()
        t0 = env.truth()
        env.set_background((10, 20, 30))
        t1 = env.truth()
        self.assertEqual(t1["bg_rgb"], [10, 20, 30])
        self.assertEqual(t1["bg_name"], "rgb(10,20,30)")
        self.assertEqual(tuple(int(c) for c in env.render()[0, 0]), (10, 20, 30))
        self.assertEqual(t1["objects"], t0["objects"])
        self.assertTrue(np.array_equal(env.sensors(), make_env().sensors()))

        env.set_background(("dusk", (40, 50, 60)))
        t2 = env.truth()
        self.assertEqual(t2["bg_name"], "dusk")
        self.assertEqual(t2["bg_rgb"], [40, 50, 60])
        self.assertEqual(tuple(int(c) for c in env.render()[0, 0]), (40, 50, 60))
        self.assertEqual(t2["objects"], t0["objects"])

        env.set_background("dark")
        self.assertEqual(env.truth()["bg_name"], "dark")
        self.assertEqual(env.truth()["bg_rgb"], list(BG_RGB["dark"]))

    def test_set_background_invalid_values_are_atomic(self):
        env = make_env()
        env.set_background("light")
        before_state = env.state_dict()
        before_frame = env.render()
        for bad in (
            "nope",
            "custom",
            (1, 2),
            (1, 2, 3, 4),
            (1, 2, 300),
            (1.0, 2, 3),
            ("dusk", (1, 2)),
            ("dusk", (1, 2, 300)),
            ("", (1, 2, 3)),
            None,
            123,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    env.set_background(bad)
                self.assertEqual(env.state_dict(), before_state)
                self.assertTrue(np.array_equal(env.render(), before_frame))

    def test_add_occluder_changes_frame_and_clear_restores(self):
        env = make_env()
        f0 = env.render()
        t0 = env.truth()
        s0 = env.sensors()
        env.add_occluder(30, 30, 50, 50, (255, 0, 255))
        f1 = env.render()
        self.assertFalse(np.array_equal(f0, f1))
        self.assertTrue(np.all(f1[30:50, 30:50] == np.array([255, 0, 255], dtype=np.uint8)))
        outside = np.ones((CANVAS, CANVAS), dtype=bool)
        outside[30:50, 30:50] = False
        self.assertTrue(np.array_equal(f1[outside], f0[outside]))
        t1 = env.truth()
        self.assertEqual(t1["objects"], t0["objects"])
        self.assertEqual(t1["occluders"], [[30, 30, 50, 50, [255, 0, 255]]])
        self.assertTrue(np.array_equal(env.sensors(), s0))
        self.assertEqual(env.step_index, 0)
        env.clear_occluders()
        self.assertTrue(np.array_equal(env.render(), f0))
        self.assertEqual(env.truth()["occluders"], [])

    def test_set_occluders_replaces_and_invalid_updates_are_atomic(self):
        env = make_env()
        env.add_occluder(1, 1, 5, 5, (9, 9, 9))
        env.set_occluders([(0, 0, 10, 10, (1, 2, 3)), (60, 60, 80, 80, (4, 5, 6))])
        self.assertEqual(
            env.truth()["occluders"],
            [[0, 0, 10, 10, [1, 2, 3]], [60, 60, 80, 80, [4, 5, 6]]],
        )
        f = env.render()
        self.assertEqual(tuple(int(c) for c in f[0, 0]), (1, 2, 3))
        self.assertEqual(tuple(int(c) for c in f[79, 79]), (4, 5, 6))
        before = env.state_dict()
        with self.assertRaises(ValueError):
            env.set_occluders([(0, 0, 5, 5, (1, 2, 3)), (5, 5, 5, 9, (1, 2, 3))])
        self.assertEqual(env.state_dict(), before)
        for bad in (
            (-1, 0, 5, 5, (0, 0, 0)),
            (0, 0, 81, 5, (0, 0, 0)),
            (5, 5, 5, 9, (0, 0, 0)),
            (0, 0, 10, 10, (300, 0, 0)),
            (0, 0, 10.5, 10, (0, 0, 0)),
            (0, 0, 10, (0, 0, 0)),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    env.add_occluder(*bad)
                self.assertEqual(env.state_dict(), before)

    def test_spawn_object_adds_renderable_identity(self):
        env = make_env()
        f0 = env.render()
        s0 = env.sensors()
        tid = env.spawn_object("blue", "square", 5, 20.0, 20.0, angle=30.0)
        self.assertEqual(tid, 2)
        self.assertFalse(np.array_equal(f0, env.render()))
        self.assertTrue(env.world.is_valid_state())
        objs = env.truth()["objects"]
        self.assertEqual(len(objs), 2)
        new = [o for o in objs if o["track_id"] == tid][0]
        self.assertEqual(new["shape"], "square")
        self.assertEqual(new["color"], "blue")
        self.assertEqual(new["radius"], 5)
        self.assertAlmostEqual(new["x"], 20.0)
        self.assertAlmostEqual(new["y"], 20.0)
        self.assertEqual(new["angle"], 30.0)
        self.assertEqual(new["rgb"], list(COLOR_RGB["blue"]))
        self.assertTrue(np.array_equal(env.sensors(), s0))

        # Explicit track id, then auto allocation continues past it.
        tid2 = env.spawn_object("green", "triangle", 5, 60.0, 15.0, track_id=40)
        self.assertEqual(tid2, 40)
        tid3 = env.spawn_object("yellow", "diamond", 5, 15.0, 60.0)
        self.assertEqual(tid3, 41)
        self.assertEqual(len(env.truth()["objects"]), 4)
        self.assertTrue(env.world.is_valid_state())

    def test_spawn_object_invalid_inputs_return_none_without_state_change(self):
        env = make_env()
        base = dict(color="blue", shape="square", radius=5, x=20.0, y=20.0, angle=0.0)
        cases = [
            dict(base, color="purple"),
            dict(base, shape="star"),
            dict(base, radius=3),
            dict(base, radius=12),
            dict(base, radius=7.0),
            dict(base, radius=True),
            dict(base, x=-1.0),
            dict(base, x=75.0),
            dict(base, y=70.6),
            dict(base, x=float("nan")),
            dict(base, y=float("inf")),
            dict(base, angle=float("nan")),
            dict(base, angle=True),
            dict(base, x=40.0, y=40.0),  # overlaps object 1 at (45, 40), r=7
            dict(base, track_id=1),  # duplicate track id
            dict(base, track_id=-1),
            dict(base, track_id=1.5),
            dict(base, track_id="2"),
        ]
        before = copy.deepcopy(env.state_dict())
        frame = env.render()
        for case in cases:
            with self.subTest(case=case):
                self.assertIsNone(env.spawn_object(**case))
                self.assertEqual(env.state_dict(), before)
                self.assertTrue(np.array_equal(env.render(), frame))
        # A valid spawn still works afterwards and gets the next auto id.
        self.assertEqual(env.spawn_object(**base), 2)

    def test_remove_object_and_attached_release(self):
        env = make_env()
        f0 = env.render()
        tid = env.spawn_object("blue", "square", 5, 20.0, 20.0)
        self.assertFalse(np.array_equal(f0, env.render()))
        self.assertTrue(env.remove_object(tid))
        self.assertTrue(np.array_equal(env.render(), f0))
        self.assertEqual(len(env.truth()["objects"]), 1)
        self.assertFalse(env.remove_object(tid))
        self.assertFalse(env.remove_object(999))
        self.assertFalse(env.remove_object("2"))
        self.assertFalse(env.remove_object(True))

        held = make_env(attached=True)
        self.assertEqual(float(held.sensors()[2]), 1.0)
        self.assertTrue(held.remove_object(1))
        self.assertIsNone(held.world.attached)
        self.assertEqual(float(held.sensors()[2]), 0.0)
        self.assertIsNone(held.truth()["attached"])
        self.assertEqual(held.truth()["objects"], [])
        out = held.step(ROTATE)
        self.assertEqual(out["events"]["outcome"], "no_object_held")
        self.assertFalse(out["events"]["success"])
        out = held.step(5)
        self.assertEqual(out["events"]["outcome"], "missed")
        self.assertFalse(out["events"]["success"])

    def test_clone_and_state_dict_roundtrip(self):
        env = make_env()
        env.step(5)  # attach
        env.step(2)  # carry right -> object x=47
        env.set_background("light")
        env.add_occluder(0, 0, 10, 10, (9, 8, 7))
        env.spawn_object("blue", "square", 5, 20.0, 20.0)
        snapshot = copy.deepcopy(env.state_dict())
        f_snap = env.render()
        s_snap = env.sensors()

        clone = env.clone()
        self.assertIsNot(clone.world, env.world)
        self.assertIsNot(clone.world.objects[0], env.world.objects[0])
        self.assertEqual(clone.state_dict(), snapshot)
        self.assertTrue(np.array_equal(clone.render(), f_snap))
        self.assertTrue(np.array_equal(clone.sensors(), s_snap))

        clone.set_background("dark")
        self.assertTrue(clone.remove_object(1))
        self.assertNotEqual(clone.state_dict(), snapshot)
        self.assertEqual(env.state_dict(), snapshot)
        self.assertTrue(np.array_equal(env.render(), f_snap))

        restored = InteractiveEnv.from_state_dict(json.loads(json.dumps(env.state_dict())))
        self.assertIsNot(restored.world, env.world)
        self.assertEqual(restored.state_dict(), snapshot)
        self.assertTrue(np.array_equal(restored.render(), f_snap))
        self.assertTrue(np.array_equal(restored.sensors(), s_snap))
        self.assertEqual(env.to_dict(), env.state_dict())

        out_env = env.step(7)  # shrink held object 7 -> 6
        out_restored = restored.step(7)
        self.assertTrue(np.array_equal(out_env["frame"], out_restored["frame"]))
        self.assertTrue(np.array_equal(out_env["sensors"], out_restored["sensors"]))
        self.assertEqual(out_env["events"], out_restored["events"])
        self.assertEqual(env.state_dict(), restored.state_dict())

    def test_truth_contains_full_oracle_state(self):
        env = make_env(shape="triangle", color="green", radius=9, angle=30.0)
        env.step(5)
        truth = env.truth()
        self.assertEqual(truth["episode_id"], "unit-test")
        self.assertEqual(truth["attached"], 1)
        self.assertTrue(truth["holding"])
        self.assertEqual(truth["bg_name"], "dark")
        self.assertEqual(truth["bg_rgb"], list(BG_RGB["dark"]))
        self.assertEqual(truth["occluders"], [])
        obj = truth["objects"][0]
        for key in ("track_id", "shape", "color", "radius", "x", "y", "position", "angle", "rgb"):
            self.assertIn(key, obj)
        self.assertEqual(obj["shape"], "triangle")
        self.assertEqual(obj["color"], "green")
        self.assertEqual(obj["radius"], 9)
        self.assertEqual(obj["angle"], 30.0)
        self.assertEqual(obj["rgb"], list(COLOR_RGB["green"]))
        self.assertEqual(truth["effector"], {"x": 37.0, "y": 40.0, "position": [round(37.0 / 79.0, 6), round(40.0 / 79.0, 6)]})


class MakeSingleObjectTests(unittest.TestCase):
    def test_generated_objects_are_valid_deterministic_and_cover_standard_values(self):
        seen_attached = set()
        seen_colors = set()
        seen_shapes = set()
        seen_radii = set()
        seen_bgs = set()
        seen_angles = set()
        for seed in range(60):
            env = InteractiveEnv.make_single_object(seed)
            self.assertEqual(env.episode_id, f"episode-{seed}")
            self.assertEqual(env.step_index, 0)
            w = env.world
            self.assertEqual(len(w.objects), 1)
            o = w.objects[0]
            self.assertEqual(o.track_id, 1)
            self.assertIn(o.color, COLOR_RGB)
            self.assertIn(o.shape, SHAPES)
            self.assertIn(o.radius, SIZE_RADII)
            self.assertIn(o.angle, (0.0, 30.0))
            self.assertEqual(tuple(o.rgb), COLOR_RGB[o.color])
            self.assertIn(w.bg_name, BG_RGB)
            self.assertEqual(tuple(w.bg_rgb), BG_RGB[w.bg_name])
            lo, hi = center_bounds(o.radius)
            self.assertTrue(lo <= o.x <= hi and lo <= o.y <= hi)
            self.assertTrue(0.0 <= w.fx <= 79.0 and 0.0 <= w.fy <= 79.0)
            self.assertTrue(w.is_valid_state())
            dist = math.hypot(o.x - w.fx, o.y - w.fy)
            self.assertLessEqual(dist, o.radius + 2.5 + 1e-9)  # grasp reachable
            self.assertLessEqual(dist, o.radius + 3.0 + 1e-9)  # push reachable
            if w.attached is not None:
                self.assertEqual(w.attached, 1)
            seen_attached.add(w.attached is not None)
            seen_colors.add(o.color)
            seen_shapes.add(o.shape)
            seen_radii.add(o.radius)
            seen_bgs.add(w.bg_name)
            seen_angles.add(o.angle)
            # Same seed, same env.
            again = InteractiveEnv.make_single_object(seed)
            self.assertEqual(again.state_dict(), env.state_dict())
            self.assertTrue(np.array_equal(again.render(), env.render()))
        self.assertEqual(seen_attached, {False, True})
        self.assertEqual(seen_colors, set(COLORS))
        self.assertEqual(seen_shapes, set(SHAPES))
        self.assertEqual(seen_radii, set(SIZE_RADII))
        self.assertEqual(seen_bgs, set(BG_RGB))
        self.assertEqual(seen_angles, {0.0, 30.0})

    def test_episode_id_override_and_start_attached_prob_only_flips_attachment(self):
        env = InteractiveEnv.make_single_object(3, episode_id="custom")
        self.assertEqual(env.episode_id, "custom")
        env_attached = InteractiveEnv.make_single_object(3, start_attached_prob=1.0)
        env_free = InteractiveEnv.make_single_object(3, start_attached_prob=0.0)
        for seed in range(10):
            a = InteractiveEnv.make_single_object(seed, start_attached_prob=1.0)
            b = InteractiveEnv.make_single_object(seed, start_attached_prob=0.0)
            self.assertEqual(a.world.attached, 1)
            self.assertIsNone(b.world.attached)
            self.assertEqual(a.world.objects, b.world.objects)
            self.assertEqual((a.world.fx, a.world.fy), (b.world.fx, b.world.fy))
            self.assertEqual(a.world.bg_rgb, b.world.bg_rgb)
        self.assertEqual(env_attached.world.objects, env_free.world.objects)
        self.assertEqual(env_attached.world.fx, env_free.world.fx)
        self.assertEqual(env_attached.world.fy, env_free.world.fy)

    def test_effector_is_near_enough_for_grasp_and_push(self):
        moved = 0
        for seed in range(20):
            env = InteractiveEnv.make_single_object(seed)
            if env.world.attached is None:
                probe = env.clone()
                out = probe.step(5)
                self.assertEqual(out["events"]["outcome"], "attached")
            probe = env.clone()
            if probe.world.attached is not None:
                out = probe.step(PUSH)
                self.assertEqual(out["events"]["outcome"], "busy_holding")
            else:
                out = probe.step(PUSH)
                self.assertIn(out["events"]["outcome"], ("moved", "blocked"))
                moved += int(out["events"]["outcome"] == "moved")
        self.assertGreater(moved, 0)

    def test_custom_backgrounds_and_optional_jitter(self):
        names = set()
        for seed in range(30):
            env = InteractiveEnv.make_single_object(
                seed, backgrounds=("dark", ("dusk", (40, 50, 60)))
            )
            names.add(env.world.bg_name)
            if env.world.bg_name == "dusk":
                self.assertEqual(tuple(env.world.bg_rgb), (40, 50, 60))
            else:
                self.assertEqual(env.world.bg_name, "dark")
                self.assertEqual(tuple(env.world.bg_rgb), BG_RGB["dark"])
        self.assertEqual(names, {"dark", "dusk"})
        env = InteractiveEnv.make_single_object(0, backgrounds=((7, 8, 9),))
        self.assertEqual(env.world.bg_name, "rgb(7,8,9)")
        self.assertEqual(tuple(env.world.bg_rgb), (7, 8, 9))
        env = InteractiveEnv.make_single_object(5, color_jitter=5, bg_jitter=3)
        o = env.world.objects[0]
        for a, b in zip(o.rgb, COLOR_RGB[o.color]):
            self.assertLessEqual(abs(a - b), 5)
        for a, b in zip(env.world.bg_rgb, BG_RGB[env.world.bg_name]):
            self.assertLessEqual(abs(a - b), 3)


class PairedInterventionTests(unittest.TestCase):
    def test_shared_initial_frame_then_push_vs_noop_diverges(self):
        env = make_env()
        before = copy.deepcopy(env.state_dict())
        res = paired_intervention(env, [PUSH, 0, 1, 0], [0, 0, 1, 0])
        self.assertEqual(env.state_dict(), before)  # initial env untouched
        a, b = res["a"], res["b"]
        self.assertIs(res["branches"][0], a)
        self.assertIs(res["branches"][1], b)
        self.assertEqual((a["name"], b["name"]), ("a", "b"))
        self.assertTrue(np.array_equal(res["initial_frame"], env.render()))
        self.assertTrue(np.array_equal(res["initial_sensors"], env.sensors()))
        self.assertEqual(res["initial_truth"], env.truth())
        for branch, acts in ((a, [PUSH, 0, 1, 0]), (b, [0, 0, 1, 0])):
            self.assertEqual(branch["actions"], acts)
            self.assertEqual(len(branch["frames"]), len(acts) + 1)
            self.assertEqual(len(branch["sensors"]), len(acts) + 1)
            self.assertEqual(len(branch["events"]), len(acts))
            self.assertEqual(len(branch["truth"]), len(acts) + 1)
            self.assertEqual(branch["frames"][0].dtype, np.uint8)
            self.assertEqual(branch["actions"], res["branches"][0 if branch is a else 1]["actions"])
        # Shared initial frame: byte-identical across both branches.
        self.assertEqual(a["frames"][0].tobytes(), b["frames"][0].tobytes())
        self.assertEqual(a["frames"][0].tobytes(), res["initial_frame"].tobytes())
        self.assertTrue(np.array_equal(a["frames"][0], b["frames"][0]))
        # First action differs (push succeeds, noop does not) -> frames differ.
        self.assertEqual(a["events"][0]["outcome"], "moved")
        self.assertTrue(a["events"][0]["success"])
        self.assertEqual(b["events"][0]["outcome"], "noop")
        self.assertFalse(np.array_equal(a["frames"][1], b["frames"][1]))
        self.assertAlmostEqual(a["truth"][1]["objects"][0]["x"], 49.0)
        self.assertAlmostEqual(b["truth"][1]["objects"][0]["x"], 45.0)
        # Follow-up actions are identical and the effectors stay in lock-step.
        self.assertEqual(a["actions"][1:], b["actions"][1:])
        self.assertEqual(res["actions_a"][1:], res["actions_b"][1:])
        for t in range(1, 5):
            self.assertTrue(np.array_equal(a["sensors"][t], b["sensors"][t]))
        self.assertEqual(a["events"][1:], b["events"][1:])

    def test_failed_rotate_branch_is_recorded_alongside_noop(self):
        env = make_env()  # not holding
        res = paired_intervention(env, [ROTATE, 0, 1], [0, 0, 1])
        a, b = res["a"], res["b"]
        self.assertEqual(a["events"][0]["outcome"], "no_object_held")
        self.assertFalse(a["events"][0]["success"])
        self.assertEqual(b["events"][0]["outcome"], "noop")
        self.assertTrue(b["events"][0]["success"])
        # A failed action leaves the state unchanged: frame/truth equal to noop.
        self.assertTrue(np.array_equal(a["frames"][1], b["frames"][1]))
        self.assertEqual(a["truth"][1], b["truth"][1])
        self.assertEqual(a["actions"][1:], b["actions"][1:])
        self.assertEqual(len(a["events"]), 3)
        self.assertEqual(len(b["events"]), 3)

    def test_rotate_success_vs_push_busy_holding_from_same_attached_state(self):
        env = make_env(attached=True, shape="square", angle=0.0)
        res = paired_intervention(env, [ROTATE, 0, 1], [PUSH, 0, 1])
        a, b = res["a"], res["b"]
        self.assertEqual(a["events"][0]["outcome"], "rotated")
        self.assertTrue(a["events"][0]["success"])
        self.assertEqual(b["events"][0]["outcome"], "busy_holding")
        self.assertFalse(b["events"][0]["success"])
        self.assertEqual(a["truth"][1]["objects"][0]["angle"], 30.0)
        self.assertEqual(b["truth"][1]["objects"][0]["angle"], 0.0)
        self.assertFalse(np.array_equal(a["frames"][1], b["frames"][1]))
        self.assertEqual(a["actions"][1:], [0, 1])
        self.assertEqual(b["actions"][1:], [0, 1])
        for t in range(4):
            self.assertTrue(np.array_equal(a["sensors"][t], b["sensors"][t]))
        self.assertEqual(a["frames"][0].tobytes(), b["frames"][0].tobytes())

    def test_paired_intervention_rejects_invalid_action_without_mutating_initial(self):
        env = make_env()
        before = copy.deepcopy(env.state_dict())
        with self.assertRaises(ValueError):
            paired_intervention(env, [8, 99], [0])
        self.assertEqual(env.state_dict(), before)


class ExperienceTests(unittest.TestCase):
    def test_generate_episode_structure_and_ordering(self):
        ep = exp.generate_episode(5, n_steps=8)
        self.assertEqual(ep["episode_id"], "episode-5")
        self.assertEqual(ep["seed"], 5)
        self.assertEqual(ep["n_steps"], 8)
        for key in exp.LEARNER_KEYS:
            self.assertIn(key, ep)
        self.assertIn("oracle", ep)
        self.assertEqual(ep["actions"].__len__(), 8)
        for i, a in enumerate(ep["actions"]):
            self.assertIsInstance(a, int)
            self.assertTrue(0 <= a < N_R1_ACTIONS)
        self.assertEqual(len(ep["frames"]), 9)
        self.assertEqual(len(ep["sensors"]), 9)
        self.assertEqual(len(ep["events"]), 8)
        self.assertEqual(len(ep["backgrounds"]), 9)
        self.assertEqual(len(ep["background_rgb"]), 9)
        self.assertEqual(len(ep["oracle"]["truth"]), 9)
        self.assertTrue(np.array_equal(ep["initial_frame"], ep["frames"][0]))
        self.assertEqual(ep["initial_frame"].dtype, np.uint8)
        self.assertEqual(ep["oracle"]["initial_truth"], ep["oracle"]["truth"][0])
        self.assertEqual(ep["oracle"]["final_truth"], ep["oracle"]["truth"][-1])
        for t in range(9):
            f = ep["frames"][t]
            self.assertIsInstance(f, np.ndarray)
            self.assertEqual(f.shape, (80, 80, 3))
            self.assertEqual(f.dtype, np.uint8)
            s = ep["sensors"][t]
            self.assertEqual(s.shape, (3,))
            self.assertEqual(s.dtype, np.float32)
            self.assertTrue(np.all(s[:2] >= 0.0) and np.all(s[:2] <= 1.0))
            self.assertIn(float(s[2]), (0.0, 1.0))
            truth = ep["oracle"]["truth"][t]
            self.assertEqual(truth["step_index"], t)
            self.assertEqual(ep["backgrounds"][t], truth["bg_name"])
            self.assertEqual(ep["background_rgb"][t], truth["bg_rgb"])
            self.assertEqual(tuple(int(c) for c in f[0, 0]), tuple(ep["background_rgb"][t]))
            self.assertEqual(bool(float(s[2]) > 0.5), truth["attached"] is not None)
            # sensors are the visible effector position
            self.assertAlmostEqual(float(s[0]), truth["effector"]["position"][0], places=5)
            self.assertAlmostEqual(float(s[1]), truth["effector"]["position"][1], places=5)
        for t in range(8):
            ev = ep["events"][t]
            self.assertEqual(ev["action_id"], ep["actions"][t])
            self.assertEqual(ev["action_name"], R1_ACTION_NAMES[ep["actions"][t]])
            self.assertIn("outcome", ev)
            self.assertIsInstance(ev["success"], bool)
            self.assertEqual(ev["step_index"], t)
            self.assertEqual(bool(float(ep["sensors"][t][2]) > 0.5), ev["attached_before"] is not None)
            self.assertEqual(bool(float(ep["sensors"][t + 1][2]) > 0.5), ev["attached_after"] is not None)
        steps = [c["before_step"] for c in ep["external_changes"]]
        self.assertEqual(steps, sorted(steps))
        self.assertTrue(all(1 <= t <= 7 for t in steps))
        for c in ep["external_changes"]:
            self.assertEqual(c["kind"], "background")
            self.assertEqual(c["to"]["name"], ep["backgrounds"][c["before_step"]])
            self.assertEqual(c["to"]["rgb"], ep["background_rgb"][c["before_step"]])
            self.assertEqual(c["from"]["name"], ep["backgrounds"][c["before_step"] - 1])
        self.assertTrue(exp.check_episode_consistency(ep)["ok"])

    def test_same_seed_is_byte_identically_reproducible(self):
        kwargs = dict(
            n_steps=10,
            backgrounds=("dark", "slate", "light"),
            bg_change_prob=0.6,
            start_attached_prob=0.5,
        )
        ep1 = exp.generate_episode(11, **kwargs)
        ep2 = exp.generate_episode(11, **kwargs)
        self.assertEqual(ep1["episode_id"], ep2["episode_id"])
        self.assertEqual(ep1["actions"], ep2["actions"])
        self.assertEqual(ep1["events"], ep2["events"])
        self.assertEqual(ep1["backgrounds"], ep2["backgrounds"])
        self.assertEqual(ep1["background_rgb"], ep2["background_rgb"])
        self.assertEqual(ep1["external_changes"], ep2["external_changes"])
        self.assertEqual(ep1["oracle"], ep2["oracle"])
        self.assertEqual(len(ep1["frames"]), 11)
        self.assertEqual(ep1["initial_frame"].tobytes(), ep2["initial_frame"].tobytes())
        for t in range(11):
            self.assertEqual(ep1["frames"][t].tobytes(), ep2["frames"][t].tobytes())
            self.assertTrue(np.array_equal(ep1["sensors"][t], ep2["sensors"][t]))
            self.assertEqual(ep1["sensors"][t].dtype, ep2["sensors"][t].dtype)
        # The very next seed is a different episode.
        ep3 = exp.generate_episode(12, **kwargs)
        self.assertFalse(
            all(
                ep3["frames"][t].tobytes() == ep1["frames"][t].tobytes()
                for t in range(11)
            )
        )

    def test_bank_uses_extended_actions_and_records_success_and_failure(self):
        bank = exp.generate_experience_bank(range(20), n_steps=8)
        self.assertEqual(len(bank), 20)
        self.assertEqual([ep["episode_id"] for ep in bank], [f"episode-{s}" for s in range(20)])
        all_actions = [a for ep in bank for a in ep["actions"]]
        self.assertEqual(set(all_actions), set(range(10)))  # all 10 incl. push(8), rotate(9)
        events = [e for ep in bank for e in ep["events"]]
        outcomes = {e["outcome"] for e in events}
        self.assertIn("rotated", outcomes)
        self.assertIn("missed", outcomes)
        self.assertIn("grown", outcomes)
        self.assertTrue(any(e["success"] for e in events))
        self.assertTrue(any(not e["success"] for e in events))
        failures = {e["outcome"] for e in events if not e["success"]}
        self.assertTrue({"blocked", "busy_holding", "missed", "no_object_held"}.issubset(failures))
        # Each episode matches the single-episode generator exactly.
        one = exp.generate_episode(3, n_steps=8)
        for t in range(9):
            self.assertEqual(one["frames"][t].tobytes(), bank[3]["frames"][t].tobytes())
        for ep in bank:
            self.assertTrue(exp.check_episode_consistency(ep)["ok"])

    def test_hold_aware_policy_probabilities_and_support(self):
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[False][5], 0.45)  # grasp
        self.assertAlmostEqual(sum(exp.HOLD_AWARE_PROBS[False][1:5]), 0.20)  # moves
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[False][8], 0.25)  # push
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[False][9], 0.05)  # rotate
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[False][0], 0.05)  # noop
        self.assertEqual(exp.HOLD_AWARE_PROBS[False][6], 0.0)
        self.assertEqual(exp.HOLD_AWARE_PROBS[False][7], 0.0)
        self.assertAlmostEqual(sum(exp.HOLD_AWARE_PROBS[True][1:5]), 0.35)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][6], 0.15)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][7], 0.15)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][9], 0.15)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][8], 0.05)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][0], 0.05)
        self.assertAlmostEqual(exp.HOLD_AWARE_PROBS[True][5], 0.10)

        draws = 20000
        for holding in (False, True):
            rng = random.Random(20261220 + int(holding))
            counts = np.zeros(N_R1_ACTIONS, dtype=np.int64)
            for _ in range(draws):
                counts[exp.hold_aware_action(holding, rng)] += 1
            freqs = counts / float(draws)
            for i, p in enumerate(exp.HOLD_AWARE_PROBS[holding]):
                self.assertAlmostEqual(
                    freqs[i], p, delta=0.02,
                    msg=f"holding={holding} action={R1_ACTION_NAMES[i]}",
                )
            if not holding:
                self.assertEqual(int(counts[6]), 0)
                self.assertEqual(int(counts[7]), 0)
            else:
                self.assertTrue(bool(np.all(counts > 0)))

    def test_background_change_schedule_and_appearance_consistency(self):
        kwargs = dict(n_steps=8, backgrounds=("dark", "slate", "light"))
        ep0 = exp.generate_episode(3, bg_change_prob=0.0, **kwargs)
        ep1 = exp.generate_episode(3, bg_change_prob=1.0, **kwargs)
        self.assertEqual(ep0["external_changes"], [])
        self.assertEqual(len(set(ep0["backgrounds"])), 1)
        self.assertTrue(
            all(rgb == ep0["background_rgb"][0] for rgb in ep0["background_rgb"])
        )
        # p=1.0: a change before every middle step 1..7, always to a different bg.
        self.assertEqual([c["before_step"] for c in ep1["external_changes"]], list(range(1, 8)))
        for c in ep1["external_changes"]:
            self.assertEqual(c["kind"], "background")
            self.assertNotEqual(c["to"]["rgb"], c["from"]["rgb"])
            self.assertNotEqual(c["to"]["name"], c["from"]["name"])
        for t in range(1, 8):
            self.assertNotEqual(ep1["backgrounds"][t], ep1["backgrounds"][t - 1])
            self.assertEqual(ep1["external_changes"][t - 1]["to"]["name"], ep1["backgrounds"][t])
            self.assertEqual(ep1["external_changes"][t - 1]["to"]["rgb"], ep1["background_rgb"][t])
        self.assertEqual(ep1["backgrounds"][8], ep1["backgrounds"][7])
        # Background changes never alter the agent's action sequence / sensors
        # (separate rng streams, and the policy only sees the holding sensor).
        self.assertEqual(ep0["actions"], ep1["actions"])
        for t in range(9):
            self.assertTrue(np.array_equal(ep0["sensors"][t], ep1["sensors"][t]))
            self.assertEqual(tuple(int(c) for c in ep1["frames"][t][0, 0]), tuple(ep1["background_rgb"][t]))
        self.assertEqual(ep0["frames"][0].tobytes(), ep1["frames"][0].tobytes())
        self.assertTrue(exp.check_episode_consistency(ep0)["ok"])
        self.assertTrue(exp.check_episode_consistency(ep1)["ok"])
        # Episodes generated with background changes still replay/forward-check.
        for seed in (0, 1, 2, 4):
            ep = exp.generate_episode(seed, n_steps=8, bg_change_prob=0.6)
            check = exp.check_episode_consistency(ep)
            self.assertTrue(check["ok"], msg=f"seed={seed}: {check}")
            self.assertEqual(check["n_observations_checked"], 9)
            self.assertEqual(check["n_transitions_checked"], 8)

    def test_custom_novel_backgrounds(self):
        backgrounds = ("dark", ("dusk", (40, 50, 60)), (3, 4, 5))
        ep = exp.generate_episode(21, n_steps=12, backgrounds=backgrounds, bg_change_prob=1.0)
        allowed_names = {"dark", "dusk", "rgb(3,4,5)"}
        rgb_by_name = {
            "dark": list(BG_RGB["dark"]),
            "dusk": [40, 50, 60],
            "rgb(3,4,5)": [3, 4, 5],
        }
        self.assertEqual(set(ep["backgrounds"]), allowed_names)
        for t in range(13):
            name = ep["backgrounds"][t]
            self.assertIn(name, allowed_names)
            self.assertEqual(ep["background_rgb"][t], rgb_by_name[name])
            self.assertEqual(tuple(int(c) for c in ep["frames"][t][0, 0]), tuple(rgb_by_name[name]))
            self.assertEqual(ep["oracle"]["truth"][t]["bg_name"], name)
        self.assertEqual(len(ep["external_changes"]), 11)
        self.assertTrue(exp.check_episode_consistency(ep)["ok"])
        the_end = exp.check_episode_consistency(ep)
        self.assertEqual(the_end["n_observations_checked"], 13)

    def test_single_background_list_never_changes(self):
        ep = exp.generate_episode(2, n_steps=5, backgrounds=("dark",), bg_change_prob=1.0)
        self.assertEqual(ep["external_changes"], [])
        self.assertEqual(ep["backgrounds"], ["dark"] * 6)
        self.assertTrue(exp.check_episode_consistency(ep)["ok"])

    def test_start_attached_prob_controls_initial_holding(self):
        for seed in range(5):
            always = exp.generate_episode(seed, n_steps=4, start_attached_prob=1.0)
            never = exp.generate_episode(seed, n_steps=4, start_attached_prob=0.0)
            self.assertEqual(float(always["sensors"][0][2]), 1.0)
            self.assertEqual(float(never["sensors"][0][2]), 0.0)
            self.assertIsNotNone(always["oracle"]["initial_truth"]["attached"])
            self.assertIsNone(never["oracle"]["initial_truth"]["attached"])
            # Only the attachment flag differs at t=0: same object, effector,
            # background and therefore the same first frame (the effector and
            # attachment state are not rendered).
            a0 = always["oracle"]["initial_truth"]
            n0 = never["oracle"]["initial_truth"]
            self.assertEqual(a0["objects"], n0["objects"])
            self.assertEqual(a0["effector"], n0["effector"])
            self.assertEqual(a0["bg_rgb"], n0["bg_rgb"])
            self.assertTrue(np.array_equal(always["frames"][0], never["frames"][0]))
        # Across a bank both initial states occur for the default 0.5.
        bank = exp.generate_experience_bank(range(12), n_steps=2)
        initial_hold = {float(ep["sensors"][0][2]) for ep in bank}
        self.assertEqual(initial_hold, {0.0, 1.0})

    def test_learner_facing_fields_have_no_shape_or_color_labels(self):
        for seed in (0, 1, 2, 7):
            ep = exp.generate_episode(seed, n_steps=8)
            learner = exp.learner_view(ep)
            self.assertNotIn("oracle", learner)
            self.assertEqual(set(learner.keys()), set(exp.LEARNER_KEYS))
            items = list(_walk_items(learner))
            keys = [k for k, _v, _p in items if k is not None]
            self.assertFalse(
                any("shape" in str(k).lower() or "color" in str(k).lower() for k in keys),
                msg=f"label-like learner key found: {[k for k in keys if 'shape' in str(k).lower() or 'color' in str(k).lower()]}",
            )
            forbidden_values = set(COLORS) | set(SHAPES)
            leaked = [
                (path, v)
                for _k, v, path in items
                if isinstance(v, str) and v in forbidden_values
            ]
            self.assertEqual(leaked, [], msg=f"label value leaked into learner fields: {leaked[:3]}")
            # Ground truth labels exist only under the isolated oracle sidecar.
            truth = ep["oracle"]["initial_truth"]["objects"][0]
            self.assertIn("shape", truth)
            self.assertIn("color", truth)
            self.assertIn(truth["shape"], SHAPES)
            self.assertIn(truth["color"], COLORS)
            # Learner-facing payload is JSON-friendly apart from the frame arrays.
            metadata = {k: v for k, v in learner.items() if k not in ("frames", "initial_frame", "sensors")}
            json.dumps(metadata)

    def test_summarize_bank_aggregates_and_oracle_coverage(self):
        bank = exp.generate_experience_bank([0, 1, 2], n_steps=4, bg_change_prob=0.5)
        summary = exp.summarize_bank(bank)
        self.assertEqual(summary["n_episodes"], 3)
        self.assertEqual(summary["n_transitions"], 12)
        self.assertEqual(summary["n_frames"], 15)
        self.assertEqual(summary["n_initial_frames"], 3)
        self.assertEqual(sum(summary["action_counts"].values()), 12)
        self.assertEqual(set(summary["action_counts"].keys()), set(R1_ACTION_NAMES))
        self.assertAlmostEqual(sum(summary["action_probs"].values()), 1.0, places=9)
        self.assertEqual(summary["n_success"] + summary["n_failure"], 12)
        self.assertAlmostEqual(summary["success_rate"], summary["n_success"] / 12.0)
        self.assertAlmostEqual(summary["failure_rate"], summary["n_failure"] / 12.0)
        self.assertEqual(sum(summary["outcome_counts"].values()), 12)
        self.assertEqual(
            sum(v for d in summary["outcome_by_action"].values() for v in d.values()), 12
        )
        self.assertEqual(
            sum(summary["failure_outcome_counts"].values()), summary["n_failure"]
        )
        oracle = summary["oracle"]
        self.assertEqual(sum(oracle["color_counts"].values()), 3)
        self.assertEqual(sum(oracle["shape_counts"].values()), 3)
        self.assertEqual(oracle["n_combos"], 16)
        self.assertEqual(len(oracle["combo_counts"]), 16)
        self.assertEqual(
            oracle["combos_covered"],
            sum(1 for v in oracle["combo_counts"].values() if v > 0),
        )
        self.assertEqual(len(oracle["combos_missing"]), 16 - oracle["combos_covered"])
        self.assertEqual(oracle["object_count_by_episode"], {"1": 3})
        self.assertEqual(
            summary["external_background_changes"]["total"],
            sum(len(ep["external_changes"]) for ep in bank),
        )
        self.assertTrue(all(summary["checks"].values()))
        self.assertTrue(summary["checks"]["all_ok"])
        self.assertEqual(
            summary,
            exp.summarize_bank(bank),
        )
        empty = exp.summarize_bank([])
        self.assertEqual(empty["n_episodes"], 0)
        self.assertEqual(empty["n_transitions"], 0)
        self.assertEqual(empty["n_frames"], 0)
        self.assertEqual(empty["success_rate"], 0.0)
        self.assertTrue(empty["checks"]["all_ok"])

    def test_default_100episode_bank_full_coverage_and_consistency(self):
        bank = exp.generate_experience_bank(range(100), n_steps=8)
        summary = exp.summarize_bank(bank)
        self.assertEqual(summary["n_episodes"], 100)
        self.assertEqual(summary["n_transitions"], 800)
        self.assertEqual(summary["n_frames"], 900)
        self.assertEqual(summary["n_initial_frames"], 100)
        self.assertEqual(summary["n_success"] + summary["n_failure"], 800)
        self.assertGreater(summary["n_success"], 0)
        self.assertGreater(summary["n_failure"], 0)
        self.assertEqual(summary["oracle"]["combos_covered"], 16)
        self.assertEqual(summary["oracle"]["n_combos"], 16)
        self.assertTrue(all(summary["oracle"]["coverage_complete"].values()))
        self.assertEqual(summary["oracle"]["initial_attached_count"], 53)
        self.assertTrue(summary["checks"]["all_ok"])
        checks = [exp.check_episode_consistency(ep) for ep in bank]
        self.assertTrue(all(c["ok"] for c in checks))
        self.assertEqual(sum(c["n_observations_checked"] for c in checks), 900)
        self.assertEqual(sum(c["n_transitions_checked"] for c in checks), 800)

    def test_consistency_check_detects_tampering(self):
        ep = exp.generate_episode(4, n_steps=8, bg_change_prob=1.0)
        good = exp.check_episode_consistency(ep)
        self.assertTrue(good["ok"])
        self.assertIsNone(good["first_mismatch"])
        self.assertEqual(good["n_issues"], 0)

        bad = copy.deepcopy(ep)
        f = bad["frames"][3].copy()
        f[0, 0] = (int(f[0, 0, 0]) + 1) % 256
        bad["frames"][3] = f
        c = exp.check_episode_consistency(bad)
        self.assertFalse(c["ok"])
        self.assertFalse(c["frames_equal"])
        self.assertIsNotNone(c["first_mismatch"])

        bad = copy.deepcopy(ep)
        s = bad["sensors"][1].copy()
        s[0] = np.float32(s[0] + 0.01)
        bad["sensors"][1] = s
        c = exp.check_episode_consistency(bad)
        self.assertFalse(c["ok"])
        self.assertFalse(c["sensors_equal"])

        bad = copy.deepcopy(ep)
        bad["events"][2]["outcome"] = "tampered"
        c = exp.check_episode_consistency(bad)
        self.assertFalse(c["ok"])
        self.assertFalse(c["events_equal"])

        bad = copy.deepcopy(ep)
        bad["oracle"]["truth"][2]["objects"][0]["x"] += 1.0
        c = exp.check_episode_consistency(bad)
        self.assertFalse(c["ok"])
        self.assertFalse(c["oracle_truth_equal"])

        bad = copy.deepcopy(ep)
        bad["actions"][0] = (bad["actions"][0] + 1) % N_R1_ACTIONS
        c = exp.check_episode_consistency(bad)
        self.assertFalse(c["ok"])

    def test_zero_steps_edge_case_and_invalid_arguments(self):
        ep = exp.generate_episode(9, n_steps=0)
        self.assertEqual(len(ep["frames"]), 1)
        self.assertEqual(len(ep["sensors"]), 1)
        self.assertEqual(ep["actions"], [])
        self.assertEqual(ep["events"], [])
        self.assertEqual(ep["n_steps"], 0)
        self.assertEqual(ep["external_changes"], [])
        self.assertEqual(ep["oracle"]["final_truth"], ep["oracle"]["initial_truth"])
        check = exp.check_episode_consistency(ep)
        self.assertTrue(check["ok"])
        self.assertEqual(check["n_observations_checked"], 1)
        self.assertEqual(check["n_transitions_checked"], 0)

        for bad_steps in (-1, 1.5, True, "8"):
            with self.subTest(n_steps=bad_steps):
                with self.assertRaises(ValueError):
                    exp.generate_episode(0, n_steps=bad_steps)
        for p in (-0.1, 1.1, float("nan")):
            with self.subTest(bg_change_prob=p):
                with self.assertRaises(ValueError):
                    exp.generate_episode(0, bg_change_prob=p)
                with self.assertRaises(ValueError):
                    exp.generate_episode(0, start_attached_prob=p)
        with self.assertRaises(TypeError):
            exp.generate_episode(0, bogus_option=1)
        with self.assertRaises(ValueError):
            exp.generate_episode(0, backgrounds=())
        with self.assertRaises(ValueError):
            exp.generate_episode(0, backgrounds=("not-a-background",))
        with self.assertRaises(ValueError):
            exp.generate_episode(0, backgrounds=(("named", (1, 2, 300)),))
        self.assertEqual(exp.generate_experience_bank([], n_steps=3), [])

    def test_optional_generator_kwargs_forwarded(self):
        ep = exp.generate_episode(
            3, n_steps=3, color_jitter=4, bg_jitter=2, radii=(5, 7), angles=(0.0,)
        )
        truth = ep["oracle"]["initial_truth"]
        obj = truth["objects"][0]
        self.assertIn(obj["radius"], (5, 7))
        self.assertEqual(obj["angle"], 0.0)
        for a, b in zip(obj["rgb"], COLOR_RGB[obj["color"]]):
            self.assertLessEqual(abs(a - b), 4)
        for a, b in zip(truth["bg_rgb"], BG_RGB[truth["bg_name"]]):
            self.assertLessEqual(abs(a - b), 2)
        self.assertTrue(exp.check_episode_consistency(ep)["ok"])

    def test_demo_summary_file_if_present(self):
        path = Path(__file__).resolve().parents[1] / "runs" / "r1" / "r3_env_summary.json"
        if not path.is_file():
            self.skipTest(f"demo summary not generated yet: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["params"]["n_episodes"], 100)
        self.assertEqual(data["params"]["n_steps"], 8)
        self.assertEqual(data["summary"]["n_episodes"], 100)
        self.assertEqual(data["summary"]["n_transitions"], 800)
        self.assertEqual(data["summary"]["n_frames"], 900)
        self.assertTrue(data["summary"]["checks"]["all_ok"])
        self.assertTrue(data["forward_consistency"]["all_ok"])
        self.assertTrue(data["reproducibility"]["all_identical"])
        self.assertGreaterEqual(len(data["paired_interventions"]), 2)
        for example in data["paired_interventions"]:
            self.assertTrue(example["initial_frames_byte_identical"])
            self.assertTrue(example["followup_actions_identical"])


if __name__ == "__main__":
    unittest.main()
