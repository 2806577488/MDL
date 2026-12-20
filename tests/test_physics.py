from __future__ import annotations

import unittest

from mdl.world import (
    GRASP,
    GROW,
    LEFT,
    MAX_RADIUS,
    NOOP,
    RIGHT,
    SHRINK,
    World,
    WorldObject,
)


def _world():
    o = WorldObject(track_id=1, shape="circle", color="red", radius=5, x=30, y=30, rgb=(210, 50, 50))
    return World(objects=[o], fx=34.0, fy=30.0, attached=None, bg_name="dark", bg_rgb=(24, 26, 32))


class PhysicsTests(unittest.TestCase):
    def test_grasp_carry_release(self):
        w = _world()
        ev = w.step(GRASP)
        self.assertEqual(w.attached, 1)
        self.assertEqual(ev["grasp"]["result"], "attached")
        w.step(RIGHT)
        self.assertAlmostEqual(w.fx, 36.0)
        self.assertAlmostEqual(w.get(1).x, 32.0)
        self.assertEqual(w.attached, 1)
        ev = w.step(GRASP)
        self.assertIsNone(w.attached)
        self.assertEqual(ev["grasp"]["result"], "released")
        w.step(RIGHT)
        self.assertAlmostEqual(w.fx, 38.0)
        self.assertAlmostEqual(w.get(1).x, 32.0, msg="released object must not follow the effector")

    def test_move_without_grasp_only_moves_effector(self):
        w = _world()
        old = (w.get(1).x, w.get(1).y)
        w.step(LEFT)
        self.assertEqual((w.get(1).x, w.get(1).y), old)
        self.assertAlmostEqual(w.fx, 32.0)

    def test_grow_shrink_only_when_attached_and_bounded(self):
        w = _world()
        w.step(GROW)  # not attached -> no resize
        self.assertEqual(w.get(1).radius, 5)
        w.step(GRASP)
        w.step(GROW)
        self.assertEqual(w.get(1).radius, 6)
        w.step(SHRINK)
        self.assertEqual(w.get(1).radius, 5)
        o = w.get(1)
        o.radius = MAX_RADIUS
        # With the enlarged radius the object may be too close to the border;
        # move it to the centre before checking the upper bound.
        o.x, o.y = 40.0, 40.0
        w.fx, w.fy = 40.0, 40.0
        w.step(GROW)
        self.assertEqual(w.get(1).radius, MAX_RADIUS)

    def test_noop_changes_nothing(self):
        w = _world()
        before = (w.fx, w.fy, w.attached, w.get(1).x, w.get(1).y, w.get(1).radius)
        w.step(NOOP)
        after = (w.fx, w.fy, w.attached, w.get(1).x, w.get(1).y, w.get(1).radius)
        self.assertEqual(before, after)

    def test_render_is_deterministic_and_effector_not_drawn(self):
        w = _world()
        a = w.render()
        b = w.render()
        self.assertTrue((a == b).all())
        # Moving only the effector must not change the image.
        w.step(RIGHT)
        c = w.render()
        self.assertTrue((a == c).all(), "effector must be a sensor, not a drawn foreground object")

    def test_invalid_action_rejected(self):
        with self.assertRaises(ValueError):
            _world().step(99)


if __name__ == "__main__":
    unittest.main()
