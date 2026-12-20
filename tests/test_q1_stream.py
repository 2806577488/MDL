from __future__ import annotations

import unittest

import numpy as np

from mdl.world import ALL_COMBOS, BG_RGB, COLOR_RGB, SHAPES, TRAIN_COMBOS, World, WorldObject
from mdl.q1.env import Q1Env, Q1_ACTION_NAMES, N_Q1_ACTIONS, ROLL, ROLL_PX, visible_event
from mdl.q1.experience import (
    generate_q1_bank, q1_episode, learner_view, budget_summary, summarize_q1_bank,
    Q1_TRAIN_SEEDS, Q1_VAL_SEEDS, Q1_TEST_SEEDS, flatten_bank,
)
from mdl.q1.probes import build_q1_probe_pools, Q1_TEST_SUITES


def _recursive_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k)); keys |= _recursive_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            keys |= _recursive_keys(v)
    return keys


def _recursive_values(obj):
    vals = []
    if isinstance(obj, dict):
        for v in obj.values(): vals += _recursive_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj: vals += _recursive_values(v)
    elif isinstance(obj, str):
        vals.append(obj)
    return vals


class Q1EnvTests(unittest.TestCase):
    def _center_env(self, shape):
        obj = WorldObject(track_id=1, shape=shape, color="red", radius=7, x=40.0, y=40.0, rgb=tuple(COLOR_RGB["red"]), angle=0.0)
        w = World(objects=[obj], fx=35.0, fy=40.0, attached=None, bg_name="dark", bg_rgb=BG_RGB["dark"])
        return Q1Env(w, episode_id="unit", step_index=0)

    def test_roll_displacement_distinguishes_four_shapes(self):
        got = {}
        for shape in SHAPES:
            env = self._center_env(shape)
            res = env.step(ROLL)
            self.assertTrue(res["events"]["success"])
            self.assertEqual(res["events"]["roll"]["result"], "rolled")
            got[shape] = round(res["events"]["roll"]["dx"], 4)
            # learner-visible event must not name shape/track_id
            vis = visible_event(res["events"])
            self.assertNotIn("track_id", _recursive_keys(vis))
            self.assertNotIn("shape", _recursive_keys(vis))
            self.assertNotIn("color", _recursive_keys(vis))
        self.assertEqual(got, {"circle": 6.0, "square": 2.0, "triangle": 3.0, "diamond": 4.0})
        self.assertEqual(len(set(got.values())), 4)

    def test_other_action_outcomes_shape_independent_discretely(self):
        for action in (5, 6, 7, 8, 9):  # grasp, grow, shrink, push, rotate from same initial attached state
            outcomes = set()
            for shape in SHAPES:
                w = World(objects=[WorldObject(track_id=1, shape=shape, color="red", radius=7, x=40.0, y=40.0, rgb=tuple(COLOR_RGB["red"]), angle=0.0)], fx=35.0, fy=40.0, attached=1, bg_name="dark", bg_rgb=BG_RGB["dark"])
                res = Q1Env(w).step(action)
                outcomes.add((res["events"]["outcome"], res["events"]["success"]))
            self.assertEqual(len(outcomes), 1, (action, outcomes))

    def test_lighting_changes_rendering_but_not_truth(self):
        e1 = self._center_env("circle")
        e2 = self._center_env("circle"); e2.lighting = 0.7; e2.light_bias = -10
        self.assertFalse(np.array_equal(e1.render(), e2.render()))
        self.assertEqual(e1.truth(), e2.truth())


class Q1StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate_q1_bank("train")
        cls.val = generate_q1_bank("val")
        cls.test = generate_q1_bank("test")

    def test_exact_budget(self):
        self.assertEqual(budget_summary(self.train), {"episodes": 300, "actions_executed": 2400, "initial_observations": 300, "followup_observations": 2400, "total_observations": 2700, "actions_per_episode": [8]})
        self.assertEqual(budget_summary(self.val)["episodes"], 100)
        self.assertEqual(budget_summary(self.val)["total_observations"], 900)
        self.assertEqual(budget_summary(self.test)["episodes"], 120)
        self.assertEqual(budget_summary(self.test)["total_observations"], 1080)
        self.assertEqual(len(Q1_TRAIN_SEEDS), 300); self.assertEqual(len(Q1_VAL_SEEDS), 100); self.assertEqual(len(Q1_TEST_SEEDS), 120)
        self.assertFalse(set(Q1_TRAIN_SEEDS) & set(Q1_VAL_SEEDS))
        self.assertFalse(set(Q1_TRAIN_SEEDS) & set(Q1_TEST_SEEDS))
        self.assertFalse(set(Q1_VAL_SEEDS) & set(Q1_TEST_SEEDS))

    def test_episode_structure_and_determinism(self):
        ep = self.train[0]
        self.assertEqual(ep["frames"].shape, (9, 80, 80, 3))
        self.assertEqual(ep["frames"].dtype, np.uint8)
        self.assertEqual(ep["sensors"].shape, (9, 3))
        self.assertEqual(len(ep["actions"]), 8); self.assertEqual(len(ep["events"]), 8)
        self.assertEqual(len(ep["backgrounds"]), 9); self.assertEqual(len(ep["background_rgb"]), 9)
        self.assertTrue(np.array_equal(ep["frames"][0], ep["initial_frame"]))
        ep2 = q1_episode(20000, "train")
        for k in ("frames", "sensors"):
            self.assertTrue(np.array_equal(ep[k], ep2[k]))
        self.assertEqual(ep["actions"], ep2["actions"])
        self.assertEqual(ep["events"], ep2["events"])
        self.assertEqual(ep["oracle"]["shape"], ep2["oracle"]["shape"])
        ep3 = q1_episode(20001, "train")
        self.assertFalse(np.array_equal(ep["frames"], ep3["frames"]))

    def test_oracle_isolation(self):
        ep = self.train[3]
        lv = learner_view(ep)
        self.assertNotIn("oracle", lv)
        keys = _recursive_keys(lv)
        for bad in ("track_id", "shape", "color", "combo", "roll_px", "heldout_combo", "initial_truth", "truth"):
            self.assertNotIn(bad, keys)
        vals = _recursive_values(lv)
        for bad in ("circle", "square", "triangle", "diamond", "red", "blue", "green", "yellow"):
            self.assertNotIn(bad, vals)
        # oracle still retains hidden truth
        self.assertIn("shape", ep["oracle"]); self.assertIn("color", ep["oracle"])
        # raw learner_view must not contain oracle numbers/identities
        self.assertNotIn("track_id", str(lv))

    def test_shape_sensitive_actions_and_failures_present(self):
        s = summarize_q1_bank(self.train)
        self.assertGreaterEqual(s["action_counts"]["roll"], 300)
        self.assertGreaterEqual(s["action_counts"]["rotate"], 200)
        for outcome in ("rolled", "rotated", "grown", "shrunk", "moved", "missed", "busy_holding", "no_object_held", "blocked", "attached", "released"):
            self.assertIn(outcome, s["outcome_counts"])
        c = s["roll_success_px_counts"]
        for v in ("6.0", "4.0", "3.0", "2.0"):
            self.assertIn(v, c)
            self.assertGreaterEqual(c[v], 100)
        self.assertGreater(s["external_events"]["background_changes"], 100)
        self.assertGreater(s["external_events"]["occluded_episodes"], 10)
        self.assertGreater(s["external_events"]["lighting_episodes"], 10)

    def test_train_combo_split_and_background_phases(self):
        train_combos = set()
        for ep in self.train:
            train_combos.add((ep["oracle"]["shape"], ep["oracle"]["color"]))
            self.assertIn((ep["oracle"]["shape"], ep["oracle"]["color"]), set(TRAIN_COMBOS))
        self.assertEqual(len(train_combos), 12)
        heldout = set(ALL_COMBOS) - set(TRAIN_COMBOS)
        val_combos = {(e["oracle"]["shape"], e["oracle"]["color"]) for e in self.val}
        test_combos = {(e["oracle"]["shape"], e["oracle"]["color"]) for e in self.test}
        self.assertTrue(heldout & val_combos); self.assertTrue(heldout & test_combos)
        self.assertEqual(len(val_combos), 16); self.assertEqual(len(test_combos), 16)
        # first 240 train episodes use only standard backgrounds; last 60 include novel
        first = self.train[:240]; last = self.train[240:]
        novel = {"teal", "sand", "plum"}
        self.assertFalse(any(set(ep["backgrounds"]) & novel for ep in first))
        self.assertTrue(any(set(ep["backgrounds"]) & novel for ep in last))
        self.assertEqual(len(last), 60)
        # flatten maps every observation with oracle labels
        fr, meta = flatten_bank(self.test)
        self.assertEqual(fr.shape[0], 1080); self.assertEqual(len(meta), 1080)
        self.assertTrue(any(m["heldout_combo"] for m in meta))

    def test_probes_are_independent_deterministic_and_balanced(self):
        p = build_q1_probe_pools(n_per_combo=2)
        q = build_q1_probe_pools(n_per_combo=2)
        for name in ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion"):
            self.assertEqual(len(p[name]), 32)
            self.assertTrue(np.array_equal(p[name].frames, q[name].frames))
            self.assertEqual(set(m["shape"] for m in p[name].meta), set(SHAPES))
            self.assertEqual(set(m["color"] for m in p[name].meta), {"red", "blue", "green", "yellow"})
        self.assertTrue(all(m["occluded"] for m in p["occlusion"].meta))
        self.assertEqual(set(m["background"] for m in p["background"].meta), {"teal", "sand", "plum"})
        self.assertEqual(set(m["background"] for m in p["background_unseen"].meta), {"rust", "navy"})
        self.assertTrue(all(m["radius"] in (4, 6, 8, 10, 11) for m in p["size"].meta))
        self.assertTrue(all(m["angle"] in (-20.0, 20.0) for m in p["rotation"].meta))
        pv = build_q1_probe_pools(n_per_combo=2, seed_offset=1000)
        self.assertFalse(np.array_equal(p["base"].frames, pv["base"].frames))
        for s in Q1_TEST_SUITES:
            self.assertIn(s, p)


if __name__ == "__main__":
    unittest.main()
