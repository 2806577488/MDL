"""Tests for Q2 (P2) multi-object experience preparation.

Run with the bundled Python from the MDL directory:

    python -m unittest tests.test_q2_experience_prep -v

These tests verify data plumbing only (scenes, oracle isolation, budgets,
paired branches, external events, replay/serialisation).  They are NOT a
relational-learning evaluation.
"""

from __future__ import annotations

import copy
import json
import random
import unittest

import numpy as np

from mdl.q2 import multi_experience as q2
from mdl.r1.env import InteractiveEnv, N_R1_ACTIONS, PUSH, R1_ACTION_NAMES
from mdl.r1.experience import hold_aware_action
from mdl.world import (
    BG_RGB,
    CANVAS,
    COLORS,
    COLOR_RGB,
    EXTENT_FACTOR,
    GAP,
    GRASP,
    LEFT,
    NOOP,
    SHAPES,
    SIZE_RADII,
    World,
    center_bounds,
)

# Keys that only belong to oracle truth / semantic metadata.
FORBIDDEN_LEARNER_KEYS = {
    "oracle",
    "truth",
    "objects",
    "initial_state",
    "initial_truth",
    "final_truth",
    "relations",
    "relation_events",
    "occlusion",
    "occlusion_plan",
    "attribution",
    "events_full",
    "track_id",
    "shape",
    "color",
    "radius",
    "angle",
    "position",
    "attached",
    "attached_before",
    "attached_after",
    "rgb",
    "state_valid",
    "min_gap_ok",
    "adjacent",
    "x",
    "y",
    "occluders",
}

PAIR_ACTIONS = {
    "push_then_common": [PUSH, LEFT, 2, 3, 4, NOOP, NOOP, NOOP],
    "noop_then_common": [NOOP, LEFT, 2, 3, 4, NOOP, NOOP, NOOP],
}


def _walk_items(obj, key=None, path=()):
    """Yield (key, value, path) recursively; numpy arrays are leaves."""
    yield key, obj, path
    if isinstance(obj, np.ndarray):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_items(v, k, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            yield from _walk_items(value, None, path + (str(index),))


def _strip_arrays(obj):
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, dict):
        return {k: _strip_arrays(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_arrays(v) for v in obj]
    return obj


class Q2LearnerIsolationMixin:
    def assert_learner_safe(self, item):
        learner = q2.learner_view(item)
        items = list(_walk_items(learner))
        keys = {str(k) for k, _v, _p in items if k is not None}
        bad = sorted(k for k in keys if k in FORBIDDEN_LEARNER_KEYS)
        self.assertEqual(bad, [], msg=f"oracle keys in learner view: {bad}")
        label_keys = sorted(
            k for k in keys if "shape" in k.lower() or "color" in k.lower()
        )
        self.assertEqual(label_keys, [], msg=f"label-like learner keys: {label_keys}")
        forbidden_values = set(COLORS) | set(SHAPES)
        leaked = [
            (path, value)
            for _k, value, path in items
            if isinstance(value, str) and value in forbidden_values
        ]
        self.assertEqual(leaked, [], msg=f"semantic labels leaked: {leaked[:3]}")
        blob = json.dumps(_strip_arrays(learner), sort_keys=True)
        for needle in ('"track_id"', '"oracle"', '"relations"', '"occlusion"', '"attribution"'):
            self.assertNotIn(needle, blob)
        return learner


class MultiObjectSceneTests(Q2LearnerIsolationMixin, unittest.TestCase):
    def test_make_env_legal_placement_and_standard_attributes(self):
        for seed in range(24):
            env = q2.make_multi_object_env(seed, layout="mixed")
            self.assertIsInstance(env, InteractiveEnv)
            self.assertIsInstance(env.world, World)
            objects = env.world.objects
            self.assertIn(len(objects), (2, 3))
            self.assertEqual([o.track_id for o in objects], list(range(1, len(objects) + 1)))
            for obj in objects:
                self.assertIn(obj.shape, SHAPES)
                self.assertIn(obj.color, COLORS)
                self.assertEqual(obj.rgb, tuple(COLOR_RGB[obj.color]))
                self.assertIn(obj.radius, SIZE_RADII)
                self.assertIn(float(obj.angle), (0.0, 30.0))
                self.assertTrue(env.world.in_bounds(obj))
            for i, a in enumerate(objects):
                for b in objects[i + 1 :]:
                    dist = float(np.hypot(a.x - b.x, a.y - b.y))
                    need = EXTENT_FACTOR * (a.radius + b.radius) + GAP
                    self.assertGreaterEqual(dist, need - 1e-9)
            self.assertTrue(env.world.is_valid_state())
            sensors = env.sensors()
            self.assertEqual(sensors.shape, (3,))
            self.assertEqual(sensors.dtype, np.float32)
            self.assertEqual(bool(float(sensors[2]) > 0.5), env.world.attached is not None)

    def test_make_env_explicit_two_and_three_objects(self):
        env2 = q2.make_multi_object_env(7, n_objects=2)
        env3 = q2.make_multi_object_env(7, n_objects=3)
        self.assertEqual(len(env2.world.objects), 2)
        self.assertEqual(len(env3.world.objects), 3)
        self.assertTrue(env2.world.is_valid_state())
        self.assertTrue(env3.world.is_valid_state())
        # Same seed with different n_objects is deterministic and independent.
        again = q2.make_multi_object_env(7, n_objects=3)
        self.assertEqual(env3.truth(), again.truth())

    def test_make_env_rejects_bad_n_objects_and_layout(self):
        for bad in (0, 1, 4, 5, True, 2.5, "3"):
            with self.assertRaises(ValueError):
                q2.make_multi_object_env(0, n_objects=bad)
        with self.assertRaises(ValueError):
            q2.make_multi_object_env(0, layout="stacked")
        with self.assertRaises(ValueError):
            q2.make_multi_object_env(0, backgrounds=("not-a-background",))

    def test_near_layout_creates_valid_adjacent_pairs(self):
        adjacent_seeds = []
        for seed in range(12):
            env = q2.make_multi_object_env(seed, n_objects=2, layout="near")
            self.assertTrue(env.world.is_valid_state())
            rel = q2.relation_truth(env.truth())
            self.assertGreaterEqual(rel["n_adjacent_pairs"], 1)
            self.assertTrue(all(p["min_gap_ok"] for p in rel["pairs"]))
            adjacent_seeds.append(seed)
        self.assertEqual(adjacent_seeds, list(range(12)))

    def test_spread_layout_starts_non_adjacent(self):
        for seed in range(8):
            env = q2.make_multi_object_env(seed, n_objects=3, layout="spread")
            rel = q2.relation_truth(env.truth())
            self.assertEqual(rel["n_adjacent_pairs"], 0)
            self.assertEqual(len(rel["pairs"]), 3)
            self.assertTrue(all(p["extent_gap_px"] >= q2.SPREAD_MIN_GAP_PX - 1e-6 for p in rel["pairs"]))

    def test_make_env_does_not_mutate_other_env(self):
        before_truth = q2.make_multi_object_env(5, n_objects=3).truth()
        env = q2.make_multi_object_env(5, n_objects=3)
        for _ in range(4):
            env.step(PUSH)
        fresh = q2.make_multi_object_env(5, n_objects=3)
        self.assertEqual(fresh.truth(), before_truth)


class RelationTruthTests(unittest.TestCase):
    def test_controlled_pair_scene_geometry_and_relations(self):
        env = q2.make_controlled_pair_env()
        truth = env.truth()
        self.assertTrue(env.world.is_valid_state())
        self.assertEqual([o["track_id"] for o in truth["objects"]], [1, 2])
        rel = q2.relation_truth(truth)
        self.assertEqual(len(rel["pairs"]), 1)
        pair = rel["pairs"][0]
        self.assertEqual((pair["a"], pair["b"]), (1, 2))
        self.assertAlmostEqual(pair["distance_px"], 16.5, places=6)
        self.assertAlmostEqual(pair["extent_gap_px"], 3.5, places=6)
        self.assertEqual(pair["b_relative_to_a"], {"horizontal": "right", "vertical": "same_y"})
        self.assertTrue(pair["adjacent"])
        self.assertTrue(pair["min_gap_ok"])
        self.assertTrue(rel["state_valid"])
        contacts = {e["track_id"]: e for e in rel["effector_contacts"]}
        self.assertFalse(contacts[1]["contact"])  # 9.5 > 5 + 2.5
        self.assertTrue(contacts[2]["contact"])  # 7.0 <= 7.5
        self.assertEqual(rel["holding"], [])
        self.assertEqual(q2.occlusion_truth(truth)["n_occluded_objects"], 0)

    def test_relation_truth_reports_directions_and_gap(self):
        env = q2.make_controlled_pair_env()
        # Move the effector so object 1 is pushed in a different geometry only
        # for checking the direction labels (world mutation is test-local).
        truth = env.truth()
        truth = copy.deepcopy(truth)
        truth["objects"][0]["x"] = 48.25
        truth["objects"][0]["y"] = 56.5
        rel = q2.relation_truth(truth)
        pair = rel["pairs"][0]
        # a=object1 at (48.25, 56.5), b=object2 at (48.25, 40.0): b is above a.
        self.assertEqual(pair["b_relative_to_a"], {"horizontal": "same_x", "vertical": "above"})
        self.assertLess(pair["dy_px"], 0)

    def test_relation_transition_events_cover_onset_persist_and_separation(self):
        env = q2.make_controlled_pair_env()
        rel0 = q2.relation_truth(env.truth())
        ev_push = env.step(PUSH)
        self.assertEqual(ev_push["events"]["push"]["result"], "moved")
        rel1 = q2.relation_truth(env.truth())
        trans = q2.relation_transition_events(rel0, rel1)
        self.assertEqual(trans["pairs"][0]["event"], "separation")
        self.assertEqual(trans["pairs"][0]["from"], "adjacent")
        self.assertEqual(trans["pairs"][0]["to"], "separated")
        self.assertGreater(trans["pairs"][0]["extent_gap_after_px"], 4.0)
        # Moving object 2 back into the adjacency band would be an onset; here
        # we only check the pure function for that direction.
        rel_after = copy.deepcopy(rel1)
        rel_after["pairs"][0]["adjacent"] = True
        onset = q2.relation_transition_events(rel1, rel_after)
        self.assertEqual(onset["pairs"][0]["event"], "contact_onset")

    def test_attribution_matches_state_difference(self):
        env = q2.make_controlled_pair_env()
        t0 = env.truth()
        env.step(PUSH)
        t1 = env.truth()
        attr = q2.attribution_from_truth(t0, t1)
        self.assertEqual(
            attr["moved"],
            [{"track_id": 2, "dx_px": 4.0, "dy_px": 0.0, "distance_px": 4.0}],
        )
        self.assertEqual(attr["resized"], [])
        self.assertEqual(attr["rotated"], [])
        self.assertIsNone(attr["held_before"])
        self.assertIsNone(attr["held_after"])

    def test_occlusion_truth_partial_and_full(self):
        truth = {
            "objects": [
                {
                    "track_id": 1, "shape": "square", "color": "red", "radius": 5,
                    "x": 40.0, "y": 40.0, "angle": 0.0,
                }
            ],
            "occluders": [[40, 20, 60, 60, [152, 126, 94]]],
        }
        occ = q2.occlusion_truth(truth)
        entry = occ["objects"][0]
        self.assertGreater(entry["occluded_fraction"], 0.0)
        self.assertLess(entry["occluded_fraction"], 1.0)
        self.assertTrue(entry["partially_occluded"])
        self.assertFalse(entry["fully_occluded"])
        truth_full = copy.deepcopy(truth)
        truth_full["occluders"] = [[20, 20, 60, 60, [152, 126, 94]]]
        full = q2.occlusion_truth(truth_full)["objects"][0]
        self.assertEqual(full["occluded_fraction"], 1.0)
        self.assertTrue(full["fully_occluded"])
        self.assertFalse(full["partially_occluded"])


class EpisodeGenerationTests(Q2LearnerIsolationMixin, unittest.TestCase):
    def test_multi_object_episode_structure_and_oracle(self):
        ep = q2.generate_multi_episode(3, n_steps=8, n_objects=3, layout="near")
        self.assertEqual(ep["schema"], q2.Q2_SCHEMA)
        self.assertEqual(ep["n_steps"], 8)
        self.assertEqual(ep["seed"], 3)
        self.assertEqual(ep["episode_id"], "q2-ep-3")
        self.assertEqual(ep["frames"].shape, (9, 80, 80, 3))
        self.assertEqual(ep["frames"].dtype, np.uint8)
        self.assertEqual(ep["sensors"].shape, (9, 3))
        self.assertEqual(ep["sensors"].dtype, np.float32)
        self.assertTrue(np.array_equal(ep["initial_frame"], ep["frames"][0]))
        self.assertEqual(len(ep["actions"]), 8)
        self.assertEqual(len(ep["events"]), 8)
        self.assertTrue(all(a in range(N_R1_ACTIONS) for a in ep["actions"]))
        for t, event in enumerate(ep["events"]):
            self.assertEqual(event["action_id"], ep["actions"][t])
            self.assertEqual(event["action_name"], R1_ACTION_NAMES[ep["actions"][t]])
            self.assertEqual(event["step_index"], t)
            self.assertIn("success", event)
            self.assertIn("outcome", event)
        oracle = ep["oracle"]
        self.assertEqual(oracle["schema"], q2.Q2_ORACLE_SCHEMA)
        self.assertEqual(oracle["scene"]["layout"], "near")
        self.assertEqual(oracle["scene"]["n_objects_initial"], 3)
        self.assertEqual(len(oracle["truth"]), 9)
        self.assertEqual(len(oracle["relations"]), 9)
        self.assertEqual(len(oracle["occlusion"]), 9)
        self.assertEqual(len(oracle["attribution"]), 8)
        self.assertEqual(len(oracle["relation_events"]), 8)
        self.assertEqual(len(oracle["events_full"]), 8)
        self.assertEqual(oracle["initial_truth"], oracle["truth"][0])
        self.assertEqual(oracle["final_truth"], oracle["truth"][-1])
        self.assertEqual(len(oracle["initial_truth"]["objects"]), 3)
        self.assertTrue(oracle["scene"]["initial_state_valid"])

    def test_episode_generation_is_deterministic(self):
        a = q2.generate_multi_episode(5, n_steps=6, n_objects=3, occluder_prob=1.0, bg_change_prob=0.8)
        b = q2.generate_multi_episode(5, n_steps=6, n_objects=3, occluder_prob=1.0, bg_change_prob=0.8)
        self.assertTrue(np.array_equal(a["frames"], b["frames"]))
        self.assertTrue(np.array_equal(a["sensors"], b["sensors"]))
        for key in ("actions", "events", "backgrounds", "background_rgb", "external_changes", "oracle"):
            self.assertEqual(a[key], b[key], msg=key)
        c = q2.generate_multi_episode(6, n_steps=6, n_objects=3, occluder_prob=1.0, bg_change_prob=0.8)
        self.assertFalse(np.array_equal(a["frames"], c["frames"]))
        self.assertNotEqual(a["oracle"], c["oracle"])

    def test_track_ids_are_continuous_in_oracle_only(self):
        for seed in (0, 1, 2, 4):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            truth = ep["oracle"]["truth"]
            initial_ids = sorted(o["track_id"] for o in truth[0]["objects"])
            self.assertIn(len(initial_ids), (2, 3))
            for t in range(1, len(truth)):
                ids = sorted(o["track_id"] for o in truth[t]["objects"])
                self.assertEqual(ids, initial_ids, msg=f"seed={seed} step={t}")
            for obj in truth[0]["objects"]:
                self.assertIn("shape", obj)
                self.assertIn("color", obj)
                self.assertIn("radius", obj)
                self.assertIn("angle", obj)
                self.assertIn("position", obj)
        # Track id survives a real movement in the controlled scene.
        env = q2.make_controlled_pair_env()
        t0 = env.truth()
        env.step(PUSH)
        t1 = env.truth()
        o2_before = next(o for o in t0["objects"] if o["track_id"] == 2)
        o2_after = next(o for o in t1["objects"] if o["track_id"] == 2)
        self.assertAlmostEqual(o2_before["x"], 48.25, places=6)
        self.assertAlmostEqual(o2_after["x"], 52.25, places=6)
        self.assertEqual([o["track_id"] for o in t1["objects"]], [1, 2])

    def test_learner_view_of_episode_is_oracle_free(self):
        for seed in (0, 1, 2, 7, 11):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            learner = self.assert_learner_safe(ep)
            self.assertNotIn("oracle", learner)
            self.assertNotIn("relations", learner)
            self.assertNotIn("occlusion", learner)
            self.assertNotIn("attribution", learner)
            self.assertEqual(set(learner.keys()), set(q2.Q2_LEARNER_KEYS) - {"pair_id", "name"})
            self.assertTrue(set(learner.keys()) <= set(q2.Q2_LEARNER_KEYS))
            # The truth really exists on the oracle side.
            oracle = ep["oracle"]
            self.assertIn("track_id", oracle["truth"][0]["objects"][0])
            self.assertIn("adjacent", oracle["relations"][0]["pairs"][0])
            self.assertIn("occluded_fraction", oracle["occlusion"][0]["objects"][0])

    def test_visible_event_whitelist_strips_truth(self):
        env = q2.make_controlled_pair_env()
        grasp = env.step(GRASP)["events"]
        self.assertEqual(grasp["grasp"], {"track_id": 2, "result": "attached"})
        visible = q2.visible_event(grasp)
        self.assertEqual(visible["grasp"], {"result": "attached"})
        self.assertTrue(visible["holding_after"])
        self.assertTrue(visible["success"])
        keys = {k for k, _v, _p in _walk_items(visible)}
        self.assertNotIn("track_id", keys)
        self.assertNotIn("attached", keys)

        env2 = q2.make_controlled_pair_env()
        push = env2.step(PUSH)["events"]
        self.assertEqual(push["push"]["track_id"], 2)
        vpush = q2.visible_event(push)
        self.assertEqual(vpush["push"], {"result": "moved", "dx": 4.0, "dy": 0.0})
        self.assertNotIn("track_id", vpush["push"])
        self.assertNotIn("from", vpush["push"])

    def test_actions_are_selected_from_visible_holding_sensor_only(self):
        for seed in (0, 3, 7, 11):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            rng = random.Random(f"{seed}:{q2._ACTION_STREAM}")
            env = InteractiveEnv.from_state_dict(ep["oracle"]["initial_state"])
            expected = []
            for _ in range(8):
                holding = bool(float(env.sensors()[2]) > 0.5)
                action = int(hold_aware_action(holding, rng))
                expected.append(action)
                env.step(action)
            self.assertEqual(expected, ep["actions"], msg=f"seed={seed}")

    def test_some_actions_fail_and_some_succeed(self):
        outcomes = {}
        failures = []
        successes = []
        for seed in range(8):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            for t, event in enumerate(ep["events"]):
                outcomes[event["outcome"]] = outcomes.get(event["outcome"], 0) + 1
                (successes if event["success"] else failures).append((seed, t, event["outcome"]))
        self.assertGreater(len(failures), 0)
        self.assertGreater(len(successes), 0)
        failed_outcomes = {outcome for _s, _t, outcome in failures}
        self.assertTrue(
            failed_outcomes & {"missed", "blocked", "busy_holding", "no_object_held"},
            msg=f"expected real failed outcomes, got {failed_outcomes}",
        )
        self.assertIn("attached", outcomes)
        self.assertIn("moved", outcomes)
        # Targeted failure: the second push on a now-too-distant object misses.
        env = q2.make_controlled_pair_env()
        first = env.step(PUSH)["events"]
        second = env.step(PUSH)["events"]
        self.assertEqual(first["push"]["result"], "moved")
        self.assertEqual(second["push"]["result"], "missed")
        self.assertEqual(second["outcome"], "missed")
        self.assertFalse(second["success"])
        self.assertEqual(second["step_index"], 1)
        visible = q2.visible_event(second)
        self.assertEqual(visible["push"], {"result": "missed"})

    def test_multi_object_actions_move_objects_and_attribute_correctly(self):
        moved_any = False
        attached_any = False
        for seed in range(10):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            for t, attr in enumerate(ep["oracle"]["attribution"]):
                if attr["moved"]:
                    moved_any = True
                if attr["held_after"] is not None:
                    attached_any = True
                # Attribution is consistent with the oracle truth difference.
                self.assertEqual(attr, q2.attribution_from_truth(ep["oracle"]["truth"][t], ep["oracle"]["truth"][t + 1]))
                for item in attr["moved"]:
                    self.assertIn(item["track_id"], [o["track_id"] for o in ep["oracle"]["truth"][t]["objects"]])
        self.assertTrue(moved_any)
        self.assertTrue(attached_any)

    def test_grasp_and_push_operate_on_one_of_several_objects(self):
        env = q2.make_controlled_pair_env()
        out = env.step(GRASP)["events"]
        self.assertEqual(out["attached_after"], 2)
        self.assertEqual(env.world.attached, 2)
        self.assertEqual(env.truth()["holding"], True)
        env2 = q2.make_controlled_pair_env()
        out2 = env2.step(PUSH)["events"]
        self.assertEqual(out2["push"]["track_id"], 2)
        self.assertTrue(out2["success"])
        moved_ids = [o["track_id"] for o in env2.truth()["objects"] if abs(o["x"] - (31.75 if o["track_id"] == 1 else 48.25)) > 1e-9]
        self.assertEqual(moved_ids, [2])

    def test_occlusion_and_background_events_are_recorded_and_visible(self):
        ep = q2.generate_multi_episode(
            2, n_steps=8, n_objects=3, occluder_prob=1.0,
            full_occlusion_prob=1.0, bg_change_prob=1.0,
        )
        plan = ep["oracle"]["occlusion_plan"]
        self.assertIsNotNone(plan)
        self.assertEqual(plan["mode"], "full")
        start, end = plan["start_step"], plan["end_step"]
        self.assertEqual(end - start, plan["duration"])
        self.assertTrue(1 <= start < end <= 7)
        kinds = [c["kind"] for c in ep["external_changes"]]
        self.assertEqual(kinds.count("occluder_added"), 1)
        self.assertEqual(kinds.count("occluder_removed"), 1)
        self.assertEqual(kinds.count("background"), 7)  # t = 1..7
        added = next(c for c in ep["external_changes"] if c["kind"] == "occluder_added")
        removed = next(c for c in ep["external_changes"] if c["kind"] == "occluder_removed")
        self.assertEqual(added["before_step"], start)
        self.assertEqual(removed["before_step"], end)
        x0, y0, x1, y1 = added["rect"]
        fill = np.array(added["fill"], dtype=np.uint8)
        self.assertTrue(np.all(ep["frames"][start][y0:y1, x0:x1] == fill))
        # Oracle-only occlusion truth: the target is fully hidden at start.
        entry = next(o for o in ep["oracle"]["occlusion"][start]["objects"] if o["track_id"] == plan["target_track_id"])
        self.assertTrue(entry["fully_occluded"])
        self.assertEqual(entry["occluded_fraction"], 1.0)
        self.assertEqual(ep["oracle"]["occlusion"][start]["n_occluders"], 1)
        # After removal no occluder and no occluded object remains.
        self.assertEqual(ep["oracle"]["occlusion"][end]["n_occluders"], 0)
        self.assertTrue(all(not o["any_occlusion"] for o in ep["oracle"]["occlusion"][end]["objects"]))
        self.assertTrue(all(c["kind"] == "background" for c in ep["external_changes"] if c["kind"] == "background"))
        # Background changes are learner-visible and hit the top-left bg pixel.
        for t in range(len(ep["frames"])):
            self.assertEqual(tuple(int(c) for c in ep["frames"][t][0, 0]), tuple(ep["background_rgb"][t]))
        self.assertGreaterEqual(len(set(ep["backgrounds"])), 2)
        self.assertTrue(q2.check_episode_consistency(ep)["ok"])

    def test_partial_occlusion_truth_and_background_only_events(self):
        ep = q2.generate_multi_episode(
            2, n_steps=8, n_objects=3, occluder_prob=1.0,
            full_occlusion_prob=0.0, bg_change_prob=0.0,
        )
        plan = ep["oracle"]["occlusion_plan"]
        self.assertEqual(plan["mode"], "partial")
        start = plan["start_step"]
        entry = next(o for o in ep["oracle"]["occlusion"][start]["objects"] if o["track_id"] == plan["target_track_id"])
        self.assertTrue(entry["partially_occluded"])
        self.assertFalse(entry["fully_occluded"])
        self.assertGreater(entry["occluded_fraction"], 0.0)
        self.assertLess(entry["occluded_fraction"], 1.0)
        self.assertEqual([c["kind"] for c in ep["external_changes"]], ["occluder_added", "occluder_removed"])

        bg = q2.generate_multi_episode(
            1, n_steps=4, n_objects=2, occluder_prob=0.0, bg_change_prob=1.0,
        )
        self.assertTrue(all(c["kind"] == "background" for c in bg["external_changes"]))
        self.assertEqual(len(bg["external_changes"]), 3)  # t = 1, 2, 3
        self.assertNotEqual(bg["backgrounds"][0], bg["backgrounds"][1])
        self.assertEqual(bg["oracle"]["occlusion_plan"], None)
        self.assertTrue(all(o["n_occluders"] == 0 for o in bg["oracle"]["occlusion"]))
        for t in range(len(bg["frames"])):
            self.assertEqual(tuple(int(c) for c in bg["frames"][t][0, 0]), tuple(bg["background_rgb"][t]))
        # A background change is external: it does not advance the agent step.
        self.assertTrue(all(ev["step_index"] == t for t, ev in enumerate(bg["events"])))

    def test_zero_step_episode_is_supported(self):
        ep = q2.generate_multi_episode(0, n_steps=0, n_objects=2)
        self.assertEqual(ep["frames"].shape, (1, 80, 80, 3))
        self.assertEqual(ep["sensors"].shape, (1, 3))
        self.assertEqual(ep["actions"], [])
        self.assertEqual(ep["events"], [])
        self.assertEqual(ep["oracle"]["attribution"], [])
        self.assertEqual(len(ep["oracle"]["truth"]), 1)
        self.assertTrue(q2.check_episode_consistency(ep)["ok"])
        budget = q2.episode_budget(ep)
        self.assertEqual(
            (budget["episodes"], budget["actions"], budget["initial_observations"], budget["followup_observations"]),
            (1, 0, 1, 0),
        )

    def test_invalid_episode_arguments(self):
        with self.assertRaises(ValueError):
            q2.generate_multi_episode(0, n_steps=-1)
        with self.assertRaises(ValueError):
            q2.generate_multi_episode(0, n_steps=8, bg_change_prob=1.5)
        with self.assertRaises(ValueError):
            q2.generate_multi_episode(0, n_steps=8, occluder_prob=-0.1)
        with self.assertRaises(ValueError):
            q2.generate_multi_episode(0, n_steps=8, n_objects=9)


class PairedInterventionTests(Q2LearnerIsolationMixin, unittest.TestCase):
    def _pair(self):
        return q2.run_paired_intervention(
            q2.make_controlled_pair_env(), PAIR_ACTIONS, pair_id="q2-pair-test"
        )

    def test_paired_branches_share_initial_state_and_diverge_by_action(self):
        pair = self._pair()
        self.assertEqual(pair["schema"], q2.Q2_PAIRED_SCHEMA)
        self.assertEqual(pair["pair_id"], "q2-pair-test")
        self.assertEqual(pair["n_branches"], 2)
        a, b = pair["branches"]
        self.assertEqual(a["name"], "push_then_common")
        self.assertEqual(b["name"], "noop_then_common")
        self.assertEqual(a["actions"][1:], b["actions"][1:])  # same followup
        self.assertNotEqual(a["actions"][0], b["actions"][0])
        # Same initial state/frame/sensors/truth.
        self.assertTrue(np.array_equal(a["frames"][0], b["frames"][0]))
        self.assertTrue(np.array_equal(a["frames"][0], pair["initial_frame"]))
        self.assertTrue(np.array_equal(a["sensors"][0], b["sensors"][0]))
        self.assertTrue(np.array_equal(a["sensors"][0], pair["initial_sensors"]))
        self.assertEqual(a["oracle"]["initial_state"], b["oracle"]["initial_state"])
        self.assertEqual(a["oracle"]["initial_truth"], b["oracle"]["initial_truth"])
        self.assertEqual(a["oracle"]["initial_state"], pair["oracle"]["shared_initial_state"])
        # First action differs in outcome and in the real oracle geometry.
        self.assertEqual(a["events"][0]["outcome"], "moved")
        self.assertEqual(b["events"][0]["outcome"], "noop")
        self.assertFalse(np.array_equal(a["frames"][1], b["frames"][1]))
        rel_a0 = a["oracle"]["relations"][0]["pairs"][0]
        rel_b0 = b["oracle"]["relations"][0]["pairs"][0]
        self.assertTrue(rel_a0["adjacent"] and rel_b0["adjacent"])
        rel_a1 = a["oracle"]["relations"][1]["pairs"][0]
        rel_b1 = b["oracle"]["relations"][1]["pairs"][0]
        self.assertFalse(rel_a1["adjacent"])
        self.assertTrue(rel_b1["adjacent"])
        self.assertAlmostEqual(rel_a1["extent_gap_px"], 7.5, places=6)
        self.assertAlmostEqual(rel_b1["extent_gap_px"], 3.5, places=6)
        self.assertEqual(a["oracle"]["relation_events"][0]["pairs"][0]["event"], "separation")
        self.assertEqual(b["oracle"]["relation_events"][0]["pairs"][0]["event"], "contact_persisted")
        self.assertEqual(a["oracle"]["attribution"][0]["moved"][0]["track_id"], 2)
        self.assertEqual(b["oracle"]["attribution"][0]["moved"], [])
        # Followup action outcomes differ where holding/carry consequences differ.
        self.assertEqual(len(a["frames"]), len(a["actions"]) + 1)
        self.assertEqual(len(b["frames"]), len(b["actions"]) + 1)
        self.assertTrue(q2.check_pair_consistency(pair)["ok"])

    def test_paired_initial_env_is_not_mutated(self):
        env = q2.make_controlled_pair_env()
        before_state = env.state_dict()
        before_truth = env.truth()
        before_frame = env.render().copy()
        pair = q2.run_paired_intervention(env, PAIR_ACTIONS, pair_id="immutable")
        self.assertEqual(env.state_dict(), before_state)
        self.assertEqual(env.truth(), before_truth)
        self.assertTrue(np.array_equal(env.render(), before_frame))
        self.assertEqual(env.step_index, 0)
        self.assertTrue(np.array_equal(pair["initial_frame"], before_frame))
        # Mapping form and the paired_intervention alias are supported.
        pair2 = q2.paired_intervention(q2.make_controlled_pair_env(), {"x": [NOOP], "y": [PUSH]})
        self.assertEqual([b["name"] for b in pair2["branches"]], ["x", "y"])
        self.assertEqual(pair2["n_branches"], 2)

    def test_paired_budget_counts_each_branch_even_with_shared_state(self):
        pair = self._pair()
        budget = q2.paired_budget(pair)
        self.assertEqual(budget["episodes"], 2)
        self.assertEqual(budget["n_branches"], 2)
        self.assertEqual(budget["actions"], 16)
        self.assertEqual(budget["initial_observations"], 2)
        self.assertEqual(budget["followup_observations"], 16)
        self.assertEqual(budget["total_observations"], 18)
        self.assertEqual(budget["unique_initial_states"], 1)  # shared state, but NOT free
        self.assertEqual(len(budget["per_branch"]), 2)
        for row in budget["per_branch"]:
            self.assertEqual(row["episodes"], 1)
            self.assertEqual(row["actions"], 8)
            self.assertEqual(row["initial_observations"], 1)
            self.assertEqual(row["followup_observations"], 8)
            self.assertEqual(row["total_observations"], 9)
        self.assertEqual({r["pair_id"] for r in budget["per_branch"]}, {"q2-pair-test"})
        self.assertEqual({r["name"] for r in budget["per_branch"]}, set(PAIR_ACTIONS))
        # Same result from a bare list of branches or a list of pairs.
        self.assertEqual(q2.paired_budget(pair["branches"]), budget)
        self.assertEqual(q2.paired_budget([pair]), budget)
        # episode_budget counts branches as episodes too.
        as_eps = q2.episode_budget(pair)
        for key in ("episodes", "actions", "initial_observations", "followup_observations", "total_observations"):
            self.assertEqual(as_eps[key], budget[key])

    def test_paired_branches_can_have_different_lengths(self):
        env = q2.make_controlled_pair_env()
        pair = q2.run_paired_intervention(
            env, [{"name": "short", "actions": [NOOP]}, {"name": "long", "actions": [PUSH, PUSH, NOOP]}]
        )
        budget = q2.paired_budget(pair)
        self.assertEqual(budget["episodes"], 2)
        self.assertEqual(budget["actions"], 4)
        self.assertEqual(budget["initial_observations"], 2)
        self.assertEqual(budget["followup_observations"], 4)
        self.assertEqual(budget["total_observations"], 6)
        self.assertEqual(budget["actions_per_episode"]["histogram"], {"1": 1, "3": 1})
        self.assertEqual(budget["per_branch"][0]["followup_observations"], 1)
        self.assertEqual(budget["per_branch"][1]["followup_observations"], 3)
        self.assertTrue(q2.check_pair_consistency(pair)["ok"])

    def test_paired_invalid_inputs_are_rejected_without_state_change(self):
        env = q2.make_controlled_pair_env()
        state = env.state_dict()
        with self.assertRaises(ValueError):
            q2.run_paired_intervention(env, [{"name": "only", "actions": [NOOP]}])
        with self.assertRaises(ValueError):
            q2.run_paired_intervention(env, [{"name": "a", "actions": [NOOP]}, {"name": "a", "actions": [PUSH]}])
        with self.assertRaises(ValueError):
            q2.run_paired_intervention(env, {"a": [99], "b": [NOOP]})
        with self.assertRaises(ValueError):
            q2.run_paired_intervention(env, {"a": [True], "b": [NOOP]})
        with self.assertRaises(TypeError):
            q2.run_paired_intervention(object(), {"a": [NOOP], "b": [NOOP]})
        self.assertEqual(env.state_dict(), state)
        # Failed validation never writes to the caller's env; step_index remains 0.

    def test_learner_view_of_pair_drops_all_oracles(self):
        pair = self._pair()
        learner = self.assert_learner_safe(pair)
        self.assertNotIn("oracle", learner)
        self.assertEqual(learner["pair_id"], "q2-pair-test")
        self.assertEqual(len(learner["branches"]), 2)
        for branch in learner["branches"]:
            self.assertNotIn("oracle", branch)
            self.assertNotIn("relations", branch)
            self.assertNotIn("occlusion", branch)
            self.assertTrue(set(branch.keys()) <= set(q2.Q2_LEARNER_KEYS))
            self.assertNotIn("track_id", json.dumps(_strip_arrays(branch), sort_keys=True))
        # Oracle fields still exist on the un-stripped pair branches.
        for branch in pair["branches"]:
            self.assertIn("track_id", branch["oracle"]["truth"][0]["objects"][0])
            self.assertIn("adjacent", branch["oracle"]["relations"][0]["pairs"][0])

    def test_carry_min_gap_violation_is_recorded_in_oracle(self):
        # Documents the real World limitation: carry does not collision-check.
        env = q2.make_controlled_pair_env()
        self.assertTrue(env.step(GRASP)["events"]["success"])
        self.assertEqual(env.world.attached, 2)
        env.step(LEFT)  # carries object 2 left by 2 px: extent gap 3.5 -> 1.5
        rel = q2.relation_truth(env.truth())
        self.assertFalse(rel["state_valid"])
        self.assertFalse(rel["pairs"][0]["min_gap_ok"])
        self.assertTrue(rel["pairs"][0]["adjacent"])
        self.assertAlmostEqual(rel["pairs"][0]["extent_gap_px"], 1.5, places=6)
        self.assertFalse(env.world.is_valid_state())

        pair = q2.run_paired_intervention(
            q2.make_controlled_pair_env(),
            [
                {"name": "grasp_left", "actions": [GRASP, LEFT, NOOP]},
                {"name": "noop_noop", "actions": [NOOP, NOOP, NOOP]},
            ],
        )
        branch = pair["branches"][0]
        self.assertTrue(branch["oracle"]["state_valid"][1])   # after grasp only
        self.assertFalse(branch["oracle"]["state_valid"][2])  # after carry-left
        self.assertFalse(branch["oracle"]["relations"][2]["state_valid"])
        self.assertTrue(q2.check_pair_consistency(pair)["ok"])


class SummaryAndBudgetTests(Q2LearnerIsolationMixin, unittest.TestCase):
    def test_episode_budget_counts_actions_and_observations(self):
        eps = [
            q2.generate_multi_episode(0, n_steps=0),
            q2.generate_multi_episode(1, n_steps=3),
            q2.generate_multi_episode(2, n_steps=8),
        ]
        budget = q2.episode_budget(eps)
        self.assertEqual(budget["episodes"], 3)
        self.assertEqual(budget["actions"], 11)
        self.assertEqual(budget["initial_observations"], 3)
        self.assertEqual(budget["followup_observations"], 11)
        self.assertEqual(budget["total_observations"], 14)
        self.assertEqual(budget["actions_per_episode"]["min"], 0)
        self.assertEqual(budget["actions_per_episode"]["max"], 8)
        self.assertEqual(budget["actions_per_episode"]["histogram"], {"0": 1, "3": 1, "8": 1})
        self.assertEqual([r["actions"] for r in budget["per_episode"]], [0, 3, 8])
        self.assertEqual([r["initial_observations"] for r in budget["per_episode"]], [1, 1, 1])
        self.assertEqual(sum(r["followup_observations"] for r in budget["per_episode"]), 11)
        self.assertEqual(len({r["episode_id"] for r in budget["per_episode"]}), 3)
        single = q2.episode_budget(eps[1])
        self.assertEqual((single["episodes"], single["actions"], single["initial_observations"], single["followup_observations"]), (1, 3, 1, 3))

    def test_budget_rejects_malformed_episode(self):
        ep = q2.generate_multi_episode(0, n_steps=2)
        bad = dict(ep)
        bad["frames"] = ep["frames"][:-1]
        with self.assertRaises(ValueError):
            q2.episode_budget([bad])
        with self.assertRaises(ValueError):
            q2.episode_budget([{"frames": [], "sensors": []}])
        with self.assertRaises(TypeError):
            q2.episode_budget([1])

    def test_summary_matches_oracle_and_budget(self):
        eps = [q2.generate_multi_episode(seed, n_steps=6) for seed in range(8)]
        pair = q2.run_paired_intervention(q2.make_controlled_pair_env(), PAIR_ACTIONS, pair_id="q2-pair-summary")
        summary = q2.summarize_episodes(eps, [pair])
        self.assertEqual(summary["schema"], "mdl-q2-summary-v1")
        self.assertIn("no relational learner", summary["purpose"])
        self.assertEqual(summary["budget"]["episodes"], q2.episode_budget(eps))
        self.assertEqual(summary["budget"]["paired_branches"], q2.paired_budget(pair))
        self.assertEqual(summary["budget"]["combined"], q2.episode_budget(eps + pair["branches"]))
        combined = summary["budget"]["combined"]
        self.assertEqual(combined["episodes"], 8 + 2)
        self.assertEqual(combined["actions"], 48 + 16)
        self.assertEqual(combined["initial_observations"], 10)
        self.assertEqual(combined["followup_observations"], 64)
        self.assertEqual(combined["total_observations"], 74)
        self.assertEqual(combined["unique_initial_states"], 8 + 1)

        # Action / outcome totals agree with the recorded events.
        n_actions = sum(len(ep["actions"]) for ep in eps)
        self.assertEqual(summary["actions"]["count"], n_actions)
        self.assertEqual(sum(summary["actions"]["action_counts"].values()), n_actions)
        self.assertEqual(sum(summary["actions"]["outcome_counts"].values()), n_actions)
        self.assertEqual(summary["actions"]["success_count"] + summary["actions"]["failure_count"], n_actions)
        self.assertEqual(
            summary["actions"]["success_count"],
            sum(1 for ep in eps for ev in ep["events"] if ev["success"]),
        )

        # Objects / combos.
        all_initial_objects = [o for ep in eps for o in ep["oracle"]["initial_truth"]["objects"]]
        self.assertEqual(summary["objects"]["total_initial_objects"], len(all_initial_objects))
        self.assertEqual(sum(summary["objects"]["shape_counts"].values()), len(all_initial_objects))
        self.assertEqual(sum(summary["objects"]["color_counts"].values()), len(all_initial_objects))
        self.assertEqual(sum(summary["objects"]["combo_counts"].values()), len(all_initial_objects))
        self.assertEqual(
            summary["objects"]["distinct_combos"],
            len({f'{o["shape"]}|{o["color"]}' for o in all_initial_objects}),
        )
        self.assertEqual(summary["objects"]["n_standard_combos"], 16)
        self.assertEqual(
            sorted(summary["objects"]["combo_counts"].keys()),
            sorted(f"{s}|{c}" for s in SHAPES for c in COLORS),
        )

        # Relations / occlusion recomputed independently from the oracle.
        pair_obs = sum(len(rel["pairs"]) for ep in eps for rel in ep["oracle"]["relations"])
        adj_obs = sum(1 for ep in eps for rel in ep["oracle"]["relations"] for p in rel["pairs"] if p["adjacent"])
        self.assertEqual(summary["relations"]["object_pair_observations"], pair_obs)
        self.assertEqual(summary["relations"]["adjacent_pair_observations"], adj_obs)
        events = [
            pe["event"]
            for ep in eps
            for re in ep["oracle"]["relation_events"]
            for pe in re["pairs"]
        ]
        for name in ("contact_onset", "separation", "contact_persisted", "remained_separated"):
            self.assertEqual(summary["relations"]["pair_event_counts"][name], events.count(name))
        initial_pairs = sum(len(ep["oracle"]["relations"][0]["pairs"]) for ep in eps)
        self.assertEqual(sum(summary["relations"]["pair_event_counts"].values()), pair_obs - initial_pairs)
        self.assertEqual(
            summary["relations"]["episodes_with_adjacent_pair"],
            sum(1 for ep in eps if any(p["adjacent"] for rel in ep["oracle"]["relations"] for p in rel["pairs"])),
        )
        self.assertEqual(
            summary["relations"]["episodes_with_separation"],
            sum(1 for ep in eps if any(pe["event"] == "separation" for re in ep["oracle"]["relation_events"] for pe in re["pairs"])),
        )
        occl_added = sum(1 for ep in eps for c in ep["external_changes"] if c["kind"] == "occluder_added")
        occl_removed = sum(1 for ep in eps for c in ep["external_changes"] if c["kind"] == "occluder_removed")
        self.assertEqual(summary["occlusion"]["occluder_added_events"], occl_added)
        self.assertEqual(summary["occlusion"]["occluder_removed_events"], occl_removed)
        self.assertEqual(summary["external"]["background_changes"], sum(1 for ep in eps for c in ep["external_changes"] if c["kind"] == "background"))
        occ_any = sum(1 for ep in eps for occ in ep["oracle"]["occlusion"] for o in occ["objects"] if o["any_occlusion"])
        self.assertEqual(summary["occlusion"]["occluded_object_observations"], occ_any)

        # Paired section.
        paired = summary["paired"]
        self.assertEqual(paired["n_pairs"], 1)
        self.assertEqual(paired["n_branches"], 2)
        entry = paired["entries"][0]
        self.assertTrue(entry["initial_frames_identical"])
        self.assertTrue(entry["initial_sensors_identical"])
        self.assertTrue(entry["initial_states_identical"])
        self.assertTrue(entry["initial_truths_identical"])
        self.assertTrue(entry["first_actions_differ"])
        self.assertTrue(entry["any_frame_divergence"])
        self.assertTrue(entry["any_relation_divergence"])
        self.assertEqual(entry["first_actions"], [PUSH, NOOP])
        self.assertEqual(entry["relation_divergence_counts_by_step"]["1"], 1)
        # Summary itself contains no round-trip problem.
        json.dumps(summary)

    def test_summary_handles_empty_input(self):
        summary = q2.summarize_episodes()
        self.assertEqual(summary["budget"]["episodes"]["episodes"], 0)
        self.assertEqual(summary["budget"]["combined"]["episodes"], 0)
        self.assertEqual(summary["actions"]["count"], 0)
        self.assertEqual(summary["actions"]["success_rate"], 0.0)
        self.assertEqual(summary["paired"]["n_pairs"], 0)
        self.assertEqual(summary["objects"]["total_initial_objects"], 0)
        self.assertEqual(summary["objects"]["standard_combos_missing"], [f"{s}|{c}" for s in SHAPES for c in COLORS])
        json.dumps(summary)


class SerializationReplayTests(Q2LearnerIsolationMixin, unittest.TestCase):
    def _episode_with_occlusion(self):
        for seed in range(24):
            ep = q2.generate_multi_episode(seed, n_steps=8)
            if ep["oracle"]["occlusion_plan"] is not None and ep["external_changes"]:
                return ep
        self.skipTest("no occluded demo episode found")

    def test_episode_replay_consistency_for_demo_like_bank(self):
        eps = [q2.generate_multi_episode(seed, n_steps=8) for seed in range(6)]
        for index, ep in enumerate(eps):
            report = q2.check_episode_consistency(ep)
            self.assertTrue(report["ok"], msg=f"seed={index}: {report['first_mismatch']}")
            self.assertEqual(report["n_observations_checked"], 9)
            self.assertEqual(report["n_transitions_checked"], 8)
            self.assertEqual(report["n_issues"], 0)

    def test_episode_json_roundtrip_and_replay(self):
        ep = self._episode_with_occlusion()
        self.assertTrue(q2.check_episode_consistency(ep)["ok"])
        data = q2.episode_to_serializable(ep)
        text = json.dumps(data)
        restored = q2.episode_from_serializable(json.loads(text))
        self.assertEqual(restored["frames"].dtype, np.uint8)
        self.assertEqual(restored["frames"].shape, ep["frames"].shape)
        self.assertEqual(restored["sensors"].dtype, np.float32)
        self.assertTrue(np.array_equal(restored["frames"], ep["frames"]))
        self.assertTrue(np.array_equal(restored["sensors"], ep["sensors"]))
        self.assertEqual(restored["actions"], ep["actions"])
        self.assertEqual(restored["events"], ep["events"])
        self.assertEqual(restored["oracle"], ep["oracle"])
        self.assertEqual(q2.to_jsonable(restored), data)
        report = q2.check_episode_consistency(restored)
        self.assertTrue(report["ok"], msg=report["first_mismatch"])

    def test_pair_json_roundtrip_and_replay(self):
        pair = q2.run_paired_intervention(q2.make_controlled_pair_env(), PAIR_ACTIONS, pair_id="q2-pair-rt")
        data = q2.to_jsonable(pair)
        text = json.dumps(data)
        restored = q2.paired_from_serializable(json.loads(text))
        self.assertEqual(restored["n_branches"], 2)
        self.assertTrue(np.array_equal(restored["initial_frame"], pair["initial_frame"]))
        self.assertTrue(np.array_equal(restored["initial_sensors"], pair["initial_sensors"]))
        for original, back in zip(pair["branches"], restored["branches"]):
            self.assertTrue(np.array_equal(original["frames"], back["frames"]))
            self.assertTrue(np.array_equal(original["sensors"], back["sensors"]))
            self.assertEqual(original["actions"], back["actions"])
            self.assertEqual(original["oracle"], back["oracle"])
        report = q2.check_pair_consistency(restored)
        self.assertTrue(report["ok"], msg=report["first_mismatch"])

    def test_replay_detects_frame_tampering(self):
        ep = self._episode_with_occlusion()
        data = json.loads(json.dumps(q2.to_jsonable(ep)))
        data["frames"][2][0][0][0] = (int(data["frames"][2][0][0][0]) + 7) % 256
        tampered = q2.episode_from_serializable(data)
        report = q2.check_episode_consistency(tampered)
        self.assertFalse(report["ok"])
        self.assertFalse(report["frames_equal"])
        self.assertIsNotNone(report["first_mismatch"])

    def test_replay_detects_action_tampering_and_relabelled_oracle(self):
        pair = q2.run_paired_intervention(q2.make_controlled_pair_env(), PAIR_ACTIONS, pair_id="q2-pair-tamper")
        data = json.loads(json.dumps(q2.to_jsonable(pair)))
        data["branches"][0]["actions"][0] = NOOP  # was PUSH
        tampered = q2.paired_from_serializable(data)
        report = q2.check_pair_consistency(tampered)
        self.assertFalse(report["ok"])
        self.assertFalse(report["per_branch"][0]["visible_events_equal"])

        ep = q2.generate_multi_episode(2, n_steps=8)
        data = json.loads(json.dumps(q2.to_jsonable(ep)))
        data["oracle"]["truth"][3]["objects"][0]["x"] += 1.0
        tampered_ep = q2.episode_from_serializable(data)
        report = q2.check_episode_consistency(tampered_ep)
        self.assertFalse(report["ok"])
        self.assertFalse(report["oracle_truth_equal"])


if __name__ == "__main__":
    unittest.main()
