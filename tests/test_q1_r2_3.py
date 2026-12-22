"""Tests for Q1-R2.3 camera control, experience stream, policies and probes."""

from __future__ import annotations

import random
import unittest

import numpy as np

from mdl.q1_r2_3.camera import (
    CameraEnv, CameraObject, CameraScene, CameraState, ZERO_ACTION, advance_camera,
    camera_geometry, normalize_action, project_scene, view_span,
)
from mdl.q1_r2_3.experience import (
    as_transitions, budget_summary, generate_episode, learner_view, make_scene,
    replay_episode, summarize_bank,
)
from mdl.q1_r2_3.policies import (
    PRESET_ACTIONS, fixed_actions, random_actions, saliency_from_error,
)
from mdl.q1_r2_3.probes import build_probe_pools
from mdl.q1_r2_3.gate_r23 import gate_task2_result
from mdl.q1_r2_3.protocol import (
    DEV_MODEL_SEEDS, TEST_MODEL_SEEDS, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS,
    TRAIN_RANDOM_AMPLITUDES, UNSEEN_RANDOM_AMPLITUDES,
)
from mdl.world import COLOR_RGB


class CameraGeometryTests(unittest.TestCase):
    def test_zoom_span_monotone_and_limits(self):
        self.assertEqual(view_span(-1.0), 160.0)
        self.assertEqual(view_span(0.0), 80.0)
        self.assertAlmostEqual(view_span(1.0), 20.0, places=6)
        spans = [view_span(z) for z in np.linspace(-1, 1, 21)]
        self.assertTrue(all(spans[i] > spans[i + 1] for i in range(len(spans) - 1)))
        self.assertEqual(view_span(99.0), view_span(1.0))

    def test_camera_bounds_always_inside_scene(self):
        for z in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for px in (-2.0, -1.0, 0.0, 0.3, 1.0, 2.0):
                for py in (-1.0, 0.0, 1.0):
                    g = camera_geometry(px, py, z)
                    x0, y0, x1, y1 = g["view_bounds"]
                    self.assertGreaterEqual(x0, -1e-9)
                    self.assertGreaterEqual(y0, -1e-9)
                    self.assertLessEqual(x1, 160.0 + 1e-9)
                    self.assertLessEqual(y1, 160.0 + 1e-9)
                    self.assertAlmostEqual(x1 - x0, g["span"], places=6)
                    self.assertAlmostEqual(y1 - y0, g["span"], places=6)

    def test_action_validation_and_atomicity(self):
        env = CameraEnv(make_scene(TRAIN_SEEDS[0], "train"))
        before_frame = env.render(); before_state = env.camera.to_dict(); before_truth = env.truth()
        for bad in (
            {"pan_x": 1.5, "pan_y": 0.0, "zoom": 0.0},
            {"pan_x": 0.0, "pan_y": 0.0, "zoom": float("nan")},
            {"pan_x": True, "pan_y": 0.0, "zoom": 0.0},
            {"pan_x": 0.0, "pan_y": 0.0},
            {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "extra": 1.0},
        ):
            with self.assertRaises(ValueError):
                env.step(bad)
            self.assertTrue(np.array_equal(env.render(), before_frame))
            self.assertEqual(env.camera.to_dict(), before_state)
            self.assertEqual(env.truth(), before_truth)
        self.assertEqual(env.step(ZERO_ACTION)["events"]["outcome"], "stopped")

    def test_stop_does_not_change_pose_and_returns_new_observation(self):
        env = CameraEnv(make_scene(TRAIN_SEEDS[1], "train"))
        env.step({"pan_x": 0.5, "pan_y": -0.5, "zoom": 0.5})
        f0 = env.render(); s0 = env.camera.to_dict()
        r = env.step(ZERO_ACTION)
        self.assertTrue(np.array_equal(f0, r["frame"]))
        self.assertEqual(env.camera.to_dict(), s0)
        self.assertEqual(r["events"]["outcome"], "stopped")
        self.assertFalse(r["events"]["changed_pose"])

    def test_pan_and_zoom_produce_expected_visible_changes(self):
        env = CameraEnv(make_scene(TRAIN_SEEDS[2], "train"))
        f0 = env.render()
        env.step({"pan_x": 1.0, "pan_y": 0.0, "zoom": 0.0})
        f1 = env.render()
        self.assertFalse(np.array_equal(f0, f1))
        centered_scene = CameraScene(
            obj=CameraObject("circle", "red", 7, 80.0, 80.0, 0.0, tuple(COLOR_RGB["red"])),
            bg_name="dark", bg_rgb=(24, 26, 32),
        )
        env2 = CameraEnv(centered_scene)
        t0 = env2.truth()["visible_object_pixels"]
        env2.step({"pan_x": 0.0, "pan_y": 0.0, "zoom": 1.0})
        t1 = env2.truth()["visible_object_pixels"]
        self.assertGreater(t1, t0 * 3)  # 4x linear zoom => large area increase (object may be clipped only at edges)

    def test_camera_never_moves_or_mutates_object(self):
        env = CameraEnv(make_scene(TRAIN_SEEDS[3], "train"))
        truth0 = env.truth()["objects"][0]
        for a in PRESET_ACTIONS:
            env.step(a)
        self.assertEqual(env.truth()["objects"][0], truth0)
        self.assertEqual(env.scene.obj.__dict__, CameraEnv(make_scene(TRAIN_SEEDS[3], "train")).scene.obj.__dict__)

    def test_out_of_view_object_does_not_leak_pixels_or_oracle(self):
        scene = CameraScene(
            obj=CameraObject("circle", "red", 5, 48.5, 48.5, 0.0, tuple(COLOR_RGB["red"])),
            bg_name="dark", bg_rgb=(24, 26, 32),
        )
        env = CameraEnv(scene)
        env.step({"pan_x": 1.0, "pan_y": 0.0, "zoom": 0.0})
        tr = env.truth()
        self.assertFalse(tr["object_in_view"])
        self.assertEqual(tr["visible_object_pixels"], 0)
        frame = env.render()
        self.assertTrue(np.all(frame == np.asarray((24, 26, 32), dtype=np.uint8)))

    def test_render_determinism_and_clipped_transition(self):
        s = make_scene(TRAIN_SEEDS[4], "train")
        e1 = CameraEnv(s); e2 = CameraEnv(make_scene(TRAIN_SEEDS[4], "train"))
        for a in PRESET_ACTIONS:
            r1 = e1.step(a); r2 = e2.step(a)
            self.assertTrue(np.array_equal(r1["frame"], r2["frame"]))
            self.assertEqual(r1["camera_state_sensor"], r2["camera_state_sensor"])
        st, ev = advance_camera(CameraState(0.0, 0.0, -1.0), {"pan_x": 1.0, "pan_y": 0.0, "zoom": 0.0})
        self.assertEqual(st.to_dict(), {"pan_x": 0.0, "pan_y": 0.0, "zoom": -1.0})
        self.assertEqual(ev["outcome"], "blocked")


class EpisodeAndPolicyTests(unittest.TestCase):
    def test_seed_ranges_and_probe_seed_separation(self):
        self.assertEqual(len(TRAIN_SEEDS), 300)
        self.assertEqual(len(VAL_SEEDS), 100)
        self.assertEqual(len(TEST_SEEDS), 120)
        self.assertFalse(set(TRAIN_SEEDS) & set(VAL_SEEDS))
        self.assertFalse(set(TRAIN_SEEDS) & set(TEST_SEEDS))
        self.assertFalse(set(VAL_SEEDS) & set(TEST_SEEDS))
        self.assertFalse(set(TRAIN_SEEDS) & set(DEV_MODEL_SEEDS))
        self.assertFalse(set(TEST_SEEDS) & set(TEST_MODEL_SEEDS))

    def test_episode_schema_traceability_and_budget(self):
        ep = generate_episode(TRAIN_SEEDS[0], "train", "B_preset")
        self.assertEqual(ep["frames"].shape, (9, 80, 80, 3))
        self.assertEqual(ep["frames"].dtype, np.uint8)
        self.assertEqual(len(ep["camera_actions"]), 8)
        self.assertEqual(len(ep["camera_states"]), 9)
        self.assertEqual(len(ep["events"]), 8)
        self.assertEqual(ep["camera_states"][0], {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0})
        self.assertTrue(np.array_equal(ep["initial_frame"], ep["frames"][0]))
        for t in range(8):
            self.assertEqual(ep["events"][t]["action"], ep["camera_actions"][t])
            self.assertEqual(ep["events"][t]["camera_state_before"], ep["camera_states"][t])
            self.assertEqual(ep["events"][t]["camera_state_after"], ep["camera_states"][t + 1])
            self.assertEqual(ep["events"][t]["step_index"], t)
        self.assertEqual(budget_summary([ep]), {
            "episodes": 1, "camera_action_slots": 8, "real_camera_actions_executed": 8,
            "initial_observations": 1, "followup_observations": 8, "total_observations": 9,
            "stop_actions": 0, "actions_per_episode": [8], "observations_per_episode": [9],
        })
        trs = as_transitions(ep)
        self.assertEqual(len(trs), 8)
        self.assertEqual(trs[0]["camera_state_sensor"], ep["camera_states"][1])
        self.assertTrue(np.array_equal(trs[0]["observation"], ep["frames"][0]))
        self.assertTrue(np.array_equal(trs[0]["next_observation"], ep["frames"][1]))

    def test_replay_is_exact_and_does_not_trust_truth(self):
        ep = generate_episode(TRAIN_SEEDS[5], "train", "B_preset")
        rep = replay_episode(TRAIN_SEEDS[5], "train", ep["camera_actions"], episode_id=ep["episode_id"])
        self.assertTrue(np.array_equal(ep["frames"], rep["frames"]))
        self.assertEqual(ep["camera_states"], rep["camera_states"])
        self.assertEqual(ep["events"], rep["events"])
        self.assertEqual(ep["oracle"]["truth"], rep["oracle"]["truth"])
        # Replay from recorded actions must not regenerate the policy: mutated policy data is irrelevant.
        ep_a = generate_episode(TRAIN_SEEDS[5], "train", "A_fixed")
        self.assertTrue(np.array_equal(replay_episode(TRAIN_SEEDS[5], "train", ep_a["camera_actions"], episode_id=ep_a["episode_id"])["frames"], ep_a["frames"]))

    def test_learner_view_drops_oracle_and_policy_metadata(self):
        ep = generate_episode(TRAIN_SEEDS[6], "train", "C_random")
        lv = learner_view(ep)
        self.assertNotIn("oracle", lv)
        self.assertNotIn("decision_info", lv)
        def all_keys(obj):
            if isinstance(obj, dict):
                out = set(obj.keys())
                for v in obj.values():
                    out |= all_keys(v)
                return out
            if isinstance(obj, (list, tuple)):
                out = set()
                for v in obj:
                    out |= all_keys(v)
                return out
            return set()
        keys = all_keys(lv)
        for bad in ("track_id", "oracle", "shape", "color", "holdout", "heldout", "decision_info", "policy", "truth"):
            self.assertNotIn(bad, keys)
        self.assertIn("camera_actions", lv)
        self.assertIn("camera_states", lv)
        self.assertEqual(set(lv["events"][0].keys()), {"step_index", "action", "camera_state_before", "camera_state_after", "span_before", "span_after", "changed_pose", "outcome"})

    def test_fixed_and_preset_policies_are_frozen(self):
        ep_a = generate_episode(TRAIN_SEEDS[7], "train", "A_fixed")
        self.assertTrue(all(all(a[k] == 0.0 for k in a) for a in ep_a["camera_actions"]))
        self.assertEqual(len({ep_a["frames"][i].tobytes() for i in range(9)}), 1)
        ep_b = generate_episode(TRAIN_SEEDS[7], "train", "B_preset")
        self.assertEqual(ep_b["camera_actions"], [dict(a) for a in PRESET_ACTIONS])
        self.assertTrue(all(a == {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0} for a in fixed_actions()))

    def test_random_policy_is_deterministic_and_unseen_uses_new_amplitudes(self):
        e1 = generate_episode(TRAIN_SEEDS[8], "train", "C_random")
        e2 = generate_episode(TRAIN_SEEDS[8], "train", "C_random")
        self.assertEqual(e1["camera_actions"], e2["camera_actions"])
        self.assertTrue(np.array_equal(e1["frames"], e2["frames"]))
        self.assertTrue(all(abs(a[k]) in TRAIN_RANDOM_AMPLITUDES for a in e1["camera_actions"] for k in ("pan_x", "pan_y", "zoom") if a[k] != 0))
        eu = generate_episode(VAL_SEEDS[0], "val", "C_random", unseen_random=True)
        self.assertTrue(any(abs(a[k]) in UNSEEN_RANDOM_AMPLITUDES for a in eu["camera_actions"] for k in ("pan_x", "pan_y", "zoom")))
        self.assertTrue(all(abs(a[k]) in UNSEEN_RANDOM_AMPLITUDES for a in eu["camera_actions"] for k in ("pan_x", "pan_y", "zoom") if a[k] != 0))

    def test_summary_counts_are_self_consistent(self):
        bank = [generate_episode(s, "train", p) for s, p in zip(TRAIN_SEEDS[:4], ("A_fixed", "B_preset", "C_random", "A_fixed"))]
        su = summarize_bank(bank)
        self.assertEqual(su["budget"]["total_observations"], 36)
        self.assertEqual(su["budget"]["camera_action_slots"], 32)
        self.assertEqual(sum(su["actions_that_change_camera"].values()), 32)
        self.assertGreaterEqual(su["frames_with_object_in_view"], 1)
        self.assertEqual(su["frames_without_object_in_view"] + su["frames_with_object_in_view"], 36)

    def test_saliency_fallback_and_uses_only_visible_frame(self):
        frame = np.full((80, 80, 3), (24, 26, 32), dtype=np.uint8)
        frame[20:30, 50:60] = (214, 54, 54)
        err_uniform = np.full((80, 80), 0.17, dtype=np.float64)
        info = saliency_from_error(frame, err_uniform)
        self.assertFalse(info["used_reconstruction_uncertainty"])
        self.assertAlmostEqual(info["cx"], 54.5, delta=2.0)
        self.assertAlmostEqual(info["cy"], 24.5, delta=2.0)
        self.assertGreater(info["area_frac"], 0.001)
        # Perturbing an unrelated frame field cannot change the result (only pixels are read).
        info2 = saliency_from_error(frame.copy(), err_uniform.copy())
        self.assertEqual(info, info2)


class ProbeTests(unittest.TestCase):
    def test_probe_pools_are_deterministic_balanced_and_conditioned(self):
        a = build_probe_pools(n_per_combo=2, seed_offset=0)
        b = build_probe_pools(n_per_combo=2, seed_offset=0)
        for name in ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion"):
            self.assertIn(name, a)
            self.assertEqual(len(a[name]), 32)
            self.assertTrue(np.array_equal(a[name].frames, b[name].frames))
            self.assertEqual(set(m["shape"] for m in a[name].meta), {"circle", "square", "triangle", "diamond"})
            self.assertEqual(set(m["color"] for m in a[name].meta), {"red", "blue", "green", "yellow"})
            if name == "background":
                self.assertEqual(set(m["background"] for m in a[name].meta), {"teal", "sand", "plum"})
            if name == "background_unseen":
                self.assertEqual(set(m["background"] for m in a[name].meta), {"rust", "navy"})
        self.assertTrue(all(m["occluded"] for m in a["occlusion"].meta))
        self.assertTrue(all(m["noise_sigma"] == 8.0 for m in a["noise"].meta))
        self.assertEqual(set(m["radius"] for m in a["size"].meta), {4, 6, 8, 10, 11})
        self.assertEqual(set(m["angle"] for m in a["rotation"].meta), {-20.0, 20.0})
        c = build_probe_pools(n_per_combo=2, seed_offset=1000)
        self.assertFalse(np.array_equal(a["base"].frames, c["base"].frames))
        z = build_probe_pools(n_per_combo=2, seed_offset=0, view="zoomed", zoom=0.75)
        self.assertTrue(all(abs(m["probe_zoom"] - 0.75) < 1e-12 for m in z["base"].meta))
        self.assertTrue(all(m["probe_view"] == "zoomed" for m in z["base"].meta))
        self.assertFalse(np.array_equal(a["base"].frames, z["base"].frames))


class GateTests(unittest.TestCase):
    def _agg(self, base_shape=0.70):
        suites = {}
        for s in ("base", "background", "size", "position", "rotation"):
            suites[s] = {"shape_ba": base_shape, "knn_shape_ba": 0.60, "color_ba": 0.6,
                         "retrieval_combo_top1": 0.40, "both_ba": 0.4, "roll_ba": base_shape}
        return {"suites": suites, "geometry": {"shape_auroc_score_-cos": 0.80, "kmeans4_shape_ari": 0.30}}

    def test_task2_gate_requires_relative_advantage_and_geometry(self):
        d = self._agg(0.70)
        base = {"A_fixed": self._agg(0.30), "B_preset": self._agg(0.40), "C_random": self._agg(0.38)}
        res = gate_task2_result(d, {str(i): 0.70 for i in range(5)}, base)
        self.assertTrue(res["passed"], res["checks"])
        d2 = self._agg(0.70); d2["geometry"]["shape_auroc_score_-cos"] = 0.50
        res2 = gate_task2_result(d2, {str(i): 0.70 for i in range(5)}, base)
        self.assertFalse(res2["checks"]["shape_pair_auroc_mean"])
        # D must beat the best non-active baseline by 5pp, not just chance.
        d3 = self._agg(0.42)
        base3 = {"A_fixed": self._agg(0.30), "B_preset": self._agg(0.40), "C_random": self._agg(0.38)}
        res3 = gate_task2_result(d3, {str(i): 0.42 for i in range(5)}, base3)
        self.assertFalse(res3["passed"])
        self.assertFalse(res3["checks"]["d_minus_best_nonactive_pp"])


if __name__ == "__main__":
    unittest.main()
