"""Unit tests for Q1-R2.4 seeds, five-strategy budget, experience schema, probes and efficiency."""

from __future__ import annotations

import unittest

import numpy as np

from mdl.q1_r2_4.efficiency import efficiency_summary
from mdl.q1_r2_4.experience import (
    as_transitions_r24, budget_summary_r24, generate_episode_r24, learner_view_r24,
    make_scene_r24, replay_episode_r24, scene_seed_table,
)
from mdl.q1_r2_4.probes import build_functional_pools, build_probe_views
from mdl.q1_r2_4.protocol import (
    STRATEGIES, DIAG_SEEDS, FORMAL_SEEDS, DIAG_PROBE_OFFSET, TEST_PROBE_OFFSET,
)


def _all_keys(obj):
    if isinstance(obj, dict):
        out = set(obj.keys())
        for v in obj.values():
            out |= _all_keys(v)
        return out
    if isinstance(obj, (list, tuple)):
        out = set()
        for v in obj:
            out |= _all_keys(v)
        return out
    return set()


class R24SeedAndEpisodeTests(unittest.TestCase):
    def test_independent_seed_blocks_and_scene_generation(self):
        all_seeds = set()
        for run_seed in DIAG_SEEDS + FORMAL_SEEDS:
            t = scene_seed_table(run_seed)
            self.assertEqual([len(t["train"]), len(t["val"]), len(t["test"])], [300, 100, 120])
            for split in ("train", "val", "test"):
                self.assertFalse(all_seeds & set(t[split]))
                all_seeds |= set(t[split])
            a = make_scene_r24(t["train"][0], "train", 0)
            b = make_scene_r24(t["train"][0], "train", 0)
            self.assertEqual(a.obj.__dict__, b.obj.__dict__)
            self.assertEqual(a.bg_rgb, b.bg_rgb)

    def test_A_and_E_share_scene_and_budget_but_not_initial_zoom(self):
        seed = scene_seed_table(DIAG_SEEDS[0])["val"][0]
        ep_a = generate_episode_r24(seed, "val", 0, "A_fixed")
        ep_e = generate_episode_r24(seed, "val", 0, "E_matched_zoom", matched_zoom=0.5)
        self.assertEqual(ep_a["oracle"]["initial_truth"]["objects"], ep_e["oracle"]["initial_truth"]["objects"])
        self.assertEqual(ep_a["oracle"]["initial_truth"]["bg_rgb"], ep_e["oracle"]["initial_truth"]["bg_rgb"])
        self.assertEqual(ep_a["frames"].shape, (9, 80, 80, 3))
        self.assertEqual(ep_e["frames"].shape, (9, 80, 80, 3))
        self.assertTrue(all(all(a[k] == 0.0 for k in a) for a in ep_a["camera_actions"]))
        self.assertTrue(all(all(a[k] == 0.0 for k in a) for a in ep_e["camera_actions"]))
        self.assertEqual(ep_a["camera_states"][0]["zoom"], 0.0)
        self.assertEqual(ep_e["camera_states"][0]["zoom"], 0.5)
        self.assertEqual(budget_summary_r24([ep_a]), budget_summary_r24([ep_e]))
        self.assertEqual(budget_summary_r24([ep_a])["camera_action_slots"], 8)
        self.assertEqual(budget_summary_r24([ep_a])["total_observations"], 9)
        lv = learner_view_r24(ep_a)
        self.assertNotIn("oracle", _all_keys(lv))
        self.assertNotIn("decision_info", _all_keys(lv))
        self.assertNotIn("strategy", _all_keys(lv))
        self.assertEqual(len(lv["observation_references"]), 9)
        self.assertEqual(len(set(lv["observation_references"])), 9)
        self.assertEqual(lv["observation_references"][0], ep_a["episode_id"] + "#frame-000")
        self.assertTrue(all(abs(lv["observation_timestamps"][i + 1] - lv["observation_timestamps"][i] - 1) < 1e-9 for i in range(8)))
        tr = as_transitions_r24(ep_a)[0]
        for k in ("episode_id", "step", "camera_action", "observation_reference", "camera_state", "observation_timestamp", "outcome"):
            self.assertIn(k, tr)
        rep = replay_episode_r24(seed, "val", 0, "A_fixed", ep_a["camera_actions"], episode_id=ep_a["episode_id"])
        self.assertTrue(np.array_equal(rep["frames"], ep_a["frames"]))
        self.assertEqual(rep["camera_states"], ep_a["camera_states"])
        rep_e = replay_episode_r24(seed, "val", 0, "E_matched_zoom", ep_e["camera_actions"], matched_zoom=0.5, episode_id=ep_e["episode_id"])
        self.assertTrue(np.array_equal(rep_e["frames"], ep_e["frames"]))
        self.assertEqual(rep_e["camera_states"], ep_e["camera_states"])

    def test_r24_oracle_fields_and_efficiency(self):
        seed = scene_seed_table(DIAG_SEEDS[0])["train"][0]
        ep = generate_episode_r24(seed, "train", 0, "A_fixed")
        for tr in ep["oracle"]["truth"]:
            r = tr["r24"]
            for k in ("object_id", "object_bbox", "object_area", "object_shape", "object_color",
                      "object_visible_fraction", "object_center", "camera_true_state"):
                self.assertIn(k, r)
            self.assertLessEqual(r["object_visible_fraction"], 1.0 + 1e-9)
            self.assertGreaterEqual(r["object_visible_fraction"], 0.0)
        eff = efficiency_summary([ep])
        self.assertEqual(eff["n_observations"], 9)
        self.assertAlmostEqual(eff["object_visible_rate"], 1.0, places=6)
        self.assertLessEqual(eff["visible_fraction_of_full_object"]["max"], 1.0 + 1e-9)
        self.assertEqual(eff["occlusion_fraction_mean"], 0.0)
        self.assertIn("zoom", eff)
        self.assertEqual(eff["zoom"]["unique_rounded_values"], 1)


class R24ProbeTests(unittest.TestCase):
    def test_two_probe_views_and_functional_task_are_deterministic(self):
        full1, canon1 = build_probe_views(n_per_combo=1, seed_offset=DIAG_PROBE_OFFSET)
        full2, canon2 = build_probe_views(n_per_combo=1, seed_offset=DIAG_PROBE_OFFSET)
        for name in ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion"):
            self.assertEqual(full1[name].frames.shape, (16, 80, 80, 3))
            self.assertEqual(canon1[name].frames.shape, (16, 80, 80, 3))
            self.assertTrue(np.array_equal(full1[name].frames, full2[name].frames))
            self.assertTrue(np.array_equal(canon1[name].frames, canon2[name].frames))
            self.assertFalse(np.array_equal(full1[name].frames, canon1[name].frames))
            self.assertEqual([m["shape"] for m in full1[name].meta], [m["shape"] for m in canon1[name].meta])
        self.assertTrue(all(m["occluded"] for m in canon1["occlusion"].meta))
        self.assertEqual(set(m["background"] for m in full1["background_unseen"].meta), {"rust", "navy"})
        tf, tt = build_functional_pools(n_per_combo=1, seed_offset=DIAG_PROBE_OFFSET)
        tf2, tt2 = build_functional_pools(n_per_combo=1, seed_offset=DIAG_PROBE_OFFSET)
        self.assertEqual(tf.frames.shape, (16, 80, 80, 3)); self.assertEqual(tt.frames.shape, (16, 80, 80, 3))
        self.assertTrue(np.array_equal(tf.frames, tf2.frames)); self.assertTrue(np.array_equal(tt.frames, tt2.frames))
        self.assertEqual(set(m["background"] for m in tt.meta), {"rust", "navy"})
        self.assertEqual(set(m["camera_state"]["zoom"] for m in tt.meta), {0.35, 0.6, 0.85})
        self.assertTrue(all(m["camera_state"]["zoom"] == 0.0 for m in tf.meta))
        dev_full, dev_canon = build_probe_views(n_per_combo=1, seed_offset=DIAG_PROBE_OFFSET)
        test_full, test_canon = build_probe_views(n_per_combo=1, seed_offset=TEST_PROBE_OFFSET)
        self.assertFalse(np.array_equal(dev_full["base"].frames, test_full["base"].frames))


if __name__ == "__main__":
    unittest.main()
