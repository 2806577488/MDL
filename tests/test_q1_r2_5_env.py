"""Torch-free tests for the Q1-R2.5 multi-object continuous experience."""

from __future__ import annotations

import unittest

import numpy as np

from mdl.q1_r2_5.env import (
    LEARNER_FORBIDDEN_KEYS, _all_keys, budget_summary, generate_episode, learner_view,
    replay_exact, scene_seed_table,
)
from mdl.q1_r2_5.protocol import EVENT_PLANS, DIAG_SEEDS, FORMAL_SEEDS, ENV_AUDIT_SEEDS


class MultiObjectEnvTests(unittest.TestCase):
    def test_seed_tables_disjoint_and_budget(self):
        all_seeds = set()
        for run_seed in DIAG_SEEDS + FORMAL_SEEDS + ENV_AUDIT_SEEDS:
            t = scene_seed_table(run_seed)
            self.assertEqual([len(t["train"]), len(t["val"]), len(t["test"])], [300, 100, 120])
            for split in ("train", "val", "test"):
                self.assertFalse(all_seeds & set(t[split]))
                all_seeds |= set(t[split])

    def test_all_plans_have_multi_object_fixed_camera_budget_and_isolation(self):
        seen = set()
        for i, expected_plan in enumerate(EVENT_PLANS):
            ep = generate_episode(2591000 + i, "val", i)
            plan = ep["oracle"]["plan"]
            seen.add(plan)
            self.assertEqual(plan, expected_plan)
            self.assertIn(ep["oracle"]["n_objects_true"], (2, 3))
            self.assertEqual(ep["frames"].shape, (9, 80, 80, 3))
            self.assertEqual(len(ep["actions"]), 8)
            self.assertTrue(all(s["camera"]["fixed"] and s["camera"]["zoom"] == 0 and s["camera"]["pan_x"] == 0 and s["camera"]["pan_y"] == 0 for s in ep["sensors"]))
            b = budget_summary([ep])
            self.assertEqual(b["actions_per_episode"], [8]); self.assertEqual(b["observations_per_episode"], [9])
            lv = learner_view(ep)
            self.assertFalse(_all_keys(lv) & (LEARNER_FORBIDDEN_KEYS | {"oracle", "truth"}))
            for t, tr in enumerate(ep["oracle"]["truth"]):
                self.assertEqual(tr["camera_true_state"], {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "fixed": True})
                for o in tr["objects"]:
                    self.assertGreaterEqual(o["visible_fraction"], 0.0)
                    self.assertLessEqual(o["visible_fraction"], 1.00001)
                    self.assertIn("visible_mask", o)
                for rel in tr["relations"]:
                    self.assertIn("full_mask_overlap_pixels", rel)
            self.assertTrue(replay_exact(ep))
        self.assertEqual(seen, set(EVENT_PLANS))

    def test_similar_twins_crossing_and_intentional_ambiguity(self):
        # plan 5 = crossing, plan 8 = intentionally ambiguous hidden swap
        cross = generate_episode(2591005, "val", 5)
        init = cross["oracle"]["objects_initial"]
        self.assertEqual(len(init), 2)
        self.assertEqual((init[0]["shape"], init[0]["color"], init[0]["radius"]), (init[1]["shape"], init[1]["color"], init[1]["radius"]))
        self.assertTrue(any(rel["full_mask_overlap_pixels"] > 0 for tr in cross["oracle"]["truth"] for rel in tr["relations"]))
        amb = generate_episode(2591008, "val", 8)
        amb_no = generate_episode(2591008, "val", 8, swap_ambiguous=False)
        self.assertTrue(np.array_equal(amb["frames"], amb_no["frames"]), "hidden identity swap must be visually indistinguishable")
        self.assertTrue(amb["oracle"]["ambiguous_episode"])
        # from occlusion start (t=2) onward both objects retain both identities as candidates
        for tr in amb["oracle"]["truth"][2:]:
            for o in tr["objects"]:
                self.assertEqual(set(o["candidate_ids"]), {0, 1})
                self.assertTrue(o["ambiguous"])
        # non-ambiguous plan: candidates are singletons everywhere
        clear = generate_episode(2591003, "val", 3)
        self.assertTrue(all(len(o["candidate_ids"]) == 1 for tr in clear["oracle"]["truth"] for o in tr["objects"]))
        self.assertFalse(clear["oracle"]["ambiguous_episode"])

    def test_occlusion_offline_gap_and_reappearance_events(self):
        # plan 3 full occlusion, plan 4 leave/return; plan 8 ambiguous full occlusion
        for plan_idx, plan_name in ((3, "full_occlusion"), (4, "leave_return"), (8, "ambiguous_swap")):
            ep = generate_episode(2591000 + plan_idx, "val", plan_idx)
            tags = set().union(*[set(e) for e in ep["oracle"]["events"]])
            self.assertIn("reappear", tags)
            # at least one object has visible>=12 before and after a genuine invisible gap
            for oi in range(ep["oracle"]["n_objects_true"]):
                vis = [tr["objects"][oi]["visible_pixels"] for tr in ep["oracle"]["truth"]]
                self.assertTrue(any(v >= 12 for v in vis))
            if plan_name == "leave_return":
                self.assertTrue(any(tr["objects"][0]["offscreen"] for tr in ep["oracle"]["truth"]))
            if plan_name == "full_occlusion":
                self.assertTrue(any(tr["objects"][0]["visible_pixels"] == 0 for tr in ep["oracle"]["truth"]))

    def test_duplicate_appearance_and_three_object_coverage(self):
        n3 = [generate_episode(2591000 + i, "val", i) for i in range(0, 45) if i % 9 == 7]
        self.assertTrue(any(ep["oracle"]["n_objects_true"] == 3 for ep in n3))
        any_twin = False
        for i in range(0, 45):
            ep = generate_episode(2591000 + i, "val", i)
            init = ep["oracle"]["objects_initial"]
            if any((init[a]["shape"], init[a]["color"], init[a]["radius"]) == (init[b]["shape"], init[b]["color"], init[b]["radius"]) for a in range(len(init)) for b in range(a + 1, len(init))):
                any_twin = True
        self.assertTrue(any_twin, "dataset must contain same-appearance different instances")


if __name__ == "__main__":
    unittest.main()
