from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mdl.phase0d.bench import process_memory_bytes, summarize_ns
from mdl.phase0d.eval import build_eval_pools, evaluate_stage1, evaluate_stage2
from mdl.phase0d.experiments import CHECK_STEPS, STAGE_CHECK_STEPS, replay_check, run_incremental, run_local_vs_full
from mdl.phase0d.features import ObjectFeatures, single_object_features
from mdl.phase0d.opal import FullRefitLearner, OnlinePrototypeLearner, OpalConfig
from mdl.phase0d.streams import (
    HELDOUT_COMBO,
    STAGE1_COMBOS,
    STAGE2_NEW_VALUE_COMBOS,
    VARIATION_RADII,
    Segment,
    ConceptStream,
    ObjectStreamSpec,
    staged_stream,
)
from mdl.phase0d.scheduler import SchedulerConfig, SurpriseScheduledLearner
from mdl.phase0d.active import run_active_all
from mdl.phase0d.eval import build_continual_pools
from mdl.phase0d.experiments import _continual_segments, run_scheduler_seed


class StreamTests(unittest.TestCase):
    def test_stream_is_index_addressable_and_replayable(self):
        s = staged_stream(seed=101)
        self.assertEqual(s.length, 1200)
        f1, t1 = s.experience(120)
        f2, t2 = s.experience(120)
        self.assertTrue(np.array_equal(f1, f2))
        self.assertEqual(t1, t2)
        self.assertEqual(f1.shape, (80, 80, 3))
        self.assertEqual(f1.dtype, np.uint8)
        self.assertEqual(t1["segment"], "stage1")
        # hidden truth is the only place labels live
        self.assertIn("color", t1)
        self.assertIn("shape", t1)

    def test_stage_boundaries_use_expected_combinations_and_nuisance(self):
        s = staged_stream(seed=101)
        for idx in (0, 599):
            _, t = s.experience(idx)
            self.assertIn(t["combo"], STAGE1_COMBOS)
        _, t = s.experience(600)
        self.assertEqual(t["combo"], HELDOUT_COMBO)
        _, t = s.experience(749)
        self.assertEqual(t["combo"], HELDOUT_COMBO)
        for idx in (750, 1049):
            _, t = s.experience(idx)
            self.assertIn(t["combo"], STAGE2_NEW_VALUE_COMBOS)
        for idx in (1050, 1199):
            _, t = s.experience(idx)
            self.assertEqual(t["segment"], "slight_variation")
            self.assertIn(t["radius"], VARIATION_RADII)
            self.assertEqual(t["color_jitter"], 12)

    def test_replay_check_helper(self):
        r = replay_check(101, 120)
        self.assertTrue(r["frames_byte_identical"])
        self.assertTrue(r["truth_equal"])
        self.assertEqual(len(r["frame_sha256"]), 64)


class FeatureAndEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = build_eval_pools()

    def test_single_object_feature_extraction_and_pools(self):
        frame, truth = staged_stream(1).experience(0)
        f = single_object_features(frame)
        self.assertIsNotNone(f)
        self.assertEqual(f.color.shape, (3,))
        self.assertEqual(f.shape.shape, (64,))
        self.assertGreater(f.area, 0)
        for k in ("cal_stage1", "test_stage1", "cal_stage2", "test_stage2", "test_variation"):
            self.assertEqual(self.pools[k].missing, 0, k)
            self.assertGreater(len(self.pools[k]), 0)
        self.assertEqual(len(self.pools["test_stage1"]), 4 * 30)
        self.assertEqual(len(self.pools["test_stage2"]), 9 * 20)

    def test_opal_learns_stage_stream_and_generalises_to_heldout_combo(self):
        s = ConceptStream(11, [Segment("s1", ObjectStreamSpec(combos=STAGE1_COMBOS), 180)])
        learner = OnlinePrototypeLearner()
        for i in range(s.length):
            frame, _ = s.experience(i)
            f = single_object_features(frame)
            if f is not None:
                learner.learn(f, frame)
        self.assertEqual(learner.prototype_counts(), (2, 2))
        ev = evaluate_stage1(learner, self.pools)
        self.assertGreaterEqual(ev["color_acc"], 0.95)
        self.assertGreaterEqual(ev["shape_acc"], 0.95)
        self.assertGreaterEqual(ev["subsets"]["unseen_combo"]["both_acc"], 0.95)

    def test_local_update_touches_only_the_relevant_rows(self):
        learner = OnlinePrototypeLearner(OpalConfig())
        s = staged_stream(5)
        for i in range(60):
            frame, _ = s.experience(i)
            f = single_object_features(frame)
            if f is not None:
                learner.learn(f, frame)
        self.assertEqual(learner.prototype_counts(), (2, 2))
        cp0, sp0 = learner.color_protos.copy(), learner.shape_protos.copy()
        ac0, ac1 = learner.color_counts.copy(), learner.shape_counts.copy()
        comp0 = set(learner.composition)
        frame = s.experience(61)[0]
        f = single_object_features(frame)
        learner.learn(f, frame)
        # At most one colour row and one shape row changed (usually exactly one each).
        changed_c = np.where(np.any(learner.color_protos != cp0, axis=1))[0]
        changed_s = np.where(np.any(learner.shape_protos != sp0, axis=1))[0]
        self.assertLessEqual(len(changed_c), 1)
        self.assertLessEqual(len(changed_s), 1)
        self.assertEqual(len(learner.color_protos), len(cp0))
        self.assertEqual(len(learner.shape_protos), len(sp0))
        # untouched rows are bit-identical
        for i in range(len(cp0)):
            if i not in changed_c:
                self.assertTrue(np.array_equal(learner.color_protos[i], cp0[i]))
        for i in range(len(sp0)):
            if i not in changed_s:
                self.assertTrue(np.array_equal(learner.shape_protos[i], sp0[i]))
        self.assertEqual(int((learner.color_counts > ac0).sum()), 1)
        self.assertEqual(int((learner.shape_counts > ac1).sum()), 1)
        self.assertEqual(len(learner.composition) - len(comp0) in (0, 1), True)

    def test_state_save_load_resume_exact(self):
        cfg = OpalConfig(replay_capacity=32)
        s = ConceptStream(23, [Segment("s1", ObjectStreamSpec(combos=STAGE1_COMBOS), 90)])
        a = OnlinePrototypeLearner(cfg)
        b = OnlinePrototypeLearner(cfg)
        frames = [s.experience(i)[0] for i in range(s.length)]
        for i in range(50):
            f = single_object_features(frames[i])
            a.learn(f, frames[i])
            b.learn(f, frames[i])
        self.assertEqual(a.state_hash(), b.state_hash())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.pkl"
            a.save(p)
            c = OnlinePrototypeLearner.load(p)
            self.assertEqual(a.state_hash(), c.state_hash())
            for i in range(50, s.length):
                f = single_object_features(frames[i])
                a.learn(f, frames[i])
                c.learn(f, frames[i])
            self.assertEqual(a.state_hash(), c.state_hash())

    def test_clone_snapshot_independent(self):
        l = OnlinePrototypeLearner()
        frame, _ = staged_stream(31).experience(0)
        f = single_object_features(frame)
        l.learn(f, frame)
        h = l.state_hash()
        c = l.clone()
        frame2, _ = staged_stream(31).experience(10)
        f2 = single_object_features(frame2)
        c.learn(f2, frame2)
        self.assertEqual(l.state_hash(), h)
        self.assertNotEqual(c.state_hash(), h)

    def test_full_refit_writes_more_structures_than_local(self):
        cfg = OpalConfig(replay_capacity=64)
        s = ConceptStream(41, [Segment("s1", ObjectStreamSpec(combos=STAGE1_COMBOS), 80)])
        local = OnlinePrototypeLearner(cfg)
        full = FullRefitLearner(cfg)
        for i in range(s.length):
            frame, _ = s.experience(i)
            f = single_object_features(frame)
            local.learn(f, frame)
            full.learn(f, frame)
        self.assertGreater(full.stats()["structure_writes"], local.stats()["structure_writes"])
        self.assertGreater(full.stats()["scalar_writes"], local.stats()["scalar_writes"])
        self.assertEqual(local.prototype_counts(), (2, 2))
        # full refit on the bounded window must also recover the two attributes here
        self.assertGreaterEqual(len(full.color_protos), 2)
        self.assertGreaterEqual(len(full.shape_protos), 2)

    def test_bench_helpers(self):
        m = process_memory_bytes()
        self.assertIn("available", m)
        if m.get("available"):
            self.assertIn("working_set_bytes", m)
            self.assertGreater(m["working_set_bytes"], 0)
        sm = summarize_ns([1_000_000, 2_000_000, 3_000_000])
        self.assertEqual(sm["n"], 3)
        self.assertAlmostEqual(sm["mean_ms"], 2.0)


class FormalRunnerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = build_eval_pools()

    def test_incremental_runner_returns_expected_schema(self):
        r = run_incremental(101, self.pools)
        self.assertEqual(r["missing_features"], 0)
        self.assertEqual(len(r["checkpoints"]), len(CHECK_STEPS))
        steps = [c["step"] for c in r["checkpoints"]]
        self.assertEqual(steps, list(CHECK_STEPS))
        last = r["checkpoints"][-1]
        self.assertIn("stage2", last["evals"])
        self.assertIn("variation", last["evals"])
        self.assertEqual(last["prototype_counts"], (3, 3))
        self.assertEqual(r["stats"]["composition_cells"], 9)
        self.assertEqual(r["stats"]["updates"], 1200)
        for k in ("generation", "data_loading", "inference_perception_assignment", "learning_update", "evaluation"):
            self.assertIn(k, r["timings"])
            self.assertEqual(r["timings"][k]["n"] > 0, True)

    def test_local_vs_full_runner_same_stage_ends(self):
        r = run_local_vs_full(101, self.pools)
        self.assertEqual([c["step"] for c in r["checkpoints"]], list(STAGE_CHECK_STEPS))
        self.assertEqual(r["missing_features"], 0)
        last = r["checkpoints"][-1]
        self.assertEqual(last["local"]["prototype_counts"], (3, 3))
        self.assertEqual(last["local"]["evals"]["stage2"]["both_acc"], 1.0)
        self.assertEqual(last["full_refit"]["evals"]["stage2"]["both_acc"], 1.0)
        self.assertGreater(
            r["stats"]["full_refit"]["scalar_writes"], r["stats"]["local"]["scalar_writes"]
        )


def _synth_feat(color, shape=0.0):
    return ObjectFeatures(
        color=np.asarray(color, dtype=np.float32),
        shape=np.full(64, float(shape), dtype=np.float32),
        radius=7.0,
        cx=40.0,
        cy=40.0,
        area=150,
        n_detected=1,
    )


class SchedulerTests(unittest.TestCase):
    def test_multi_indicator_requires_repeated_confirmation(self):
        cfg = OpalConfig(replay_capacity=8)
        scfg = SchedulerConfig(confirm_count=3, pending_match_tol=0.5)
        learner = SurpriseScheduledLearner("multi_indicator", config=cfg, sched_config=scfg)
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        # Two known colours sharing one shape -> 2 colour prototypes, 1 shape prototype.
        learner.warmup(_synth_feat([214, 54, 54]), frame)
        learner.warmup(_synth_feat([52, 92, 214]), frame)
        self.assertEqual(learner.prototype_counts(), (2, 1))
        novel = _synth_feat([100, 180, 120])
        info1 = learner.observe(novel, frame, 1)
        self.assertFalse(info1["triggered"])
        self.assertEqual(info1["kind"], "multi_pending_new")
        self.assertEqual(learner.prototype_counts(), (2, 1))
        info2 = learner.observe(_synth_feat([104, 176, 124]), frame, 2)
        self.assertFalse(info2["triggered"])
        self.assertEqual(info2["kind"], "multi_pending_repeat")
        self.assertEqual(learner.prototype_counts(), (2, 1))
        info3 = learner.observe(_synth_feat([98, 182, 118]), frame, 3)
        self.assertTrue(info3["triggered"])
        self.assertEqual(info3["kind"], "multi_new_concept")
        self.assertEqual(learner.prototype_counts(), (3, 1))
        self.assertEqual(info3["pending_count"], 0)
        # A single isolated outlier never creates a prototype.
        n_before = learner.prototype_counts()
        info4 = learner.observe(_synth_feat([40, 140, 220], shape=0.0), frame, 4)
        self.assertEqual(learner.prototype_counts(), n_before)
        self.assertFalse(info4["triggered"])

    def test_fixed_threshold_creates_on_first_novel_outlier(self):
        cfg = OpalConfig(replay_capacity=8)
        learner = SurpriseScheduledLearner("fixed", config=cfg, sched_config=SchedulerConfig())
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        learner.warmup(_synth_feat([214, 54, 54]), frame)
        learner.warmup(_synth_feat([52, 92, 214]), frame)
        self.assertEqual(learner.prototype_counts(), (2, 1))
        info = learner.observe(_synth_feat([100, 180, 120]), frame, 1)
        self.assertTrue(info["triggered"])
        self.assertTrue(info["created_color"])
        self.assertEqual(learner.prototype_counts(), (3, 1))

    def test_scheduler_seed_protocol_and_noise_rejection(self):
        pools = build_eval_pools()
        r = run_scheduler_seed(91, pools)
        self.assertEqual(r["scheduled"]["missing_features"], 0)
        always = r["policies"]["always"]
        fixed = r["policies"]["fixed"]
        multi = r["policies"]["multi_indicator"]
        self.assertEqual(always["final_eval"]["stats"]["triggered"], 1200)
        self.assertLess(multi["final_eval"]["stats"]["triggered"], fixed["final_eval"]["stats"]["triggered"])
        self.assertLess(fixed["final_eval"]["stats"]["triggered"], 1200)
        self.assertEqual(multi["final_eval"]["stats"]["color_prototypes"], 3)
        self.assertEqual(multi["final_eval"]["stats"]["shape_prototypes"], 3)
        self.assertEqual(multi["records"]["by_event"]["noise"]["new_proto_events"], 0)
        self.assertGreater(always["records"]["by_event"]["noise"]["new_proto_events"], 0)
        self.assertEqual(multi["final_eval"]["stage2"]["both_acc"], 1.0)
        self.assertEqual(multi["final_eval"]["variation"]["both_acc"], 1.0)
        self.assertEqual(multi["final_eval"]["stats"]["composition_cells"], 8)


class ContinualAndActiveTests(unittest.TestCase):
    def test_continual_segments_and_pools(self):
        segments, new3 = _continual_segments()
        self.assertEqual([s.n for s in segments], [400, 500, 600, 200])
        self.assertEqual([s.name for s in segments], ["batch1", "batch2", "batch3", "batch4"])
        self.assertEqual(len(new3), 7)
        self.assertEqual(len(set(new3)), 7)
        pools = build_continual_pools()
        self.assertEqual(len(pools["test_2"]), 4 * 12)
        self.assertEqual(len(pools["test_3"]), 9 * 12)
        self.assertEqual(len(pools["test_4"]), 16 * 10)

    def test_active_exploration_prototype(self):
        res = run_active_all(seeds=(801,))
        self.assertEqual(res["learner"]["color_prototypes"], 3)
        self.assertEqual(res["learner"]["shape_prototypes"], 3)
        active = res["policies"]["active_entropy"]
        fixed = res["policies"]["fixed"]
        random = res["policies"]["random"]
        self.assertLess(active["mean_actions"], fixed["mean_actions"])
        self.assertLess(fixed["mean_actions"], random["mean_actions"])
        self.assertEqual(active["success_rate"], 1.0)
        self.assertEqual(active["accuracy"], 1.0)
        self.assertEqual(active["learning_updates"], 0)
        self.assertGreater(active["mean_actions_by_family"]["shape_only"], 0)
        self.assertLess(active["mean_actions_by_family"]["shape_only"], fixed["mean_actions_by_family"]["shape_only"])


if __name__ == "__main__":
    unittest.main()
