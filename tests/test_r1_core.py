from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from mdl.r1.probes import build_probe_pools, render_probe_frame
from mdl.r1.concepts import ConceptConfig, ConceptLearner, cluster_purity, evaluate_concepts
from mdl.r1.memory import ExperienceMemory, RawExperienceUnavailable
from mdl.r1.perception import representation_report, ridge_probe_fit, ridge_probe_predict, encode_raw_pixel_downsample
from mdl.r1.perception import torch_available


class ProbeTests(unittest.TestCase):
    def test_probe_pools_sizes_and_determinism(self):
        a = build_probe_pools(2)
        b = build_probe_pools(2)
        self.assertEqual(len(a["probe_fit"]), 16 * 2)
        self.assertEqual(len(a["base"]), 16 * 2)
        self.assertEqual(len(a["novel_color"]), 16 * 2)
        self.assertEqual(len(a["novel_shape"]), 8 * 2)
        self.assertTrue(np.array_equal(a["base"].frames, b["base"].frames))
        self.assertEqual(a["base"].meta[0]["combo"], b["base"].meta[0]["combo"])
        self.assertEqual(a["occlusion"].meta[0]["occluded"], True)
        self.assertEqual(a["background"].meta[0]["background"] in ("teal", "sand", "plum"), True)
        self.assertEqual(a["size"].meta[0]["radius"] in (4, 6, 8, 10, 11), True)
        self.assertEqual(a["rotation"].meta[0]["angle"] in (-20.0, 20.0), True)

    def test_render_single_frame_matches_pool_generation(self):
        import random

        fr, meta = render_probe_frame("red", "circle", 7, rng=random.Random(1))
        self.assertEqual(fr.shape, (80, 80, 3))
        self.assertEqual(fr.dtype, np.uint8)
        self.assertEqual(meta["combo"], "red_circle")
        fr_occ, meta_occ = render_probe_frame("red", "circle", 7, rng=random.Random(1), occlude=True)
        self.assertFalse(np.array_equal(fr, fr_occ))
        self.assertTrue(meta_occ["occluded"])


class ConceptTests(unittest.TestCase):
    def _onehot_like(self, d, hot, noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        v = np.zeros(d, dtype=np.float32)
        v[hot] = 1.0
        return v + rng.normal(0, noise, d).astype(np.float32)

    def test_create_requires_confirmation_and_isolated_outlier_stays_pending(self):
        cfg = ConceptConfig(accept_threshold=0.4, candidate_tol=0.15, confirm_new=2, confirm_window=20)
        learner = ConceptLearner(cfg)
        a = self._onehot_like(6, 0)
        r1 = learner.observe(a, "a1")
        self.assertEqual(len(learner.protos), 0)
        self.assertEqual(r1["event"], "pending")
        r2 = learner.observe(a + 0.01, "a2")
        self.assertEqual(len(learner.protos), 1)
        self.assertEqual(r2["event"], "create")
        # a single far outlier must not create a concept
        outlier = self._onehot_like(6, 3)
        r3 = learner.observe(outlier, "outlier")
        self.assertEqual(r3["event"], "pending")
        self.assertEqual(len(learner.protos), 1)
        self.assertEqual(len(learner.pending), 1)
        # assignment is idempotent/read-only
        before = learner.step
        ids = learner.assign_batch(np.stack([a, outlier]))
        self.assertEqual(learner.step, before)
        self.assertEqual(ids[0], learner.protos[0]["id"])

    def test_new_concept_confirmation(self):
        cfg = ConceptConfig(accept_threshold=0.3, candidate_tol=0.12, confirm_new=2)
        learner = ConceptLearner(cfg)
        for i in range(4):
            learner.observe(self._onehot_like(8, 0, 0.005, i), f"a{i}")
        self.assertEqual(len(learner.protos), 1)
        b = self._onehot_like(8, 4)
        self.assertEqual(learner.observe(b, "b1")["event"], "pending")
        self.assertEqual(len(learner.protos), 1)
        self.assertEqual(learner.observe(b + 0.005, "b2")["event"], "create")
        self.assertEqual(len(learner.protos), 2)
        learner.observe(self._onehot_like(8, 0, 0.005, 9), "a4")
        self.assertEqual(len(learner.protos), 2)
        self.assertEqual(learner.assign_batch(np.stack([b, self._onehot_like(8, 0)]))[0], learner.protos[1]["id"])

    def test_split_shadow_when_broad_concept_has_subpattern(self):
        cfg = ConceptConfig(
            accept_threshold=0.8, candidate_tol=0.05, confirm_new=2, confirm_split=2,
            warn_fraction=0.4, merge_threshold=-1.0,
        )
        learner = ConceptLearner(cfg)
        c = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        for i in range(4):
            learner.observe(c, f"c{i}")
        # subpattern at ~0.5 cosine distance from centroid, well inside broad accept_threshold 0.8
        s = np.array([0.5, 0.8660254, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # two distinct subpatterns: each needs two hits to split
        learner.observe(s, "s1")
        learner.observe(s, "s2")
        self.assertGreaterEqual(len(learner.protos), 2)
        self.assertTrue(any(e["event"] == "create" for e in learner.events))
        self.assertTrue(any(p.get("splits", 0) >= 1 for p in learner.protos))

    def test_merge_close_duplicates(self):
        cfg = ConceptConfig(
            accept_threshold=0.01, candidate_tol=0.05, confirm_new=2,
            merge_threshold=0.2, merge_min_count=2, warn_fraction=2.0,
        )
        learner = ConceptLearner(cfg)
        a = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
        b = np.array([0.98, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # cosine dist ~0.02? normalize
        b = b / np.linalg.norm(b)
        for i in range(3):
            learner.observe(a, f"a{i}")
        for i in range(3):
            learner.observe(b, f"b{i}")
        # close enough to merge; no split pending should block merging; after enough observations <=1 proto
        self.assertLessEqual(len(learner.protos), 2)
        if len(learner.protos) == 2:
            # ensure merge happens on next accepted observation
            learner.observe(a, "a_extra")
        self.assertEqual(len(learner.protos), 1)

    def test_state_roundtrip_and_evaluation_helpers(self):
        cfg = ConceptConfig(accept_threshold=0.3, candidate_tol=0.1, confirm_new=2)
        learner = ConceptLearner(cfg)
        X = []
        meta = []
        for ci, cname in enumerate(("red", "blue")):
            for si, sname in enumerate(("circle", "square")):
                v = np.zeros(8, dtype=np.float32)
                v[ci] = 1.0
                v[2 + si] = 1.0
                for k in range(3):
                    learner.observe(v + 0.002 * k, f"{cname}_{sname}_{k}")
                    X.append(v)
                    meta.append({"combo": f"{cname}_{sname}", "color": cname, "shape": sname})
        X = np.stack(X)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.pkl"
            learner.save(p)
            loaded = ConceptLearner.load(p)
            self.assertEqual(loaded.step, learner.step)
            self.assertTrue(np.array_equal(loaded.assign_batch(X), learner.assign_batch(X)))
        ev = evaluate_concepts(learner, X, meta, ref_X=X, ref_meta=meta)
        self.assertIn("combo_acc_hungarian", ev)
        self.assertGreaterEqual(ev["color_purity"], 0.99)
        self.assertEqual(cluster_purity(np.array([0, 0, 1, 1]), np.array(["a", "a", "b", "b"])), 1.0)


class MemoryTests(unittest.TestCase):
    def test_raw_recovery_anchor_regeneration_and_persistence(self):
        rng = np.random.default_rng(0)
        def regen(params):
            r = np.random.default_rng([params["seed"], params["idx"]])
            return (r.integers(0, 256, (80, 80, 3), dtype=np.uint8))

        mem = ExperienceMemory(max_anchor_frames=1)
        mem.register_regenerator("synthetic", regen)
        frames = []
        for i in range(3):
            frame = regen({"seed": 9, "idx": i})
            frames.append(frame)
            rid = mem.add(
                {"regenerator": {"kind": "synthetic", "seed": 9, "idx": i}, "source": "test"},
                frame,
                action=i,
                sensors=[0.1, 0.2, 0.0],
                tags=("counterexample",) if i == 2 else (),
            )
            mem.link_concept(rid, 7, "member" if i < 2 else "counterexample")
        self.assertEqual(mem.summary()["records"], 3)
        self.assertEqual(mem.summary()["anchor_frames"], 1)
        for rid in range(3):
            self.assertTrue(np.array_equal(mem.get_raw(rid), frames[rid]))
        self.assertEqual(len(mem.recall_concept(7, k=10)), 3)
        self.assertEqual(len(mem.recall_by_tag("counterexample")), 1)
        with tempfile.TemporaryDirectory() as td:
            mem.save(td)
            loaded = ExperienceMemory.load(td)
            self.assertEqual(loaded.summary()["records"], 3)
            self.assertEqual(loaded.summary()["anchor_frames"], 1)
            self.assertTrue(np.array_equal(loaded.get_raw(0), frames[0]))  # anchor
            loaded.register_regenerator("synthetic", regen)
            self.assertTrue(np.array_equal(loaded.get_raw(2), frames[2]))  # regenerated
            self.assertEqual(len(loaded.recall_concept(7)), 3)

    def test_unrecoverable_raw_raises(self):
        mem = ExperienceMemory()
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        rid = mem.add({"source": "no-regen"}, frame)
        # remove anchor manually to emulate a non-anchor record without regenerator
        mem.anchors.pop(rid)
        with self.assertRaises(RawExperienceUnavailable):
            mem.get_raw(rid)


class PerceptionHelperTests(unittest.TestCase):
    def test_raw_downsample_and_ridge_probe(self):
        frames = np.zeros((4, 80, 80, 3), dtype=np.uint8)
        frames[:, :, :, 0] = 255
        X = encode_raw_pixel_downsample(frames)
        self.assertEqual(X.shape, (4, 16 * 16 * 3))
        self.assertAlmostEqual(float(X[0, 0]), 1.0)
        # linear separable synthetic data
        rng = np.random.default_rng(0)
        X = np.concatenate([rng.normal(1.0, 0.1, (10, 3)), rng.normal(-1.0, 0.1, (10, 3))])
        y = np.array(["a"] * 10 + ["b"] * 10)
        probe = ridge_probe_fit(X[:16], y[:16], ["a", "b"], lam=1e-3)
        self.assertGreaterEqual(float((ridge_probe_predict(probe, X[16:]) == y[16:]).mean()), 0.99)

    def test_representation_report_synthetic(self):
        # small synthetic pools built by hand-like fallback: use real tiny pools and fake perfect embeddings
        pools = build_probe_pools(1)
        # create synthetic embedding keyed by oracle attributes (test of report code, not a claim about a model)
        embs = {}
        for name, pool in pools.items():
            rows = []
            for m in pool.meta:
                idx = (("red", "blue", "green", "yellow", "purple", "cyan", "orange", "magenta").index(m["color"]) if m["color"] in ("red", "blue", "green", "yellow", "purple", "cyan", "orange", "magenta") else 8)
                sidx = (("circle", "square", "triangle", "diamond", "cross", "hexagon").index(m["shape"]) if m["shape"] in ("circle", "square", "triangle", "diamond", "cross", "hexagon") else 6)
                v = np.zeros(16, dtype=np.float32)
                v[idx] = 1.0
                v[8 + sidx] = 1.0
                rows.append(v)
            embs[name] = np.stack(rows)
        rep = representation_report(embs, pools)
        self.assertIn("base", rep["suites"])
        self.assertGreaterEqual(rep["suites"]["base"]["both_acc"], 0.99)
        self.assertIn("effective_rank_probe_fit", rep["embedding_stats"])
        self.assertIn("ood_vs_known_base", rep)

    def test_torch_optional_flag_is_bool(self):
        self.assertIn(torch_available(), (True, False))


if __name__ == "__main__":
    unittest.main()
