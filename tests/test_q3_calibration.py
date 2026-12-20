"""Unit tests for Q3: uncertainty wrapper, calibration metrics and EIG probing.

All tests are CPU-only (numpy; no torch) and run with the bundled Python:

    python -m unittest tests.test_q3_calibration -v
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mdl.phase0d.features import ObjectFeatures, single_object_features
from mdl.phase0d.opal import OpalConfig
from mdl.phase0d.streams import STAGE1_COMBOS, ConceptStream, Segment, ObjectStreamSpec
from mdl.q3.calibration import (
    EIGProbeEnv,
    ProbeConfig,
    auroc,
    bootstrap_ci,
    classification_metrics,
    ece_mce,
    eig_contrast,
    entropy,
    mean_std,
    run_probe_trial,
    softmax,
    summarize_probe_rows,
    threshold_at_fpr,
    update_posterior,
    wilson_ci,
)
from mdl.q3.uncertainty import UncertaintyConfig, UncertaintyOPAL

ROOT = Path(__file__).resolve().parents[1]


def _feat(color, shape) -> ObjectFeatures:
    return ObjectFeatures(
        color=np.asarray(color, dtype=np.float32),
        shape=np.asarray(shape, dtype=np.float32),
        radius=5.0,
        cx=40.0,
        cy=40.0,
        area=50,
        n_detected=1,
    )


def _shapes():
    return np.zeros(64, dtype=np.float32), np.ones(64, dtype=np.float32)


def _build_two_by_two(learner: UncertaintyOPAL):
    """Feed two far-apart known objects with an always-accept config."""
    z, o = _shapes()
    p1 = _feat([200.0, 0.0, 0.0], z)
    p2 = _feat([0.0, 0.0, 200.0], o)
    for step in range(10):
        learner.observe(p1, step=step, raw_index=step, source="unit")
    for step in range(10, 20):
        learner.observe(p2, step=step, raw_index=step, source="unit")
    return p1, p2


class WelfordAndLedgerTests(unittest.TestCase):
    def test_welford_mean_variance_history_and_provenance_bounds(self):
        cfg = UncertaintyConfig(
            known_threshold=1e9,
            confirm_count=3,
            confirm_window=10,
            boundary_min_support=1000,
            history_limit=4,
            provenance_limit=2,
        )
        opal = OpalConfig(color_tol=1000.0, shape_tol=1000.0, color_lr=0.0, shape_lr=0.0, replay_capacity=0)
        learner = UncertaintyOPAL(cfg, opal)
        z, _ = _shapes()
        raw = np.asarray([[100.0 + 0.5 * i, 50.0, 20.0 + (i % 3)] for i in range(20)], dtype=np.float32)
        for i in range(20):
            r = learner.observe(_feat(raw[i], z), step=i, raw_index=100 + i, source="unit:test")
            self.assertTrue(r["triggered"])
            self.assertIn(r["decision"], ("bootstrap", "known"))
        self.assertEqual(learner.prototype_counts(), (1, 1))
        st = learner.color_stats[0]
        x = raw.astype(np.float64)
        self.assertEqual(st.count, 20)
        np.testing.assert_allclose(st.mean, x.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(st.variance, x.var(axis=0), rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(st.rms_dispersion, float(np.sqrt(np.mean(x.var(axis=0)))), places=9)
        # bounded history / provenance
        self.assertEqual(len(st.history), 4)
        self.assertEqual(st.history[-1]["step"], 19)
        self.assertEqual(st.history[-1]["count"], 20)
        self.assertEqual(st.history[-1]["kind"], "known")
        self.assertEqual(len(st.provenance), 2)
        self.assertEqual(st.provenance[-1]["raw_index"], 119)
        self.assertEqual(st.first_step, 0)
        self.assertEqual(st.last_step, 19)
        self.assertEqual(st.n_updates, 20)
        # confidence heuristic is a probability-like value in [0, 1]
        conf = learner.prototype_confidence("color", 0)
        self.assertGreaterEqual(conf["confidence"], 0.0)
        self.assertLessEqual(conf["confidence"], 1.0)
        self.assertGreater(conf["support_confidence"], 0.0)
        # inner OPAL untouched semantics: counts increment on local updates
        self.assertEqual(int(learner.inner.color_counts[0]), 20)
        self.assertEqual(int(learner.inner.shape_counts[0]), 20)
        # checkpoint-style state roundtrip
        state = learner.to_state()
        restored = UncertaintyOPAL.from_state(state)
        self.assertEqual(restored.state_hash(), learner.state_hash())
        table = learner.prototype_table()
        self.assertEqual(len(table), 2)
        self.assertTrue(all("welford_mean_digest" in row for row in table))
        mem = learner.memory_report()
        self.assertEqual(mem["history_entries"], 8)  # 4 colour + 4 shape
        self.assertEqual(mem["provenance_entries"], 4)  # 2 colour + 2 shape
        self.assertGreater(mem["total_pickle_bytes"], mem["inner_array_bytes"])

    def test_pending_confirmation_rejection_and_all_ledger_kinds(self):
        base_cfg = UncertaintyConfig(
            known_threshold=float("inf"), confirm_count=3, confirm_window=10, pending_match_tol=0.5,
            boundary_min_support=4, history_limit=8, provenance_limit=4,
        )
        learner = UncertaintyOPAL(base_cfg, OpalConfig(color_lr=0.0, shape_lr=0.0, replay_capacity=0))
        p1, p2 = _build_two_by_two(learner)
        self.assertEqual(learner.prototype_counts(), (2, 2))
        self.assertEqual(learner.tentative_boundary, {})  # supports 10 >= 4, zero dispersion
        # switch to the strict, calibrated-style configuration (same prototypes/stats)
        cfg = UncertaintyConfig(
            known_threshold=1.0, confirm_count=3, confirm_window=10, pending_match_tol=0.5,
            boundary_min_support=4, history_limit=8, provenance_limit=4,
        )
        learner = learner.with_config(cfg)
        z, o = _shapes()
        anomaly = _feat([0.0, 200.0, 0.0], z)
        other = _feat([200.0, 200.0, 0.0], o)
        r1 = learner.observe(anomaly, step=100, raw_index=1000, source="unit")
        self.assertEqual(r1["decision"], "pending_new")
        self.assertEqual(len(learner.pending), 1)
        self.assertEqual(learner.pending[0]["cluster_count"], 1)
        r2 = learner.observe(other, step=101, raw_index=1001, source="unit")
        self.assertEqual(r2["decision"], "pending_new")
        self.assertEqual(len(learner.pending), 2)
        # a known observation after the window expires both pending candidates
        r3 = learner.observe(p2, step=120, raw_index=1200, source="unit")
        self.assertEqual(r3["decision"], "known")
        self.assertEqual(len(learner.pending), 0)
        self.assertEqual(learner.counters["pending_expired"], 2)
        rejected = [e for e in learner.ledger if e["kind"] == "rejected_anomaly"]
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(e["reason"] == "expired_unconfirmed" for e in rejected))
        opened = [e for e in learner.ledger if e["kind"] == "possible_new_concept"]
        self.assertTrue(all(e["status"] == "rejected" for e in opened))
        # three similar repeats within the window -> confirmed new colour prototype
        decisions = []
        for k, step in enumerate((200, 201, 202)):
            rr = learner.observe(anomaly, step=step, raw_index=2000 + k, source="unit")
            decisions.append(rr["decision"])
        self.assertEqual(decisions, ["pending_new", "pending_repeat", "promoted"])
        self.assertEqual(learner.prototype_counts(), (3, 2))
        self.assertEqual(learner.counters["promotions"], 1)
        newst = learner.color_stats[2]
        self.assertEqual(newst.origin, "pending_confirmed")
        self.assertEqual(newst.count, 3)
        np.testing.assert_allclose(newst.mean, np.asarray(anomaly.color, dtype=np.float64), rtol=1e-12, atol=1e-12)
        self.assertEqual([p["raw_index"] for p in newst.provenance], [2000, 2001, 2002])
        self.assertAlmostEqual(newst.last_step, 202)
        self.assertIn("color:2", learner.tentative_boundary)  # support 3 < boundary_min_support 4
        # one more accepted observation of the new concept resolves the tentative boundary
        r_after = learner.observe(anomaly, step=203, raw_index=2003, source="unit")
        self.assertEqual(r_after["decision"], "known")
        self.assertEqual(learner.color_stats[2].count, 4)
        self.assertNotIn("color:2", learner.tentative_boundary)
        kinds = {e["kind"] for e in learner.ledger}
        for required in (
            "possible_new_concept",
            "unexplained_experience",
            "unverified_hypothesis",
            "rejected_anomaly",
            "tentative_boundary",
            "confirmed_new_concept",
        ):
            self.assertIn(required, kinds)
        boundary = [e for e in learner.ledger if e["kind"] == "tentative_boundary" and e["proto"] == "color:2"]
        self.assertTrue(boundary)
        self.assertEqual(boundary[0]["status"], "inactive")
        # the ledger records lifecycle transitions, not just final counters
        confirmed = [e for e in learner.ledger if e["kind"] == "confirmed_new_concept"]
        self.assertEqual(len(confirmed), 1)
        self.assertTrue(confirmed[0]["created_color"])
        self.assertFalse(confirmed[0]["created_shape"])
        summary = learner.ledger_summary()
        self.assertEqual(summary["total"], len(learner.ledger))
        self.assertIn("rejected_anomaly", summary["by_kind"])

    def test_save_load_and_fresh_runtime(self):
        cfg = UncertaintyConfig(
            known_threshold=float("inf"), confirm_count=3, confirm_window=10, pending_match_tol=0.5,
            boundary_min_support=4, history_limit=8, provenance_limit=4,
        )
        learner = UncertaintyOPAL(cfg, OpalConfig(color_lr=0.0, shape_lr=0.0, replay_capacity=0))
        p1, p2 = _build_two_by_two(learner)
        z, o = _shapes()
        anomaly = _feat([0.0, 200.0, 0.0], z)
        learner = learner.with_config(
            UncertaintyConfig(
                known_threshold=1.0, confirm_count=3, confirm_window=10, pending_match_tol=0.5,
                boundary_min_support=4, history_limit=8, provenance_limit=4,
            )
        )
        learner.observe(anomaly, step=100, raw_index=1000, source="unit")
        self.assertEqual(len(learner.pending), 1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "q3_state.pkl"
            learner.save(path)
            self.assertGreater(path.stat().st_size, 0)
            loaded = UncertaintyOPAL.load(path)
        self.assertEqual(loaded.state_hash(), learner.state_hash())
        self.assertEqual(len(loaded.pending), 1)
        clone = learner.clone()
        for k in range(3):
            f = anomaly if k < 2 else p1
            ra = clone.observe(f, step=200 + k, raw_index=3000 + k, source="unit")
            rb = loaded.observe(f, step=200 + k, raw_index=3000 + k, source="unit")
            self.assertEqual(ra, rb)
        self.assertEqual(clone.state_hash(), loaded.state_hash())
        # fresh runtime keeps learned prototypes / stats but starts an empty stream ledger
        strict = UncertaintyConfig(known_threshold=1.0, confirm_count=3, confirm_window=10)
        fresh = learner.fresh_runtime(strict)
        self.assertEqual(fresh.ledger, [])
        self.assertEqual(fresh.pending, [])
        self.assertEqual(fresh.steps, 0)
        self.assertEqual(dict(fresh.counters), {k: 0 for k in fresh.counters})
        self.assertEqual(fresh.prototype_counts(), learner.prototype_counts())
        self.assertIsNot(fresh.inner, learner.inner)
        np.testing.assert_array_equal(fresh.inner.color_protos, learner.inner.color_protos)
        self.assertEqual(fresh.color_stats[0].count, learner.color_stats[0].count)
        before_hash = learner.state_hash()
        fresh.observe(p1, step=0, raw_index=0, source="fresh")
        self.assertEqual(learner.state_hash(), before_hash)  # original not mutated
        self.assertEqual(fresh.scfg, strict)
        self.assertIsNot(fresh.scfg, learner.scfg)
        self.assertEqual(learner.scfg.known_threshold, 1.0)

    def test_rendered_feature_integration_on_phase0d_stream(self):
        stream = ConceptStream(
            101, [Segment("stage1", ObjectStreamSpec(combos=STAGE1_COMBOS), 80)], name="q3-test-integration"
        )
        learner = UncertaintyOPAL(UncertaintyConfig(known_threshold=float("inf")))
        for i in range(stream.length):
            frame, _ = stream.experience(i)
            f = single_object_features(frame)
            self.assertIsNotNone(f)
            learner.observe(f, step=i, raw_index=i, source="unit:rendered")
        self.assertEqual(learner.prototype_counts(), (2, 2))
        self.assertEqual(sum(s.count for s in learner.color_stats), 80)
        self.assertEqual(sum(s.count for s in learner.shape_stats), 80)
        self.assertEqual(len(learner.inner.color_counts), 2)
        self.assertEqual(int(learner.inner.color_counts.sum()), 80)
        self.assertEqual(learner.inner.replay, [])  # wrapper stores provenance, not raw frames
        # every prototype has bounded provenance and history entries
        for st in learner.color_stats + learner.shape_stats:
            self.assertGreaterEqual(len(st.history), 1)
            self.assertGreaterEqual(len(st.provenance), 1)
            self.assertLessEqual(len(st.provenance), learner.scfg.provenance_limit)


class MetricTests(unittest.TestCase):
    def test_auroc_ranks_ties_and_threshold(self):
        self.assertAlmostEqual(auroc([0.1, 0.2, 0.3, 0.4], [False, False, True, True]), 1.0)
        self.assertAlmostEqual(auroc([0.4, 0.3, 0.2, 0.1], [False, False, True, True]), 0.0)
        self.assertAlmostEqual(auroc([0.5, 0.5], [False, True]), 0.5)
        self.assertIsNone(auroc([0.1, 0.2], [True, True]))
        neg = list(range(1, 11))
        t = threshold_at_fpr(neg, 0.2)
        self.assertEqual(t, 8.0)
        self.assertAlmostEqual(np.mean(np.asarray(neg) > t), 0.2)
        scores = [0.1, 0.2, 0.3, 9.0, 8.0, 0.0]
        labels = [False, False, False, True, True, False]
        m = classification_metrics(scores, labels, 0.25)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (2, 0, 1, 3))
        self.assertAlmostEqual(m["tpr"], 1.0)
        self.assertAlmostEqual(m["fpr"], 0.25)
        self.assertAlmostEqual(m["fnr"], 0.0)
        ci = wilson_ci(2, 4)
        self.assertLess(ci["lo"], 0.5)
        self.assertGreater(ci["hi"], 0.5)
        self.assertEqual(mean_std([1.0, None, 3.0])["n"], 2)
        self.assertAlmostEqual(mean_std([1.0, 3.0])["mean"], 2.0)

    def test_ece_mce_hand_computed(self):
        conf = [0.1, 0.5, 0.9, 0.9, 0.95]
        corr = [False, True, True, True, True]
        res = ece_mce(conf, corr, n_bins=10, adaptive=False)
        # bins: 0.1 -> acc 0 (gap .1, w 1/5); 0.5 -> acc 1 (gap .5, w 1/5);
        # 0.9,0.9,0.95 -> acc 1 (gap 1-2.75/3=1/12, w 3/5)
        expected = 0.1 / 5 + 0.5 / 5 + (3 / 5) * (1.0 - (0.9 + 0.9 + 0.95) / 3)
        self.assertAlmostEqual(res["ece"], expected, places=12)
        self.assertAlmostEqual(res["mce"], 0.5, places=12)
        self.assertEqual(res["n"], 5)
        non_empty = [b for b in res["bins"] if b["n"] > 0]
        self.assertEqual(sum(b["n"] for b in non_empty), 5)
        perfect = ece_mce([0.25, 0.25, 0.25, 0.25], [True, False, False, False], n_bins=10)
        self.assertAlmostEqual(perfect["ece"], 0.0, places=12)
        self.assertAlmostEqual(perfect["mce"], 0.0, places=12)
        adaptive = ece_mce(conf, corr, n_bins=5, adaptive=True)
        self.assertEqual(adaptive["n"], 5)
        self.assertGreaterEqual(adaptive["ece"], 0.0)
        self.assertLessEqual(adaptive["ece"], 1.0)
        empty = ece_mce([], [])
        self.assertIsNone(empty["ece"])

    def test_softmax_and_bootstrap(self):
        np.testing.assert_allclose(softmax([0.0, 0.0]), [0.5, 0.5])
        p = softmax([0.0, -100.0])
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        self.assertGreater(p[0], 0.999999)
        vals = list(range(10))
        ci1 = bootstrap_ci(lambda idx: float(np.mean(np.asarray(vals)[idx])), 10, n_boot=200, seed=7)
        ci2 = bootstrap_ci(lambda idx: float(np.mean(np.asarray(vals)[idx])), 10, n_boot=200, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1["lo"], 4.5)
        self.assertGreaterEqual(ci1["hi"], 4.5)


class EIGTests(unittest.TestCase):
    @staticmethod
    def _env():
        protos = np.asarray([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        deltas = [np.array([0.0, 0.0]), np.array([0.3, 0.0]), np.array([0.0, 0.3]), np.array([0.3, 0.3])]
        vals = [[p + d for d in deltas] for p in protos]
        return EIGProbeEnv(protos, protos.copy(), vals, [list(v) for v in vals], 2.0, 2.0)

    def test_eig_matches_full_joint_entropy_definition(self):
        env = self._env()
        P = np.full((3, 3), 1.0 / 9.0)
        Ec = env.eig(P, "color")
        Es = env.eig(P, "shape")
        self.assertGreater(Ec, 0.3)
        self.assertAlmostEqual(Ec, Es, places=12)  # symmetric synthetic environment
        # brute force: H(P) - sum_x P(x) H(P(.|x)) with the full 3x3 posterior
        K = env.Kc
        p = P.sum(axis=1)
        px = p @ K
        H0 = entropy(P)
        brute = H0
        for i in range(K.shape[1]):
            if px[i] <= 0:
                continue
            post = P * K[:, i][:, None]
            post = post / post.sum()
            brute -= float(px[i]) * entropy(post)
        self.assertAlmostEqual(brute, Ec, places=10)
        # shape_only-style prior: colour fixed -> colour EIG > 0, shape EIG == 0
        P_single = np.zeros((3, 3))
        P_single[1, :] = 1.0 / 3.0
        self.assertGreater(env.eig(P_single, "shape"), 0.3)
        self.assertAlmostEqual(env.eig(P_single, "color"), 0.0, places=9)
        # after observing colour, the colour posterior is resolved and shape is informative
        x = env.sample("color", 1, np.random.default_rng(0))
        P1, ok = update_posterior(env, P, "color", x)
        self.assertTrue(ok)
        self.assertAlmostEqual(float(P1.sum()), 1.0, places=12)
        self.assertGreater(float(P1[1].sum()), 0.999)
        self.assertLess(entropy(P1), H0)
        self.assertGreater(env.eig(P1, "shape"), 0.5)
        self.assertLess(env.eig(P1, "color"), 1e-3)

    def test_probe_policies_and_eig_contrast(self):
        env = self._env()
        cfg = ProbeConfig(max_steps=4, confidence_stop=0.99, eig_stop=1e-3, eig_zero_tol=1e-4)
        rows = {"eig_greedy": [], "random": [], "fixed": [], "marginal_entropy": []}
        for i in range(30):
            family = ("color_only", "shape_only", "both")[i % 3]
            for policy in rows:
                rng = np.random.default_rng([2024, i, 777])
                rows[policy].append(run_probe_trial(env, policy, family, rng, cfg))
        s_eig = summarize_probe_rows(rows["eig_greedy"], cfg)
        self.assertGreaterEqual(s_eig["success_rate"], 0.99)
        self.assertLessEqual(s_eig["mean_actions"], 2.5)
        self.assertGreaterEqual(s_eig["actions_total"], 30)
        # eig_greedy only executes actions with EIG > eig_stop, so the invalid rate is zero
        self.assertEqual(s_eig["invalid_exploration_rate"], 0.0)
        self.assertEqual(s_eig["info_positive_action_rate"], 1.0)
        for r in rows["eig_greedy"]:
            for a in r["action_log"]:
                self.assertGreater(a["eig"], cfg.eig_stop)
                self.assertGreaterEqual(a["realized_drop"], -1e-12)
                self.assertLessEqual(a["entropy_after"], a["entropy_before"] + 1e-12)
        for policy in ("random", "fixed", "marginal_entropy"):
            s = summarize_probe_rows(rows[policy], cfg)
            self.assertGreater(s["actions_total"], 0)
            self.assertGreaterEqual(s["invalid_exploration_rate"], 0.0)
            self.assertLessEqual(s["invalid_exploration_rate"], 1.0)
        self.assertLess(s_eig["mean_actions"], summarize_probe_rows(rows["random"], cfg)["mean_actions"])
        contrast = eig_contrast(rows["random"] + rows["fixed"] + rows["marginal_entropy"])
        pos = contrast["positive_eig_actions"]
        non = contrast["nonpositive_eig_actions"]
        self.assertGreater(pos["n"], 0)
        self.assertGreater(non["n"], 0)
        self.assertGreater(pos["mean_realized_entropy_drop"], non["mean_realized_entropy_drop"])
        self.assertGreater(pos["fraction_realized_drop_gt_1e-9"], 0.9)
        self.assertLess(non["fraction_realized_drop_gt_1e-9"], 0.5)
        # fixed colour->shape on 'both' should stop as soon as confidence is reached
        fixed_both = [r for r in rows["fixed"] if r["family"] == "both"]
        self.assertTrue(all(r["actions"] == 2 for r in fixed_both))


class ToolSmokeTests(unittest.TestCase):
    @staticmethod
    def _load_tool():
        path = ROOT / "tools" / "q3_calibration.py"
        spec = importlib.util.spec_from_file_location("q3_calibration_tool_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_tool_helpers_and_seed_disjointness(self):
        tool = self._load_tool()
        cleaned = tool._clean({"a": np.float32(1.5), "b": float("nan"), "c": np.int64(3), "d": np.bool_(True)})
        self.assertEqual(cleaned, {"a": 1.5, "b": None, "c": 3, "d": True})
        # seeds used by Q3 are new and disjoint from the Phase 0D / R1 evaluation seeds
        old = {101, 202, 303, 401, 402, 403, 601, 602, 603, 801, 802, 803, 160, 7201, 7101, 7102, 7103, 7104, 7105, 7106,
               9101, 9102, 9103, 9104, 9105, 91, 92, 5, 11, 41, 77, 123}
        new = {tool.TRAIN_SEED, tool.LABEL_SEED, tool.STAGE2_MAP_SEED, tool.FINAL_EVAL_SEED, tool.ACTIVE_TRAIN_SEED,
               tool.ACTIVE_OBS_SEED}
        for group in (tool.VAL_POOL_SEEDS, tool.VAL_STREAM_SEEDS, tool.TEST_POOL_SEEDS, tool.TEST_STREAM_SEEDS,
                      tool.ACTIVE_VAL_SEEDS, tool.ACTIVE_TEST_SEEDS):
            new.update(group)
        self.assertTrue(old.isdisjoint(new))
        val_side = set(tool.VAL_POOL_SEEDS) | set(tool.VAL_STREAM_SEEDS) | set(tool.ACTIVE_VAL_SEEDS)
        test_side = set(tool.TEST_POOL_SEEDS) | set(tool.TEST_STREAM_SEEDS) | set(tool.ACTIVE_TEST_SEEDS)
        self.assertTrue(val_side.isdisjoint(test_side))
        self.assertGreaterEqual(len(tool.VAL_POOL_SEEDS), 2)
        self.assertGreaterEqual(len(tool.TEST_POOL_SEEDS), 3)
        self.assertGreaterEqual(len(tool.TEST_STREAM_SEEDS), 3)
        # score_features keys and consistency with the wrapper's novelty score
        learner = UncertaintyOPAL(UncertaintyConfig(known_threshold=float("inf")))
        z, o = _shapes()
        learner.observe(_feat([200.0, 0.0, 0.0], z), step=0, raw_index=0, source="unit")
        feat = _feat([210.0, 5.0, 0.0], z)
        scores = tool.score_features(learner, feat)
        self.assertEqual(set(scores), set(tool.SCORE_NAMES))
        expected_novelty = max(
            learner.assign(feat)["color_dist"] / learner.inner.cfg.color_tol,
            learner.assign(feat)["shape_dist"] / learner.inner.cfg.shape_tol,
        )
        self.assertAlmostEqual(scores["novelty_max"], expected_novelty, places=6)
        self.assertGreaterEqual(scores["energy"], 0.0)
        self.assertGreaterEqual(scores["entropy_softmax"], 0.0)
        nll = tool.mdl_nll_components(learner, feat)
        self.assertIsNotNone(nll)
        self.assertTrue(np.isfinite(nll["color"]) and np.isfinite(nll["shape"]))
        self.assertGreater(nll["shape"], nll["color"])  # 64-dim shape needs more nats than 3-dim colour


if __name__ == "__main__":
    unittest.main()
