"""A/B/C matcher tests on synthetic frozen features/visible positions."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from mdl.q1_r2_6.history_builder import MatchCandidate, QueryInput
from mdl.q1_r2_6.identity_experiment import predict, predict_all, appearance_scores, motion_scores, fused_scores, rank_normalize


def _q(cands, query_feature, center=(0.0, 0.0), t=3):
    return QueryInput(query_id="qtest", t=t, feature=np.asarray(query_feature, dtype=np.float32),
                      center=center, bbox=(0, 0, 5, 5), width=5, height=5, visible_pixels=20,
                      frame_ref="frame", timestamp=t, candidates=tuple(cands))


def _cand(key, feats, positions, times):
    return MatchCandidate(key=key, features=tuple(np.asarray(f, dtype=np.float32) for f in feats),
                          positions=tuple(positions), times=tuple(times))


class IdentityMatcherTests(unittest.TestCase):
    def setUp(self):
        e1 = np.array([1.0, 0.0], dtype=np.float32); e2 = np.array([0.0, 1.0], dtype=np.float32)
        self.c0 = _cand("c0", [e1, e2], [(10, 10), (12, 10)], [0, 1])
        self.c1 = _cand("c1", [e2, e2], [(60, 60), (62, 60)], [0, 1])
        self.q = _q([self.c0, self.c1], e1, center=(13.0, 10.0), t=2)

    def test_A_equals_B_K1_max_and_mean_query_by_query(self):
        a = predict(self.q, "A", 1); b = predict(self.q, "B_max", 1); bm = predict(self.q, "B_mean", 1)
        self.assertEqual(a.top_key, b.top_key); self.assertEqual(a.top_key, bm.top_key)
        self.assertEqual(a.output_track_keys, b.output_track_keys)
        self.assertTrue(allclose(a.scores, b.scores)); self.assertTrue(allclose(a.scores, bm.scores))

    def test_B_max_vs_mean_and_K_window(self):
        mx = appearance_scores(self.q, 2, "max"); mn = appearance_scores(self.q, 2, "mean")
        one = appearance_scores(self.q, 1, "max")
        self.assertAlmostEqual(mx["c0"], 1.0); self.assertAlmostEqual(mn["c0"], 0.5)
        self.assertAlmostEqual(one["c0"], 0.0)  # latest c0 feature is e2, query e1
        b2 = predict(self.q, "B_max", 2); b6 = predict(self.q, "B_max", 6)
        self.assertEqual(b2.top_key, b6.top_key)
        bm2 = predict(self.q, "B_mean", 2); self.assertNotAlmostEqual(bm2.scores["c0"], b2.scores["c0"])

    def test_C_uses_fixed_half_half_rank_fusion_and_motion_prediction(self):
        app = appearance_scores(self.q, 2, "max"); mot = motion_scores(self.q, 2)
        self.assertGreater(mot["c0"], mot["c1"])
        fused = fused_scores(self.q, 2)
        # c0 best on both -> fused 1.0; c1 worst -> 0.0
        self.assertAlmostEqual(fused["c0"], 1.0); self.assertAlmostEqual(fused["c1"], 0.0)
        c = predict(self.q, "C", 2)
        self.assertEqual(c.top_key, "c0")
        # K=1 velocity is zero: predicted = last position, not hidden velocity
        m1 = motion_scores(self.q, 1)
        expected_c0 = -np.hypot(self.q.center[0] - 12.0, self.q.center[1] - 10.0)
        self.assertAlmostEqual(m1["c0"], float(expected_c0), places=5)

    def test_rank_normalize_ties_and_candidate_order_invariance(self):
        s = rank_normalize({"a": 1.0, "b": 1.0, "c": 0.0})
        self.assertAlmostEqual(s["a"], s["b"]); self.assertAlmostEqual(s["c"], 0.0)
        q2 = replace(self.q, candidates=tuple(reversed(self.q.candidates)))
        for method in ("A", "B_max", "B_mean", "C"):
            for k in (1, 2, 4, 6) if method != "A" else (1,):
                p1 = predict(self.q, method, k); p2 = predict(q2, method, k)
                self.assertEqual(p1.top_key, p2.top_key)
                self.assertEqual(p1.output_track_keys, p2.output_track_keys)
                self.assertTrue(allclose(p1.scores, p2.scores))

    def test_predict_all_has_only_ABC_and_all_K(self):
        preds = predict_all([self.q])
        self.assertEqual(len(preds), 1 + 3 * 4)  # A + Bmax/Bmean/C x K=1,2,4,6
        self.assertEqual({p.method for p in preds}, {"A", "B_max", "B_mean", "C"})
        self.assertEqual({p.k for p in preds}, {1, 2, 4, 6})


def allclose(a, b):
    return all(abs(float(a[k]) - float(b[k])) < 1e-6 for k in a)


if __name__ == "__main__":
    unittest.main()
