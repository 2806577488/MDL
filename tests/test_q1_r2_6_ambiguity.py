"""Ambiguity/candidate-set tests for Q1-R2.6."""

from __future__ import annotations

import unittest

import numpy as np

from mdl.q1_r2_6.history_builder import MatchCandidate, QueryInput
from mdl.q1_r2_6.identity_experiment import predict
from mdl.q1_r2_6.metrics import ambiguity_metrics, clear_uncertainty_metrics


def _q(c0, c1, center):
    return QueryInput(query_id="q", t=6, feature=np.array([1.0, 0.0], dtype=np.float32),
                      center=center, bbox=(0, 0, 5, 5), width=5, height=5, visible_pixels=20,
                      frame_ref="f", timestamp=6, candidates=(c0, c1))


class AmbiguityTests(unittest.TestCase):
    def test_identical_candidates_keep_both_for_appearance_and_motion_does_not_force_unique(self):
        e = np.array([1.0, 0.0], dtype=np.float32)
        c0 = MatchCandidate("h0", (e,), ((10, 10),), (1,))
        c1 = MatchCandidate("h1", (e,), ((10, 10),), (1,))
        q = _q(c0, c1, (10, 10))
        a = predict(q, "A", 1); b = predict(q, "B_max", 6); c = predict(q, "C", 6)
        self.assertFalse(len(a.output_track_keys) == 1)
        self.assertFalse(len(b.output_track_keys) == 1)
        self.assertFalse(len(c.output_track_keys) == 1)  # same positions -> tied motion rank, both stay
        # same features but different positions: C's motion can break the tie -> unique prediction
        c1b = MatchCandidate("h1", (e,), ((70, 70),), (1,))
        q2 = _q(c0, c1b, (10, 10))
        self.assertNotEqual(len(predict(q2, "A", 1).output_track_keys), 1)
        self.assertEqual(len(predict(q2, "C", 6).output_track_keys), 1)

    def test_forced_singleton_is_not_counted_as_retention_success(self):
        # handcrafted per-record metrics semantics
        recs = [
            {"ambiguous_eligible": True, "t": 6, "forced_singleton": True, "candidate_retention": False,
             "uncertainty_coverage": 0.5, "wrong_confident": False, "out_id_count": 1, "out_track_count": 1},
            {"ambiguous_eligible": True, "t": 6, "forced_singleton": False, "candidate_retention": True,
             "uncertainty_coverage": 1.0, "wrong_confident": False, "out_id_count": 2, "out_track_count": 2},
        ]
        m = ambiguity_metrics(recs)
        self.assertAlmostEqual(m["forced_unique_identity_rate"], 0.5)
        self.assertAlmostEqual(m["multi_candidate_retention_rate"], 0.5)
        self.assertAlmostEqual(m["uncertainty_coverage_mean"], 0.75)
        self.assertAlmostEqual(m["wrong_confident_rate"], 0.0)
        # clear uncertainty: all-singleton is not automatically correct; wrong-confident catches wrong singleton
        clear = [
            {"retrieval_eligible": True, "forced_singleton": True, "candidate_retention": True, "wrong_confident": False,
             "wrong_inclusion": False, "out_id_count": 1},
            {"retrieval_eligible": True, "forced_singleton": True, "candidate_retention": False, "wrong_confident": True,
             "wrong_inclusion": True, "out_id_count": 1},
            {"retrieval_eligible": True, "forced_singleton": False, "candidate_retention": True, "wrong_confident": False,
             "wrong_inclusion": True, "out_id_count": 2},
        ]
        cu = clear_uncertainty_metrics(clear)
        self.assertAlmostEqual(cu["stable_identity_coverage"], 2 / 3, places=4)
        self.assertAlmostEqual(cu["wrong_confident_rate"], 1 / 3, places=4)
        self.assertAlmostEqual(cu["true_in_output_coverage"], 2 / 3, places=4)


if __name__ == "__main__":
    unittest.main()
