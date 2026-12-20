from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from mdl.evaluation.metrics import (
    adjusted_rand_index,
    best_label_mapping,
    linear_sum_assignment,
    match_detections_to_truth,
    normalized_mutual_info,
)
from mdl.learner.tracking import OnlineTracker


class HungarianTests(unittest.TestCase):
    def test_small_known_case(self):
        cost = np.array([[1.0, 2.0], [2.0, 100.0]])
        self.assertEqual(linear_sum_assignment(cost), [1, 0])

    def test_rectangular_and_identity(self):
        cost = np.array([[5.0, 1.0, 4.0], [2.0, 8.0, 3.0]])
        rows = linear_sum_assignment(cost)
        self.assertEqual(rows, [1, 0])
        cost2 = np.array([[1.0, 5.0, 9.0], [2.0, 1.0, 7.0], [8.0, 3.0, 1.0]])
        self.assertEqual(linear_sum_assignment(cost2), [0, 1, 2])


class ClusterMetricTests(unittest.TestCase):
    def test_ari_nmi_identical_and_permuted(self):
        a = [0, 0, 1, 1, 2, 2]
        b = ["x", "x", "y", "y", "z", "z"]
        self.assertAlmostEqual(adjusted_rand_index(a, b), 1.0)
        self.assertAlmostEqual(normalized_mutual_info(a, b), 1.0)
        perm = {0: 2, 1: 0, 2: 1}
        self.assertAlmostEqual(adjusted_rand_index(a, [perm[v] for v in a]), 1.0)

    def test_ari_nmi_low_for_mixed_labels(self):
        a = [0, 0, 0, 1, 1, 1]
        b = [0, 1, 0, 1, 0, 1]
        self.assertLess(adjusted_rand_index(a, b), 0.0)
        self.assertLess(normalized_mutual_info(a, b), 1.0)

    def test_best_label_mapping_recovers_permutation(self):
        true = ["red", "red", "blue", "blue", "green", "green"]
        pred = [7, 7, 3, 3, 9, 9]
        mapping = best_label_mapping(pred, true)
        self.assertEqual(mapping, {7: "red", 3: "blue", 9: "green"})

    def test_best_label_mapping_extra_clusters(self):
        true = ["a", "a", "b", "b"]
        pred = [0, 0, 1, 1, 2, 2]
        mapping = best_label_mapping(pred, true)
        # There are more predicted clusters than true labels: one cluster stays
        # unmapped (treated as an error by the evaluator).
        self.assertEqual(len(mapping), 2)
        self.assertEqual(set(mapping.values()), {"a", "b"})


class MatchingTests(unittest.TestCase):
    def test_centroid_matching_respects_gate(self):
        dets = [SimpleNamespace(cx=20.0, cy=20.0), SimpleNamespace(cx=59.0, cy=59.0)]
        truth = [
            {"position": [20.0 / 79.0, 20.0 / 79.0]},
            {"position": [59.0 / 79.0, 59.0 / 79.0]},
        ]
        pairs = match_detections_to_truth(dets, truth, 80, 80, gate_px=6.0)
        self.assertEqual(sorted((i, j) for i, j, _ in pairs), [(0, 0), (1, 1)])
        dets[1] = SimpleNamespace(cx=10.0, cy=10.0)
        pairs = match_detections_to_truth(dets, truth, 80, 80, gate_px=6.0)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 0)])

    def test_tracker_keeps_identity_for_smooth_motion(self):
        t = OnlineTracker()
        ids = t.update([SimpleNamespace(cx=10.0, cy=10.0), SimpleNamespace(cx=30.0, cy=10.0)])
        self.assertEqual(len(set(ids)), 2)
        ids2 = t.update([SimpleNamespace(cx=11.0, cy=10.0), SimpleNamespace(cx=29.0, cy=10.0)])
        self.assertEqual(ids, ids2)
        # A far jump is not associated.
        ids3 = t.update([SimpleNamespace(cx=60.0, cy=60.0)])
        self.assertEqual(len(ids3), 1)
        self.assertNotIn(ids3[0], ids)


if __name__ == "__main__":
    unittest.main()
