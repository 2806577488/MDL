from __future__ import annotations

import unittest

import numpy as np

from mdl.phase0c.probes import (
    RidgeClassifier,
    RidgeRegressor,
    identity_probe,
    sample_feature_map,
)


class ProbeTests(unittest.TestCase):
    def test_bilinear_sampling_corners_and_centre(self):
        feat = np.array([[[0.0, 1.0], [2.0, 3.0]]], dtype=np.float32)  # (1,2,2)
        xs = np.array([0.0, 79.0, 0.0, 79.0, 39.5])
        ys = np.array([0.0, 0.0, 79.0, 79.0, 39.5])
        out = sample_feature_map(feat, xs, ys).reshape(-1)
        self.assertTrue(np.allclose(out, [0.0, 1.0, 2.0, 3.0, 1.5], atol=1e-5))

    def test_ridge_classifier_separable(self):
        rng = np.random.default_rng(0)
        X = np.concatenate([rng.normal(2.0, 0.2, (20, 4)), rng.normal(-2.0, 0.2, (20, 4))])
        y = np.array(["a"] * 20 + ["b"] * 20)
        Xtr = np.concatenate([X[:10], X[20:30]])
        ytr = np.concatenate([y[:10], y[20:30]])
        Xval = np.concatenate([X[10:14], X[30:34]])
        yval = np.concatenate([y[10:14], y[30:34]])
        clf = RidgeClassifier(Xtr, ytr, Xval, yval)
        self.assertEqual(clf.val_acc, 1.0)
        self.assertTrue((clf.predict(X) == y).all())

    def test_ridge_classifier_ignores_unknown_validation_labels(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        ytr = np.array(["a", "a", "b", "b"])
        clf = RidgeClassifier(X, ytr, X, np.array(["a", "a", "b", "unseen"]))
        self.assertIn(clf.lam, (0.01, 0.1, 1.0, 10.0, 100.0))
        self.assertEqual(len(clf.predict(X)), 4)

    def test_ridge_regressor_linear_r2(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 3))
        y = (2.0 * X[:, 0] - 3.0 * X[:, 1] + 0.5 * X[:, 2]).reshape(-1, 1)
        reg = RidgeRegressor(X[:40], y[:40], X[40:50], y[40:50])
        pred = reg.predict(X[50:])
        ss_res = ((pred - y[50:]) ** 2).sum()
        ss_tot = ((y[50:] - y[50:].mean()) ** 2).sum()
        self.assertGreater(1 - ss_res / ss_tot, 0.999)

    def test_identity_probe(self):
        meta = [
            {"episode_id": "e", "step": 0, "track_id": 1},
            {"episode_id": "e", "step": 0, "track_id": 2},
            {"episode_id": "e", "step": 1, "track_id": 1},
            {"episode_id": "e", "step": 1, "track_id": 2},
        ]
        feats = np.array([[1.0, 0.1], [0.1, 1.0], [0.9, 0.2], [0.2, 0.8]], dtype=np.float32)
        table = {"meta": meta, "features": {"h": feats}}
        res = identity_probe(table, "h", {("e", 0): {1}})
        self.assertEqual(res["top1_same_object_acc"], 1.0)
        self.assertEqual(res["n_object_frame_pairs"], 2)
        self.assertEqual(res["moving_subset"]["n_pairs"], 1)
        self.assertEqual(res["moving_subset"]["top1_same_object_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
