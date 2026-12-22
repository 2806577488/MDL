"""Optional torch tests for the Q1-R2.3 Task 3 sensorimotor predictor."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is required for sensorimotor tests")
class SensorimotorTests(unittest.TestCase):
    def _synthetic(self, n=8, t=3):
        frames = np.zeros((n, t, 80, 80, 3), dtype=np.uint8)
        for i in range(n):
            frames[i, :, 10 + i:30 + i, 20:40, 0] = 200
            frames[i, 1:, 12 + i:34 + i, 20:45, 1] = 180
        actions = np.zeros((n, t - 1, 3), dtype=np.float32); actions[:, :, 0] = 0.5
        states = np.zeros((n, t, 3), dtype=np.float32); states[:, 1:, 0] = 0.5
        return {"frames": frames, "actions": actions, "states": states}

    def test_transition_shapes_and_tiny_train_eval(self):
        from mdl.q1_r2_3.sensorimotor import (
            SensorimotorNet, evaluate_sensorimotor, train_sensorimotor, transitions_from_dataset,
        )
        ds = self._synthetic(); tr = transitions_from_dataset(ds)
        self.assertEqual(tr["frame"].shape, (16, 80, 80, 3))
        self.assertEqual(tr["action"].shape, (16, 3))
        self.assertEqual(tr["next_state"].shape, (16, 3))
        self.assertGreater(sum(p.numel() for p in SensorimotorNet().parameters()), 100000)
        model, summary = train_sensorimotor(tr, seed=1, steps=3, batch_size=4, device="cpu")
        ev = evaluate_sensorimotor(model, tr, "cpu")
        self.assertEqual(ev["n_transitions"], 16)
        for k in ("next_frame_mse", "camera_state_mae", "change_magnitude_corr", "delta_sign_accuracy"):
            self.assertIn(k, ev)
        self.assertGreaterEqual(len(summary["history"]), 1)

    def test_task3_gate_requires_all_three_conditions(self):
        from mdl.q1_r2_3.sensorimotor import task3_gate
        ok = {"mse_improvement_over_copy": 0.5, "camera_state_mae": 0.01, "change_magnitude_corr": 0.9}
        self.assertTrue(task3_gate(ok)["passed"])
        bad = dict(ok); bad["change_magnitude_corr"] = 0.2
        self.assertFalse(task3_gate(bad)["passed"])
        bad2 = dict(ok); bad2["camera_state_mae"] = 0.2
        self.assertFalse(task3_gate(bad2)["checks"]["camera_state_mae"])


if __name__ == "__main__":
    unittest.main()
