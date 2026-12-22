"""Torch tests: split controllers must match original Q1-R2.3 D exactly."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is required for controller equivalence tests")
class ControllerSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from mdl.q1_r2_3.model import load_camera_checkpoint
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.model, cls.decoder, _ = load_camera_checkpoint(
            "runs/q1_r2_3/dev/D_uncertainty/seed-1001.pt", device=cls.device,
        )

    def _scenes(self):
        from mdl.q1_r2_3.experience import make_scene
        return [make_scene(s, "val") for s in (34000, 34005, 34010, 34015, 34020)]

    def test_combined_matches_original_d_action_for_action(self):
        from mdl.q1_r2_3.camera import CameraEnv
        from mdl.q1_r2_3.policies import UncertaintyActivePolicy
        from mdl.q1_r2_4.controllers import CombinedActiveController
        for scene in self._scenes():
            e1 = CameraEnv(scene, episode_id="orig"); e2 = CameraEnv(scene.clone(), episode_id="new")
            c1 = UncertaintyActivePolicy(device=self.device); c2 = CombinedActiveController(device=self.device)
            stopped = False
            for t in range(8):
                if stopped:
                    a1 = {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0}; a2 = dict(a1)
                else:
                    d1 = c1.decide(e1.render(), e1.camera.to_dict(), self.model, self.decoder)
                    d2 = c2.decide(e2.render(), e2.camera.to_dict(), self.model, self.decoder)
                    # CUDA kernels may differ at the 1e-8 level between two
                    # identical forward calls; behavior is compared numerically.
                    for k in ("pan_x", "pan_y", "zoom"):
                        self.assertTrue(np.isclose(d1.action[k], d2.action[k], rtol=0.0, atol=1e-6), (t, k, d1.action, d2.action))
                    self.assertEqual(d1.stop_now, d2.stop_now)
                    a1, a2 = d1.action, d2.action
                    stopped = bool(d1.stop_now)
                r1 = e1.step(a1); r2 = e2.step(a2)
                # Actions differ only by GPU float noise; after a pan, pixel
                # frames may differ by a single pixel-level rounding.  Compare
                # camera pose tightly and frames with at most a tiny tolerance.
                for k in ("pan_x", "pan_y", "zoom"):
                    self.assertAlmostEqual(e1.camera.to_dict()[k], e2.camera.to_dict()[k], places=6)
                self.assertLessEqual(int(np.abs(r1["frame"].astype(int) - r2["frame"].astype(int)).max()), 1)

    def test_zoom_only_never_pans_and_pan_only_never_zooms(self):
        from mdl.q1_r2_3.camera import CameraEnv
        from mdl.q1_r2_4.controllers import ZoomOnlyController, PanOnlyController
        for scene in self._scenes():
            for Controller, forbidden in ((ZoomOnlyController, "pan"), (PanOnlyController, "zoom")):
                env = CameraEnv(scene.clone())
                ctrl = Controller(device=self.device)
                stopped = False; zero = {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0}
                for t in range(8):
                    if stopped:
                        act = dict(zero)
                    else:
                        d = ctrl.decide(env.render(), env.camera.to_dict(), self.model, self.decoder)
                        act = dict(d.action); stopped = bool(d.stop_now)
                    if forbidden == "pan":
                        self.assertEqual(act["pan_x"], 0.0); self.assertEqual(act["pan_y"], 0.0)
                    else:
                        self.assertEqual(act["zoom"], 0.0)
                    for v in act.values():
                        self.assertGreaterEqual(v, -1.0); self.assertLessEqual(v, 1.0)
                    env.step(act)


if __name__ == "__main__":
    unittest.main()
