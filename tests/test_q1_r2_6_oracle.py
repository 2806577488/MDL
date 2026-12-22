"""Oracle visible-mask crop tests for Q1-R2.6."""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from mdl.q1_r2_6.oracle_observation import masked_crop80, mask_geometry, DetectionObservation


class OracleCropTests(unittest.TestCase):
    def test_crop_uses_visible_mask_only_and_neutralizes_outside(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        frame[:, :] = (30, 40, 50)                       # would be background / hidden object color
        yy, xx = np.mgrid[0:80, 0:80]
        mask = (xx - 40) ** 2 + (yy - 36) ** 2 <= 8 ** 2
        frame[mask] = (200, 20, 20)                       # only visible object pixels
        # hidden region: another color inside a hypothetical full mask must NOT appear
        hidden = np.zeros_like(mask); hidden[20:28, 34:46] = True
        frame[hidden] = (10, 250, 10)                     # hidden green must not leak into crop
        crop = masked_crop80(frame, mask)
        self.assertEqual(crop.shape, (80, 80, 3))
        neutral_frac = float(np.mean(np.max(np.abs(crop.astype(int) - 128), axis=2) <= 8))
        self.assertGreater(neutral_frac, 0.12)
        # visible red survives; hidden green / original blue background do not dominate
        red_like = (crop[:, :, 0] > 150) & (crop[:, :, 1] < 80)
        green_like = (crop[:, :, 1] > 200) & (crop[:, :, 0] < 80)
        blue_like = (crop[:, :, 2] > 120) & (crop[:, :, 0] < 80)
        self.assertGreater(int(red_like.sum()), 100)
        self.assertLess(int(green_like.sum()), 20)
        self.assertLess(int(blue_like.sum()), 20)
        self.assertNotIn("full_mask", inspect.signature(masked_crop80).parameters)

    def test_geometry_excludes_hidden_region(self):
        m = np.zeros((80, 80), dtype=bool); m[10:18, 20:30] = True
        g = mask_geometry(m)
        self.assertEqual(g["bbox"], (20, 10, 30, 18))
        self.assertEqual(g["width"], 10); self.assertEqual(g["height"], 8)
        self.assertEqual(g["visible_pixels"], 80)
        self.assertAlmostEqual(g["center"][0], 24.5, places=4)
        self.assertAlmostEqual(g["center"][1], 13.5, places=4)
        with self.assertRaises(ValueError):
            mask_geometry(np.zeros((80, 80), dtype=bool))

    def test_detection_observation_dataclass_has_no_identity_or_semantic_fields(self):
        forbidden = {"true_track_id", "track_id", "object_id", "shape", "color", "radius", "plan",
                     "visible_mask", "full_mask", "candidate_ids", "allowed_ids", "true_velocity", "hidden"}
        fields = set(DetectionObservation.__dataclass_fields__)
        self.assertFalse(fields & forbidden)


if __name__ == "__main__":
    unittest.main()
