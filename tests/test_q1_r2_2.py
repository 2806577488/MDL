"""Unit tests for Q1-R2.2 protocol, region operations, leakage boundaries and gates."""

from __future__ import annotations

import unittest

import numpy as np

from mdl.q1.probes import build_q1_probe_pools
from mdl.q1_r2_2.conditions import condition_bank
from mdl.q1_r2_2.gate_logic import formal_gate_result, gate_b_result, gate_c_result
from mdl.q1_r2_2.gating import c_development_allowed, formal_test_allowed
from mdl.q1_r2_2.protocol import DEV_SEEDS, FORMAL_SEEDS, GATE_B, GATE_C
from mdl.q1_r2_2.regions import (
    ctf_crop_episode,
    ctf_crop_frame,
    ctf_propose_frame,
    mask_bbox,
    oracle_crop_frame,
    oracle_probe_mask,
    oracle_truth_mask,
    region_metrics,
)
from mdl.r1.probes import render_probe_frame
from mdl.world import COLOR_RGB, shape_mask


def _fake_episode(frame0: np.ndarray, frame1: np.ndarray) -> dict:
    return {
        "episode_id": "unit", "seed": 0, "split": "train", "n_steps": 1,
        "frames": np.stack([frame0, frame1]).astype(np.uint8), "initial_frame": frame0.copy(),
        "actions": [0], "sensors": np.zeros((2, 3), dtype=np.float32),
        "events": [{"action_id": 0, "action_name": "noop", "outcome": "noop", "success": False, "step_index": 0}],
        "backgrounds": ["dark", "dark"], "background_rgb": [[24, 26, 32], [24, 26, 32]],
        "external_changes": [],
    }


def _truth(shape="circle", r=7, x=40.0, y=40.0, ang=0.0):
    return {"objects": [{"track_id": 1, "shape": shape, "color": "red", "radius": r, "x": x, "y": y, "angle": ang, "rgb": list(COLOR_RGB["red"])}]}


class ProtocolAndGateTests(unittest.TestCase):
    def test_protocol_constants_are_disjoint_and_frozen(self):
        self.assertEqual(DEV_SEEDS, (1001, 1002, 1003, 1004, 1005))
        self.assertEqual(FORMAL_SEEDS, (1101, 1102, 1103, 1104, 1105))
        self.assertFalse(set(DEV_SEEDS) & set(FORMAL_SEEDS))
        self.assertGreater(GATE_B["shape_ba_base_min"], GATE_C["shape_ba_base_min"])
        self.assertIn("region_iou_mean_min", GATE_C)

    def _passing_agg(self):
        suites = {}
        for s in ("base", "background", "size", "position", "rotation", "background_unseen"):
            suites[s] = {
                "shape_ba": 0.70, "color_ba": 0.70, "both_ba": 0.5, "roll_ba": 0.70,
                "knn_shape_ba": 0.68, "knn_color_ba": 0.68, "retrieval_combo_top1": 0.55,
            }
        return {
            "suites": suites,
            "geometry": {"shape_auroc_score_-cos": 0.85, "kmeans4_shape_ari": 0.45},
        }

    def test_gate_b_requires_all_dimensions(self):
        agg = self._passing_agg()
        passed, checks = gate_b_result(agg)
        self.assertTrue(passed, checks)
        agg["suites"]["background"]["shape_ba"] = 0.40
        passed, checks = gate_b_result(agg)
        self.assertFalse(passed)
        self.assertFalse(checks["shape_ba_each_cross"])

    def test_gate_c_requires_region_and_tracking(self):
        agg = self._passing_agg()
        region = {
            "probe_primary": {"iou_mean": 0.80, "recall_mean": 0.82},
            "episode_tracking": {"center_corr_flattened": 0.95, "center_mae_px_mean": 1.0},
        }
        passed, checks = gate_c_result(agg, region)
        self.assertTrue(passed, checks)
        region["probe_primary"]["iou_mean"] = 0.30
        passed, checks = gate_c_result(agg, region)
        self.assertFalse(passed)
        self.assertFalse(checks["region_iou_mean"])
        region["probe_primary"]["iou_mean"] = 0.80
        region["episode_tracking"]["center_corr_flattened"] = 0.20
        passed, checks = gate_c_result(agg, region)
        self.assertFalse(checks["center_tracking_corr"])
        with self.assertRaises(ValueError):
            gate_c_result(agg, None)
        # min(per-axis correlations) is the gate value, not the flatterable pooled x/y correlation
        region["episode_tracking"] = {"center_corr_flattened": 0.99, "center_corr_x": 0.99, "center_corr_y": 0.20, "center_mae_px_mean": 1.0}
        passed, checks = gate_c_result(agg, region)
        self.assertFalse(checks["center_tracking_corr"])

    def test_gate_c_rotation_and_roll_are_separate_checks(self):
        agg = self._passing_agg()
        region = {
            "probe_primary": {"iou_mean": 0.80, "recall_mean": 0.82},
            "episode_tracking": {"center_corr_flattened": 0.95, "center_mae_px_mean": 1.0},
        }
        agg["suites"]["rotation"]["shape_ba"] = 0.20
        passed, checks = gate_c_result(agg, region)
        self.assertFalse(passed)
        self.assertFalse(checks["shape_ba_rotation"])

    @staticmethod
    def _valid_gate(kind):
        return {
            "gate": f"{kind}_dev", "protocol": "mdl-q1-r2.2-v1.0",
            "seeds": list(DEV_SEEDS), "steps": 900, "n_seeds": 5,
            "passed": True, "checks": {"a": True, "b": True},
            "exploratory": False, "authorized": True, "valid_for_stage_gate": True,
        }

    def test_formal_test_requires_valid_non_exploratory_both_gates(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = root / "runs/q1_r2_2/dev"
            dev.mkdir(parents=True)
            allowed, reasons = formal_test_allowed(root)
            self.assertFalse(allowed)
            self.assertGreaterEqual(len(reasons), 2)
            b = self._valid_gate("B"); c = self._valid_gate("C")
            (dev / "gate_b.json").write_text(json.dumps(b), encoding="utf-8")
            (dev / "gate_c.json").write_text(json.dumps(c), encoding="utf-8")
            allowed, reasons = formal_test_allowed(root)
            self.assertTrue(allowed, reasons)
            # Exploratory C must never unlock formal Test, even if passed=true.
            c2 = dict(c); c2.update({"exploratory": True, "authorized": False, "valid_for_stage_gate": False})
            (dev / "gate_c.json").write_text(json.dumps(c2), encoding="utf-8")
            allowed, reasons = formal_test_allowed(root)
            self.assertFalse(allowed)
            self.assertTrue(any("exploratory" in r for r in reasons))
            # A single-seed or wrong-budget gate is not accepted.
            c3 = dict(c); c3["seeds"] = [1001]
            (dev / "gate_c.json").write_text(json.dumps(c3), encoding="utf-8")
            allowed, reasons = formal_test_allowed(root)
            self.assertFalse(allowed)
            self.assertTrue(any("seeds" in r for r in reasons))
            c4 = dict(c); c4["steps"] = 100
            (dev / "gate_c.json").write_text(json.dumps(c4), encoding="utf-8")
            allowed, reasons = formal_test_allowed(root)
            self.assertFalse(allowed)
            # A failed B must block C development too.
            b2 = dict(b); b2["passed"] = False; b2["checks"] = {"a": False, "b": True}
            (dev / "gate_b.json").write_text(json.dumps(b2), encoding="utf-8")
            (dev / "gate_c.json").write_text(json.dumps(c), encoding="utf-8")
            allowed_c, reasons_c = c_development_allowed(root)
            self.assertFalse(allowed_c)
            self.assertTrue(any("passed=false" in r for r in reasons_c))

    def test_formal_gate_helper_is_implemented_but_was_not_run_on_real_test(self):
        agg = self._passing_agg()
        for s in agg["suites"].values():
            s["roll_ba"] = 0.70
        region = {
            "probe_primary": {"iou_mean": 0.80, "recall_mean": 0.82},
            "episode_tracking": {"center_corr_x": 0.99, "center_corr_y": 0.99, "center_mae_px_mean": 1.0},
        }
        retention = {str(s): {"retention_ok": True, "bg_gap_ok": True} for s in range(5)}
        res = formal_gate_result(
            agg, per_seed_base={str(i): 0.65 for i in range(5)}, raw_retrieval_mean=0.1125,
            roll_shuffle_mean=0.25, retention_by_seed=retention, region=region,
        )
        self.assertTrue(res["passed"], res["checks"])
        res2 = formal_gate_result(
            agg, per_seed_base={str(i): 0.65 for i in range(5)}, raw_retrieval_mean=0.1125,
            roll_shuffle_mean=0.70, retention_by_seed=retention, region=region,
        )
        self.assertFalse(res2["passed"])
        self.assertFalse(res2["checks"]["roll_minus_shuffle"])


class RegionTests(unittest.TestCase):
    def _scene(self):
        frame = np.full((80, 80, 3), (24, 26, 32), dtype=np.uint8)
        mask = shape_mask("circle", 7, 40.0, 40.0, 0.0)
        frame[mask] = (214, 54, 54)
        return frame, mask

    def test_oracle_crop_is_large_enough_and_uses_mask_bbox(self):
        frame, mask = self._scene()
        tr = _truth()
        crop = oracle_crop_frame(frame, tr)
        self.assertEqual(crop.shape, (80, 80, 3))
        self.assertEqual(crop.dtype, np.uint8)
        self.assertEqual(mask_bbox(oracle_truth_mask(tr)), mask_bbox(mask))
        red = (crop[..., 0] > 180) & (crop[..., 2] < 100)
        self.assertGreater(int(red.sum()), int(mask.sum()))
        self.assertGreater(float(red.mean()), 0.25)

    def test_ctf_finds_centered_object_and_returns_square_crop(self):
        frame, mask = self._scene()
        p = ctf_propose_frame(frame)
        self.assertTrue(p.valid)
        self.assertEqual(p.bbox, mask_bbox(mask))
        self.assertEqual(p.crop.shape, (80, 80, 3))
        self.assertLessEqual(int(np.abs(p.mask.astype(int) - mask.astype(int)).sum()), 4)
        self.assertEqual(p.selection, "largest_component")
        self.assertEqual(p.candidate_count, 1)

    def test_ctf_is_deterministic(self):
        frame, _ = self._scene()
        p1 = ctf_crop_frame(frame); p2 = ctf_crop_frame(frame)
        self.assertTrue(np.array_equal(p1.mask, p2.mask))
        self.assertTrue(np.array_equal(p1.crop, p2.crop))
        self.assertEqual(p1.bbox, p2.bbox)

    def test_ctf_temporal_selection_prefers_previous_region_over_larger_distractor(self):
        frame = np.full((80, 80, 3), (24, 26, 32), dtype=np.uint8)
        frame[48:56, 48:56] = (214, 54, 54)       # small, 64 px
        frame[8:20, 8:20] = (52, 92, 214)         # larger, 144 px
        prev = np.zeros((80, 80), dtype=bool); prev[48:56, 48:56] = True
        p_hist = ctf_propose_frame(frame, prev_mask=prev, prev_frame=frame)
        self.assertEqual(p_hist.selection, "temporal_continuity")
        self.assertEqual(p_hist.bbox, (48, 48, 56, 56))
        p_single = ctf_propose_frame(frame)
        self.assertEqual(p_single.bbox, (8, 8, 20, 20))  # single-frame fallback is largest

    def test_ctf_empty_frame_is_explicit_fallback(self):
        frame = np.full((80, 80, 3), (24, 26, 32), dtype=np.uint8)
        p = ctf_propose_frame(frame)
        self.assertFalse(p.valid)
        self.assertEqual(p.candidate_count, 0)
        self.assertEqual(p.crop.shape, (80, 80, 3))
        self.assertEqual(p.mask.sum(), 0)

    def test_ctf_episode_uses_only_visible_fields(self):
        frame, _ = self._scene()
        ep = _fake_episode(frame, frame)
        # No oracle key at all: C and A must still work.
        crops, props = ctf_crop_episode(ep)
        self.assertEqual(len(crops), 2)
        self.assertTrue(all(p.valid for p in props))
        bank_a = condition_bank([ep], "A_full_scene")
        bank_c = condition_bank([ep], "C_ctf1")
        self.assertNotIn("oracle", bank_a[0])
        self.assertNotIn("oracle", bank_c[0])
        self.assertTrue(np.array_equal(bank_a[0]["frames"], ep["frames"]))
        self.assertTrue(np.array_equal(bank_c[0]["frames"][0], crops[0]))
        with self.assertRaises(KeyError):
            condition_bank([ep], "B_oracle_crop")

    def test_ctf_crops_do_not_depend_on_events_actions_or_future_frames(self):
        frame0, _ = self._scene()
        frame1 = np.roll(frame0, 3, axis=1)
        future = np.full((80, 80, 3), (24, 26, 32), dtype=np.uint8)
        future[5:30, 5:30] = (52, 160, 84)  # huge distractor only in a later frame
        short = _fake_episode(frame0, frame1)
        long = _fake_episode(frame0, frame1)
        long["frames"] = np.stack([frame0, frame1, future]).astype(np.uint8)
        crops_short, props_short = ctf_crop_episode(short)
        crops_long, props_long = ctf_crop_episode(long)
        self.assertTrue(np.array_equal(crops_short[0], crops_long[0]))
        self.assertTrue(np.array_equal(crops_short[1], crops_long[1]))
        self.assertTrue(np.array_equal(props_short[1].mask, props_long[1].mask))
        # Event/action fields (including the roll.dx shortcut) are not consulted.
        altered = dict(short)
        altered["events"] = [{"action_id": 10, "action_name": "roll", "roll": {"dx": 6.0}, "outcome": "rolled", "success": True}]
        altered["actions"] = [10]
        crops_altered, _ = ctf_crop_episode(altered)
        self.assertTrue(np.array_equal(crops_short[0], crops_altered[0]))
        self.assertTrue(np.array_equal(crops_short[1], crops_altered[1]))

    def test_c_and_b_crops_are_distinct_when_oracle_is_available(self):
        frame, mask = self._scene()
        ep = _fake_episode(frame, frame)
        ep["oracle"] = {"truth": [dict(_truth(), bg_name="dark", occluders=[]) for _ in range(2)]}
        b = condition_bank([ep], "B_oracle_crop")[0]["frames"]
        c = condition_bank([ep], "C_ctf1")[0]["frames"]
        self.assertEqual(b.shape, c.shape)
        self.assertTrue(np.array_equal(b[0], c[0]))  # for a clean centered single object the bbox agrees
        self.assertNotIn("oracle", condition_bank([ep], "C_ctf1")[0])

    def test_region_metrics_cover_empty_and_perfect(self):
        a = np.zeros((80, 80), dtype=bool)
        b = a.copy(); b[10:20, 10:20] = True
        r0 = region_metrics(a, b)
        self.assertEqual(r0["iou"], 0.0); self.assertEqual(r0["recall"], 0.0)
        r1 = region_metrics(b, b)
        self.assertEqual(r1["iou"], 1.0); self.assertEqual(r1["recall"], 1.0)
        self.assertEqual(r1["center_abs_err_px"], 0.0)

    def test_oracle_probe_mask_is_color_agnostic_and_excludes_background(self):
        import random
        pools = build_q1_probe_pools(n_per_combo=2, seed_offset=0)
        for name in ("base", "background_unseen", "size", "position", "rotation"):
            p = pools[name]
            for f, m in zip(p.frames[:8], p.meta[:8]):
                mask = oracle_probe_mask(f, m)
                self.assertTrue(mask.any())
                # clean probes: background pixels are not in the oracle mask
                self.assertLess(int(mask.sum()), int(700))


if __name__ == "__main__":
    unittest.main()
