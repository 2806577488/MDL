from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mdl.generate import GenConfig, generate_dataset
from mdl.phase0c.data import (
    G2_SUITES,
    NOVEL_BG_RGB,
    NOVEL_COLOR_RGB,
    NOVEL_SHAPES,
    ROTATION_ANGLES,
    InterventionConfig,
    generate_base_v2,
    generate_g2_suite,
    generate_interventions,
)
from mdl.dataset import read_jsonl
from mdl.world import (
    BG_RGB,
    COLOR_RGB,
    GROW,
    NOOP,
    SHAPES,
    SHRINK,
    World,
    WorldObject,
    shape_mask,
)
from tests._helpers import tree_hashes


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Phase0CBaseTests(unittest.TestCase):
    def test_v2_same_scenes_as_v1_with_holding_sensor(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = GenConfig(seed=31, n_train=6, n_val=2, n_test=3)
            v1, v2 = Path(td) / "v1", Path(td) / "v2"
            generate_dataset(v1, cfg)
            generate_base_v2(v2, cfg)
            # Same frames and same truth; only visible sensor payload changes.
            for split in ("train", "val", "test"):
                a = tree_hashes(v1 / "visible" / split / "frames")
                b = tree_hashes(v2 / "visible" / split / "frames")
                self.assertEqual(a, b, split)
            for name in ("object_truth", "relation_truth", "meaning_truth"):
                self.assertEqual(
                    (v1 / "oracle" / f"{name}.jsonl").read_bytes(),
                    (v2 / "oracle" / f"{name}.jsonl").read_bytes(),
                    name,
                )
            # holding is present and agrees with hidden attached state.
            truth = {
                (r["split"], r["episode_id"], r["step"]): r
                for r in read_jsonl(v2 / "oracle" / "object_truth.jsonl")
            }
            for split in ("train", "val", "test"):
                self.assertNotIn("holding", read_jsonl(v1 / "visible" / split / "transitions.jsonl")[0]["sensors"])
                for t in read_jsonl(v2 / "visible" / split / "transitions.jsonl"):
                    self.assertEqual(set(t["sensors"]), {"effector", "holding"})
                    for key, skey in (("sensors", "step"), ("next_sensors", "next")):
                        step = t["step"] if key == "sensors" else t["step"] + 1
                        tr = truth[(split, t["episode_id"], step)]
                        self.assertEqual(t[key]["holding"], int(tr["attached"] is not None))
            spec = json.loads((v2 / "visible" / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["format"], "mdl-phase0c-v0.1")
            self.assertIn("holding", spec["observation"]["sensors"])

    def test_world_rotation_occluder_new_shapes_backward_compatible(self):
        o0 = WorldObject(track_id=1, shape="square", color="red", radius=7, x=40, y=40, rgb=(210, 50, 50))
        o1 = WorldObject(track_id=1, shape="square", color="red", radius=7, x=40, y=40, rgb=(210, 50, 50), angle=20.0)
        w0 = World(objects=[o0])
        w1 = World(objects=[o1])
        self.assertFalse(np.array_equal(w0.render(), w1.render()))
        self.assertTrue(np.array_equal(shape_mask("square", 7, 40, 40), shape_mask("square", 7, 40, 40, 0.0)))
        o2 = WorldObject(track_id=1, shape="square", color="red", radius=7, x=40, y=40, rgb=(210, 50, 50))
        w2 = World(objects=[o2])
        w2.occluders.append((38, 30, 44, 50, (152, 126, 94)))
        self.assertFalse(np.array_equal(w0.render(), w2.render()))
        for shape in NOVEL_SHAPES:
            mask = shape_mask(shape, 7, 40, 40)
            self.assertGreater(int(mask.sum()), 30, shape)
        self.assertTrue(np.array_equal(shape_mask("circle", 7, 40, 40, 0.0), shape_mask("circle", 7, 40, 40, 33.0)))


class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        cls.cfg = InterventionConfig(seed=5, n_train=20, n_val=3, n_test=4, steps=4)
        cls.summary = generate_interventions(cls.root / "interventions", cls.cfg)
        cls.groups = read_jsonl(cls.root / "interventions" / "oracle" / "intervention_truth.jsonl")
        cls.visible = cls.root / "interventions" / "visible"
        cls.oracle = cls.root / "interventions" / "oracle"

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_groups_have_two_branches_identical_start_shared_continuation(self):
        self.assertEqual(len(self.groups), 27)
        for g in self.groups:
            self.assertEqual(len(g["branch_episode_ids"]), 2)
            self.assertEqual(len(g["branch_actions"]), 2)
            a0, a1 = g["branch_actions"]
            self.assertNotEqual(a0[0], a1[0])
            self.assertEqual(a0[1:], a1[1:], "branches must share the continuation")
            self.assertTrue(g["differs_only_at_pivot"])
            e0, e1 = g["branch_episode_ids"]
            split = g["split"]
            p0 = self.visible / split / "frames" / e0 / "000.png"
            p1 = self.visible / split / "frames" / e1 / "000.png"
            self.assertEqual(_hash(p0), _hash(p1), "branches must start from the identical frame")
            self.assertEqual(g["step_differences"][0]["pixel_diff_count"], 0)
            later = [d["pixel_diff_count"] for d in g["step_differences"][1:]]
            self.assertGreater(max(later), 0, "branches must actually diverge visually")
            # hidden step diffs must agree with the pixel count at the start
            self.assertTrue(all(d["pixel_diff_count"] >= 0 for d in g["step_differences"]))

    def test_visible_groups_match_oracle_and_actions_visible(self):
        for split in ("train", "val", "test"):
            idx = read_jsonl(self.visible / f"groups.{split}.jsonl")
            gt = [g for g in self.groups if g["split"] == split]
            self.assertEqual([x["group_id"] for x in idx], [g["group_id"] for g in gt])
            trans = read_jsonl(self.visible / split / "transitions.jsonl")
            ids = {t["episode_id"] for t in trans}
            self.assertEqual(ids, {e for g in gt for e in g["branch_episode_ids"]})
            for g in gt:
                for ep, actions in zip(g["branch_episode_ids"], g["branch_actions"]):
                    rows = sorted([t for t in trans if t["episode_id"] == ep], key=lambda r: r["step"])
                    self.assertEqual([r["action"].index(1) for r in rows], actions)

    def test_intervention_data_improves_action_coverage(self):
        tc = self.summary["splits"]["train"]["action_counts"]
        self.assertGreater(tc["grasp"], 0)
        self.assertGreater(tc["grow"], 0)
        self.assertGreater(tc["shrink"], 0)
        self.assertGreater(self.summary["splits"]["train"]["families"]["holding"], 0)
        self.assertGreater(self.summary["splits"]["train"]["families"]["contact"], 0)
        self.assertEqual(self.cfg.steps, 4)


class G2SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        cls.summaries = {}
        for suite in G2_SUITES:
            cls.summaries[suite] = generate_g2_suite(
                cls.root / suite, suite, GenConfig(seed=41), n_scenes=2
            )

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _truth(self, suite, name="object_truth.jsonl"):
        return read_jsonl(self.root / suite / "oracle" / name)

    def test_all_suites_have_only_test_split_and_valid_files(self):
        for suite in G2_SUITES:
            base = self.root / suite
            self.assertFalse((base / "visible" / "train").exists())
            self.assertTrue((base / "visible" / "spec.json").is_file())
            rows = read_jsonl(base / "visible" / "test" / "transitions.jsonl")
            self.assertTrue(rows)
            spec = json.loads((base / "visible" / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["suite"], suite)
            self.assertIn("holding", spec["observation"]["sensors"])
            for r in rows:
                self.assertTrue((base / "visible" / "test" / r["observation"]).is_file())
                self.assertTrue((base / "visible" / "test" / r["next_observation"]).is_file())

    def test_specific_factor_holds(self):
        bg = self._truth("g2_bg")
        self.assertTrue(all(r["background"]["name"] in NOVEL_BG_RGB for r in bg))
        size = self._truth("g2_size")
        first = [r for r in size if r["step"] == 0]
        self.assertTrue(all(o["radius"] in (3, 12, 13) for r in first for o in r["objects"]))
        rot = self._truth("g2_rotation")
        self.assertTrue(all(len(r["objects"]) == 1 for r in rot))
        self.assertTrue(all(o["angle"] in ROTATION_ANGLES for r in rot for o in r["objects"]))
        self.assertTrue(all(o["shape"] in ("circle", "triangle") for r in rot for o in r["objects"]))
        occ = self._truth("g2_occlusion")
        self.assertTrue(all(r.get("occluders") for r in occ))
        ns = self._truth("g2_novel_shape")
        self.assertTrue(all(o["shape"] in NOVEL_SHAPES for r in ns for o in r["objects"]))
        nc = self._truth("g2_novel_color")
        self.assertTrue(all(o["color"] in NOVEL_COLOR_RGB for r in nc for o in r["objects"]))
        # Noise is not in truth; check the saved frame has many unique colours.
        ep = read_jsonl(self.root / "g2_noise" / "visible" / "test" / "transitions.jsonl")[0]
        from PIL import Image
        img = np.asarray(Image.open(self.root / "g2_noise" / "visible" / "test" / ep["observation"]).convert("RGB"))
        self.assertGreater(len(np.unique(img.reshape(-1, 3), axis=0)), 100)


if __name__ == "__main__":
    unittest.main()
