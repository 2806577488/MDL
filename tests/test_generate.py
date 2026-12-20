from __future__ import annotations

import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from mdl.dataset import read_jsonl
from mdl.generate import GenConfig, generate_dataset
from tests._helpers import make_run, tree_hashes


class GenerationTests(unittest.TestCase):
    def test_same_seed_reproduces_identical_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            cfg = GenConfig(seed=123, n_train=6, n_val=2, n_test=2)
            generate_dataset(a, cfg)
            generate_dataset(b, cfg)
            ha = tree_hashes(a, exclude_names=("run_manifest.json",))
            hb = tree_hashes(b, exclude_names=("run_manifest.json",))
            self.assertEqual(ha, hb)
            self.assertIn("visible/spec.json", ha)
            self.assertIn("oracle/object_truth.jsonl", ha)

    def test_collectors_still_work_like_documented(self):
        # Minimal documented schema from the source spec: visible transition
        # and hidden truth are different trees and different files.
        with tempfile.TemporaryDirectory() as td:
            run = make_run(td, seed=7, n_train=8, n_val=2, n_test=4)
            rows = read_jsonl(run / "visible" / "train" / "transitions.jsonl")
            self.assertTrue(rows)
            r = rows[0]
            self.assertEqual(
                set(r),
                {
                    "episode_id",
                    "step",
                    "observation",
                    "action",
                    "next_observation",
                    "sensors",
                    "next_sensors",
                },
            )
            self.assertEqual(len(r["action"]), 8)
            self.assertEqual(sum(r["action"]), 1)
            self.assertTrue((run / "visible" / "train" / r["observation"]).is_file())
            self.assertTrue((run / "visible" / "train" / r["next_observation"]).is_file())
            self.assertEqual(len(r["sensors"]["effector"]), 2)
            self.assertNotIn("action_name", r)
            self.assertNotIn("oracle", r)


class SplitAndLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.run_dir = make_run(cls._td.name, seed=13, n_train=30, n_val=8, n_test=20)
        cls.obj = read_jsonl(cls.run_dir / "oracle" / "object_truth.jsonl")
        cls.meaning = read_jsonl(cls.run_dir / "oracle" / "meaning_truth.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_no_textual_label_leak_in_visible_tree(self):
        forbidden = [
            "circle", "square", "triangle", "diamond",
            "red", "blue", "green", "yellow",
            "grasp", "grow", "shrink", "oracle",
            "held_out", "held-out", "unseen", "track_id",
            "true_color", "true_shape", "radius", "color", "colour",
        ]
        for path in (self.run_dir / "visible").rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".txt", ".md"):
                text = path.read_text(encoding="utf-8").lower()
                for token in forbidden:
                    self.assertNotIn(token, text, f"visible file {path} contains forbidden token {token!r}")

    def test_episode_and_scene_disjoint_across_splits(self):
        ep_ids = defaultdict(set)
        for r in self.obj:
            ep_ids[r["split"]].add(r["episode_id"])
        all_ids = [i for s in ep_ids.values() for i in s]
        self.assertEqual(len(all_ids), len(set(all_ids)), "episode ids overlap across splits")
        for split in ("train", "val", "test"):
            trans = read_jsonl(self.run_dir / "visible" / split / "transitions.jsonl")
            vis_ids = {t["episode_id"] for t in trans}
            self.assertEqual(vis_ids, ep_ids[split])
            frames = self.run_dir / "visible" / split / "frames"
            self.assertEqual({p.name for p in frames.iterdir() if p.is_dir()}, vis_ids)
        # Every frame reference stays inside its own split tree and exists.
        for split in ("train", "val", "test"):
            for t in read_jsonl(self.run_dir / "visible" / split / "transitions.jsonl"):
                for key in ("observation", "next_observation"):
                    rel = t[key]
                    self.assertNotIn("..", rel)
                    self.assertTrue(rel.startswith("frames/"))
                    self.assertTrue((self.run_dir / "visible" / split / rel).is_file())

    def test_unseen_combinations_only_in_test(self):
        for split in ("train", "val"):
            for r in self.obj:
                if r["split"] == split:
                    for o in r["objects"]:
                        self.assertFalse(o["combo_unseen_in_train"], f"unseen combo leaked into {split}")
        test_rows = [r for r in self.obj if r["split"] == "test"]
        self.assertTrue(test_rows)
        per_ep = defaultdict(int)
        combos = set()
        for r in test_rows:
            for o in r["objects"]:
                if o["combo_unseen_in_train"]:
                    per_ep[r["episode_id"]] += 1
                    combos.add((o["shape"], o["color"]))
        self.assertTrue(combos, "test split contains no held-out combinations")
        test_eps = {r["episode_id"] for r in test_rows}
        self.assertEqual(set(per_ep), test_eps, "every test episode must contain a held-out combo object")

    def test_visible_and_oracle_actions_are_consistent(self):
        meaning = {(m["split"], m["episode_id"], m["step"]): m for m in self.meaning}
        for split in ("train", "val", "test"):
            for t in read_jsonl(self.run_dir / "visible" / split / "transitions.jsonl"):
                aid = t["action"].index(1)
                m = meaning[(split, t["episode_id"], t["step"])]
                self.assertEqual(aid, m["action_id"])
                self.assertEqual(m["action_name"], ["noop", "left", "right", "up", "down", "grasp", "grow", "shrink"][aid])

    def test_visible_tree_does_not_contain_truth_filenames(self):
        names = {p.name for p in (self.run_dir / "visible").rglob("*")}
        for n in names:
            self.assertNotIn("truth", n)
            self.assertNotIn("oracle", n)
            self.assertNotIn("legend", n)
        self.assertFalse((self.run_dir / "visible" / "oracle").exists())
        self.assertTrue((self.run_dir / "oracle" / "legend.json").is_file())

    def test_replay_does_not_need_oracle(self):
        # load_split only reads visible/; make a visible-only copy and read it.
        import shutil
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree(self.run_dir / "visible", Path(td) / "visible")
            from mdl.dataset import load_split
            eps = load_split(Path(td) / "visible" / "test")
            self.assertTrue(eps)
            self.assertTrue(all(ep["actions"] for ep in eps))


if __name__ == "__main__":
    unittest.main()
