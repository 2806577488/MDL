from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from mdl.dataset import read_jsonl
from mdl.evaluation import evaluate
from mdl.learner import ConceptModel, fit_concepts
from tests._helpers import make_run, tree_hashes


class LearnerEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name)
        cls.run_dir = make_run(root, seed=11, n_train=48, n_val=8, n_test=12)
        # The learner only ever sees a copy of visible/; oracle is not present in this tree.
        cls.visible_only = root / "visible_only"
        shutil.copytree(cls.run_dir / "visible", cls.visible_only)
        cls.before = tree_hashes(cls.visible_only)
        cls.model = fit_concepts(cls.visible_only)
        cls.art = root / "artifacts"
        cls.art.mkdir()
        cls.model.save(cls.art / "model.json")
        cls.report = evaluate(cls.run_dir, cls.art / "model.json", cls.art / "report")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_prototypes_found_without_names(self):
        self.assertEqual(len(self.model.color_prototypes), 4)
        self.assertEqual(len(self.model.shape_prototypes), 4)
        raw = (self.art / "model.json").read_text(encoding="utf-8")
        for label in ('"red"', '"blue"', '"green"', '"yellow"', '"circle"', '"square"', '"triangle"', '"diamond"', "grasp", "oracle"):
            self.assertNotIn(label, raw)

    def test_reload_roundtrip_is_numerically_identical(self):
        loaded = ConceptModel.load(self.art / "model.json")
        self.assertTrue((loaded.color_prototypes == self.model.color_prototypes).all())
        self.assertTrue((loaded.shape_prototypes == self.model.shape_prototypes).all())

    def test_fit_and_eval_do_not_mutate_visible_tree(self):
        after = tree_hashes(self.visible_only)
        self.assertEqual(self.before, after)
        self.assertFalse((self.visible_only / "oracle").exists())

    def test_split_integrity_and_report_schema(self):
        r = self.report
        self.assertEqual(r["dataset"]["counts"]["test"]["episodes"], 12)
        self.assertGreater(r["dataset"]["test_unseen_objects"], 0)
        self.assertGreater(r["dataset"]["test_unseen_episodes"], 0)
        self.assertIn("eval_report.json", {p.name for p in (self.art / "report").iterdir()})
        self.assertIn("eval_report.md", {p.name for p in (self.art / "report").iterdir()})
        json.loads((self.art / "report" / "eval_report.json").read_text(encoding="utf-8"))

    def test_detection_near_perfect_on_simple_world(self):
        for s in ("val", "test"):
            d = self.report["detection"][s]
            self.assertGreaterEqual(d["precision"], 0.99, (s, d))
            self.assertGreaterEqual(d["recall"], 0.99, (s, d))

    def test_attribute_clusters_recover_hidden_truth_on_test(self):
        for attr in ("color", "shape"):
            x = self.report["concept"][attr]["by_split"]["test"]
            self.assertGreaterEqual(x["accuracy"], 0.99, (attr, x))
            self.assertGreaterEqual(x["ari"], 0.99, (attr, x))
            self.assertGreaterEqual(x["nmi"], 0.99, (attr, x))

    def test_compositional_generalisation_on_held_out_combinations(self):
        ol = self.report["object_level"]
        self.assertGreaterEqual(ol["val"]["both_accuracy"], 0.95, ol["val"])
        self.assertGreaterEqual(ol["test"]["overall"]["both_accuracy"], 0.95, ol["test"]["overall"])
        unseen = ol["test"]["unseen_combo"]
        seen = ol["test"]["seen_combo"]
        self.assertGreater(unseen["n_objects"], 0, "no held-out combo objects in test")
        self.assertGreaterEqual(unseen["both_accuracy"], 0.95, unseen)
        self.assertGreaterEqual(seen["both_accuracy"], 0.95, seen)

    def test_object_continuity_holds_even_for_moving_objects(self):
        c = self.report["continuity"]
        for s in ("val", "test"):
            self.assertGreaterEqual(c["by_split"][s]["continuity_accuracy"], 0.99, c["by_split"][s])
            self.assertGreater(c["moving_objects"][s]["object_frame_pairs"], 0)
            self.assertGreaterEqual(c["moving_objects"][s]["continuity_accuracy"], 0.95, c["moving_objects"][s])

    def test_report_caveats_present(self):
        for word in ("hand-designed", "not OS-level", "not a neural", "No language"):
            self.assertTrue(any(word in c for c in self.report["caveats"]), word)


if __name__ == "__main__":
    unittest.main()
