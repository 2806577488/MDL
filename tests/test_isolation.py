from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path

from mdl.learner.concepts import fit_concepts

LEARNER_DIR = Path(__file__).resolve().parents[1] / "mdl" / "learner"
FORBIDDEN_MODULES = {"world", "generate", "evaluation", "metrics", "oracle"}


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add(node.module or "")
    return out


class IsolationTests(unittest.TestCase):
    def test_learner_never_imports_oracle_or_environment_side_modules(self):
        for path in sorted(LEARNER_DIR.glob("*.py")):
            mods = imported_modules(path)
            for m in mods:
                leaf = m.split(".")[-1]
                self.assertNotIn(leaf, FORBIDDEN_MODULES, f"{path.name} imports {m}")

    def test_learner_sources_do_not_mention_oracle(self):
        for path in sorted(LEARNER_DIR.glob("*.py")):
            self.assertNotIn("oracle", path.read_text(encoding="utf-8").lower(), path.name)

    def test_fit_concepts_signature_has_no_truth_argument(self):
        params = list(inspect.signature(fit_concepts).parameters)
        self.assertEqual(params, ["visible_dir", "cfg", "progress"])

    def test_evaluator_is_only_place_that_reads_oracle(self):
        # mdl.generate writes oracle by design; mdl.evaluation reads it.  The
        # learner package contains no reference at all.
        for path in sorted((LEARNER_DIR).glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("object_truth", text)
            self.assertNotIn("meaning_truth", text)
            self.assertNotIn("concept_truth", text)
            self.assertNotIn("run_manifest", text)


if __name__ == "__main__":
    unittest.main()
