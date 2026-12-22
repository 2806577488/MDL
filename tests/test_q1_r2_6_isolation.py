"""Isolation tests: matcher/history builder never accept oracle identity/plan/future fields."""

from __future__ import annotations

import inspect
import unittest
from pathlib import Path

import mdl.q1_r2_6.identity_experiment as ie
import mdl.q1_r2_6.history_builder as hb
from mdl.q1_r2_6.history_builder import QueryInput, MatchCandidate
from mdl.q1_r2_6.oracle_observation import DetectionObservation


FORBIDDEN = {"true_track_id", "track_id", "object_id", "object_ids", "plan", "shape", "color", "radius",
             "visible_mask", "full_mask", "candidate_ids", "allowed_ids", "future", "true_velocity", "hidden"}


class IsolationTests(unittest.TestCase):
    def test_matcher_and_history_input_dataclasses_have_no_oracle_fields(self):
        for cls in (DetectionObservation, QueryInput, MatchCandidate):
            self.assertFalse(set(cls.__dataclass_fields__) & FORBIDDEN, cls.__name__)

    def test_builder_signature_has_no_oracle_or_identity_argument(self):
        for fn in (hb.build_history, hb.build_seed_history):
            sig = inspect.signature(fn)
            self.assertFalse(set(sig.parameters) & FORBIDDEN)
        sig = inspect.signature(hb.build_history)
        self.assertEqual(set(sig.parameters), {"detections_by_frame", "key_prefix"})

    def test_matcher_and_history_modules_do_not_read_oracle_ledger_or_plan(self):
        for mod, forbidden_tokens in ((ie, ("oracle", "true_track_id", "plan", "candidate_ids", "allowed_ids")),
                                      (hb, ("true_track_id", "candidate_ids", "allowed_ids", "oracle_ledger"))):
            src = Path(mod.__file__).read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, src, f"{mod.__name__} contains forbidden token {token}")

    def test_tools_do_not_read_forbidden_test_seeds(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("q1_r2_6_prepare.py", "q1_r2_6_run.py", "q1_r2_6_evaluate.py"):
            src = (root / "tools" / name).read_text(encoding="utf-8")
            for seed in ("2701", "2702", "2703", "2704", "2705"):
                self.assertNotIn(seed, src, f"{name} mentions forbidden test seed {seed}")
        # dev drivers use only DEV_SEEDS
        for name in ("q1_r2_6_run.py", "q1_r2_6_evaluate.py"):
            src = (root / "tools" / name).read_text(encoding="utf-8")
            self.assertIn("DEV_SEEDS", src)


if __name__ == "__main__":
    unittest.main()
