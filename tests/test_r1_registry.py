"""Tests for the R1 baseline registry, unified experience schema and resource-tool helpers.

Runs under both the bundled Python (numpy/Pillow, no torch) and the torch venv:
torch-only checkpoint checks are skipped automatically when torch is absent.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.r1 import registry as reg  # noqa: E402

PHASE0C_CKPT = ROOT / "runs/phase0c/seed-20261220/models/action/model.pt"
PHASE0C_SUMMARY = ROOT / "runs/phase0c/seed-20261220/models/action/train_summary.json"
REAL_TEST_TRANSITIONS = ROOT / "runs/phase0c/seed-20261220/data/base/visible/test/transitions.jsonl"


def _frame(value: int = 1) -> np.ndarray:
    return np.full(reg.FRAME_SHAPE, value, dtype=np.uint8)


def _experience(**overrides):
    base = dict(
        episode_id="exp-1",
        step=0,
        observation=_frame(1),
        previous_observation=None,
        action=[1, 0, 0, 0, 0, 0, 0, 0],
        next_observation=_frame(2),
        sensor_state={"effector": [0.4, 0.5], "holding": 0},
        next_sensor_state=[0.42, 0.5, 0.0],
    )
    base.update(overrides)
    return reg.UnifiedExperience(**base)


def _visible_row(**extra):
    row = {
        "episode_id": "ep-9",
        "step": 3,
        "observation": "frames/ep-9/003.png",
        "previous_observation": "frames/ep-9/002.png",
        "action": [0, 0, 1, 0, 0, 0, 0, 0],
        "next_observation": "frames/ep-9/004.png",
        "sensors": {"effector": [0.25, 0.75], "holding": 1},
        "next_sensors": {"effector": [0.26, 0.75], "holding": 1},
    }
    row.update(extra)
    return row


def _load_benchmark_tool():
    name = "r1_resource_benchmark_under_test"
    path = ROOT / "tools/r1_resource_benchmark.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


class ExperienceSchemaTests(unittest.TestCase):
    def test_schema_declares_eight_fields_and_oracle_policy(self):
        self.assertEqual(tuple(reg.EXPERIENCE_SCHEMA["required_fields"]), reg.EXPERIENCE_FIELDS)
        self.assertEqual(tuple(reg.EXPERIENCE_SCHEMA["fields"].keys()), reg.EXPERIENCE_FIELDS)
        self.assertEqual(len(reg.EXPERIENCE_FIELDS), 8)
        for name in ("shape", "color", "shape_name", "combo", "track_id", "truth", "labels", "event_type"):
            self.assertIn(name, reg.ORACLE_FIELDS)
            self.assertIn(name, reg.EXPERIENCE_SCHEMA["forbidden_top_level_fields"])
        self.assertIn("whitelist", reg.EXPERIENCE_SCHEMA["oracle_policy"].lower())
        self.assertEqual(reg.FRAME_SHAPE, (80, 80, 3))
        self.assertIn("int >= 0", reg.EXPERIENCE_SCHEMA["fields"]["action"]["type"])

    def test_valid_experience_validates_and_canonicalises(self):
        exp = _experience()
        self.assertTrue(exp.validate())
        self.assertTrue(exp.is_valid())
        d = exp.to_dict()
        self.assertEqual(set(d.keys()), set(reg.EXPERIENCE_FIELDS))
        vec = exp.canonical_vectors()
        self.assertEqual(vec["action"].dtype, np.float32)
        self.assertEqual(vec["action"].shape, (reg.ACTION_DIM,))
        self.assertEqual(int(np.argmax(vec["action"])), 0)
        self.assertAlmostEqual(float(vec["action"].sum()), 1.0)
        np.testing.assert_allclose(vec["sensor_state"], [0.4, 0.5, 0.0], atol=1e-6)
        np.testing.assert_allclose(vec["next_sensor_state"], [0.42, 0.5, 0.0], atol=1e-6)
        # integer action is accepted and converts to one-hot
        exp_int = _experience(action=3)
        self.assertTrue(exp_int.validate())
        np.testing.assert_allclose(reg.as_action_vector(3), [0, 0, 0, 1, 0, 0, 0, 0])
        # the unified schema is not hard-coded to 8 actions: the R1 env's extended ids (0..9) validate,
        # while the Phase 0C adapter's fixed 8-dim conversion still rejects them
        exp_ext = _experience(action=9)
        self.assertTrue(exp_ext.validate())
        with self.assertRaises(reg.ExperienceValidationError):
            reg.as_action_vector(9)
        np.testing.assert_allclose(reg.as_action_vector(9, action_dim=10), [0] * 9 + [1])
        np.testing.assert_allclose(exp_ext.canonical_vectors(action_dim=10)["action"], [0] * 9 + [1])
        # generic control vectors are finite 1-D sequences of any positive length
        exp_ctrl = _experience(action=[0.1, 0.2, 0.3, 0.4])
        self.assertTrue(exp_ctrl.validate())
        with self.assertRaises(reg.ExperienceValidationError):
            exp_ctrl.canonical_vectors()  # default Phase 0C adapter dim is 8
        # JSON-ready form is strict JSON and contains only the eight fields
        text = json.dumps(exp.to_json_dict(), allow_nan=False)
        self.assertEqual(set(json.loads(text)), set(reg.EXPERIENCE_FIELDS))
        # dict roundtrip
        rt = reg.UnifiedExperience.from_dict(exp.to_json_dict())
        self.assertEqual(rt, exp)
        self.assertEqual(rt.to_json_dict(), exp.to_json_dict())

    def test_invalid_fields_are_rejected(self):
        bad_cases = {
            "float_frame": dict(observation=_frame().astype(np.float32)),
            "wrong_channels": dict(observation=np.zeros((80, 80, 4), dtype=np.uint8)),
            "wrong_ndim": dict(observation=np.zeros((80, 80), dtype=np.uint8)),
            "missing_next_observation": dict(next_observation=None),
            "empty_observation_ref": dict(observation="   "),
            "bad_ref_mapping": dict(observation={"ref": "a.png", "extra": 1}),
            "negative_action": dict(action=-1),
            "empty_action_vector": dict(action=[]),
            "two_dimensional_action": dict(action=[[1, 0, 0, 0, 0, 0, 0, 0]]),
            "action_bool": dict(action=True),
            "action_nan": dict(action=[float("nan")] + [0] * 7),
            "sensor_nan": dict(sensor_state=[0.1, float("nan"), 0.0]),
            "sensor_wrong_length": dict(sensor_state=[0.1, 0.2]),
            "holding_out_of_range": dict(next_sensor_state=[0.1, 0.2, 1.5]),
            "negative_step": dict(step=-1),
            "empty_episode": dict(episode_id=""),
            "bool_step": dict(step=True),
            "sensor_extra_oracle_key": dict(sensor_state={"effector": [0.4, 0.5], "holding": 0, "shape": "circle"}),
        }
        for name, override in bad_cases.items():
            with self.subTest(name=name):
                exp = _experience(**override)
                with self.assertRaises(reg.ExperienceValidationError):
                    exp.validate()
                self.assertFalse(exp.is_valid())
        # previous_observation may be None; observation may not
        self.assertTrue(_experience(previous_observation=None).is_valid())
        with self.assertRaises(reg.ExperienceValidationError):
            _experience(observation=None).validate()

    def test_from_visible_transition_ignores_top_level_oracle_labels(self):
        row = _visible_row(
            shape="circle",
            color="red",
            shape_name="SECRET_ORACLE_SHAPE",
            color_name="SECRET_ORACLE_COLOR",
            combo=["red", "circle"],
            combo_unseen_in_train=True,
            track_id=7,
            truth={"x": 1.0, "y": 2.0},
            labels=[1, 2, 3],
            event_type="novel_shape",
        )
        exp = reg.UnifiedExperience.from_visible_transition(row)
        self.assertTrue(exp.validate())
        d = exp.to_json_dict()
        self.assertEqual(set(d), set(reg.EXPERIENCE_FIELDS))
        self.assertEqual(set(exp.__dict__), set(reg.EXPERIENCE_FIELDS))
        text = json.dumps(d, allow_nan=False)
        self.assertNotIn("SECRET_ORACLE_SHAPE", text)
        self.assertNotIn("SECRET_ORACLE_COLOR", text)
        for key in ("shape", "color", "combo", "track_id", "truth", "labels", "event_type", "shape_name"):
            self.assertNotIn(key, d)
        self.assertEqual(d["episode_id"], "ep-9")
        self.assertEqual(d["step"], 3)
        self.assertEqual(d["action"], [0, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(d["sensor_state"], [0.25, 0.75, 1.0], atol=1e-6)
        np.testing.assert_allclose(d["next_sensor_state"], [0.26, 0.75, 1.0], atol=1e-6)
        self.assertEqual(d["previous_observation"], "frames/ep-9/002.png")
        # alias is the same helper; absent previous_observation becomes None
        row2 = _visible_row()
        del row2["previous_observation"]
        exp2 = reg.UnifiedExperience.from_visible_row(row2)
        self.assertIsNone(exp2.previous_observation)
        # explicit overrides replace row values without re-introducing oracle fields
        f0, f1, f2 = _frame(10), _frame(11), _frame(12)
        exp3 = reg.UnifiedExperience.from_visible_transition(
            row,
            observation=f0,
            previous_observation=None,
            next_observation=f1,
            action=5,
            sensor_state=[0.1, 0.2, 0.0],
            next_sensor_state=[0.1, 0.2, 1.0],
        )
        self.assertIs(exp3.observation, f0)
        self.assertIsNone(exp3.previous_observation)
        self.assertEqual(int(np.argmax(reg.as_action_vector(exp3.action))), 5)
        self.assertEqual(set(exp3.to_json_dict()), set(reg.EXPERIENCE_FIELDS))
        self.assertNotIn("SECRET_ORACLE_SHAPE", json.dumps(exp3.to_json_dict()))
        # an oracle key nested inside the visible sensors mapping is rejected, not copied
        bad_sensors = {"sensors": {"effector": [0.25, 0.75], "holding": 1, "shape": "circle"}}
        with self.assertRaises(reg.ExperienceValidationError):
            reg.UnifiedExperience.from_visible_transition(_visible_row(**bad_sensors))
        # missing visible field is an error
        incomplete = _visible_row()
        del incomplete["next_observation"]
        with self.assertRaises(reg.ExperienceValidationError):
            reg.UnifiedExperience.from_visible_transition(incomplete)
        # observation must not be silently empty / invalid
        with self.assertRaises(reg.ExperienceValidationError):
            reg.UnifiedExperience.from_visible_transition(_visible_row(next_observation=""))

    @unittest.skipUnless(REAL_TEST_TRANSITIONS.is_file(), "generated Phase 0C visible data not included in the slim GitHub snapshot")
    def test_real_phase0c_visible_row_roundtrips(self):
        with REAL_TEST_TRANSITIONS.open("r", encoding="utf-8") as f:
            row = json.loads(f.readline())
        exp = reg.UnifiedExperience.from_visible_transition(row)
        self.assertTrue(exp.validate())
        d = exp.to_json_dict()
        self.assertEqual(set(d), set(reg.EXPERIENCE_FIELDS))
        self.assertEqual(d["episode_id"], row["episode_id"])
        self.assertEqual(d["step"], row["step"])
        self.assertEqual(d["observation"], row["observation"])
        self.assertEqual(d["next_observation"], row["next_observation"])
        self.assertEqual(d["action"], row["action"])
        np.testing.assert_allclose(
            d["sensor_state"], [row["sensors"]["effector"][0], row["sensors"]["effector"][1], row["sensors"]["holding"]], atol=1e-6
        )
        self.assertEqual(reg.UnifiedExperience.from_dict(d), exp)
        self.assertNotIn("sensors", d)
        self.assertNotIn("next_sensors", d)

    def test_oracle_or_extra_fields_in_dict_construction_are_rejected(self):
        good = _experience().to_json_dict()
        reg.assert_learner_mapping(good)
        with self.assertRaises(reg.OracleLeakError) as ctx:
            reg.UnifiedExperience.from_dict({**good, "shape": "circle"})
        self.assertIn("shape", str(ctx.exception))
        with self.assertRaises(reg.OracleLeakError):
            reg.UnifiedExperience.from_dict({**good, "color_name": "red"})
        with self.assertRaises(reg.OracleLeakError):
            reg.assert_learner_mapping({**good, "truth": {}})
        with self.assertRaises(reg.ExperienceValidationError):
            reg.UnifiedExperience.from_dict({**good, "notes": "not a schema field"})
        with self.assertRaises(reg.ExperienceValidationError):
            reg.assert_learner_mapping({k: v for k, v in good.items() if k != "sensor_state"})
        # unknown constructor kwargs (e.g. oracle label) fail at construction time
        with self.assertRaises(TypeError):
            reg.UnifiedExperience(**good, shape="circle")
        # dicts nested inside observation are restricted to ref/path
        with self.assertRaises(reg.ExperienceValidationError):
            reg.UnifiedExperience.from_dict({**good, "observation": {"path": "a.png", "shape": "circle"}})

    def test_adapters_for_a_and_b_are_real_and_c_is_not_implemented_here(self):
        from mdl.phase0d.streams import staged_stream

        stream = staged_stream(7)
        f0, _ = stream.experience(0)
        f1, _ = stream.experience(1)
        exp = _experience(
            observation=f0,
            previous_observation=None,
            next_observation=f1,
            action=2,
            sensor_state={"effector": [0.5, 0.5], "holding": 0},
            next_sensor_state={"effector": [0.5, 0.5], "holding": 0},
        )
        a = reg.adapt_experience("A", exp)
        self.assertEqual(a["features"].color.shape, (3,))
        self.assertEqual(a["features"].shape.shape, (64,))
        self.assertEqual(a["frame"].dtype, np.uint8)
        b = reg.adapt_experience("phase0c_cnn", exp)
        self.assertEqual(b["frame"].shape, (3, 80, 80))
        self.assertEqual(b["next_frame"].shape, (3, 80, 80))
        self.assertIsNone(b["previous_frame"])
        self.assertEqual(b["frame"].dtype, np.float32)
        self.assertGreaterEqual(float(b["frame"].min()), 0.0)
        self.assertLessEqual(float(b["frame"].max()), 1.0)
        np.testing.assert_allclose(b["frame"], f0.transpose(2, 0, 1).astype(np.float32) / 255.0)
        self.assertEqual(b["action"].shape, (8,))
        self.assertEqual(int(np.argmax(b["action"])), 2)
        self.assertEqual(b["sensors"].shape, (3,))
        self.assertEqual(b["next_sensors"].shape, (3,))
        with self.assertRaises(NotImplementedError):
            reg.adapt_experience("C", exp)
        # R1 extended integer actions (8/9) and non-8-dim control vectors are valid UnifiedExperience
        # values but cannot be fed to the Phase 0C adapter's native 8-dim action space
        with self.assertRaises(reg.ExperienceValidationError):
            reg.adapt_experience("phase0c_cnn", _experience(observation=f0, next_observation=f1, action=9))
        with self.assertRaises(reg.ExperienceValidationError):
            reg.adapt_experience("phase0c_cnn", _experience(observation=f0, next_observation=f1, action=[0.5, 0.5, 0.0]))
        # OPAL does not consume the action, so A still adapts an extended-action experience
        a_ext = reg.adapt_experience("A", _experience(observation=f0, next_observation=f1, action=9))
        self.assertEqual(a_ext["features"].shape.shape, (64,))
        # frame references are not loaded by the registry adapter
        with self.assertRaises(TypeError):
            reg.adapt_experience("A", _experience(observation="frames/x.png"))


class BaselineRegistryTests(unittest.TestCase):
    REQUIRED_KEYS = (
        "id",
        "letter",
        "name",
        "family",
        "input_modality",
        "human_semantic_features",
        "uses_gpu",
        "device_support",
        "entry_modules",
        "checkpoint_or_config",
        "seed_policy",
        "model_version",
        "status",
        "implementation_status",
        "result_status",
        "evidence",
    )

    def test_baselines_contain_a_b_c_with_required_fields(self):
        self.assertEqual(set(reg.BASELINES), {"handcrafted_opal", "phase0c_cnn", "r1_experience_learner"})
        self.assertEqual({b["letter"] for b in reg.BASELINES.values()}, {"A", "B", "C"})
        for bid, b in reg.BASELINES.items():
            with self.subTest(baseline=bid):
                self.assertEqual(b["id"], bid)
                for key in self.REQUIRED_KEYS:
                    self.assertIn(key, b, f"{bid} missing {key}")
                self.assertIsInstance(b["human_semantic_features"], bool)
                self.assertTrue(b["entry_modules"])
                self.assertTrue(b["evidence"])
                self.assertTrue(b["seed_policy"])
                self.assertTrue(b["input_modality"])
                self.assertTrue(b["name"])
        a = reg.get_baseline("handcrafted_opal")
        b = reg.get_baseline("phase0c_cnn")
        c = reg.get_baseline("r1_experience_learner")
        self.assertTrue(a["human_semantic_features"])
        self.assertIs(a["uses_gpu"], False)
        self.assertIs(b["human_semantic_features"], False)
        self.assertIs(b["uses_gpu"], True)
        self.assertIs(c["human_semantic_features"], False)
        self.assertIsNone(c["uses_gpu"])  # registry deliberately does not fix C's device use
        self.assertEqual(c["status"], "integrated_by_r1_main")
        self.assertEqual(c["implementation_status"], "integrated_by_r1_main")
        self.assertIsNone(c["documented_results"])
        self.assertIn("R2", c["result_status"])
        # 0C preregistered verdicts remain untouched
        self.assertEqual(b["preregistered_results"]["P1"], "pass")
        self.assertEqual(b["preregistered_results"]["P2"], "fail")
        self.assertEqual(b["preregistered_results"]["P3"], "fail")
        self.assertEqual(b["documented_results"]["params"], 906790)
        # OPAL config recorded in the entry matches the live OpalConfig defaults
        from mdl.phase0d.opal import OpalConfig

        self.assertEqual(a["checkpoint_or_config"]["config"], reg._opal_config())
        self.assertEqual(a["checkpoint_or_config"]["config"]["shape_tol"], 2.7)
        self.assertIsInstance(OpalConfig(), OpalConfig)

    def test_get_baseline_aliases_and_copy_safety(self):
        self.assertEqual(reg.get_baseline("A")["id"], "handcrafted_opal")
        self.assertEqual(reg.get_baseline("a")["id"], "handcrafted_opal")
        self.assertEqual(reg.get_baseline("B")["id"], "phase0c_cnn")
        self.assertEqual(reg.get_baseline("cnn")["id"], "phase0c_cnn")
        self.assertEqual(reg.get_baseline("C")["id"], "r1_experience_learner")
        self.assertEqual(reg.get_baseline("r1")["id"], "r1_experience_learner")
        self.assertEqual(reg.get_baseline("phase0c_cnn")["id"], "phase0c_cnn")
        with self.assertRaises(KeyError):
            reg.get_baseline("no_such_baseline")
        got = reg.get_baseline("phase0c_cnn")
        got["params_hacked"] = 1
        got["evidence"].clear()
        self.assertNotIn("params_hacked", reg.BASELINES["phase0c_cnn"])
        self.assertTrue(reg.BASELINES["phase0c_cnn"]["evidence"])

    def test_entry_modules_evidence_and_checkpoint_exist(self):
        for bid, b in reg.BASELINES.items():
            for module in b["entry_modules"]:
                with self.subTest(baseline=bid, module=module):
                    self.assertTrue((ROOT / module).exists(), f"missing entry module {module}")
            for ev in b["evidence"]:
                with self.subTest(baseline=bid, evidence=ev["path"]):
                    self.assertTrue((ROOT / ev["path"]).exists(), f"missing evidence path {ev['path']}")
        self.assertTrue((ROOT / reg.get_baseline("phase0c_cnn")["checkpoint_or_config"]["checkpoint"]).exists())
        self.assertIsNone(reg.get_baseline("handcrafted_opal")["checkpoint_or_config"]["checkpoint"])
        self.assertIsNone(reg.get_baseline("r1_experience_learner")["checkpoint_or_config"]["checkpoint"])

    def test_describe_baseline_reads_live_artifact_metadata(self):
        d = reg.describe_baseline("phase0c_cnn")
        self.assertEqual(d["registry_format"], reg.R1_REGISTRY_FORMAT)
        live = d["live"]
        ckpt = live["checkpoint"]
        self.assertTrue(ckpt["exists"])
        self.assertEqual(ckpt["bytes"], PHASE0C_CKPT.stat().st_size)
        self.assertEqual(ckpt["bytes"], 3638784)
        self.assertEqual(ckpt["sha256"], hashlib.sha256(PHASE0C_CKPT.read_bytes()).hexdigest())
        self.assertEqual(len(ckpt["sha256"]), 64)
        self.assertEqual(live["summary"]["params"], 906790)
        self.assertEqual(live["summary"]["device"], "cuda")
        self.assertEqual(live["summary"]["torch"], "2.9.1+cu130")
        self.assertEqual(live["summary"]["elapsed_sec"], 156.44)
        self.assertEqual(live["summary"]["best_epoch"], 16)
        self.assertEqual(live["summary"]["history_epochs"], 16)
        self.assertEqual(live["train_config"]["batch_size"], 64)
        self.assertEqual(live["train_config"]["epochs"], 16)
        self.assertEqual(live["train_config"]["seed"], 0)
        self.assertEqual(live["train_config"]["use_action"], True)
        self.assertEqual(live["model_config"]["enc_channels"], [32, 64, 96, 128])
        self.assertEqual(live["model_config"]["use_action"], True)
        self.assertEqual(live["model_config"]["action_dim"], 8)
        self.assertEqual(live["source"], "runs/phase0c/seed-20261220/models/action/train_summary.json")
        self.assertTrue(all(item["exists"] for item in d["live_evidence"]))
        # the plan is embedded and is explicitly non-executing
        self.assertIs(d["evaluation_plan"]["executed_by_registry"], False)
        # A and C descriptions also work; C reports no metrics
        da = reg.describe_baseline("A")
        self.assertTrue(all(item["exists"] for item in da["live_evidence"]))
        dc = reg.describe_baseline("C")
        self.assertEqual(dc["status"], "integrated_by_r1_main")
        self.assertIsNone(dc["documented_results"])
        self.assertIn("perception.py", dc["live"]["r1_python_files"])
        self.assertEqual(dc["live"]["missing_entry_modules"], [])
        # no-live mode skips live keys
        dnl = reg.describe_baseline("phase0c_cnn", include_live=False)
        self.assertNotIn("live", dnl)
        self.assertNotIn("live_evidence", dnl)

    def test_registry_summary_is_json_and_lists_all_baselines(self):
        summary = reg.registry_summary()
        text = json.dumps(summary, ensure_ascii=False, allow_nan=False)
        self.assertEqual(len(json.loads(text)["baselines"]), 3)
        self.assertEqual([b["letter"] for b in summary["baselines"]], ["A", "B", "C"])
        self.assertEqual(set(summary["status_taxonomy"]), set(reg.STATUS_LEVELS))
        self.assertIn("evaluate_record does not execute", " ".join(summary["descriptive_or_not_implemented_here"]))

    def test_main_prints_json_summary(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = reg.main(["--id", "phase0c_cnn", "--no-live"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["id"], "phase0c_cnn")
        self.assertNotIn("live", payload)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = reg.main([])
        self.assertEqual(rc2, 0)
        self.assertEqual(len(json.loads(buf2.getvalue())["baselines"]), 3)


class ExperimentRecordTests(unittest.TestCase):
    CFG = {"lr": 0.001, "seed": 0, "tags": ["a", "b"], "nested": {"x": 1, "y": [1.0, 2.0]}}

    def test_config_hash_is_stable_and_sensitive(self):
        h = reg.config_hash(self.CFG)
        self.assertEqual(len(h), 64)
        reordered = {"nested": {"y": [1.0, 2.0], "x": 1}, "tags": ["a", "b"], "seed": 0, "lr": 0.001}
        self.assertEqual(h, reg.config_hash(reordered))
        self.assertNotEqual(h, reg.config_hash({**self.CFG, "lr": 0.002}))
        self.assertNotEqual(h, reg.config_hash({**self.CFG, "extra": 1}))
        self.assertNotEqual(h, reg.config_hash({**self.CFG, "seed": 1}))
        # changing a type changes the hash (canonical JSON distinguishes 1 vs "1")
        self.assertNotEqual(reg.config_hash({"n": 1}), reg.config_hash({"n": "1"}))
        # numpy values normalise deterministically
        self.assertEqual(
            reg.config_hash({"x": np.array([1, 2]), "y": np.float32(0.5)}),
            reg.config_hash({"x": [1, 2], "y": 0.5}),
        )
        with self.assertRaises(ValueError):
            reg.config_hash({"bad": float("nan")})

    def test_record_experiment_fields_defaults_and_errors(self):
        rec = reg.record_experiment(
            "B",
            config=self.CFG,
            seed=0,
            experiment_id="phase0c-exp-1",
            created_at="2026-12-20T00:00:00Z",
            result_paths="runs/phase0c/exp-1/result.json",
            command="python -m mdl.phase0c eval",
            status="has_results_not_fully_validated",
        )
        self.assertEqual(rec.baseline_id, "phase0c_cnn")
        self.assertEqual(rec.model_version, reg.BASELINES["phase0c_cnn"]["model_version"])
        self.assertEqual(rec.config_hash, reg.config_hash(self.CFG))
        self.assertEqual(rec.seed, 0)
        self.assertEqual(rec.result_paths, ("runs/phase0c/exp-1/result.json",))
        self.assertEqual(rec.created_at, "2026-12-20T00:00:00Z")
        self.assertEqual(rec.status, "has_results_not_fully_validated")
        # config is snapshotted: mutating the caller's dict does not change the record/hash
        cfg2 = {"a": [1, 2]}
        rec2 = reg.record_experiment("A", config=cfg2, seed=101)
        cfg2["a"].append(3)
        self.assertEqual(rec2.config, {"a": [1, 2]})
        self.assertEqual(rec2.config_hash, reg.config_hash({"a": [1, 2]}))
        self.assertEqual(rec2.baseline_id, "handcrafted_opal")
        self.assertTrue(rec2.experiment_id.startswith("handcrafted_opal-seed101-"))
        self.assertEqual(len(rec2.experiment_id.rsplit("-", 1)[-1]), 10)
        # deterministic default experiment id for identical config+seed
        rec3 = reg.record_experiment("A", config={"a": [1, 2]}, seed=101)
        self.assertEqual(rec2.experiment_id, rec3.experiment_id)
        self.assertTrue(rec2.created_at.endswith("Z"))
        # errors
        with self.assertRaises(reg.RegistryError):
            reg.ExperimentRecord(
                experiment_id="x",
                baseline_id="phase0c_cnn",
                model_version="v",
                config={"a": 1},
                seed=0,
                config_hash="0" * 64,
            )
        with self.assertRaises(reg.RegistryError):
            reg.ExperimentRecord(experiment_id="x", baseline_id="phase0c_cnn", model_version="v", config={}, seed=True)
        with self.assertRaises(reg.RegistryError):
            reg.record_experiment("B", config={}, seed=0, experiment_id="")
        with self.assertRaises(KeyError):
            reg.record_experiment("no_such_baseline", config={}, seed=0)

    def test_registry_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            registry = reg.ExperimentRegistry()
            rec_b = registry.record(
                "B",
                config=self.CFG,
                seed=0,
                experiment_id="exp-b",
                created_at="2026-12-20T00:00:00Z",
                result_paths=["runs/phase0c/exp-b/result.json"],
                command="python -m mdl.phase0c eval --run runs/phase0c/exp-b",
            )
            rec_a = registry.record(
                "A",
                config=reg.BASELINES["handcrafted_opal"]["checkpoint_or_config"]["config"],
                seed=101,
                experiment_id="exp-a",
                created_at="2026-12-20T00:00:01Z",
                result_paths=["runs/phase0d/seed-101/result.json"],
                status="has_results_not_fully_validated",
            )
            path = td / "registry.json"
            returned = reg.save_registry_json(path, registry)
            self.assertEqual(returned, path)
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], reg.R1_REGISTRY_FORMAT)
            self.assertEqual([b["id"] for b in payload["baselines"]], list(reg.BASELINES))
            self.assertEqual([e["experiment_id"] for e in payload["experiments"]], ["exp-b", "exp-a"])
            self.assertEqual(payload["experiments"][0]["config_hash"], rec_b.config_hash)
            self.assertEqual(payload["experiments"][0]["created_at"], "2026-12-20T00:00:00Z")
            loaded = reg.load_registry_json(path)
            self.assertEqual(len(loaded.experiments), 2)
            self.assertEqual(loaded.to_dict(), registry.to_dict())
            self.assertEqual(loaded.get("exp-a"), rec_a)
            self.assertEqual(loaded.get("exp-b"), rec_b)
            # direct ExperimentRecord roundtrip
            rt = reg.ExperimentRecord.from_dict(rec_b.to_dict())
            self.assertEqual(rt, rec_b)
            self.assertEqual(rt.config_hash, reg.config_hash(rt.config))
            # a single record and a list are accepted too
            p_single = td / "single.json"
            reg.save_registry_json(p_single, rec_b)
            self.assertEqual(len(reg.load_registry_json(p_single).experiments), 1)
            p_list = td / "list.json"
            reg.save_registry_json(p_list, [rec_a, rec_b.to_dict()])
            self.assertEqual([e.experiment_id for e in reg.load_registry_json(p_list).experiments], ["exp-a", "exp-b"])
            # None writes an empty experiment list plus baseline summaries
            p_empty = td / "empty.json"
            reg.save_registry_json(p_empty)
            self.assertEqual(reg.load_registry_json(p_empty).experiments, [])
            # duplicates are rejected
            with self.assertRaises(reg.RegistryError):
                registry.add(rec_b)
            # tampered hash or tampered config is detected on load
            with self.assertRaises(reg.RegistryError):
                reg.ExperimentRecord.from_dict({**rec_a.to_dict(), "config_hash": "0" * 64})
            tampered = rec_b.to_dict()
            tampered["config"]["lr"] = 0.002
            with self.assertRaises(reg.RegistryError):
                reg.ExperimentRecord.from_dict(tampered)
            bad_payload = json.loads(path.read_text(encoding="utf-8"))
            bad_payload["format"] = "some-other-format"
            with self.assertRaises(reg.RegistryError):
                reg.ExperimentRegistry.from_dict(bad_payload)
            # unknown record fields are rejected rather than silently dropped
            with self.assertRaises(reg.RegistryError):
                reg.ExperimentRecord.from_dict({**rec_a.to_dict(), "unexpected": 1})


class EvaluationPlanTests(unittest.TestCase):
    def test_evaluation_entries_describe_pools_metrics_and_existing_scripts(self):
        a = reg.get_evaluation_entry("A")
        self.assertEqual(a["baseline_id"], "handcrafted_opal")
        for pool in ("cal_stage1", "test_stage1", "cal_stage2", "test_stage2", "test_variation"):
            self.assertIn(pool, a["pools"])
        for metric in ("color_acc", "shape_acc", "both_acc", "ari_color", "ari_shape", "unseen_combo_both_acc"):
            self.assertIn(metric, a["metrics"])
        self.assertEqual(a["pool_seeds"]["test_variation"], 9105)
        self.assertFalse(a["executed_by_registry"])
        self.assertTrue(all(a["availability"].values()))
        self.assertIn("mdl/phase0d/eval.py", a["availability"])
        self.assertTrue(any("run-all" in c for c in a["runner_cli"]))
        b = reg.get_evaluation_entry("phase0c_cnn")
        for pool in ("base_test", "interventions_test", "g2_novel_shape"):
            self.assertIn(pool, b["pools"])
        for metric in ("mse_all", "mse_changed_region", "color_acc", "shape_acc", "both_acc", "counterfactual_cosine"):
            self.assertIn(metric, b["metrics"])
        self.assertFalse(b["executed_by_registry"])
        self.assertTrue(all(b["availability"].values()))
        self.assertIn("mdl/phase0c/evaluate.py", b["availability"])
        self.assertIn("tools/analyze_phase0c.py", b["availability"])
        c = reg.get_evaluation_entry("r1_experience_learner")
        for pool in ("probe_fit", "base", "novel_color", "novel_shape"):
            self.assertIn(pool, c["pools"])
        for metric in ("color_acc", "shape_acc", "both_acc"):
            self.assertIn(metric, c["metrics"])
        self.assertFalse(c["executed_by_registry"])
        self.assertTrue(all(c["availability"].values()))
        self.assertIn("mdl/r1/probes.py", c["availability"])
        self.assertIn("mdl/r1/perception.py", c["availability"])
        self.assertEqual(c["runner_cli"], [])
        self.assertIn("main task", c["status"] + c["notes"])

    def test_resolve_evaluation_plan_and_request_validation(self):
        req = reg.EvaluationRequest(
            baseline_id="B",
            pools=["base_test"],
            metrics=["mse_changed_region", "shape_acc"],
            split="test",
            seed=20261220,
        )
        self.assertEqual(req.baseline_id, "phase0c_cnn")
        plan = reg.resolve_evaluation_plan(req)
        self.assertEqual(plan["baseline_id"], "phase0c_cnn")
        self.assertEqual(plan["evaluation_pools"], ["base_test"])
        self.assertEqual(plan["metrics"], ["mse_changed_region", "shape_acc"])
        self.assertEqual(plan["split"], "test")
        self.assertEqual(plan["seed"], 20261220)
        self.assertIs(plan["executed"], False)
        self.assertEqual(plan["status"], "resolved_not_executed")
        self.assertTrue(all(plan["availability"].values()))
        # defaults: all pools and metrics for the baseline
        plan_a = reg.resolve_evaluation_plan("A")
        self.assertEqual(plan_a["evaluation_pools"], reg.get_evaluation_entry("A")["pools"])
        self.assertEqual(plan_a["metrics"], reg.get_evaluation_entry("A")["metrics"])
        self.assertIs(plan_a["executed"], False)
        plan_c = reg.resolve_evaluation_plan(reg.EvaluationRequest(baseline_id="r1"))
        self.assertIn("base", plan_c["evaluation_pools"])
        self.assertIs(plan_c["executed"], False)
        # string shorthand for pools/metrics
        req_single = reg.EvaluationRequest("handcrafted_opal", pools="test_stage2", metrics="both_acc")
        self.assertEqual(req_single.pools, ("test_stage2",))
        self.assertEqual(req_single.metrics, ("both_acc",))
        # unknown pools/metrics are rejected
        with self.assertRaises(reg.RegistryError):
            reg.resolve_evaluation_plan(reg.EvaluationRequest("B", pools=["not_a_pool"]))
        with self.assertRaises(reg.RegistryError):
            reg.resolve_evaluation_plan(reg.EvaluationRequest("C", metrics=["not_a_metric"]))
        with self.assertRaises(reg.RegistryError):
            reg.EvaluationRequest("B", split="")
        with self.assertRaises(KeyError):
            reg.EvaluationRequest("unknown_baseline")
        self.assertTrue(reg.EvaluationRequest("A").to_dict()["pools"] is None)

    def test_evaluate_record_checks_baseline_and_never_executes(self):
        rec = reg.record_experiment(
            "B",
            config={"lr": 0.001, "epochs": 16},
            seed=0,
            experiment_id="exp-b-eval",
            created_at="2026-12-20T00:00:00Z",
        )
        out = reg.evaluate_record(
            reg.EvaluationRequest("B", pools=["base_test"], metrics=["mse_changed_region"]),
            rec,
        )
        self.assertIs(out["executed"], False)
        self.assertEqual(out["status"], "resolved_not_executed")
        self.assertTrue(out["record_checked"])
        self.assertEqual(out["experiment"]["experiment_id"], "exp-b-eval")
        self.assertEqual(out["experiment"]["config_hash"], rec.config_hash)
        self.assertEqual(out["experiment"]["model_version"], rec.model_version)
        self.assertEqual(out["experiment"]["seed"], 0)
        # record may be passed as a plain mapping too
        out_map = reg.evaluate_record("B", rec.to_dict())
        self.assertEqual(out_map["experiment"]["config_hash"], rec.config_hash)
        self.assertTrue(out_map["record_checked"])
        # no record
        out2 = reg.evaluate_record("B")
        self.assertIsNone(out2["experiment"])
        self.assertFalse(out2["record_checked"])
        self.assertIs(out2["executed"], False)
        # baseline mismatch is rejected
        with self.assertRaises(reg.RegistryError):
            reg.evaluate_record("A", rec)
        # every baseline plan is non-executing
        for bid in reg.BASELINES:
            self.assertIs(reg.evaluate_record(bid)["executed"], False)


class BenchmarkToolHelperTests(unittest.TestCase):
    def test_tool_imports_without_torch_and_metadata_helper_works(self):
        rb = _load_benchmark_tool()
        # the tool module must be importable under bundled Python (torch optional at import)
        self.assertIsInstance(rb.FORMAT, str)
        stats = rb.summarize_ms([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["mean_ms"], 2.5)
        self.assertEqual(stats["median_ms"], 2.5)
        self.assertEqual(stats["min_ms"], 1.0)
        self.assertEqual(stats["max_ms"], 4.0)
        self.assertEqual(len(stats["each_ms"]), 4)
        hist = rb.collect_historical_training(ROOT)
        self.assertNotIn("error", hist)
        self.assertEqual(hist["action"]["device"], "cuda")
        self.assertEqual(hist["action"]["elapsed_sec"], 156.44)
        self.assertEqual(hist["action"]["epochs"], 16)
        self.assertEqual(hist["action"]["best_epoch"], 16)
        self.assertEqual(hist["action"]["history_epochs"], 16)
        self.assertEqual(hist["action"]["params"], 906790)
        self.assertEqual(hist["action"]["batch_size"], 64)
        self.assertEqual(hist["action"]["seed"], 0)
        # Dataset counts require the generated Phase 0C visible transitions, which are
        # intentionally not committed to the slim GitHub snapshot.  Assert them only
        # when the local/generated data exists; the historical train summary checks
        # above still run everywhere.
        dataset_present = (
            ROOT / "runs/phase0c/seed-20261220/data/base/visible/train/transitions.jsonl"
        ).is_file()
        if dataset_present:
            self.assertEqual(hist["dataset"]["base_train"], 7473)
            self.assertEqual(hist["dataset"]["interventions_train"], 3000)
            self.assertEqual(hist["derived"]["train_transitions"], 10473)
            self.assertEqual(hist["derived"]["val_transitions"], 2118)
            self.assertEqual(hist["derived"]["examples_presented"], 167568)
            self.assertEqual(hist["derived"]["optimizer_steps"], 2624)
        self.assertEqual(hist["no_action"]["elapsed_sec"], 160.39)
        self.assertEqual(hist["gpu_name_from_train_log"], "NVIDIA GeForce RTX 5060")
        prev = rb.collect_previous_cpu_reference(ROOT)
        self.assertEqual(prev["source"], "runs/phase0d/phase0c_cpu_bench.json")
        self.assertEqual(prev["cpu_inference_batch1_ms"]["n"], 20)
        self.assertAlmostEqual(prev["cpu_inference_batch1_ms"]["mean"], 20.063)
        # the output JSON produced by an actual run (if present) has the documented top-level sections
        out_path = ROOT / "runs/r1/resource_benchmark.json"
        if out_path.exists():
            data = json.loads(out_path.read_text(encoding="utf-8"))
            for key in (
                "environment",
                "phase0c_cnn",
                "opal_cpu",
                "handcrafted",
                "historical_phase0c_training",
                "previous_phase0d_cpu_reference",
            ):
                self.assertIn(key, data)
            p = data["phase0c_cnn"]
            self.assertEqual(p["params"], 906790)
            self.assertEqual(p["state_dict_bytes"], 3627160)
            self.assertEqual(p["file_bytes"], 3638784)
            self.assertEqual(p["cpu_infer_ms"]["n"], 30)
            self.assertGreaterEqual(p["cpu_infer_ms"]["n"], 20)
            self.assertEqual(p["cuda_infer_ms"]["n"], 30)
            self.assertEqual(len(p["cuda_infer_ms"]["each_ms"]), 30)
            self.assertEqual(p["cuda_batch_per_example_ms"]["batch_size"], 16)
            self.assertGreater(p["peak_vram_allocated"]["bytes"], 0)
            self.assertGreaterEqual(p["peak_vram_reserved"]["bytes"], p["peak_vram_allocated"]["bytes"])
            self.assertGreater(p["cpu_peak_rss"]["bytes"], 0)
            self.assertEqual(data["opal_cpu"]["stats"]["experiences"], 1200)
            self.assertEqual(data["opal_cpu"]["stats"]["updates"], 1200)
            self.assertGreater(data["opal_cpu"]["derived"]["prototype_floats_total"], 0)
            self.assertGreater(data["handcrafted"]["per_frame_ms"]["n"], 0)


@unittest.skipUnless(_torch_available(), "PyTorch not installed in this interpreter (bundled Python); torch checks are skipped")
class TorchCheckpointTests(unittest.TestCase):
    def test_phase0c_checkpoint_loads_and_metadata_matches(self):
        import torch
        from mdl.phase0c.model import load_checkpoint

        desc = reg.describe_baseline("phase0c_cnn")
        model, meta = load_checkpoint(PHASE0C_CKPT, map_location="cpu")
        model.eval()
        self.assertEqual(model.n_params(), 906790)
        self.assertEqual(model.n_params(), desc["live"]["summary"]["params"])
        state_bytes = int(sum(p.numel() * p.element_size() for p in model.state_dict().values()))
        self.assertEqual(state_bytes, 3627160)
        self.assertEqual(PHASE0C_CKPT.stat().st_size, 3638784)
        self.assertIsInstance(meta, dict)
        ts = json.loads(PHASE0C_SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(int(ts["params"]), model.n_params())
        self.assertEqual(ts["train_config"]["epochs"], 16)
        self.assertEqual(ts["device"], "cuda")
        self.assertEqual(ts["elapsed_sec"], 156.44)
        self.assertEqual(len(ts["history"]), 16)
        # one tiny real CPU forward on a zero frame (shapes only; not a metric)
        x = torch.zeros(1, 3, 80, 80)
        s = torch.tensor([[0.4, 0.5, 0.0]])
        a = torch.zeros(1, 8)
        a[0, 0] = 1.0
        with torch.no_grad():
            out = model(x, s, a)
        self.assertEqual(tuple(out["next_frame"].shape), (1, 3, 80, 80))
        self.assertEqual(tuple(out["sensors"].shape), (1, 3))
        self.assertEqual(tuple(out["z"].shape), (1, 128, 10, 10))
        self.assertEqual(desc["live"]["checkpoint"]["sha256"], hashlib.sha256(PHASE0C_CKPT.read_bytes()).hexdigest())

    def test_benchmark_tool_sees_torch_and_reads_environment(self):
        rb = _load_benchmark_tool()
        self.assertIsNotNone(rb.torch)
        env = rb.collect_environment_cpu()
        self.assertIsNotNone(env["torch"])
        self.assertEqual(env["python_version"].split(".")[0], "3")
        self.assertGreaterEqual(env["cpu_count_logical"], 1)
        self.assertTrue(env["processor"])
        rb.collect_environment_gpu(env)
        if env.get("cuda_available"):
            self.assertIn("gpu_name", env)
            self.assertGreater(env["gpu_total_memory_mib"], 0)
            self.assertIn("gpu_compute_capability", env)
        smi = rb.nvidia_smi_query()
        self.assertIn("available", smi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
