"""Phase 0D-R1 baseline registry, unified experience schema and experiment records.

Scope of this module (pure standard library + numpy; torch is optional and never
imported here):

* ``UnifiedExperience`` -- the learner-facing experience record (the eight
  fields of the R1 task book §5.1).  Oracle labels are rejected at the top
  level and are never copied by ``from_visible_transition``.
* ``BASELINES`` / ``get_baseline`` / ``describe_baseline`` -- the three
  preserved baselines A/B/C.  Entries are declarative metadata; artifact
  fingerprints and Phase 0C training metadata are read live when describing.
* ``ExperimentRecord`` / ``record_experiment`` / ``ExperimentRegistry`` /
  ``save_registry_json`` / ``load_registry_json`` -- a small JSON registry that
  records model version, config, seed, result paths and a deterministic
  ``config_hash``.
* ``EvaluationRequest`` / ``get_evaluation_entry`` / ``resolve_evaluation_plan``
  / ``evaluate_record`` -- an evaluation *plan resolver*: it returns the pools
  and metric names to use and points at existing evaluation entry points.  It
  does NOT load models, run inference or recompute metrics.
* ``adapt_experience`` -- real numpy adapters for A (handcrafted features) and
  B (Phase 0C tensors).  The adapter for C is owned by the R1 main task and is
  deliberately not implemented here.

Nothing in this module writes to existing Phase 0A/0B/0C/0D files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

R1_REGISTRY_FORMAT = "mdl-phase0d-r1-registry-v0.1"
MDL_ROOT = Path(__file__).resolve().parents[2]

FRAME_SHAPE = (80, 80, 3)
ACTION_DIM = 8
SENSOR_DIM = 3  # effector x, effector y, holding

# ---------------------------------------------------------------------------
# 1. Unified experience input interface
# ---------------------------------------------------------------------------

EXPERIENCE_FIELDS: tuple[str, ...] = (
    "episode_id",
    "step",
    "observation",
    "previous_observation",
    "action",
    "next_observation",
    "sensor_state",
    "next_sensor_state",
)

# Names that must never appear at the top level of a learner-facing record.
# The schema is whitelist-only (any extra top-level key is rejected), so this
# set is used for precise error messages and for documentation/tests.
ORACLE_FIELDS: frozenset[str] = frozenset(
    {
        # object attributes / identity / geometry
        "shape",
        "shape_name",
        "shape_id",
        "shape_label",
        "true_shape",
        "color",
        "colour",
        "color_name",
        "colour_name",
        "color_id",
        "colour_id",
        "color_label",
        "true_color",
        "true_colour",
        "combo",
        "combo_name",
        "combo_unseen_in_train",
        "heldout_combo",
        "held_out_combo",
        "track_id",
        "object_id",
        "radius",
        "position",
        "pos",
        "x",
        "y",
        "rgb",
        "size",
        "angle",
        "background",
        "bg_name",
        # truth tables / labels / evaluation-only metadata
        "object_truth",
        "relation_truth",
        "meaning_truth",
        "intervention_truth",
        "concept_truth",
        "truth",
        "label",
        "labels",
        "target",
        "targets",
        "event_type",
        "segment",
        "stream_index",
        "segment_index",
        "new_values",
        "split",
        "scene_id",
    }
)

EXPERIENCE_SCHEMA: dict[str, Any] = {
    "format": R1_REGISTRY_FORMAT,
    "schema": "UnifiedExperience",
    "required_fields": list(EXPERIENCE_FIELDS),
    "allowed_top_level_fields": list(EXPERIENCE_FIELDS),
    "fields": {
        "episode_id": {"type": "str | int (non-empty str or non-negative int)", "role": "episode identifier"},
        "step": {"type": "int >= 0", "role": "step index inside the episode"},
        "observation": {
            "type": "uint8 ndarray HxWx3 or frame reference (str/Path or {'ref'|'path': str}); to_json_dict() writes arrays as nested integer lists and from_dict() rehydrates valid HxWx3 0..255 integer lists to uint8 ndarrays",
            "environment_shape": list(FRAME_SHAPE),
            "role": "visible frame/tensor at step t",
        },
        "previous_observation": {
            "type": "same as observation, or None for the first step of an episode",
            "role": "visible frame/tensor at step t-1 (optional at episode start)",
        },
        "action": {
            "type": "int >= 0 or non-empty finite 1-D numeric control vector",
            "role": "action / control vector taken at step t",
            "adapter_note": (
                "the unified schema does not hard-code an action-space size: it accepts the R1 interactive env's "
                "extended integer action ids as well as vector controls. Baseline adapters enforce their native space "
                "(the Phase 0C adapter expects an 8-dim one-hot vector; OPAL does not consume action)."
            ),
        },
        "next_observation": {"type": "same as observation", "role": "visible frame/tensor at step t+1"},
        "sensor_state": {
            "type": "finite vector [effector_x, effector_y, holding] or {'effector': [x, y], 'holding': h}",
            "role": "visible proprioception at step t; holding in [0, 1]",
        },
        "next_sensor_state": {"type": "same as sensor_state", "role": "visible proprioception at step t+1"},
    },
    "optional_none_fields": ["previous_observation"],
    "forbidden_top_level_fields": sorted(ORACLE_FIELDS),
    "oracle_policy": (
        "Whitelist-only: a learner-facing record has exactly the eight fields above. "
        "Oracle labels (shape/color/shape_name/combo/track_id/truth/...) and all other "
        "extra top-level keys are rejected by validate()/from_dict(); "
        "from_visible_transition copies only the visible columns of a row and ignores "
        "everything else. Oracle labels may be used by evaluation code only."
    ),
    "known_inconsistency": (
        "Phase 0C JSONL rows name the proprioception fields 'sensors'/'next_sensors'; "
        "UnifiedExperience canonicalises them to sensor_state/next_sensor_state."
    ),
    "implemented": [
        "UnifiedExperience.validate / to_dict / from_dict / from_visible_transition",
        "as_sensor_vector / as_action_vector",
        "mdl.r1.registry.adapt_experience for A and B (numpy only)",
    ],
        "not_implemented": [
            "frame-reference loader (observation may be a ref; registry does not open image files)",
            "adapter for baseline C (owned by the R1 main task)",
        ],
}


class RegistryError(ValueError):
    """Base error for invalid registry input."""


class ExperienceValidationError(RegistryError):
    """A UnifiedExperience field failed validation."""


class OracleLeakError(ExperienceValidationError):
    """An oracle/evaluation-only or extra field appeared in a learner record."""


def _to_jsonable(obj: Any) -> Any:
    """Convert numpy/path/set values to strict-JSON-friendly Python values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        values = [_to_jsonable(v) for v in obj]
        return sorted(values, key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False, default=str))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite float is not JSON-serializable")
    return obj


def config_hash(config: Any) -> str:
    """Deterministic SHA-256 of a JSON-like config (key-order and whitespace insensitive)."""
    payload = json.dumps(
        _to_jsonable(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_frame(value: Any, name: str, *, allow_none: bool = False) -> None:
    if value is None:
        if allow_none:
            return
        raise ExperienceValidationError(f"{name} is required (None is only allowed for previous_observation)")
    if isinstance(value, np.ndarray):
        if value.dtype != np.uint8:
            raise ExperienceValidationError(f"{name} ndarray must have dtype uint8, got {value.dtype}")
        if value.ndim != 3 or value.shape[2] != 3:
            raise ExperienceValidationError(f"{name} ndarray must be HxWx3, got shape {value.shape}")
        if value.shape[0] <= 0 or value.shape[1] <= 0:
            raise ExperienceValidationError(f"{name} ndarray has an empty spatial dimension: {value.shape}")
        return
    if isinstance(value, (str, Path)):
        if not str(value).strip():
            raise ExperienceValidationError(f"{name} reference must be a non-empty string")
        return
    if isinstance(value, Mapping):
        keys = set(value.keys())
        if keys not in ({"ref"}, {"path"}):
            raise ExperienceValidationError(
                f"{name} reference mapping must be exactly {{'ref': str}} or {{'path': str}}, got keys {sorted(map(str, keys))}"
            )
        ref = next(iter(value.values()))
        if not isinstance(ref, (str, Path)) or not str(ref).strip():
            raise ExperienceValidationError(f"{name} reference value must be a non-empty string")
        return
    raise ExperienceValidationError(
        f"{name} must be a uint8 ndarray, a frame reference (str/Path/mapping) or None (previous only), got {type(value).__name__}"
    )


def _frame_array(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(
            f"{name} is a frame reference, not an in-memory array; pass a uint8 ndarray to adapt_experience (registry has no frame loader)"
        )
    _validate_frame(value, name)
    return value


def _coerce_frame_from_json(value: Any, name: str) -> Any:
    """Rehydrate an HxWx3 uint8-valued nested list (to_json_dict roundtrip) to ndarray."""
    if isinstance(value, (list, tuple)):
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ExperienceValidationError(f"{name} list is not a valid numeric HxWx3 array: {exc}") from exc
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype.kind not in "iu":
            raise ExperienceValidationError(
                f"{name} list must be an HxWx3 integer array (JSON roundtrip form), got shape {arr.shape} dtype {arr.dtype}"
            )
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
            raise ExperienceValidationError(
                f"{name} list values must be in [0, 255], got [{int(arr.min())}, {int(arr.max())}]"
            )
        return arr.astype(np.uint8)
    return value


def as_sensor_vector(sensor_state: Any) -> np.ndarray:
    """Canonicalise visible proprioception to float32 [effector_x, effector_y, holding]."""
    if isinstance(sensor_state, Mapping):
        keys = set(sensor_state.keys())
        if keys == {"effector", "holding"}:
            eff = sensor_state["effector"]
            try:
                eff_arr = np.asarray(eff, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ExperienceValidationError(f"sensors.effector must be numeric: {exc}") from exc
            if eff_arr.shape != (2,):
                raise ExperienceValidationError(f"sensors.effector must have length 2, got shape {eff_arr.shape}")
            parts = [eff_arr[0], eff_arr[1], sensor_state["holding"]]
        elif keys == {"effector_x", "effector_y", "holding"}:
            parts = [sensor_state["effector_x"], sensor_state["effector_y"], sensor_state["holding"]]
        else:
            raise ExperienceValidationError(
                "sensor_state mapping must have exactly {'effector': [x, y], 'holding': h} "
                f"or {{'effector_x', 'effector_y', 'holding'}}; got keys {sorted(map(str, keys))}"
            )
        try:
            arr = np.asarray(parts, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ExperienceValidationError(f"sensor_state values must be numeric: {exc}") from exc
    else:
        try:
            arr = np.asarray(sensor_state, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ExperienceValidationError(f"sensor_state must be numeric: {exc}") from exc
    if arr.shape != (SENSOR_DIM,):
        raise ExperienceValidationError(f"sensor_state must have shape ({SENSOR_DIM},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ExperienceValidationError("sensor_state contains non-finite values")
    if not (0.0 <= float(arr[2]) <= 1.0):
        raise ExperienceValidationError(f"sensor_state holding must be in [0, 1], got {float(arr[2])}")
    return arr.astype(np.float32)


def _validate_action_value(action: Any) -> None:
    """Generic UnifiedExperience action check (no hard-coded action-space size).

    Integer action ids are non-negative (the R1 interactive environment extends
    the original 8 world actions to 10 ids; Phase 0C only uses 0..7).  Control
    vectors are non-empty finite 1-D numeric arrays.  Baseline adapters enforce
    their own native action dimension.
    """
    if isinstance(action, (bool, np.bool_)):
        raise ExperienceValidationError("action must be a non-negative integer or a finite 1-D numeric vector, not bool")
    if isinstance(action, (int, np.integer)):
        if int(action) < 0:
            raise ExperienceValidationError(f"integer action must be >= 0, got {int(action)}")
        return
    try:
        arr = np.asarray(action, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExperienceValidationError(f"action must be an integer or numeric vector: {exc}") from exc
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ExperienceValidationError(f"action control vector must be a non-empty 1-D sequence, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ExperienceValidationError("action vector contains non-finite values")


def as_action_vector(action: Any, *, action_dim: int = ACTION_DIM) -> np.ndarray:
    """Convert an action to a fixed-dimension float32 vector for a baseline adapter.

    Integer ids become one-hot rows of length ``action_dim`` (default 8 = the
    Phase 0C action space); control vectors must already have length
    ``action_dim``.  UnifiedExperience.validate() itself accepts any non-negative
    integer / finite 1-D vector; the dimension check belongs to each adapter.
    """
    if isinstance(action_dim, (bool, np.bool_)) or not isinstance(action_dim, (int, np.integer)) or int(action_dim) < 1:
        raise ValueError(f"action_dim must be a positive int, got {action_dim!r}")
    dim = int(action_dim)
    if isinstance(action, (bool, np.bool_)):
        raise ExperienceValidationError(f"action must be a non-negative integer or a length-{dim} numeric vector, not bool")
    if isinstance(action, (int, np.integer)):
        idx = int(action)
        if not (0 <= idx < dim):
            raise ExperienceValidationError(
                f"integer action must be in [0, {dim}) for this {dim}-dim adapter, got {idx}"
            )
        out = np.zeros((dim,), dtype=np.float32)
        out[idx] = 1.0
        return out
    try:
        arr = np.asarray(action, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExperienceValidationError(f"action must be an integer or numeric vector: {exc}") from exc
    if arr.shape != (dim,):
        raise ExperienceValidationError(f"action vector must have shape ({dim},) for this adapter, got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ExperienceValidationError("action vector contains non-finite values")
    return arr.astype(np.float32)


_UNSET = object()
_VISIBLE_ROW_KEYS: tuple[str, ...] = (
    "episode_id",
    "step",
    "observation",
    "previous_observation",
    "action",
    "next_observation",
    "sensors",
    "next_sensors",
    "sensor_state",
    "next_sensor_state",
)


def _extra_field_error(extra: Iterable[str], where: str = "learner record") -> ExperienceValidationError:
    extra = sorted(str(k) for k in extra)
    oracle = sorted(set(extra) & ORACLE_FIELDS)
    other = sorted(set(extra) - ORACLE_FIELDS)
    parts = [f"{where} accepts only the eight UnifiedExperience fields; got extra top-level field(s): {extra}"]
    if oracle:
        parts.append(f"oracle/evaluation-only fields are forbidden in learner-facing records: {oracle}")
    if other:
        parts.append(f"non-schema fields: {other}")
    cls = OracleLeakError if oracle else ExperienceValidationError
    return cls("; ".join(parts))


@dataclass(eq=False)
class UnifiedExperience:
    """One learner-facing transition.

    Field order follows the R1 task book §5.1.  The dataclass has exactly these
    eight attributes; unknown constructor kwargs raise TypeError.  Call
    ``validate()`` before handing an instance to a learner.
    """

    episode_id: Any
    step: Any
    observation: Any
    previous_observation: Any
    action: Any
    next_observation: Any
    sensor_state: Any
    next_sensor_state: Any

    # -- validation ------------------------------------------------------
    def validate(self) -> bool:
        ep = self.episode_id
        if isinstance(ep, (bool, np.bool_)):
            raise ExperienceValidationError("episode_id must be a non-empty str or int, not bool")
        if isinstance(ep, str):
            if not ep.strip():
                raise ExperienceValidationError("episode_id must not be empty")
        elif isinstance(ep, (int, np.integer)):
            if int(ep) < 0:
                raise ExperienceValidationError(f"integer episode_id must be >= 0, got {int(ep)}")
        else:
            raise ExperienceValidationError(f"episode_id must be str or int, got {type(ep).__name__}")
        if isinstance(self.step, (bool, np.bool_)) or not isinstance(self.step, (int, np.integer)):
            raise ExperienceValidationError(f"step must be an int >= 0, got {self.step!r}")
        if int(self.step) < 0:
            raise ExperienceValidationError(f"step must be >= 0, got {int(self.step)}")
        _validate_frame(self.observation, "observation")
        _validate_frame(self.previous_observation, "previous_observation", allow_none=True)
        _validate_frame(self.next_observation, "next_observation")
        _validate_action_value(self.action)
        as_sensor_vector(self.sensor_state)
        as_sensor_vector(self.next_sensor_state)
        return True

    def is_valid(self) -> bool:
        try:
            return bool(self.validate())
        except ExperienceValidationError:
            return False

    def canonical_vectors(self, *, action_dim: int = ACTION_DIM) -> dict[str, Any]:
        """Return float32 vectors for both sensor states and a fixed-dim action vector.

        ``action_dim`` defaults to 8 (the Phase 0C action space).  Pass the R1
        environment's action-space size (10 in mdl/r1/env.py) when using the
        extended action ids.
        """
        self.validate()
        return {
            "action": as_action_vector(self.action, action_dim=action_dim),
            "sensor_state": as_sensor_vector(self.sensor_state),
            "next_sensor_state": as_sensor_vector(self.next_sensor_state),
        }

    # -- serialisation ---------------------------------------------------
    def to_dict(self, *, serialize_arrays: bool = False) -> dict[str, Any]:
        """Learner-facing dict: exactly the eight schema fields, never oracle data."""
        out = {name: getattr(self, name) for name in EXPERIENCE_FIELDS}
        return _to_jsonable(out) if serialize_arrays else out

    def to_json_dict(self) -> dict[str, Any]:
        return self.to_dict(serialize_arrays=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "UnifiedExperience":
        if not isinstance(data, Mapping):
            raise ExperienceValidationError(f"UnifiedExperience.from_dict expects a mapping, got {type(data).__name__}")
        keys = set(data.keys())
        allowed = set(EXPERIENCE_FIELDS)
        extra = keys - allowed
        if extra:
            raise _extra_field_error(extra, "UnifiedExperience.from_dict")
        missing = [name for name in EXPERIENCE_FIELDS if name not in keys]
        if missing:
            raise ExperienceValidationError(f"learner record is missing required field(s): {missing}")
        fields = {name: data[name] for name in EXPERIENCE_FIELDS}
        # JSON roundtrip: to_json_dict() stores uint8 frames as nested lists.
        for frame_name in ("observation", "previous_observation", "next_observation"):
            fields[frame_name] = _coerce_frame_from_json(fields[frame_name], frame_name)
        exp = cls(**fields)
        if validate:
            exp.validate()
        return exp

    @classmethod
    def from_visible_transition(
        cls,
        row: Mapping[str, Any],
        *,
        episode_id: Any = _UNSET,
        step: Any = _UNSET,
        observation: Any = _UNSET,
        previous_observation: Any = _UNSET,
        action: Any = _UNSET,
        next_observation: Any = _UNSET,
        sensor_state: Any = _UNSET,
        next_sensor_state: Any = _UNSET,
        validate: bool = True,
    ) -> "UnifiedExperience":
        """Build a learner record from a visible transition row by whitelist only.

        ``row`` may be a Phase 0C JSONL row or an in-memory visibility dict.  Only
        the visible columns listed in ``_VISIBLE_ROW_KEYS`` are read: oracle
        columns such as shape/color/shape_name at the top level are ignored and
        never enter the returned record.  ``sensors``/``next_sensors`` are
        canonicalised to ``sensor_state``/``next_sensor_state``.  Explicit
        keyword overrides replace the corresponding row value (e.g. a uint8
        array for ``observation``).
        """
        if not isinstance(row, Mapping):
            raise ExperienceValidationError(f"row must be a mapping, got {type(row).__name__}")

        def pick(value: Any, key: str, default: Any = _UNSET) -> Any:
            if value is not _UNSET:
                return value
            if key in row:
                return row[key]
            return None if default is _UNSET else default

        def pick_sensor(sensor_key: str, alias_key: str, explicit: Any) -> Any:
            if explicit is not _UNSET:
                return explicit
            if sensor_key in row:
                return row[sensor_key]
            if alias_key in row:
                return row[alias_key]
            return _UNSET

        exp = cls(
            episode_id=pick(episode_id, "episode_id"),
            step=pick(step, "step"),
            observation=pick(observation, "observation"),
            previous_observation=pick(previous_observation, "previous_observation", None),
            action=pick(action, "action"),
            next_observation=pick(next_observation, "next_observation"),
            sensor_state=pick_sensor("sensor_state", "sensors", sensor_state),
            next_sensor_state=pick_sensor("next_sensor_state", "next_sensors", next_sensor_state),
        )
        missing = [name for name in EXPERIENCE_FIELDS if getattr(exp, name) is _UNSET]
        if missing:
            raise ExperienceValidationError(f"visible transition row is missing required field(s): {missing}")
        # Canonicalise the visible proprioception mapping to a float32 vector.
        exp.sensor_state = as_sensor_vector(exp.sensor_state)
        exp.next_sensor_state = as_sensor_vector(exp.next_sensor_state)
        if validate:
            exp.validate()
        return exp

    # Common alias requested by the task description.
    from_visible_row = from_visible_transition

    # -- equality / repr -------------------------------------------------
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnifiedExperience):
            return NotImplemented
        return self.to_dict(serialize_arrays=True) == other.to_dict(serialize_arrays=True)

    __hash__ = None  # mutable-array fields make hashing unsafe

    def __repr__(self) -> str:  # compact; avoid dumping full frames
        def tag(value: Any) -> str:
            if isinstance(value, np.ndarray):
                return f"ndarray{tuple(value.shape)}:{value.dtype}"
            if isinstance(value, (str, Path)):
                return repr(str(value)) if len(str(value)) <= 48 else repr(str(value)[:45] + "...")
            return type(value).__name__

        return (
            f"UnifiedExperience(episode_id={self.episode_id!r}, step={self.step!r}, "
            f"observation={tag(self.observation)}, previous_observation={tag(self.previous_observation)}, "
            f"action={tag(self.action)}, next_observation={tag(self.next_observation)}, "
            f"sensor_state={tag(self.sensor_state)}, next_sensor_state={tag(self.next_sensor_state)})"
        )


def assert_learner_mapping(data: Mapping[str, Any], *, where: str = "learner record") -> None:
    """Raise if ``data`` is not exactly an 8-field learner-facing mapping."""
    if not isinstance(data, Mapping):
        raise ExperienceValidationError(f"{where} must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    extra = keys - set(EXPERIENCE_FIELDS)
    if extra:
        raise _extra_field_error(extra, where)
    missing = [name for name in EXPERIENCE_FIELDS if name not in keys]
    if missing:
        raise ExperienceValidationError(f"{where} is missing required field(s): {missing}")


# ---------------------------------------------------------------------------
# 2. Baseline registry (A / B / C)
# ---------------------------------------------------------------------------

STATUS_LEVELS: dict[str, str] = {
    "implemented": "已实现",
    "actually_run": "已实际运行",
    "passed_independent_tests": "已通过独立测试",
    "has_results_not_fully_validated": "已有实验结果但尚未充分验证",
    "design_only": "仅有设计",
    "not_implemented": "未实现",
}

_FALLBACK_OPAL_CONFIG: dict[str, Any] = {
    "color_tol": 25.0,
    "shape_tol": 2.7,
    "color_lr": 0.05,
    "shape_lr": 0.05,
    "replay_capacity": 256,
    "max_color_protos": 32,
    "max_shape_protos": 32,
}


def _opal_config() -> dict[str, Any]:
    """Read the live OpalConfig defaults (numpy-only import); fall back to frozen copy."""
    try:
        from ..phase0d.opal import OpalConfig

        return asdict(OpalConfig())
    except Exception:  # registry stays importable without the rest of the package
        return dict(_FALLBACK_OPAL_CONFIG)


def _build_baselines() -> dict[str, dict[str, Any]]:
    opal_cfg = _opal_config()
    baselines: dict[str, dict[str, Any]] = {
        # ------------------------------------------------------------------
        "handcrafted_opal": {
            "id": "handcrafted_opal",
            "letter": "A",
            "name": "手工对象特征 + OPAL 在线原型学习（Phase 0D 基线）",
            "name_en": "Handcrafted object features + OPAL online prototype learner",
            "family": "non-gradient online prototype learning (attribute-wise EMA prototypes + composition cells) on engineered object features",
            "input_modality": "raw RGB frame -> engineered object features: foreground segmentation, median RGB (3), pooled 8x8 silhouette (64); no end-to-end pixel learning",
            "human_semantic_features": True,
            "human_semantic_features_note": "感知前端由人设计：背景差分/连通域/中位RGB/8×8轮廓（Phase 0B 手工无标签前端）；属性轴（颜色/形状）仍是人预先选定的。",
            "uses_gpu": False,
            "device_support": "cpu (numpy/Pillow only; the 0D path does not import torch)",
            "entry_modules": [
                "mdl/phase0d/features.py",
                "mdl/phase0d/opal.py",
                "mdl/phase0d/streams.py",
                "mdl/phase0d/eval.py",
                "mdl/phase0d/experiments.py",
                "mdl/perception.py",
                "mdl/learner/concepts.py",
            ],
            "checkpoint_or_config": {
                "checkpoint": None,
                "checkpoint_note": "OPAL is non-parametric in the gradient sense: no model.pt; its learned state is prototype arrays + composition cells + bounded raw-frame replay (in-memory / not in this registry).",
                "config_class": "mdl.phase0d.opal.OpalConfig",
                "config": opal_cfg,
                "config_source": "live OpalConfig() defaults; frozen protocol table in docs/phase0d/EXPERIMENT-PROTOCOL.md §3",
            },
            "seed_policy": "0D-2/0D-3 formal seeds 101, 202, 303 (one fresh process per seed); tuning seeds separate; evaluation pools fixed by mdl.phase0d.eval.POOL_SEEDS = 9101..9105 and disjoint from stream seeds.",
            "model_version": "opal-v0.1",
            "status": "has_results_not_fully_validated",
            "status_levels": ["implemented", "actually_run", "has_results_not_fully_validated"],
            "status_zh": "已实现 / 已实际运行 / 已有实验结果但尚未充分验证",
            "implementation_status": "implemented_in_existing_phase0d",
            "result_status": "已有 0D 正式结果：3 seeds × 1200 条 staged 流；干净对象特征上训练/评估链路完整，但未完成同输入三方对照、阈值仍手调。",
            "evidence": [
                {"path": "mdl/phase0d/features.py", "role": "shared frozen label-free object feature front-end"},
                {"path": "mdl/phase0d/opal.py", "role": "OnlinePrototypeLearner / FullRefitLearner"},
                {"path": "mdl/phase0d/experiments.py", "role": "formal 0D-2/0D-3 runners"},
                {"path": "mdl/phase0d/eval.py", "role": "oracle-side evaluation on fixed calibration/test pools"},
                {"path": "docs/phase0d/README.md", "role": "0D index and limitations"},
                {"path": "docs/phase0d/EXPERIMENT-PROTOCOL.md", "role": "frozen protocol, seeds and configs"},
                {"path": "docs/phase0d/RESOURCE-BENCHMARK.md", "role": "previous CPU-only resource numbers"},
                {"path": "runs/phase0d/summary.json", "role": "3-seed aggregate results"},
                {"path": "runs/phase0d/seed-101/result.json", "role": "formal seed-101 result (checkpoints/timings/stats)"},
            ],
            "documented_results": {
                "protocol": "0D-2/0D-3 staged single-object stream: 1200 experiences (stage1 600 / novel_combo 150 / new_values 300 / slight_variation 150), seeds 101/202/303, CPU-only",
                "all_checkpoints_and_stages_both_acc": 1.0,
                "final_color_prototypes": 3,
                "final_shape_prototypes": 3,
                "final_composition_cells": 9,
                "prototype_floats": 201,
                "state_bytes_including_256_raw_replay_frames": 4916124,
                "local_update_mean_ms_per_experience_incremental_seeds": [0.0466, 0.0492, 0.0406],
                "local_update_total_ms_1200_in_local_vs_full_seeds": [63.2342, 69.3016, 58.6243],
                "full_refit_update_total_ms_1200_seed101": 9252.4652,
                "known_limitations": [
                    "只在 Phase 0B 手工无标签对象特征（中位 RGB + 8×8 轮廓）上验证，不是原始像素端到端学习",
                    "shape_tol=2.7 手调；4 形状持续学习流（0D-6）seed602 出现过分割 4/5、both acc 96.25%",
                    "未与 Phase 0C 做同输入、同经验流的三方对照；100% 不是同输入胜负证据",
                ],
                "source_note": "numbers are copied from docs/phase0d/README.md and runs/phase0d/summary.json / runs/phase0d/seed-101/result.json; R1 does not re-run or upgrade these conclusions",
            },
            "input_adapter": "mdl.r1.registry.adapt_experience",
            "evaluation_entry_ref": "mdl.r1.registry.get_evaluation_entry",
        },
        # ------------------------------------------------------------------
        "phase0c_cnn": {
            "id": "phase0c_cnn",
            "letter": "B",
            "name": "Phase 0C 原始像素 CNN 世界模型（action checkpoint）",
            "name_en": "Phase 0C raw-pixel CNN world model (action checkpoint)",
            "family": "batch-trained convolutional encoder / FiLM-conditioned residual transition / decoder world model (PyTorch)",
            "input_modality": "raw RGB 80x80x3 normalised to [0,1] + visible effector(x,y) + holding + action one-hot(8); no hand-crafted colour/shape/position features",
            "human_semantic_features": False,
            "human_semantic_features_note": "模型只接收原始 RGB 与可见本体感受/动作；没有人工颜色/形状特征进入模型或损失（docs/PHASE0C-REPORT.md §2）。",
            "uses_gpu": True,
            "uses_gpu_note": "historical formal training ran on CUDA; the same checkpoint also has a CPU inference path. R1 resource_benchmark measures both device paths.",
            "device_support": "cpu and cuda (mdl.phase0c.train.resolve_device)",
            "entry_modules": [
                "mdl/phase0c/model.py",
                "mdl/phase0c/train.py",
                "mdl/phase0c/evaluate.py",
                "mdl/phase0c/probes.py",
            ],
            "checkpoint_or_config": {
                "checkpoint": "runs/phase0c/seed-20261220/models/action/model.pt",
                "train_summary": "runs/phase0c/seed-20261220/models/action/train_summary.json",
                "config_source": "train_summary.json (train_config + model_config); live snapshot added by describe_baseline()",
            },
            "seed_policy": "world/data seed 20261220; training seed 0 (train_config.seed); single training run per model (action and no_action share architecture/data/budget); evaluation probe seeds are frozen by the Phase 0C protocol.",
            "model_version": "phase0c-cnn-v0.1-seed20261220-action",
            "status": "has_results_not_fully_validated",
            "status_levels": ["implemented", "actually_run", "has_results_not_fully_validated"],
            "status_zh": "已实现 / 已实际运行 / 已有正式实验结果但尚未充分验证（预注册 P2、P3 未通过）",
            "implementation_status": "implemented_in_existing_phase0c",
            "result_status": "正式结果已产生：预注册 P1 通过；P2、P3 未通过 → 第一轮 Phase 0C 未全部门槛通过（docs/PHASE0C-REPORT.md）。",
            "preregistered_results": {
                "P1": "pass",
                "P2": "fail",
                "P3": "fail",
                "overall": "fail (P1 only)",
                "source": "runs/phase0c/seed-20261220/reports/phase0c_analysis.json + docs/PHASE0C-REPORT.md §8",
            },
            "evidence": [
                {"path": "mdl/phase0c/model.py", "role": "PixelWorldModel / ModelConfig / load_checkpoint"},
                {"path": "mdl/phase0c/train.py", "role": "training loop and checkpoint saving"},
                {"path": "mdl/phase0c/evaluate.py", "role": "official single-step / rollout / counterfactual / probe evaluation"},
                {"path": "mdl/phase0c/probes.py", "role": "representation probes"},
                {"path": "runs/phase0c/seed-20261220/models/action/model.pt", "role": "action checkpoint used by the R1 resource benchmark"},
                {"path": "runs/phase0c/seed-20261220/models/action/train_summary.json", "role": "historical GPU training metadata + model/train config"},
                {"path": "runs/phase0c/seed-20261220/models/action/history.json", "role": "16-epoch training history"},
                {"path": "runs/phase0c/seed-20261220/reports/phase0c_report.json", "role": "official evaluation report"},
                {"path": "runs/phase0c/seed-20261220/reports/phase0c_analysis.json", "role": "preregistered P1/P2/P3 verdicts"},
                {"path": "docs/PHASE0C-TASKBOOK.md", "role": "preregistered criteria (frozen before training)"},
                {"path": "docs/PHASE0C-REPORT.md", "role": "Phase 0C report and failures"},
                {"path": "runs/phase0d/phase0c_cpu_bench.json", "role": "previous round CPU-only microbenchmark (comparison only)"},
            ],
            "documented_results": {
                "params": 906790,
                "checkpoint_file_bytes": 3638784,
                "state_dict_bytes": 3627160,
                "training": {
                    "device": "cuda",
                    "gpu_name": "NVIDIA GeForce RTX 5060",
                    "torch": "2.9.1+cu130",
                    "epochs": 16,
                    "batch_size": 64,
                    "lr": 0.001,
                    "best_epoch": 16,
                    "elapsed_sec": 156.44,
                    "train_transitions": 10473,
                    "val_transitions": 2118,
                    "examples_presented": 167568,
                    "optimizer_steps": 2624,
                    "seed": 0,
                },
                "preregistered": {
                    "P1_action_mse_changed": 0.0702,
                    "P1_copy_mse_changed": 0.170309,
                    "P1_ratio_action_over_copy": 0.4121919569723268,
                    "P2_ratio_action_over_no_action": 0.9705571184688259,
                    "P2_mean_counterfactual_cosine": 0.09278,
                    "P3_color_acc": 1.0,
                    "P3_shape_acc": 0.2848,
                    "P3_both_acc": 0.2848,
                    "P3_unseen_combo_both_acc": 0.0564,
                    "P3_identity_top1_same_object_acc": 0.9986,
                },
                "no_action_control_elapsed_sec": 160.39,
                "source_note": "training numbers from train_summary.json / train log; P1-P3 numbers from phase0c_analysis.json and docs/PHASE0C-REPORT.md. P2/P3 FAIL - do not rewrite or soften these verdicts.",
            },
            "input_adapter": "mdl.r1.registry.adapt_experience",
            "evaluation_entry_ref": "mdl.r1.registry.get_evaluation_entry",
        },
        # ------------------------------------------------------------------
        "r1_experience_learner": {
            "id": "r1_experience_learner",
            "letter": "C",
            "name": "R1 经验驱动学习器（新模块；由 R1 主任务实现/接入）",
            "name_en": "R1 experience-driven learner (new; integrated by the R1 main task)",
            "family": "experience-driven learnable perception + adaptive concept/memory/surprise modules (R1); implementation owned by the R1 main task",
            "input_modality": "raw RGB frames + visible sensors/actions from R1 interactive experience streams (UnifiedExperience; mdl/r1/env.py exposes 10 integer action ids 0..9 and 3-vector sensors [fx/79, fy/79, holding]); no colour/shape names in learner updates (mdl/r1/perception.py, mdl/r1/concepts.py); exact protocol in the R2 report",
            "human_semantic_features": False,
            "human_semantic_features_note": "据 mdl/r1/perception.py 模块文档：编码器从不接收颜色/形状名称或对象坐标，使用时序一致性目标；如主任务后续改变设计，以 R2 报告为准。",
            "uses_gpu": None,
            "uses_gpu_note": "registry 不固定 C 的运行设备：mdl/r1/perception.py 提供 choose_device('auto')（有 CUDA 时可用 GPU，torch 可选）；实际设备与 CPU-only 认知模块运行情况以 R1 主任务/R2 报告为准。",
            "device_support": "mdl/r1/perception.py: torch optional (CPU-capable helpers); learnable encoder can select cpu or cuda via choose_device('auto'). Actual R1 device use: see R2 report.",
            "entry_modules": [
                "mdl/r1/perception.py",
                "mdl/r1/concepts.py",
                "mdl/r1/memory.py",
                "mdl/r1/surprise.py",
                "mdl/r1/experience.py",
                "mdl/r1/env.py",
                "mdl/r1/probes.py",
            ],
            "checkpoint_or_config": {
                "checkpoint": None,
                "config": None,
                "checkpoint_note": "not recorded in this registry; configured/saved by the R1 main task (see R2 report)",
            },
            "seed_policy": "set by the R1 main task; record actual seeds via ExperimentRecord (configured seeds are not predicted here).",
            "model_version": "r1-pending-R2-report",
            "status": "integrated_by_r1_main",
            "status_levels": [],
            "status_zh": "由 R1 主任务接入；registry 只登记条目，不评定 C 的完成等级",
            "implementation_status": "integrated_by_r1_main",
            "result_status": "见 R2 报告（不在本 registry 中预填或臆造任何指标）",
            "evidence": [
                {"path": "mdl/r1/perception.py", "role": "R1 learnable perception / encoder / probes entry points (main-task module)"},
                {"path": "mdl/r1/concepts.py", "role": "R4 label-free adaptive concept prototypes on learned embeddings (main-task module)"},
                {"path": "mdl/r1/memory.py", "role": "R6 experience/provenance memory with recoverable raw evidence (main-task module)"},
                {"path": "mdl/r1/surprise.py", "role": "R5 mechanism-level surprise monitor (main-task module)"},
                {"path": "mdl/r1/experience.py", "role": "R3 continuous interactive experience streams (main-task module)"},
                {"path": "mdl/r1/env.py", "role": "R3 interactive environment wrapper: original 8 world actions + push/rotate (main-task module)"},
                {"path": "mdl/r1/probes.py", "role": "R1 probe pools (main-task module)"},
                {"path": "mdl/r1/__init__.py", "role": "package marker / R1_FORMAT"},
                {"path": "mdl/r1/registry.py", "role": "this registry and unified experience interface"},
                {"path": "docs/phase0d_r1/BASELINE-REGISTRY.md", "role": "R1 baseline registry report"},
            ],
            "documented_results": None,
            "metrics_note": "no C metrics in this registry; see the R2 report produced by the R1 main task",
            "input_adapter": None,
            "input_adapter_note": "C's adapter is owned by the R1 main task; UnifiedExperience is the registry-level input contract. adapt_experience('r1_experience_learner', ...) raises NotImplementedError.",
            "evaluation_entry_ref": "mdl.r1.registry.get_evaluation_entry",
        },
    }
    return baselines


BASELINES: dict[str, dict[str, Any]] = _build_baselines()

BASELINE_ALIASES: dict[str, str] = {
    "a": "handcrafted_opal",
    "b": "phase0c_cnn",
    "c": "r1_experience_learner",
    "handcrafted": "handcrafted_opal",
    "handcrafted_features": "handcrafted_opal",
    "opal": "handcrafted_opal",
    "cnn": "phase0c_cnn",
    "phase0c": "phase0c_cnn",
    "r1": "r1_experience_learner",
    "r1_learner": "r1_experience_learner",
}


def _canonical_baseline_id(baseline_id: str) -> str:
    if not isinstance(baseline_id, str) or not baseline_id.strip():
        raise KeyError(f"baseline_id must be a non-empty string, got {baseline_id!r}")
    key = baseline_id.strip()
    if key in BASELINES:
        return key
    low = key.lower()
    if low in BASELINES:
        return low
    if low in BASELINE_ALIASES:
        return BASELINE_ALIASES[low]
    raise KeyError(f"unknown baseline {baseline_id!r}; known ids: {list(BASELINES)} (aliases: A/B/C or {sorted(BASELINE_ALIASES)})")


def get_baseline(baseline_id: str) -> dict[str, Any]:
    """Return the declarative registry entry for a baseline (static copy)."""
    return copy.deepcopy(BASELINES[_canonical_baseline_id(baseline_id)])


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_info(rel_path: str) -> dict[str, Any]:
    p = MDL_ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False, "kind": "missing"}
    if p.is_dir():
        return {"path": rel_path, "exists": True, "kind": "dir"}
    return {
        "path": rel_path,
        "exists": True,
        "kind": "file",
        "bytes": int(p.stat().st_size),
        "sha256": _sha256_file(p),
    }


def _live_phase0c_info() -> dict[str, Any]:
    out: dict[str, Any] = {}
    ckpt_rel = "runs/phase0c/seed-20261220/models/action/model.pt"
    summary_rel = "runs/phase0c/seed-20261220/models/action/train_summary.json"
    ckpt = MDL_ROOT / ckpt_rel
    if ckpt.exists():
        out["checkpoint"] = {
            "path": ckpt_rel,
            "exists": True,
            "bytes": int(ckpt.stat().st_size),
            "sha256": _sha256_file(ckpt),
        }
    else:
        out["checkpoint"] = {"path": ckpt_rel, "exists": False}
    try:
        ts = json.loads((MDL_ROOT / summary_rel).read_text(encoding="utf-8"))
        out["train_config"] = ts.get("train_config")
        out["model_config"] = ts.get("model_config")
        out["summary"] = {
            "params": ts.get("params"),
            "device": ts.get("device"),
            "torch": ts.get("torch"),
            "elapsed_sec": ts.get("elapsed_sec"),
            "best_epoch": ts.get("best_epoch"),
            "history_epochs": len(ts.get("history") or []),
        }
        out["source"] = summary_rel
    except Exception as exc:  # metadata should never break a description
        out["summary_error"] = f"{type(exc).__name__}: {exc}"
    return out


def describe_baseline(baseline_id: str, *, include_live: bool = True) -> dict[str, Any]:
    """Return a JSON-ready description with live artifact hashes and metadata.

    Live fields are read from disk on every call: SHA-256/bytes of evidence
    files, the Phase 0C checkpoint and its train summary.  Missing artifacts are
    reported as ``exists: False`` rather than failing.
    """
    bid = _canonical_baseline_id(baseline_id)
    entry = copy.deepcopy(BASELINES[bid])
    entry["registry_format"] = R1_REGISTRY_FORMAT
    entry["evaluation_plan"] = get_evaluation_entry(bid)
    if not include_live:
        return entry
    rel_paths: list[str] = []
    for ev in entry["evidence"]:
        if ev["path"] not in rel_paths:
            rel_paths.append(ev["path"])
    ckpt_cfg = entry.get("checkpoint_or_config") or {}
    for key in ("checkpoint", "train_summary"):
        rel = ckpt_cfg.get(key)
        if isinstance(rel, str) and rel not in rel_paths:
            rel_paths.append(rel)
    entry["live_evidence"] = [_artifact_info(rel) for rel in rel_paths]
    if bid == "phase0c_cnn":
        entry["live"] = _live_phase0c_info()
    elif bid == "r1_experience_learner":
        r1_dir = MDL_ROOT / "mdl" / "r1"
        present = sorted(p.name for p in r1_dir.glob("*.py")) if r1_dir.exists() else []
        entry["live"] = {
            "r1_python_files": present,
            "missing_entry_modules": [m for m in entry["entry_modules"] if not (MDL_ROOT / m).exists()],
        }
    else:
        entry["live"] = {}
    return entry


def registry_summary() -> dict[str, Any]:
    """Compact JSON-ready overview printed by ``python -m mdl.r1.registry``."""
    items = []
    for bid, b in BASELINES.items():
        items.append(
            {
                "id": bid,
                "letter": b["letter"],
                "name": b["name"],
                "family": b["family"],
                "human_semantic_features": b["human_semantic_features"],
                "uses_gpu": b["uses_gpu"],
                "device_support": b["device_support"],
                "model_version": b["model_version"],
                "status": b["status"],
                "status_zh": b["status_zh"],
                "implementation_status": b["implementation_status"],
                "result_status": b["result_status"],
                "entry_modules": list(b["entry_modules"]),
            }
        )
    return {
        "format": R1_REGISTRY_FORMAT,
        "experience_fields": list(EXPERIENCE_FIELDS),
        "status_taxonomy": dict(STATUS_LEVELS),
        "baselines": items,
        "implemented_here": [
            "UnifiedExperience schema/validation + from_visible_transition oracle whitelist",
            "BASELINES A/B/C, get_baseline, describe_baseline (live artifact sha256/metadata)",
            "ExperimentRecord + config_hash + record_experiment + save/load_registry_json",
            "EvaluationRequest + get_evaluation_entry + resolve_evaluation_plan + evaluate_record (plan only)",
            "adapt_experience for A and B (numpy)",
        ],
        "descriptive_or_not_implemented_here": [
            "evaluate_record does not execute any model/evaluation; it returns the resolved plan with executed=False",
            "C adapter, C end-to-end runner and C results: owned by the R1 main task / R2 report",
            "no database; registry persistence is a JSON file",
        ],
    }


# ---------------------------------------------------------------------------
# 3. Experiment records and JSON persistence
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_RECORD_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "baseline_id",
    "model_version",
    "config",
    "config_hash",
    "seed",
    "result_paths",
    "command",
    "notes",
    "status",
    "created_at",
)


@dataclass(frozen=True)
class ExperimentRecord:
    """One experiment: baseline, model version, config (+hash), seed, result paths.

    ``config`` is stored as a JSON-normalised snapshot; ``config_hash`` is
    ``SHA-256(canonical JSON of config)`` and is recomputed/verified on
    construction and on ``from_dict``.
    """

    experiment_id: str
    baseline_id: str
    model_version: str
    config: dict[str, Any]
    seed: int
    result_paths: tuple[str, ...] = ()
    command: str | None = None
    notes: str = ""
    status: str | None = None
    created_at: str = ""
    config_hash: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise RegistryError("experiment_id must be a non-empty string")
        bid = _canonical_baseline_id(self.baseline_id)  # raises KeyError for unknown baseline
        object.__setattr__(self, "baseline_id", bid)
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise RegistryError("model_version must be a non-empty string")
        if not isinstance(self.config, Mapping):
            raise RegistryError(f"config must be a mapping, got {type(self.config).__name__}")
        cfg = _to_jsonable(dict(self.config))
        object.__setattr__(self, "config", cfg)
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(self.seed, (int, np.integer)):
            raise RegistryError(f"seed must be an int, got {self.seed!r}")
        object.__setattr__(self, "seed", int(self.seed))
        paths = self.result_paths
        if paths is None:
            paths = []
        if isinstance(paths, (str, Path)):
            paths = [str(paths)]
        object.__setattr__(self, "result_paths", tuple(str(p) for p in paths))
        if self.command is not None and not isinstance(self.command, str):
            raise RegistryError("command must be a string or None")
        if not isinstance(self.notes, str):
            raise RegistryError("notes must be a string")
        if self.status is not None and not isinstance(self.status, str):
            raise RegistryError("status must be a string or None")
        if not self.created_at:
            object.__setattr__(self, "created_at", _utc_now())
        elif not isinstance(self.created_at, str):
            raise RegistryError("created_at must be an ISO-like string")
        digest = config_hash(cfg)
        if self.config_hash and self.config_hash != digest:
            raise RegistryError(
                f"config_hash mismatch for experiment {self.experiment_id!r}: stored {self.config_hash!r} != computed {digest!r}"
            )
        object.__setattr__(self, "config_hash", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "baseline_id": self.baseline_id,
            "model_version": self.model_version,
            "config": copy.deepcopy(self.config),
            "config_hash": self.config_hash,
            "seed": self.seed,
            "result_paths": list(self.result_paths),
            "command": self.command,
            "notes": self.notes,
            "status": self.status,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentRecord":
        if not isinstance(data, Mapping):
            raise RegistryError(f"ExperimentRecord.from_dict expects a mapping, got {type(data).__name__}")
        keys = set(data.keys())
        unknown = sorted(str(k) for k in keys - set(_RECORD_FIELDS))
        if unknown:
            raise RegistryError(f"ExperimentRecord has unknown field(s): {unknown}")
        required = ("experiment_id", "baseline_id", "model_version", "config", "seed")
        missing = [k for k in required if k not in data]
        if missing:
            raise RegistryError(f"ExperimentRecord is missing required field(s): {missing}")
        return cls(
            experiment_id=data["experiment_id"],
            baseline_id=data["baseline_id"],
            model_version=data["model_version"],
            config=data["config"],
            seed=data["seed"],
            result_paths=data.get("result_paths", ()),
            command=data.get("command"),
            notes=data.get("notes", ""),
            status=data.get("status"),
            created_at=data.get("created_at", ""),
            config_hash=data.get("config_hash", ""),
        )


def record_experiment(
    baseline_id: str,
    *,
    config: Mapping[str, Any],
    seed: int,
    experiment_id: str | None = None,
    model_version: str | None = None,
    result_paths: str | Iterable[str] | None = (),
    command: str | None = None,
    notes: str = "",
    status: str | None = None,
    created_at: str = "",
) -> ExperimentRecord:
    """Create an ExperimentRecord, filling default id/model_version from the baseline."""
    bid = _canonical_baseline_id(baseline_id)
    if model_version is None:
        model_version = BASELINES[bid]["model_version"]
    if experiment_id is None:
        experiment_id = f"{bid}-seed{int(seed)}-{config_hash(dict(config))[:10]}"
    return ExperimentRecord(
        experiment_id=experiment_id,
        baseline_id=bid,
        model_version=model_version,
        config=config,
        seed=seed,
        result_paths=result_paths if result_paths is not None else (),
        command=command,
        notes=notes,
        status=status,
        created_at=created_at,
    )


@dataclass
class ExperimentRegistry:
    """A small in-memory list of ExperimentRecords with JSON save/load."""

    experiments: list[ExperimentRecord] = field(default_factory=list)

    def add(self, record: ExperimentRecord | Mapping[str, Any]) -> ExperimentRecord:
        if isinstance(record, Mapping):
            record = ExperimentRecord.from_dict(record)
        if not isinstance(record, ExperimentRecord):
            raise TypeError(f"expected ExperimentRecord or mapping, got {type(record).__name__}")
        if any(e.experiment_id == record.experiment_id for e in self.experiments):
            raise RegistryError(f"duplicate experiment_id: {record.experiment_id!r}")
        self.experiments.append(record)
        return record

    def record(self, baseline_id: str, **kwargs: Any) -> ExperimentRecord:
        return self.add(record_experiment(baseline_id, **kwargs))

    def get(self, experiment_id: str) -> ExperimentRecord:
        for e in self.experiments:
            if e.experiment_id == experiment_id:
                return e
        raise KeyError(f"unknown experiment_id: {experiment_id!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": R1_REGISTRY_FORMAT,
            "baselines": [
                {
                    "id": b["id"],
                    "letter": b["letter"],
                    "name": b["name"],
                    "model_version": b["model_version"],
                    "status": b["status"],
                    "result_status": b["result_status"],
                }
                for b in BASELINES.values()
            ],
            "experiments": [e.to_dict() for e in self.experiments],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentRegistry":
        if not isinstance(payload, Mapping):
            raise RegistryError(f"registry payload must be a mapping, got {type(payload).__name__}")
        fmt = payload.get("format")
        if fmt is not None and fmt != R1_REGISTRY_FORMAT:
            raise RegistryError(f"unsupported registry format: {fmt!r}")
        items = payload.get("experiments", [])
        if not isinstance(items, list):
            raise RegistryError("registry 'experiments' must be a list")
        reg = cls()
        for item in items:
            reg.add(ExperimentRecord.from_dict(item))
        return reg

    def save(self, path: str | Path) -> Path:
        return save_registry_json(path, self)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentRegistry":
        return load_registry_json(path)


def save_registry_json(
    path: str | Path,
    experiments: ExperimentRegistry | ExperimentRecord | Mapping[str, Any] | Iterable[ExperimentRecord | Mapping[str, Any]] | None = None,
) -> Path:
    """Write the experiment registry to a UTF-8 JSON file; returns the path.

    ``experiments`` may be an ExperimentRegistry, one record/mapping, an
    iterable of records/mappings, or None (writes an empty experiment list plus
    baseline summaries).  The parent directory is created when missing.
    """
    path = Path(path)
    if isinstance(experiments, ExperimentRegistry):
        payload = experiments.to_dict()
    elif experiments is None:
        payload = {"format": R1_REGISTRY_FORMAT, "baselines": registry_summary()["baselines"], "experiments": []}
    elif isinstance(experiments, (ExperimentRecord, Mapping)):
        reg = ExperimentRegistry()
        reg.add(experiments)
        payload = reg.to_dict()
    else:
        reg = ExperimentRegistry()
        for item in experiments:
            reg.add(item)
        payload = reg.to_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def load_registry_json(path: str | Path) -> ExperimentRegistry:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExperimentRegistry.from_dict(payload)


# ---------------------------------------------------------------------------
# 4. Evaluation-entry plan (descriptive references; nothing is executed here)
# ---------------------------------------------------------------------------

_EVALUATION_SPECS: dict[str, dict[str, Any]] = {
    "handcrafted_opal": {
        "baseline_id": "handcrafted_opal",
        "status": "descriptive_reference_to_existing_entry_points",
        "protocol": "Phase 0D-2/0D-3 staged single-object stream; prototype->name mapping is fitted on a calibration pool and frozen for the held-out test pool (mdl.phase0d.eval.evaluate_pool). Labels are oracle-side only.",
        "pools": ["cal_stage1", "test_stage1", "cal_stage2", "test_stage2", "test_variation"],
        "pool_seeds": {"cal_stage1": 9101, "test_stage1": 9102, "cal_stage2": 9103, "test_stage2": 9104, "test_variation": 9105},
        "metrics": [
            "color_acc",
            "shape_acc",
            "both_acc",
            "ari_color",
            "ari_shape",
            "nmi_color",
            "nmi_shape",
            "stage1_seen_both_acc",
            "unseen_combo_both_acc",
            "new_values_both_acc",
            "stage2_old_seen_both_acc",
        ],
        "entry_points": [
            {"module": "mdl.phase0d.eval", "function": "build_eval_pools", "path": "mdl/phase0d/eval.py", "role": "build fixed calibration/test feature pools"},
            {"module": "mdl.phase0d.eval", "function": "evaluate_stage1", "path": "mdl/phase0d/eval.py", "role": "stage1 accuracy/ARI/NMI with frozen label mapping"},
            {"module": "mdl.phase0d.eval", "function": "evaluate_stage2", "path": "mdl/phase0d/eval.py", "role": "stage2 / new-values evaluation"},
            {"module": "mdl.phase0d.eval", "function": "evaluate_variation", "path": "mdl/phase0d/eval.py", "role": "slight-variation evaluation"},
            {"module": "mdl.phase0d.experiments", "function": "run_incremental", "path": "mdl/phase0d/experiments.py", "role": "formal 0D-2 incremental runner"},
            {"module": "mdl.phase0d.experiments", "function": "run_local_vs_full", "path": "mdl/phase0d/experiments.py", "role": "formal 0D-3 local vs full-refit runner"},
        ],
        "runner_cli": ["python -m mdl.phase0d run-all --out-root runs\\phase0d --seeds 101 202 303"],
        "notes": "Pool/metric names such as unseen_combo_both_acc and new_values_both_acc correspond to nested 'subsets' entries returned by evaluate_pool. The hand-written 0A/0B static clustering baseline lives in mdl/perception.py + mdl/learner/ and is documented in docs/PHASE0-REPORT.md; it is a background control, not the R1 0D evaluator.",
    },
    "phase0c_cnn": {
        "baseline_id": "phase0c_cnn",
        "status": "descriptive_reference_to_existing_entry_points",
        "protocol": "Phase 0C frozen evaluation: base/interventions/G2 transition metrics, open-loop rollouts, G3 counterfactual metrics, ridge probes on frozen encoder features (h and z), preregistered P1/P2/P3 analysis. Official report is in runs/phase0c/seed-20261220/reports/.",
        "pools": [
            "base_val",
            "base_test",
            "interventions_val",
            "interventions_test",
            "g2_bg",
            "g2_noise",
            "g2_size",
            "g2_rotation",
            "g2_occlusion",
            "g2_novel_shape",
            "g2_novel_color",
            "probe_suites(base_test + G2)",
        ],
        "metrics": [
            "mse_all",
            "mse_changed_region",
            "change_iou",
            "effector_mae_px",
            "holding_acc",
            "rollout_weighted_mse",
            "counterfactual_cosine",
            "color_acc",
            "shape_acc",
            "both_acc",
            "unseen_combo_both_acc",
            "identity_top1_same_object_acc",
            "leave_one_color_out_shape_acc",
            "leave_one_shape_out_color_acc",
        ],
        "entry_points": [
            {"module": "mdl.phase0c.evaluate", "function": "evaluate_model", "path": "mdl/phase0c/evaluate.py", "role": "official full evaluation for one model"},
            {"module": "mdl.phase0c.evaluate", "function": "transition_metrics", "path": "mdl/phase0c/evaluate.py", "role": "single-step prediction metrics"},
            {"module": "mdl.phase0c.evaluate", "function": "rollout_dataset", "path": "mdl/phase0c/evaluate.py", "role": "open-loop multi-step rollouts"},
            {"module": "mdl.phase0c.evaluate", "function": "counterfactual_metrics", "path": "mdl/phase0c/evaluate.py", "role": "G3 counterfactual direction cosine"},
            {"module": "mdl.phase0c.evaluate", "function": "probe_suite", "path": "mdl/phase0c/evaluate.py", "role": "attribute/identity probes"},
            {"module": "mdl.phase0c.cli", "function": "cmd_eval", "path": "mdl/phase0c/cli.py", "role": "CLI evaluation entry"},
            {"module": "tools.analyze_phase0c", "function": "main", "path": "tools/analyze_phase0c.py", "role": "preregistered P1/P2/P3 analysis"},
        ],
        "runner_cli": [
            "python -m mdl.phase0c eval --run runs\\phase0c\\seed-20261220 --device cuda",
            "python tools\\analyze_phase0c.py",
        ],
        "notes": "Metric names are registry-level labels; actual JSON keys include mse_changed_region, change_iou, effector_mae_px, holding_acc, probe entries color_acc/shape_acc/both_acc/unseen_combo.both_acc, and identity top1_same_object_acc. This registry does not re-run the Phase 0C evaluation or alter its P1-pass/P2-fail/P3-fail verdicts.",
    },
    "r1_experience_learner": {
        "baseline_id": "r1_experience_learner",
        "status": "partial_entry_points_owned_by_r1_main_task",
        "protocol": "R1 experiment protocol / R2 report (owned by the R1 main task). Probe pools and linear-readout helpers exist in mdl/r1/probes.py and mdl/r1/perception.py; no C result is stored in this registry.",
        "pools": [
            "probe_fit",
            "base",
            "position",
            "size",
            "rotation",
            "background",
            "noise",
            "occlusion",
            "novel_color",
            "novel_shape",
        ],
        "pool_seeds": {
            "probe_fit": 9301,
            "base": 9302,
            "position": 9303,
            "size": 9304,
            "rotation": 9305,
            "background": 9306,
            "noise": 9307,
            "occlusion": 9308,
            "novel_color": 9309,
            "novel_shape": 9310,
        },
        "metrics": [
            "color_acc",
            "shape_acc",
            "both_acc",
            "combo_centroid_acc",
            "ood_auroc_known_vs_novel",
            "embedding_effective_rank",
        ],
        "entry_points": [
            {"module": "mdl.r1.probes", "function": "build_probe_pools", "path": "mdl/r1/probes.py", "role": "fixed R1/R2 probe suites"},
            {"module": "mdl.r1.perception", "function": "representation_report", "path": "mdl/r1/perception.py", "role": "linear colour/shape readouts + combo-centroid + OOD diagnostics"},
            {"module": "mdl.r1.perception", "function": "ridge_probe_fit", "path": "mdl/r1/perception.py", "role": "linear readout fitting"},
            {"module": "mdl.r1.perception", "function": "ridge_probe_predict", "path": "mdl/r1/perception.py", "role": "linear readout prediction"},
            {"module": "mdl.r1.perception", "function": "encode_frames", "path": "mdl/r1/perception.py", "role": "encode raw frames into embeddings"},
        ],
        "runner_cli": [],
        "notes": "C is integrated/run by the R1 main task. This registry only references probe/encoder entry points that exist in mdl/r1; the end-to-end C runner and R2 results belong to the main task/R2 report. evaluate_record returns a plan, never C metrics.",
    },
}


def get_evaluation_entry(baseline_id: str) -> dict[str, Any]:
    """Return the descriptive evaluation plan for a baseline (no execution)."""
    bid = _canonical_baseline_id(baseline_id)
    entry = copy.deepcopy(_EVALUATION_SPECS[bid])
    entry["executed_by_registry"] = False
    entry["implemented_here"] = [
        "EvaluationRequest validation and pool/metric subset resolution (mdl.r1.registry.resolve_evaluation_plan)",
        "references to existing evaluation entry points (this dict)",
    ]
    entry["availability"] = {
        ep["path"]: (MDL_ROOT / ep["path"]).exists() for ep in entry["entry_points"]
    }
    entry["registry_note"] = (
        "Descriptive references only: registry does not import these entry points, load models, "
        "run data generation/evaluation, or store baseline metrics. Run the referenced scripts/CLIs directly."
    )
    return entry


@dataclass(frozen=True)
class EvaluationRequest:
    """A request to resolve pools/metrics for a baseline; it is not an execution job."""

    baseline_id: str
    pools: tuple[str, ...] | None = None
    metrics: tuple[str, ...] | None = None
    split: str = "test"
    seed: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "baseline_id", _canonical_baseline_id(self.baseline_id))
        for name in ("pools", "metrics"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, str):
                value = (value,)
            object.__setattr__(self, name, tuple(value))
        if not isinstance(self.split, str) or not self.split:
            raise RegistryError("split must be a non-empty string")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer))):
            raise RegistryError("seed must be an int or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "pools": None if self.pools is None else list(self.pools),
            "metrics": None if self.metrics is None else list(self.metrics),
            "split": self.split,
            "seed": None if self.seed is None else int(self.seed),
            "note": self.note,
        }


def resolve_evaluation_plan(request: EvaluationRequest | str) -> dict[str, Any]:
    """Resolve the evaluation pools/metrics/entry points for a request; never executes."""
    if isinstance(request, str):
        request = EvaluationRequest(request)
    if not isinstance(request, EvaluationRequest):
        raise TypeError(f"expected EvaluationRequest or baseline id string, got {type(request).__name__}")
    entry = get_evaluation_entry(request.baseline_id)
    pools = list(entry["pools"]) if request.pools is None else list(request.pools)
    metrics = list(entry["metrics"]) if request.metrics is None else list(request.metrics)
    unknown_pools = [p for p in pools if p not in entry["pools"]]
    if unknown_pools:
        raise RegistryError(
            f"unknown pool(s) {unknown_pools} for baseline {request.baseline_id!r}; available: {entry['pools']}"
        )
    unknown_metrics = [m for m in metrics if m not in entry["metrics"]]
    if unknown_metrics:
        raise RegistryError(
            f"unknown metric(s) {unknown_metrics} for baseline {request.baseline_id!r}; available: {entry['metrics']}"
        )
    return {
        "baseline_id": request.baseline_id,
        "request": request.to_dict(),
        "status": "resolved_not_executed",
        "executed": False,
        "evaluation_pools": pools,
        "metrics": metrics,
        "split": request.split,
        "seed": request.seed,
        "entry_points": entry["entry_points"],
        "availability": entry["availability"],
        "runner_cli": entry["runner_cli"],
        "protocol": entry["protocol"],
        "notes": entry["notes"],
        "registry_note": entry["registry_note"],
    }


def evaluate_record(
    request: EvaluationRequest | str,
    record: ExperimentRecord | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve an EvaluationRequest, optionally checking it against an ExperimentRecord.

    This is the registry-level *entry point*: it returns the evaluation plan and
    ``executed: False``.  It does not load a model, run inference, or compute
    metrics.  Actual evaluation is done by the referenced scripts/CLIs.
    """
    plan = resolve_evaluation_plan(request)
    if record is not None:
        rec = record if isinstance(record, ExperimentRecord) else ExperimentRecord.from_dict(record)
        if rec.baseline_id != plan["baseline_id"]:
            raise RegistryError(
                f"record baseline {rec.baseline_id!r} does not match evaluation baseline {plan['baseline_id']!r}"
            )
        plan["experiment"] = {
            "experiment_id": rec.experiment_id,
            "model_version": rec.model_version,
            "config_hash": rec.config_hash,
            "seed": rec.seed,
            "result_paths": list(rec.result_paths),
        }
        plan["record_checked"] = True
    else:
        plan["experiment"] = None
        plan["record_checked"] = False
    return plan


# ---------------------------------------------------------------------------
# 5. Unified-experience -> baseline-native input adapters (A and B only)
# ---------------------------------------------------------------------------

def adapt_experience(baseline_id: str, experience: UnifiedExperience) -> dict[str, Any]:
    """Map a validated UnifiedExperience to a baseline's native numpy input.

    Implemented (real code, numpy only): A handcrafted_opal (frame -> engineered
    ObjectFeatures), B phase0c_cnn (frame/next frame -> CHW [0,1] tensors,
    3-vector sensors, 8-dim action vector; B's native action space is 0..7, so
    R1 extended integer actions 8/9 are rejected by the B adapter).  Not
    implemented here: C r1_experience_learner (owned by the R1 main task).
    Frame references are not loaded: observations must be uint8 ndarrays.
    """
    bid = _canonical_baseline_id(baseline_id)
    if not isinstance(experience, UnifiedExperience):
        raise TypeError(f"expected UnifiedExperience, got {type(experience).__name__}")
    experience.validate()
    if bid == "handcrafted_opal":
        from ..phase0d.features import single_object_features

        frame = _frame_array(experience.observation, "observation")
        features = single_object_features(frame)
        if features is None:
            raise ValueError("handcrafted adapter: no single object perceived in observation")
        return {"features": features, "frame": frame}
    if bid == "phase0c_cnn":
        frame = _frame_array(experience.observation, "observation")
        next_frame = _frame_array(experience.next_observation, "next_observation")
        previous = None
        if experience.previous_observation is not None:
            previous = _frame_array(experience.previous_observation, "previous_observation")
        vecs = experience.canonical_vectors()

        def chw(rgb: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0

        return {
            "frame": chw(frame),
            "next_frame": chw(next_frame),
            "previous_frame": None if previous is None else chw(previous),
            "sensors": vecs["sensor_state"],
            "next_sensors": vecs["next_sensor_state"],
            "action": vecs["action"],
        }
    raise NotImplementedError(
        "adapt_experience for r1_experience_learner is owned by the R1 main task; "
        "the registry only registers the baseline and its UnifiedExperience input contract"
    )


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mdl.r1.registry",
        description="Print the Phase 0D-R1 baseline registry / unified experience schema.",
    )
    parser.add_argument("--id", default=None, help="baseline id or letter (A/B/C); print describe_baseline for it")
    parser.add_argument("--full", action="store_true", help="with no --id, describe every baseline (includes live hashes)")
    parser.add_argument("--no-live", action="store_true", help="skip live artifact hashing/metadata")
    args = parser.parse_args(argv)
    if args.id is not None:
        payload: Any = describe_baseline(args.id, include_live=not args.no_live)
    elif args.full:
        payload = [describe_baseline(bid, include_live=not args.no_live) for bid in BASELINES]
    else:
        payload = registry_summary()
    print(json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "ACTION_DIM",
    "BASELINES",
    "BASELINE_ALIASES",
    "EXPERIENCE_FIELDS",
    "EXPERIENCE_SCHEMA",
    "ExperimentRecord",
    "ExperimentRegistry",
    "EvaluationRequest",
    "ExperienceValidationError",
    "FRAME_SHAPE",
    "MDL_ROOT",
    "ORACLE_FIELDS",
    "OracleLeakError",
    "R1_REGISTRY_FORMAT",
    "RegistryError",
    "STATUS_LEVELS",
    "UnifiedExperience",
    "adapt_experience",
    "as_action_vector",
    "as_sensor_vector",
    "assert_learner_mapping",
    "config_hash",
    "describe_baseline",
    "evaluate_record",
    "get_baseline",
    "get_evaluation_entry",
    "load_registry_json",
    "main",
    "record_experiment",
    "registry_summary",
    "resolve_evaluation_plan",
    "save_registry_json",
]


if __name__ == "__main__":
    raise SystemExit(main())
