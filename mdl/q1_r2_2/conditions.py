"""Build condition A/B/C input banks without touching Q1 source data."""

from __future__ import annotations

import copy

import numpy as np

from ..q1.experience import learner_view
from .regions import ctf_crop_episode, oracle_crop_frame

CONDITIONS = ("A_full_scene", "B_oracle_crop", "C_ctf1")


def _base_copy(ep: dict) -> dict:
    """Deep-copy learner-visible content only; oracle is intentionally excluded."""
    lv = learner_view(ep)
    out = copy.deepcopy(lv)
    out["frames"] = np.asarray(out["frames"], dtype=np.uint8).copy()
    out["initial_frame"] = out["frames"][0].copy()
    out["sensors"] = np.asarray(out["sensors"], dtype=np.float32).copy()
    return out


def condition_bank(bank: list[dict], condition: str) -> list[dict]:
    """Return learner-only bank with condition-specific frames.

    A and C never read `episode["oracle"]`.  B is the only oracle-assisted
    diagnostic; it reads truth only to crop after the visible frame is copied.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
    out: list[dict] = []
    for ep in bank:
        base = _base_copy(ep)
        if condition == "A_full_scene":
            out.append(base)
        elif condition == "B_oracle_crop":
            truth = ep["oracle"]["truth"]
            if len(base["frames"]) != len(truth):
                raise ValueError("frame/truth length mismatch")
            frames = np.stack([oracle_crop_frame(base["frames"][t], truth[t]) for t in range(len(truth))], axis=0).astype(np.uint8)
            base["frames"] = frames
            base["initial_frame"] = frames[0].copy()
            out.append(base)
        else:  # C_ctf1
            crops, _proposals = ctf_crop_episode(base)
            frames = np.stack(crops, axis=0).astype(np.uint8)
            base["frames"] = frames
            base["initial_frame"] = frames[0].copy()
            out.append(base)
    return out


def input_sha256(bank: list[dict]) -> str:
    import hashlib
    h = hashlib.sha256()
    for ep in bank:
        h.update(np.asarray(ep["frames"], dtype=np.uint8).tobytes())
        h.update(np.asarray(ep["actions"], dtype=np.int64).tobytes())
    return h.hexdigest()
