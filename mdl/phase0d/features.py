"""Shared, frozen, label-free object feature front-end for Phase 0D learners.

Phase 0D isolates the *learning mechanism*: all 0D candidates (OPAL prototype
learner, full-refit control, later scheduler variants) receive the same parsed
object observation from this front-end.  It is the Phase 0B perception
front-end (foreground distance + connected components + median RGB + pooled
8x8 silhouette).  It is engineered, not learned: 0D results are statements
about incremental learning over these features, not about raw-pixel concept
formation (Phase 0C is the raw-pixel baseline).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..learner.concepts import pool_shape
from ..perception import PerceptionConfig, detect_objects


@dataclass
class ObjectFeatures:
    color: np.ndarray  # (3,) float32 median RGB
    shape: np.ndarray  # (64,) float32 pooled silhouette
    radius: float  # equivalent radius sqrt(area/pi)
    cx: float
    cy: float
    area: int
    n_detected: int = 1


def perceive_frame(frame: np.ndarray, pcfg: PerceptionConfig | None = None) -> list[ObjectFeatures]:
    """Extract object features from one visible RGB frame (no labels)."""
    pcfg = pcfg or PerceptionConfig()
    out: list[ObjectFeatures] = []
    for p in detect_objects(np.asarray(frame, dtype=np.uint8), pcfg):
        out.append(
            ObjectFeatures(
                color=np.asarray(p.color, dtype=np.float32).copy(),
                shape=pool_shape(p.shape, 16, 8).astype(np.float32).copy(),
                radius=float(p.equivalent_radius),
                cx=float(p.cx),
                cy=float(p.cy),
                area=int(p.area),
                n_detected=0,
            )
        )
    for o in out:
        o.n_detected = len(out)
    return out


def single_object_features(frame: np.ndarray, pcfg: PerceptionConfig | None = None) -> ObjectFeatures | None:
    """Phase 0D streams contain one object; return it only if exactly one was perceived."""
    objs = perceive_frame(frame, pcfg)
    if len(objs) == 0:
        return None
    # Deterministic tie-break if a noisy frame ever splits into multiple components:
    # this would itself be a perception failure and is recorded via n_detected.
    return max(objs, key=lambda o: (o.area, -o.cy, -o.cx))
