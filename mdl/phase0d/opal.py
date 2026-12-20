"""OPAL: Online Prototype Attribute Learner (CPU-only, non-gradient).

It maintains separate colour and silhouette prototypes, discovers new
prototypes only when a new observation lies farther than a per-attribute
tolerance, updates *only* the matched prototypes on ordinary observations,
records which colour-shape compositions have been seen, and keeps a bounded
raw-observation replay memory (256 entries by default).

FullRefitLearner is the high-resource control of the same model family:
it re-fits all attribute prototypes and all composition cells from the bounded
256-entry buffer on every experience (a full-model update).
"""

from __future__ import annotations

import copy
import hashlib
import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .features import ObjectFeatures


@dataclass(frozen=True)
class OpalConfig:
    color_tol: float = 25.0
    # Chosen on independent tuning seeds 5/11/41/77/123: 2.5 split one shape on
    # seed 5; 2.6-2.8 gave stable 2/2 -> 3/3 prototypes; 3.0+ merged shapes.
    shape_tol: float = 2.7
    color_lr: float = 0.05
    shape_lr: float = 0.05
    replay_capacity: int = 256
    max_color_protos: int = 32
    max_shape_protos: int = 32


def _nearest(protos: np.ndarray, x: np.ndarray):
    if len(protos) == 0:
        return None, float("inf"), float("inf")
    d = np.linalg.norm(protos - x[None, :], axis=1)
    order = np.argsort(d)
    i = int(order[0])
    second = float(d[order[1]]) if len(d) > 1 else float("inf")
    return i, float(d[i]), second


def _assign_arrays(color_protos, shape_protos, feat: ObjectFeatures) -> dict:
    ci, dc, dc2 = _nearest(color_protos, feat.color)
    si, ds, ds2 = _nearest(shape_protos, feat.shape)
    return {
        "color_idx": ci,
        "shape_idx": si,
        "color_dist": dc,
        "shape_dist": ds,
        "color_margin": (dc2 - dc) if math.isfinite(dc2) else float("inf"),
        "shape_margin": (ds2 - ds) if math.isfinite(ds2) else float("inf"),
        "color_second": dc2,
        "shape_second": ds2,
    }


class OnlinePrototypeLearner:
    """Incremental local-update learner over shared Phase 0D object features."""

    def __init__(self, config: Optional[OpalConfig] = None):
        self.cfg = config or OpalConfig()
        self.color_protos = np.zeros((0, 3), dtype=np.float32)
        self.color_counts = np.zeros((0,), dtype=np.int64)
        self.shape_protos = np.zeros((0, 64), dtype=np.float32)
        self.shape_counts = np.zeros((0,), dtype=np.int64)
        self.composition: set[tuple[int, int]] = set()
        self.replay: list[dict] = []
        self.total_experiences = 0
        self.total_updates = 0
        self.total_color_updated = 0
        self.total_shape_updated = 0
        self.total_color_created = 0
        self.total_shape_created = 0
        self.total_new_combinations = 0
        self.total_scalar_writes = 0
        self.total_structure_writes = 0
        self.unresolved: list[dict] = []

    # -- inference -------------------------------------------------------
    def assign(self, feat: ObjectFeatures) -> dict:
        return _assign_arrays(self.color_protos, self.shape_protos, feat)

    def novelty(self, feat: ObjectFeatures) -> dict:
        a = self.assign(feat)
        return {
            "color_dist": a["color_dist"],
            "shape_dist": a["shape_dist"],
            "color_ratio": a["color_dist"] / self.cfg.color_tol if a["color_idx"] is not None else float("inf"),
            "shape_ratio": a["shape_dist"] / self.cfg.shape_tol if a["shape_idx"] is not None else float("inf"),
        }

    # -- learning --------------------------------------------------------
    def learn(self, feat: ObjectFeatures, frame: Optional[np.ndarray] = None) -> dict:
        """One local update: matched prototypes only (or new prototypes if far)."""
        a = self.assign(feat)
        ci, si = a["color_idx"], a["shape_idx"]
        info = {
            "color_created": False,
            "shape_created": False,
            "color_updated": False,
            "shape_updated": False,
            "new_combo": False,
            "scalar_writes": 0,
            "structure_writes": 0,
        }
        # colour prototype
        if ci is None or a["color_dist"] > self.cfg.color_tol:
            if len(self.color_protos) < self.cfg.max_color_protos:
                self.color_protos = np.vstack([self.color_protos, feat.color[None, :].astype(np.float32)])
                self.color_counts = np.append(self.color_counts, 1).astype(np.int64)
                ci = len(self.color_protos) - 1
                info["color_created"] = True
                info["scalar_writes"] += 3
                info["structure_writes"] += 1
                self.total_color_created += 1
        else:
            # only the matched colour prototype changes (local plasticity)
            old = self.color_protos[ci].copy()
            self.color_protos[ci] = old + self.cfg.color_lr * (feat.color - old)
            self.color_counts[ci] += 1
            info["color_updated"] = True
            info["scalar_writes"] += int(np.count_nonzero(self.color_protos[ci] != old))
            info["structure_writes"] += 1
            self.total_color_updated += 1
        # shape prototype
        if si is None or a["shape_dist"] > self.cfg.shape_tol:
            if len(self.shape_protos) < self.cfg.max_shape_protos:
                self.shape_protos = np.vstack([self.shape_protos, feat.shape[None, :].astype(np.float32)])
                self.shape_counts = np.append(self.shape_counts, 1).astype(np.int64)
                si = len(self.shape_protos) - 1
                info["shape_created"] = True
                info["scalar_writes"] += 64
                info["structure_writes"] += 1
                self.total_shape_created += 1
        else:
            old = self.shape_protos[si].copy()
            self.shape_protos[si] = old + self.cfg.shape_lr * (feat.shape - old)
            self.shape_counts[si] += 1
            info["shape_updated"] = True
            info["scalar_writes"] += int(np.count_nonzero(self.shape_protos[si] != old))
            info["structure_writes"] += 1
            self.total_shape_updated += 1
        # colour-shape composition evidence (just the touched cell)
        if ci is not None and si is not None:
            cell = (int(ci), int(si))
            if cell not in self.composition:
                self.composition.add(cell)
                info["new_combo"] = True
                info["scalar_writes"] += 1
                info["structure_writes"] += 1
                self.total_new_combinations += 1
        # bounded raw experience memory (ring buffer); raw frame kept separate from prototypes
        if frame is not None and self.cfg.replay_capacity > 0:
            entry = {
                "step": self.total_experiences,
                "frame": np.asarray(frame, dtype=np.uint8).copy(),
                "surprise": max(a["color_dist"] / self.cfg.color_tol, a["shape_dist"] / self.cfg.shape_tol)
                if a["color_idx"] is not None
                else float("inf"),
            }
            if len(self.replay) >= self.cfg.replay_capacity:
                self.replay.pop(0)
            self.replay.append(entry)
        self.total_experiences += 1
        self.total_updates += 1
        self.total_scalar_writes += info["scalar_writes"]
        self.total_structure_writes += info["structure_writes"]
        info["color_idx"] = ci
        info["shape_idx"] = si
        return info

    # -- introspection/persistence --------------------------------------
    def prototype_counts(self) -> tuple[int, int]:
        return int(len(self.color_protos)), int(len(self.shape_protos))

    def state_bytes(self) -> int:
        n = self.color_protos.nbytes + self.shape_protos.nbytes + self.color_counts.nbytes + self.shape_counts.nbytes
        n += sum(e["frame"].nbytes for e in self.replay)
        n += 8 * len(self.composition)
        return int(n)

    def state_hash(self, include_replay: bool = True) -> str:
        h = hashlib.sha256()
        for a in (self.color_protos, self.shape_protos, self.color_counts, self.shape_counts):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(str(sorted(self.composition)).encode())
        if include_replay:
            for e in self.replay:
                h.update(e["frame"].tobytes())
                h.update(str(e["step"]).encode())
        return h.hexdigest()

    def clone(self) -> "OnlinePrototypeLearner":
        return copy.deepcopy(self)

    def snapshot_dict(self) -> dict:
        return {
            "color_protos": self.color_protos.copy(),
            "shape_protos": self.shape_protos.copy(),
            "color_counts": self.color_counts.copy(),
            "shape_counts": self.shape_counts.copy(),
            "composition": sorted(self.composition),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.__dict__.copy()
        with path.open("wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "OnlinePrototypeLearner":
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        return obj

    def stats(self) -> dict:
        return {
            "experiences": self.total_experiences,
            "updates": self.total_updates,
            "color_prototypes": int(len(self.color_protos)),
            "shape_prototypes": int(len(self.shape_protos)),
            "composition_cells": len(self.composition),
            "color_created": self.total_color_created,
            "shape_created": self.total_shape_created,
            "color_updated": self.total_color_updated,
            "shape_updated": self.total_shape_updated,
            "new_combinations": self.total_new_combinations,
            "scalar_writes": self.total_scalar_writes,
            "structure_writes": self.total_structure_writes,
            "state_bytes": self.state_bytes(),
            "replay_entries": len(self.replay),
        }


def _leader_cluster(X: np.ndarray, tol: float):
    centers: list[np.ndarray] = []
    counts: list[int] = []
    for x in X:
        if centers:
            d = np.linalg.norm(np.stack(centers) - x[None, :], axis=1)
            j = int(np.argmin(d))
            if d[j] <= tol:
                counts[j] += 1
                centers[j] = centers[j] + (x - centers[j]) / counts[j]
                continue
        centers.append(x.astype(np.float32).copy())
        counts.append(1)
    return (np.stack(centers) if centers else np.zeros((0, X.shape[1]), dtype=np.float32)), np.asarray(counts, dtype=np.int64)


class FullRefitLearner:
    """High-resource control: re-fit all prototypes from the bounded buffer on every step."""

    def __init__(self, config: Optional[OpalConfig] = None):
        self.cfg = config or OpalConfig()
        self.buffer: list[dict] = []
        self.color_protos = np.zeros((0, 3), dtype=np.float32)
        self.color_counts = np.zeros((0,), dtype=np.int64)
        self.shape_protos = np.zeros((0, 64), dtype=np.float32)
        self.shape_counts = np.zeros((0,), dtype=np.int64)
        self.composition: set[tuple[int, int]] = set()
        self.total_experiences = 0
        self.total_updates = 0
        self.total_scalar_writes = 0
        self.total_structure_writes = 0

    def assign(self, feat: ObjectFeatures) -> dict:
        return _assign_arrays(self.color_protos, self.shape_protos, feat)

    def prototype_counts(self) -> tuple[int, int]:
        return int(len(self.color_protos)), int(len(self.shape_protos))

    def _refit(self) -> None:
        Xc = np.stack([e["color"] for e in self.buffer])
        Xs = np.stack([e["shape"] for e in self.buffer])
        Cc, nCc = _leader_cluster(Xc, self.cfg.color_tol)
        Cs, nCs = _leader_cluster(Xs, self.cfg.shape_tol)
        # cap sizes consistently with OPAL (very rare to hit)
        Cc, nCc = Cc[: self.cfg.max_color_protos], nCc[: self.cfg.max_color_protos]
        Cs, nCs = Cs[: self.cfg.max_shape_protos], nCs[: self.cfg.max_shape_protos]
        comp = set()
        for e in self.buffer:
            ci = int(np.argmin(np.linalg.norm(Cc - e["color"][None, :], axis=1)))
            si = int(np.argmin(np.linalg.norm(Cs - e["shape"][None, :], axis=1)))
            comp.add((ci, si))
        self.color_protos, self.color_counts = Cc, nCc
        self.shape_protos, self.shape_counts = Cs, nCs
        self.composition = comp
        self.total_structure_writes += len(Cc) + len(Cs) + len(comp)
        self.total_scalar_writes += Cc.size + Cs.size + len(comp)

    def learn(self, feat: ObjectFeatures, frame: Optional[np.ndarray] = None) -> dict:
        self.total_experiences += 1
        self.total_updates += 1
        entry = {"step": self.total_experiences - 1, "color": feat.color.astype(np.float32).copy(), "shape": feat.shape.astype(np.float32).copy()}
        if frame is not None and self.cfg.replay_capacity > 0:
            entry["frame"] = np.asarray(frame, dtype=np.uint8).copy()
        self.buffer.append(entry)
        cap = max(1, self.cfg.replay_capacity)
        if len(self.buffer) > cap:
            self.buffer = self.buffer[-cap:]
        self._refit()
        return {"full_refit": True}

    def state_bytes(self) -> int:
        n = self.color_protos.nbytes + self.shape_protos.nbytes + self.color_counts.nbytes + self.shape_counts.nbytes
        n += sum(e.get("frame", np.zeros(0, dtype=np.uint8)).nbytes + e["color"].nbytes + e["shape"].nbytes for e in self.buffer)
        return int(n)

    def stats(self) -> dict:
        return {
            "experiences": self.total_experiences,
            "updates": self.total_updates,
            "color_prototypes": int(len(self.color_protos)),
            "shape_prototypes": int(len(self.shape_protos)),
            "composition_cells": len(self.composition),
            "scalar_writes": self.total_scalar_writes,
            "structure_writes": self.total_structure_writes,
            "state_bytes": self.state_bytes(),
            "replay_entries": len(self.buffer),
        }
