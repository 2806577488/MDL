"""R4: label-free adaptive concept prototypes on top of learned embeddings.

This is a new concept manager (not OPAL on hand-crafted attributes).  It
observes embeddings and maintains concept prototypes with:
  * familiar assignment + EMA centroid update;
  * pending candidates for novel observations (repeated confirmation required);
  * shadow split candidates for borderline observations (a too-broad concept can
    split when a coherent sub-pattern repeats);
  * conservative merge of duplicate prototypes whose centroids are close;
  * provenance links (experience keys) on every prototype for later audit.

No colour/shape labels enter updates.  Oracle labels are only used in
evaluation helpers at the bottom of the file.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ConceptConfig:
    metric: str = "cosine"
    accept_threshold: float = 0.30       # max cosine distance to an existing prototype
    candidate_tol: float = 0.20           # similarity required to join a pending candidate
    confirm_new: int = 2                  # repeated similar novel observations before creating a concept
    confirm_split: int = 3                # repeated borderline observations before splitting
    confirm_window: int = 40              # pending candidates expire after this many observations
    warn_fraction: float = 0.72           # distance > warn_fraction*accept is a split shadow candidate
    ema_alpha: float = 0.05
    merge_threshold: float = 0.06         # centroid cosine distance to consider duplicate merge
    merge_min_count: int = 3
    max_prototypes: int = 48
    evidence_per_concept: int = 32
    max_events: int = 2000


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X / n


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(0.0, min(2.0, 1.0 - float(np.dot(a, b)))))


class ConceptLearner:
    def __init__(self, cfg: Optional[ConceptConfig] = None, embedding_dim: Optional[int] = None):
        self.cfg = cfg or ConceptConfig()
        self.embedding_dim = embedding_dim
        self.protos: list[dict] = []
        self.pending: list[dict] = []
        self.next_id = 0
        self.step = 0
        self.events: list[dict] = []
        self.novel_observations = 0
        self.skipped_isolated = 0

    # -- state -----------------------------------------------------------
    def _log(self, event: str, **kw) -> None:
        rec = {"step": int(self.step), "event": event}
        rec.update(kw)
        self.events.append(rec)
        if len(self.events) > self.cfg.max_events:
            self.events = self.events[-self.cfg.max_events :]

    def prototype_counts(self) -> tuple[int, int]:
        """(number of prototypes, total accepted observations in prototypes)."""
        return len(self.protos), int(sum(p["count"] for p in self.protos))

    def _new_proto(self, mean: np.ndarray, step_origin: Optional[int] = None, **event_kw):
        pid = self.next_id
        self.next_id += 1
        p = {
            "id": pid,
            "mean": _norm(mean).astype(np.float32),
            "count": 1,
            "sum_dist": 0.0,
            "evidence": [],
            "created_step": int(self.step if step_origin is None else step_origin),
            "last_step": int(self.step),
            "splits": 0,
            "merges": 0,
        }
        self.protos.append(p)
        self._log("create", concept=pid, **event_kw)
        return p

    def _expire_pending(self) -> None:
        self.pending = [
            c for c in self.pending if self.step - c["last_step"] <= self.cfg.confirm_window
        ]

    def _update_proto(self, p: dict, x: np.ndarray, dist: float, provenance) -> None:
        a = self.cfg.ema_alpha
        p["mean"] = _norm((1.0 - a) * p["mean"] + a * x).astype(np.float32)
        p["count"] += 1
        p["sum_dist"] += float(dist)
        p["last_step"] = int(self.step)
        if provenance is not None:
            p["evidence"].append(provenance)
            if len(p["evidence"]) > self.cfg.evidence_per_concept:
                p["evidence"] = p["evidence"][-self.cfg.evidence_per_concept :]

    def _pending_observe(self, x: np.ndarray, kind: str, parent: Optional[int], provenance) -> Optional[dict]:
        """Match/update pending candidate; promote if confirmed. Returns promoted proto or None."""
        best, bestd = None, 9.0
        for c in self.pending:
            if c["kind"] != kind:
                continue
            if kind == "split" and c["parent"] != parent:
                continue
            d = _cosine_dist(x, c["mean"])
            if d < bestd:
                best, bestd = c, d
        if best is not None and bestd <= self.cfg.candidate_tol:
            best["count"] += 1
            best["last_step"] = int(self.step)
            a = 1.0 / best["count"]
            best["mean"] = _norm((1.0 - a) * best["mean"] + a * x).astype(np.float32)
            best["dist_sum"] += bestd
            c = best
        else:
            c = {
                "mean": _norm(x).astype(np.float32),
                "count": 1,
                "kind": kind,
                "parent": parent,
                "first_step": int(self.step),
                "last_step": int(self.step),
                "dist_sum": 0.0,
                "provenance": provenance,
            }
            self.pending.append(c)
        threshold = self.cfg.confirm_new if kind == "new" else self.cfg.confirm_split
        if c["count"] >= threshold and len(self.protos) < self.cfg.max_prototypes:
            self.pending = [q for q in self.pending if q is not c]
            if kind == "new":
                p = self._new_proto(c["mean"], provenance=provenance, kind="novel_confirmed")
            else:
                # split from parent: create a child; parent remains with its existing evidence
                p = self._new_proto(c["mean"], provenance=provenance, kind="split_confirmed", parent=parent)
                for q in self.protos:
                    if q["id"] == parent:
                        q["splits"] += 1
            p["evidence"].append(provenance) if provenance is not None else None
            return p
        return None

    def _maybe_merge(self, provenance=None) -> None:
        if len(self.protos) < 2:
            return
        changed = True
        while changed:
            changed = False
            best = None
            for i in range(len(self.protos)):
                for j in range(i + 1, len(self.protos)):
                    a, b = self.protos[i], self.protos[j]
                    if a["count"] < self.cfg.merge_min_count or b["count"] < self.cfg.merge_min_count:
                        continue
                    d = _cosine_dist(a["mean"], b["mean"])
                    if d <= self.cfg.merge_threshold and (best is None or d < best[0]):
                        best = (d, i, j)
            if best is not None:
                d, i, j = best
                a, b = self.protos[i], self.protos[j]
                # merge b into a (weighted mean, accumulate counts/evidence, keep id of larger)
                if a["count"] < b["count"]:
                    a, b = b, a
                    i, j = j, i
                na, nb = a["count"], b["count"]
                a["mean"] = _norm((na * a["mean"] + nb * b["mean"]) / max(1, na + nb)).astype(np.float32)
                a["count"] = na + nb
                a["sum_dist"] += b["sum_dist"]
                a["evidence"] = (a["evidence"] + b["evidence"])[-self.cfg.evidence_per_concept :]
                a["merges"] += 1
                a["last_step"] = int(self.step)
                removed_id = b["id"]
                self.protos = [p for p in self.protos if p is not b]
                self._log("merge", concept=a["id"], merged=removed_id, distance=round(d, 4), provenance=provenance)
                changed = True

    # -- main online API -------------------------------------------------
    def observe(self, embedding: np.ndarray, provenance=None) -> dict:
        x = _norm(np.asarray(embedding, dtype=np.float32))
        if self.embedding_dim is None:
            self.embedding_dim = int(len(x))
        self.step += 1
        self._expire_pending()
        if not self.protos:
            self.novel_observations += 1
            p = self._pending_observe(x, "new", None, provenance)
            if p is not None:
                self._update_proto(p, x, 0.0, provenance)
                return {"event": "create", "concept": p["id"], "distance": 0.0}
            return {"event": "pending", "concept": None, "distance": None}
        dists = np.asarray([_cosine_dist(x, p["mean"]) for p in self.protos])
        order = np.argsort(dists)
        ni = int(order[0])
        nd = float(dists[ni])
        if nd <= self.cfg.accept_threshold:
            p = self.protos[ni]
            self._update_proto(p, x, nd, provenance)
            warnings = []
            if nd > self.cfg.accept_threshold * self.cfg.warn_fraction:
                sp = self._pending_observe(x, "split", p["id"], provenance)
                if sp is not None:
                    warnings.append("split_created")
                    self._update_proto(sp, x, _cosine_dist(x, sp["mean"]), provenance)
            self._maybe_merge(provenance)
            return {"event": "assign", "concept": p["id"], "distance": round(nd, 4), "warnings": warnings}
        # high novelty: pending new-concept candidate; never create on a single outlier
        self.novel_observations += 1
        cand_before = len([c for c in self.pending if c["kind"] == "new"])
        p = self._pending_observe(x, "new", None, provenance)
        if p is not None:
            self._update_proto(p, x, 0.0, provenance)
            self._maybe_merge(provenance)
            return {"event": "create", "concept": p["id"], "distance": None}
        still_pending = len([c for c in self.pending if c["kind"] == "new"])
        return {"event": "pending", "concept": None, "distance": round(nd, 4), "pending_new": still_pending}

    def assign_batch(self, X: np.ndarray) -> np.ndarray:
        """Read-only nearest-prototype ids for evaluation/readout (no state change)."""
        X = _normalize_rows(X)
        if not self.protos:
            return np.full(len(X), -1, dtype=np.int64)
        M = np.stack([p["mean"] for p in self.protos]).astype(np.float32)
        sims = X @ M.T
        return np.asarray([p["id"] for p in self.protos])[np.argmax(sims, axis=1)].astype(np.int64)

    # -- persistence -----------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "config": asdict(self.cfg),
            "embedding_dim": self.embedding_dim,
            "protos": [{**p, "mean": np.asarray(p["mean"]).copy()} for p in self.protos],
            "pending": [{**c, "mean": np.asarray(c["mean"]).copy()} for c in self.pending],
            "next_id": self.next_id,
            "step": self.step,
            "events": list(self.events),
            "novel_observations": self.novel_observations,
        }

    def load_state_dict(self, state: dict) -> None:
        self.cfg = ConceptConfig(**state["config"])
        self.embedding_dim = state.get("embedding_dim")
        self.protos = [
            {**p, "mean": np.asarray(p["mean"], dtype=np.float32).copy()} for p in state["protos"]
        ]
        self.pending = [
            {**c, "mean": np.asarray(c["mean"], dtype=np.float32).copy()} for c in state["pending"]
        ]
        self.next_id = int(state["next_id"])
        self.step = int(state["step"])
        self.events = list(state.get("events", []))
        self.novel_observations = int(state.get("novel_observations", 0))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f)

    @classmethod
    def load(cls, path: str | Path) -> "ConceptLearner":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(ConceptConfig(**state["config"]))
        obj.load_state_dict(state)
        return obj

    def summary(self) -> dict:
        ev = {}
        for e in self.events:
            ev[e["event"]] = ev.get(e["event"], 0) + 1
        return {
            "steps": self.step,
            "prototypes": len(self.protos),
            "pending": len(self.pending),
            "accepted_observations": int(sum(p["count"] for p in self.protos)),
            "novel_observations": self.novel_observations,
            "event_counts": ev,
            "config": asdict(self.cfg),
        }


# ---------------------------------------------------------------------------
# Evaluation helpers (oracle labels used only here)
# ---------------------------------------------------------------------------

def cluster_purity(ids: np.ndarray, labels: np.ndarray) -> float:
    ids = np.asarray(ids)
    labels = np.asarray(labels)
    total = 0
    for cid in np.unique(ids):
        labs = labels[ids == cid]
        if len(labs) == 0:
            continue
        vals, counts = np.unique(labs, return_counts=True)
        total += int(counts.max())
    return float(total / max(1, len(labels)))


def evaluate_concepts(
    learner: ConceptLearner,
    X: np.ndarray,
    meta: list[dict],
    ref_meta: Optional[list[dict]] = None,
    ref_X: Optional[np.ndarray] = None,
) -> dict:
    """Cluster metrics; optional Hungarian naming fitted on a separate reference pool."""
    from ..evaluation.metrics import adjusted_rand_index, best_label_mapping, normalized_mutual_info

    ids = learner.assign_batch(X)
    combos = np.asarray([m["combo"] for m in meta])
    colors = np.asarray([m["color"] for m in meta])
    shapes = np.asarray([m["shape"] for m in meta])
    out = {
        "n": int(len(meta)),
        "n_concepts": int(len(learner.protos)),
        "ari_combo": round(adjusted_rand_index(ids.tolist(), combos.tolist()), 4),
        "nmi_combo": round(normalized_mutual_info(ids.tolist(), combos.tolist()), 4),
        "color_purity": round(cluster_purity(ids, colors), 4),
        "shape_purity": round(cluster_purity(ids, shapes), 4),
    }
    if ref_X is not None and ref_meta is not None:
        rid = learner.assign_batch(ref_X)
        rcombos = [m["combo"] for m in ref_meta]
        mapping = best_label_mapping(rid.tolist(), rcombos)
        pred = [mapping.get(int(i)) for i in ids]
        out["combo_acc_hungarian"] = round(float(np.mean([p == c for p, c in zip(pred, combos)])), 4)
        out["mapping"] = {str(k): v for k, v in sorted(mapping.items())}
    return out
