"""Q3 uncertainty wrapper around Phase 0D OPAL (hand-engineered features only).

The wrapped ``OnlinePrototypeLearner`` is left untouched: it still owns the
nearest-prototype assignment and the EMA prototype centres.  This wrapper adds
a second, *empirical* view of every prototype (exact Welford mean / M2 / count
over accepted observations), bounded update history, bounded provenance, a
heuristic confidence, a pending/confirmation buffer and a ledger of known
unknowns.

All numbers produced here are on the frozen OPAL hand-engineered colour /
silhouette features (Phase 0D), NOT on the R2 learnable representation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..phase0d.features import ObjectFeatures
from ..phase0d.opal import OnlinePrototypeLearner, OpalConfig


def _digest(vec: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float32))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _canonical(o):
    """Deterministic, pickle-byte-independent canonical structure for state hashing."""
    if isinstance(o, dict):
        return {str(k): _canonical(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [_canonical(v) for v in o]
    if isinstance(o, (set, frozenset)):
        items = [_canonical(v) for v in o]
        return sorted(items, key=lambda z: json.dumps(z, sort_keys=True, ensure_ascii=False))
    if isinstance(o, np.ndarray):
        return {"__ndarray__": o.tolist(), "dtype": str(o.dtype), "shape": list(o.shape)}
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, bool):
        return o
    if isinstance(o, int):
        return o
    if isinstance(o, float):
        return o
    if isinstance(o, str) or o is None:
        return o
    if hasattr(o, "__dict__"):
        return {"__class__": type(o).__name__, **_canonical(vars(o))}
    return repr(o)


@dataclass(frozen=True)
class UncertaintyConfig:
    """Configuration of the wrapper.

    ``known_threshold``, ``confirm_count``, ``confirm_window`` and
    ``pending_match_tol`` are the four thresholds calibrated on the independent
    validation split by ``tools/q3_calibration.py``; the remaining fields are
    fixed design constants (see the Q3 report).
    """

    known_threshold: float = 1.0
    confirm_count: int = 3
    confirm_window: int = 30
    pending_match_tol: float = 0.5
    # fixed design constants
    boundary_min_support: int = 8
    boundary_dispersion_frac: float = 0.5
    confidence_support_k: float = 5.0
    stability_scale_frac: float = 0.5
    history_limit: int = 64
    provenance_limit: int = 8
    pending_provenance_limit: int = 16
    pending_limit: int = 256
    ledger_limit: int = 4096


_HISTORY_KINDS = ("create", "known", "composition", "bootstrap", "promoted", "update_after_promotion")


@dataclass
class ProtoStats:
    """Empirical (Welford) statistics of one prototype.

    ``mean`` / ``m2`` are float64 feature vectors; ``variance = m2 / count`` is
    the population variance.  ``count`` counts accepted observations assigned
    to this prototype, including the observations merged in from a confirmed
    pending cluster.  ``history`` / ``provenance`` are bounded (oldest entries
    dropped) so memory stays bounded over a long stream.
    """

    mean: np.ndarray
    m2: np.ndarray
    count: int
    first_step: int
    last_step: int
    n_updates: int
    history: list
    provenance: list
    origin: str = "observed"

    @classmethod
    def from_single(cls, x, step: int, raw_index: int, source: str, origin: str = "observed") -> "ProtoStats":
        x = np.asarray(x, dtype=np.float64).copy()
        return cls(
            mean=x,
            m2=np.zeros_like(x),
            count=1,
            first_step=int(step),
            last_step=int(step),
            n_updates=1,
            history=[{"step": int(step), "raw_index": int(raw_index), "kind": "create", "count": 1}],
            provenance=[{"step": int(step), "raw_index": int(raw_index), "source": str(source)}],
            origin=origin,
        )

    @classmethod
    def from_pending(cls, pending: dict, attr: str, cfg: UncertaintyConfig) -> "ProtoStats":
        mean = np.asarray(pending[f"{attr}_mean"], dtype=np.float64).copy()
        m2 = np.asarray(pending[f"{attr}_m2"], dtype=np.float64).copy()
        prov = [dict(p) for p in pending["provenance"][-cfg.provenance_limit :]]
        last = int(pending["last_step"])
        count = int(pending["cluster_count"])
        last_raw = prov[-1]["raw_index"] if prov else -1
        return cls(
            mean=mean,
            m2=m2,
            count=count,
            first_step=int(pending["first_step"]),
            last_step=last,
            n_updates=count,
            history=[{"step": last, "raw_index": int(last_raw), "kind": "promoted", "count": count}],
            provenance=prov,
            origin="pending_confirmed",
        )

    def update(self, x, step: int, raw_index: int, source: str, kind: str, cfg: UncertaintyConfig) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        self.m2 = self.m2 + delta * (x - self.mean)
        self.last_step = int(step)
        self.n_updates += 1
        self.history.append({"step": int(step), "raw_index": int(raw_index), "kind": str(kind), "count": int(self.count)})
        if len(self.history) > cfg.history_limit:
            self.history = self.history[-cfg.history_limit :]
        self.provenance.append({"step": int(step), "raw_index": int(raw_index), "source": str(source)})
        if len(self.provenance) > cfg.provenance_limit:
            self.provenance = self.provenance[-cfg.provenance_limit :]

    @property
    def variance(self) -> np.ndarray:
        return self.m2 / max(self.count, 1)

    @property
    def rms_dispersion(self) -> float:
        v = self.variance
        return float(np.sqrt(np.mean(v))) if v.size else 0.0

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.astype(np.float64).copy(),
            "m2": self.m2.astype(np.float64).copy(),
            "count": int(self.count),
            "first_step": int(self.first_step),
            "last_step": int(self.last_step),
            "n_updates": int(self.n_updates),
            "history": [dict(h) for h in self.history],
            "provenance": [dict(p) for p in self.provenance],
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ProtoStats":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64).copy(),
            m2=np.asarray(d["m2"], dtype=np.float64).copy(),
            count=int(d["count"]),
            first_step=int(d["first_step"]),
            last_step=int(d["last_step"]),
            n_updates=int(d["n_updates"]),
            history=[dict(h) for h in d["history"]],
            provenance=[dict(p) for p in d["provenance"]],
            origin=str(d.get("origin", "observed")),
        )


def _empty_counters() -> dict:
    return {
        "bootstrap": 0,
        "accepted_known": 0,
        "accepted_composition": 0,
        "high_novelty": 0,
        "pending_created": 0,
        "pending_matched": 0,
        "pending_expired": 0,
        "pending_dropped": 0,
        "promotions": 0,
        "unexplained": 0,
    }


class UncertaintyOPAL:
    """Uncertainty-aware wrapper around ``OnlinePrototypeLearner``."""

    def __init__(self, config: Optional[UncertaintyConfig] = None, opal_config: Optional[OpalConfig] = None):
        self.scfg = config or UncertaintyConfig()
        self.inner = OnlinePrototypeLearner(opal_config or OpalConfig())
        self.color_stats: list[ProtoStats] = []
        self.shape_stats: list[ProtoStats] = []
        self.pending: list[dict] = []
        self.ledger: list[dict] = []
        self.tentative_boundary: dict[str, dict] = {}
        self.steps = 0
        self.counters = _empty_counters()
        self._next_pending_id = 0
        self._next_ledger_id = 0

    # -- convenience pass-throughs --------------------------------------
    def assign(self, feat: ObjectFeatures) -> dict:
        return self.inner.assign(feat)

    def novelty(self, feat: ObjectFeatures) -> dict:
        return self.inner.novelty(feat)

    def prototype_counts(self) -> tuple[int, int]:
        return self.inner.prototype_counts()

    @property
    def tolerances(self) -> tuple[float, float]:
        return float(self.inner.cfg.color_tol), float(self.inner.cfg.shape_tol)

    # -- ledger helpers --------------------------------------------------
    def _append_ledger(self, entry: dict) -> dict:
        entry = dict(entry)
        entry["id"] = self._next_ledger_id
        self._next_ledger_id += 1
        if "step" in entry:
            entry["step"] = int(entry["step"])
        self.ledger.append(entry)
        if len(self.ledger) > self.scfg.ledger_limit:
            self.ledger = self.ledger[-self.scfg.ledger_limit :]
        return entry

    def _set_ledger_status(self, entry_id: Optional[int], status: str) -> None:
        if entry_id is None:
            return
        for e in reversed(self.ledger):
            if e.get("id") == entry_id:
                e["status"] = status
                return

    def ledger_summary(self) -> dict:
        counts: dict[str, int] = {}
        for e in self.ledger:
            counts[e.get("kind", "?")] = counts.get(e.get("kind", "?"), 0) + 1
        return {
            "total": len(self.ledger),
            "by_kind": counts,
            "active_pending": len(self.pending),
            "active_tentative_boundaries": len(self.tentative_boundary),
        }

    def ledger_examples(self, per_kind: int = 3) -> list[dict]:
        """Small JSON-safe examples per ledger kind (no large arrays)."""
        out: list[dict] = []
        seen: dict[str, int] = {}
        for e in self.ledger:
            k = e.get("kind", "?")
            if seen.get(k, 0) >= per_kind:
                continue
            seen[k] = seen.get(k, 0) + 1
            ex = {}
            for key, val in e.items():
                if isinstance(val, (int, float, str, bool)) or val is None:
                    ex[key] = val
            out.append(ex)
        return out

    # -- pending helpers ------------------------------------------------
    @staticmethod
    def _pending_distance(p: dict, feat: ObjectFeatures) -> float:
        dc = float(np.linalg.norm(p["color_mean"] - feat.color)) / float(p["color_tol"])
        ds = float(np.linalg.norm(p["shape_mean"] - feat.shape)) / float(p["shape_tol"])
        return max(dc, ds)

    def _expire_pending(self, step: int) -> None:
        kept: list[dict] = []
        changed = False
        for p in self.pending:
            if step - p["last_step"] > self.scfg.confirm_window:
                changed = True
                self.counters["pending_expired"] += 1
                self._set_ledger_status(p.get("ledger_id"), "rejected")
                if p.get("hypothesis_ledger_id") is not None:
                    self._set_ledger_status(p.get("hypothesis_ledger_id"), "rejected")
                self._append_ledger(
                    {
                        "kind": "rejected_anomaly",
                        "pending_id": p["id"],
                        "status": "rejected",
                        "reason": "expired_unconfirmed",
                        "step": int(step),
                        "first_step": int(p["first_step"]),
                        "last_step": int(p["last_step"]),
                        "cluster_count": int(p["cluster_count"]),
                        "color_mean_digest": _digest(p["color_mean"]),
                        "shape_mean_digest": _digest(p["shape_mean"]),
                    }
                )
            else:
                kept.append(p)
        if changed:
            self.pending = kept

    def _add_to_pending(self, p: dict, feat: ObjectFeatures, step: int, raw_index: int, source: str) -> None:
        p["cluster_count"] += 1
        n = p["cluster_count"]
        for attr in ("color", "shape"):
            x = np.asarray(getattr(feat, attr), dtype=np.float64)
            delta = x - p[f"{attr}_mean"]
            p[f"{attr}_mean"] = p[f"{attr}_mean"] + delta / n
            p[f"{attr}_m2"] = p[f"{attr}_m2"] + delta * (x - p[f"{attr}_mean"])
        p["last_step"] = int(step)
        p["provenance"].append({"step": int(step), "raw_index": int(raw_index), "source": str(source)})
        if len(p["provenance"]) > self.scfg.pending_provenance_limit:
            p["provenance"] = p["provenance"][-self.scfg.pending_provenance_limit :]

    def _new_pending(self, feat: ObjectFeatures, step: int, raw_index: int, source: str, novelty: float) -> dict:
        tc, ts = self.tolerances
        if len(self.pending) >= self.scfg.pending_limit:
            dropped = self.pending.pop(0)
            self.counters["pending_dropped"] += 1
            self._set_ledger_status(dropped.get("ledger_id"), "rejected")
            self._append_ledger(
                {
                    "kind": "rejected_anomaly",
                    "pending_id": dropped["id"],
                    "status": "rejected",
                    "reason": "pending_limit",
                    "step": int(step),
                    "cluster_count": int(dropped["cluster_count"]),
                }
            )
        p = {
            "id": self._next_pending_id,
            "color_mean": np.asarray(feat.color, dtype=np.float64).copy(),
            "color_m2": np.zeros(int(np.asarray(feat.color).size), dtype=np.float64),
            "shape_mean": np.asarray(feat.shape, dtype=np.float64).copy(),
            "shape_m2": np.zeros(int(np.asarray(feat.shape).size), dtype=np.float64),
            "cluster_count": 1,
            "first_step": int(step),
            "last_step": int(step),
            "provenance": [{"step": int(step), "raw_index": int(raw_index), "source": str(source)}],
            "color_tol": tc,
            "shape_tol": ts,
            "initial_novelty": float(novelty),
            "ledger_id": None,
            "hypothesis_ledger_id": None,
        }
        self._next_pending_id += 1
        self.pending.append(p)
        self.counters["pending_created"] += 1
        entry = self._append_ledger(
            {
                "kind": "possible_new_concept",
                "status": "open",
                "pending_id": p["id"],
                "step": int(step),
                "raw_index": int(raw_index),
                "novelty": float(novelty),
                "cluster_count": 1,
                "confirm_count": int(self.scfg.confirm_count),
                "confirm_window": int(self.scfg.confirm_window),
                "color_mean_digest": _digest(p["color_mean"]),
                "shape_mean_digest": _digest(p["shape_mean"]),
            }
        )
        p["ledger_id"] = entry["id"]
        return p

    # -- learning -------------------------------------------------------
    def _refresh_boundary(self, kind: str, idx: int, step: int) -> None:
        stats = self.color_stats[idx] if kind == "color" else self.shape_stats[idx]
        tol = self.inner.cfg.color_tol if kind == "color" else self.inner.cfg.shape_tol
        rms = stats.rms_dispersion
        flagged = (stats.count < self.scfg.boundary_min_support) or (
            rms > self.scfg.boundary_dispersion_frac * float(tol)
        )
        key = f"{kind}:{idx}"
        if flagged:
            entry = self.tentative_boundary.get(key)
            if entry is None:
                led = self._append_ledger(
                    {
                        "kind": "tentative_boundary",
                        "status": "active",
                        "proto": key,
                        "step": int(step),
                        "support": int(stats.count),
                        "rms_dispersion": float(rms),
                        "tol": float(tol),
                        "boundary_min_support": int(self.scfg.boundary_min_support),
                        "boundary_dispersion_frac": float(self.scfg.boundary_dispersion_frac),
                    }
                )
                entry = {"ledger_id": led["id"], "proto": key}
                self.tentative_boundary[key] = entry
            entry["support"] = int(stats.count)
            entry["rms_dispersion"] = float(rms)
        else:
            entry = self.tentative_boundary.pop(key, None)
            if entry is not None:
                self._set_ledger_status(entry["ledger_id"], "inactive")

    def _accept(self, feat: ObjectFeatures, frame, step: int, raw_index: int, source: str, kind: str, cluster: Optional[dict] = None):
        before_c = len(self.inner.color_protos)
        before_s = len(self.inner.shape_protos)
        info = self.inner.learn(feat, frame)
        created_c = len(self.inner.color_protos) > before_c
        created_s = len(self.inner.shape_protos) > before_s
        ci = int(info["color_idx"])
        si = int(info["shape_idx"])
        # colour statistics
        while len(self.color_stats) < len(self.inner.color_protos):
            idx = len(self.color_stats)
            if cluster is not None and created_c and idx == len(self.inner.color_protos) - 1:
                self.color_stats.append(ProtoStats.from_pending(cluster, "color", self.scfg))
            else:
                self.color_stats.append(ProtoStats.from_single(feat.color, step, raw_index, source))
        if not created_c:
            self.color_stats[ci].update(feat.color, step, raw_index, source, kind, self.scfg)
        # shape statistics
        while len(self.shape_stats) < len(self.inner.shape_protos):
            idx = len(self.shape_stats)
            if cluster is not None and created_s and idx == len(self.inner.shape_protos) - 1:
                self.shape_stats.append(ProtoStats.from_pending(cluster, "shape", self.scfg))
            else:
                self.shape_stats.append(ProtoStats.from_single(feat.shape, step, raw_index, source))
        if not created_s:
            self.shape_stats[si].update(feat.shape, step, raw_index, source, kind, self.scfg)
        self._refresh_boundary("color", ci, step)
        self._refresh_boundary("shape", si, step)
        return info, created_c, created_s, ci, si

    def observe(
        self,
        feat: ObjectFeatures,
        frame: Optional[np.ndarray] = None,
        step: Optional[int] = None,
        raw_index: Optional[int] = None,
        source: str = "stream",
    ) -> dict:
        """Process one experience and return the diagnostic decision record.

        ``step`` is the learner-time index used for pending expiry and history;
        ``raw_index`` is the provenance index of the raw experience in its
        source stream.  The wrapper never receives the hidden label.
        """
        step = int(self.steps if step is None else step)
        raw_index = int(step if raw_index is None else raw_index)
        self._expire_pending(step)
        self.steps = max(self.steps, step + 1)
        a = self.inner.assign(feat)
        ci0, si0 = a["color_idx"], a["shape_idx"]
        tc, ts = self.tolerances
        rc = a["color_dist"] / tc if ci0 is not None else float("inf")
        rs = a["shape_dist"] / ts if si0 is not None else float("inf")
        novelty = float(max(rc, rs))
        out = {
            "step": step,
            "raw_index": raw_index,
            "novelty": novelty,
            "color_ratio": float(rc),
            "shape_ratio": float(rs),
            "decision": None,
            "triggered": False,
            "created_color": False,
            "created_shape": False,
            "new_combo": False,
            "pending_count": len(self.pending),
            "pending_id": None,
            "promoted": False,
            "color_idx": ci0,
            "shape_idx": si0,
        }
        if ci0 is None or si0 is None:
            info, cc, cs, ci, si = self._accept(feat, frame, step, raw_index, source, "bootstrap")
            self.counters["bootstrap"] += 1
            out.update(
                decision="bootstrap",
                triggered=True,
                created_color=bool(cc),
                created_shape=bool(cs),
                new_combo=bool(info["new_combo"]),
                color_idx=ci,
                shape_idx=si,
            )
        elif novelty <= self.scfg.known_threshold:
            comp_novel = (int(ci0), int(si0)) not in self.inner.composition
            kind = "composition" if comp_novel else "known"
            info, cc, cs, ci, si = self._accept(feat, frame, step, raw_index, source, kind)
            self.counters["accepted_composition" if comp_novel else "accepted_known"] += 1
            out.update(
                decision=kind,
                triggered=True,
                created_color=bool(cc),
                created_shape=bool(cs),
                new_combo=bool(info["new_combo"]),
                color_idx=ci,
                shape_idx=si,
            )
        else:
            self.counters["high_novelty"] += 1
            self.counters["unexplained"] += 1
            best = None
            bestd = float("inf")
            for p in self.pending:
                d = self._pending_distance(p, feat)
                if d < bestd:
                    bestd = d
                    best = p
            if best is not None and bestd <= self.scfg.pending_match_tol:
                self.counters["pending_matched"] += 1
                self._add_to_pending(best, feat, step, raw_index, source)
                out["pending_id"] = best["id"]
                if best["cluster_count"] == 2 and self.scfg.confirm_count > 2:
                    h = self._append_ledger(
                        {
                            "kind": "unverified_hypothesis",
                            "status": "open",
                            "pending_id": best["id"],
                            "step": int(step),
                            "cluster_count": int(best["cluster_count"]),
                            "confirm_count": int(self.scfg.confirm_count),
                            "note": "repeated similar anomaly; hypothesis 'stable new concept' not yet confirmed",
                        }
                    )
                    best["hypothesis_ledger_id"] = h["id"]
                self._append_ledger(
                    {
                        "kind": "unexplained_experience",
                        "status": "linked_to_pending",
                        "pending_id": best["id"],
                        "step": int(step),
                        "raw_index": int(raw_index),
                        "source": str(source),
                        "novelty": float(novelty),
                        "color_ratio": float(rc),
                        "shape_ratio": float(rs),
                        "matched_existing_pending": True,
                        "pending_distance": float(bestd),
                    }
                )
                if best["cluster_count"] >= self.scfg.confirm_count:
                    self.pending.remove(best)
                    centroid = ObjectFeatures(
                        color=best["color_mean"].astype(np.float32),
                        shape=best["shape_mean"].astype(np.float32),
                        radius=float(feat.radius),
                        cx=float(feat.cx),
                        cy=float(feat.cy),
                        area=int(feat.area),
                        n_detected=int(feat.n_detected),
                    )
                    info, cc, cs, ci, si = self._accept(
                        centroid, None, step, raw_index, source, "promoted", cluster=best
                    )
                    self.counters["promotions"] += 1
                    self._set_ledger_status(best.get("ledger_id"), "confirmed")
                    self._set_ledger_status(best.get("hypothesis_ledger_id"), "confirmed")
                    self._append_ledger(
                        {
                            "kind": "confirmed_new_concept",
                            "status": "confirmed",
                            "pending_id": best["id"],
                            "step": int(step),
                            "support": int(best["cluster_count"]),
                            "created_color": bool(cc),
                            "created_shape": bool(cs),
                            "color_mean_digest": _digest(best["color_mean"]),
                            "shape_mean_digest": _digest(best["shape_mean"]),
                        }
                    )
                    out.update(
                        decision="promoted",
                        triggered=True,
                        promoted=True,
                        created_color=bool(cc),
                        created_shape=bool(cs),
                        new_combo=bool(info["new_combo"]),
                        color_idx=ci,
                        shape_idx=si,
                    )
                else:
                    out.update(decision="pending_repeat")
            else:
                p = self._new_pending(feat, step, raw_index, source, novelty)
                out["pending_id"] = p["id"]
                self._append_ledger(
                    {
                        "kind": "unexplained_experience",
                        "status": "new_pending",
                        "pending_id": p["id"],
                        "step": int(step),
                        "raw_index": int(raw_index),
                        "source": str(source),
                        "novelty": float(novelty),
                        "color_ratio": float(rc),
                        "shape_ratio": float(rs),
                        "matched_existing_pending": False,
                        "pending_distance": None if not np.isfinite(bestd) else float(bestd),
                    }
                )
                out.update(decision="pending_new")
            out["pending_count"] = len(self.pending)
        return out

    # -- confidence / introspection -------------------------------------
    def prototype_confidence(self, kind: str, idx: int) -> dict:
        stats = self.color_stats[idx] if kind == "color" else self.shape_stats[idx]
        tol = float(self.inner.cfg.color_tol if kind == "color" else self.inner.cfg.shape_tol)
        rms = stats.rms_dispersion
        support_conf = stats.count / (stats.count + self.scfg.confidence_support_k)
        stability = float(np.exp(-rms / max(self.scfg.stability_scale_frac * tol, 1e-12)))
        return {
            "support_confidence": float(support_conf),
            "dispersion_stability": float(stability),
            "confidence": float(support_conf * stability),
            "rms_dispersion": float(rms),
            "tol": tol,
            "support": int(stats.count),
        }

    def prototype_table(self) -> list[dict]:
        rows: list[dict] = []
        for kind, stats_list, protos in (
            ("color", self.color_stats, self.inner.color_protos),
            ("shape", self.shape_stats, self.inner.shape_protos),
        ):
            for i, stats in enumerate(stats_list):
                conf = self.prototype_confidence(kind, i)
                center = np.asarray(protos[i], dtype=np.float32) if i < len(protos) else None
                rows.append(
                    {
                        "kind": kind,
                        "index": int(i),
                        "support": int(stats.count),
                        "n_updates": int(stats.n_updates),
                        "first_step": int(stats.first_step),
                        "last_step": int(stats.last_step),
                        "rms_dispersion": conf["rms_dispersion"],
                        "tol": conf["tol"],
                        "support_confidence": conf["support_confidence"],
                        "dispersion_stability": conf["dispersion_stability"],
                        "confidence": conf["confidence"],
                        "origin": stats.origin,
                        "history_entries": len(stats.history),
                        "provenance_entries": len(stats.provenance),
                        "last_provenance": (stats.provenance[-1] if stats.provenance else None),
                        "welford_mean_digest": _digest(stats.mean),
                        "inner_center_digest": _digest(center) if center is not None else None,
                        "welford_vs_inner_l2": float(np.linalg.norm(stats.mean - center)) if center is not None else None,
                        "tentative_boundary": f"{kind}:{i}" in self.tentative_boundary,
                    }
                )
        return rows

    def _stats_bytes(self) -> dict:
        stats_all = self.color_stats + self.shape_stats
        mean_bytes = int(sum(s.mean.nbytes for s in stats_all))
        m2_bytes = int(sum(s.m2.nbytes for s in stats_all))
        history = [s.history for s in stats_all]
        provenance = [s.provenance for s in stats_all]
        return {
            "welford_mean_bytes": mean_bytes,
            "welford_m2_bytes": m2_bytes,
            "history_entries": int(sum(len(s.history) for s in stats_all)),
            "history_bytes": int(len(pickle.dumps(history, protocol=pickle.HIGHEST_PROTOCOL))),
            "provenance_entries": int(sum(len(s.provenance) for s in stats_all)),
            "provenance_bytes": int(len(pickle.dumps(provenance, protocol=pickle.HIGHEST_PROTOCOL))),
        }

    def memory_report(self) -> dict:
        sb = self._stats_bytes()
        ledger_bytes = int(len(pickle.dumps(self.ledger, protocol=pickle.HIGHEST_PROTOCOL)))
        pending_bytes = int(len(pickle.dumps(self.pending, protocol=pickle.HIGHEST_PROTOCOL)))
        boundary_bytes = int(len(pickle.dumps(self.tentative_boundary, protocol=pickle.HIGHEST_PROTOCOL)))
        inner_array_bytes = int(
            self.inner.color_protos.nbytes
            + self.inner.shape_protos.nbytes
            + self.inner.color_counts.nbytes
            + self.inner.shape_counts.nbytes
        )
        tracked_total = (
            sb["welford_mean_bytes"]
            + sb["welford_m2_bytes"]
            + sb["history_bytes"]
            + sb["provenance_bytes"]
            + ledger_bytes
            + pending_bytes
            + boundary_bytes
        )
        total_pickle = int(len(pickle.dumps(self.to_state(), protocol=pickle.HIGHEST_PROTOCOL)))
        return {
            "color_prototypes": int(len(self.color_stats)),
            "shape_prototypes": int(len(self.shape_stats)),
            "pending_entries": int(len(self.pending)),
            "ledger_entries": int(len(self.ledger)),
            "tentative_boundary_flags": int(len(self.tentative_boundary)),
            "history_entries": sb["history_entries"],
            "provenance_entries": sb["provenance_entries"],
            "welford_mean_bytes": sb["welford_mean_bytes"],
            "welford_m2_bytes": sb["welford_m2_bytes"],
            "history_bytes": sb["history_bytes"],
            "provenance_bytes": sb["provenance_bytes"],
            "ledger_bytes": ledger_bytes,
            "pending_bytes": pending_bytes,
            "tentative_boundary_bytes": boundary_bytes,
            "tracked_total_bytes": int(tracked_total),
            "total_pickle_bytes": total_pickle,
            "inner_array_bytes": inner_array_bytes,
            "inner_state_bytes": int(self.inner.state_bytes()),
            "replay_entries": int(len(self.inner.replay)),
            "pending_provenance_entries": int(sum(len(p["provenance"]) for p in self.pending)),
        }

    def stats(self) -> dict:
        out = dict(self.inner.stats())
        out.update(
            {
                "steps": int(self.steps),
                "pending_remaining": int(len(self.pending)),
                "ledger_entries": int(len(self.ledger)),
                "tentative_boundary_flags": int(len(self.tentative_boundary)),
                "counters": dict(self.counters),
            }
        )
        return out

    # -- persistence ----------------------------------------------------
    def to_state(self) -> dict:
        return {
            "format": "mdl-q3-uncertainty-v1",
            "config": asdict(self.scfg),
            "inner": self.inner,
            "color_stats": [s.to_dict() for s in self.color_stats],
            "shape_stats": [s.to_dict() for s in self.shape_stats],
            "pending": copy.deepcopy(self.pending),
            "ledger": copy.deepcopy(self.ledger),
            "tentative_boundary": copy.deepcopy(self.tentative_boundary),
            "steps": int(self.steps),
            "counters": dict(self.counters),
            "next_pending_id": int(self._next_pending_id),
            "next_ledger_id": int(self._next_ledger_id),
        }

    @classmethod
    def from_state(cls, state: dict) -> "UncertaintyOPAL":
        if state.get("format") != "mdl-q3-uncertainty-v1":
            raise ValueError("unsupported Q3 state format")
        cfg_fields = set(UncertaintyConfig.__dataclass_fields__)
        cfg = UncertaintyConfig(**{k: v for k, v in state["config"].items() if k in cfg_fields})
        obj = cls.__new__(cls)
        obj.scfg = cfg
        obj.inner = copy.deepcopy(state["inner"])
        obj.color_stats = [ProtoStats.from_dict(d) for d in state["color_stats"]]
        obj.shape_stats = [ProtoStats.from_dict(d) for d in state["shape_stats"]]
        obj.pending = copy.deepcopy(state["pending"])
        obj.ledger = copy.deepcopy(state["ledger"])
        obj.tentative_boundary = copy.deepcopy(state["tentative_boundary"])
        obj.steps = int(state["steps"])
        counters = _empty_counters()
        counters.update(state.get("counters", {}))
        obj.counters = counters
        obj._next_pending_id = int(state["next_pending_id"])
        obj._next_ledger_id = int(state["next_ledger_id"])
        return obj

    def clone(self) -> "UncertaintyOPAL":
        return UncertaintyOPAL.from_state(pickle.loads(pickle.dumps(self.to_state(), protocol=pickle.HIGHEST_PROTOCOL)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.to_state(), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "UncertaintyOPAL":
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        return cls.from_state(state)

    def state_hash(self, include_ledger: bool = True) -> str:
        """Semantic SHA-256 hash of the full wrapper state (stable across save/load)."""
        state = self.to_state()
        if not include_ledger:
            state = dict(state)
            state["ledger"] = []
        blob = json.dumps(_canonical(state), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def with_config(self, config: UncertaintyConfig) -> "UncertaintyOPAL":
        obj = self.clone()
        obj.scfg = config
        return obj

    def fresh_runtime(self, config: Optional[UncertaintyConfig] = None) -> "UncertaintyOPAL":
        """Clone learned prototypes/statistics but start an empty stream ledger."""
        obj = UncertaintyOPAL(config or self.scfg, self.inner.cfg)
        obj.inner = copy.deepcopy(self.inner)
        obj.color_stats = copy.deepcopy(self.color_stats)
        obj.shape_stats = copy.deepcopy(self.shape_stats)
        return obj
