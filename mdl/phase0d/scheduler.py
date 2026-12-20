"""0D-4 surprise-driven learning scheduler variants on top of OPAL.

Policies:
  always         : local OPAL update on every experience (no scheduling)
  fixed          : one normalized novelty score; trigger if score > fixed_threshold
                   (or if an unseen colour-shape combination is detected)
  multi_indicator: uses attribute novelty, composition novelty and repeated
                   anomaly evidence separately; isolated high-novelty outliers
                   only enter an unresolved pending buffer until confirmed by a
                   second similar observation within confirm_window; familiar
                   repeats below known_threshold trigger no update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .features import ObjectFeatures
from .opal import OnlinePrototypeLearner, OpalConfig


@dataclass(frozen=True)
class SchedulerConfig:
    fixed_threshold: float = 0.8
    known_threshold: float = 0.8
    confirm_count: int = 3
    confirm_window: int = 30
    pending_match_tol: float = 0.5  # normalized attribute distance for same pending anomaly


class SurpriseScheduledLearner:
    """Wrapper around OPAL adding a scheduler policy and decision diagnostics."""

    def __init__(
        self,
        policy: str = "always",
        config: Optional[OpalConfig] = None,
        sched_config: Optional[SchedulerConfig] = None,
    ):
        if policy not in ("always", "fixed", "multi_indicator"):
            raise ValueError(policy)
        self.policy = policy
        self.inner = OnlinePrototypeLearner(config or OpalConfig())
        self.scfg = sched_config or SchedulerConfig()
        self.pending: list[dict] = []
        self.observations = 0
        self.triggered = 0
        self.trigger_counts: dict[str, int] = {}
        self.kind_counts: dict[str, int] = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def assign(self, feat: ObjectFeatures) -> dict:
        return self.inner.assign(feat)

    def warmup(self, feat: ObjectFeatures, frame: np.ndarray) -> None:
        self.inner.learn(feat, frame)

    def _indicators(self, feat: ObjectFeatures) -> dict:
        a = self.inner.assign(feat)
        has_protos = a["color_idx"] is not None and a["shape_idx"] is not None
        rc = a["color_dist"] / self.inner.cfg.color_tol if a["color_idx"] is not None else float("inf")
        rs = a["shape_dist"] / self.inner.cfg.shape_tol if a["shape_idx"] is not None else float("inf")
        comp_novel = bool(
            has_protos and (int(a["color_idx"]), int(a["shape_idx"])) not in self.inner.composition
        )
        return {
            "color_ratio": float(rc),
            "shape_ratio": float(rs),
            "novelty": float(max(rc, rs)),
            "composition_novel": comp_novel,
            "color_idx": a["color_idx"],
            "shape_idx": a["shape_idx"],
        }

    def _expire_pending(self, step: int) -> None:
        self.pending = [
            p for p in self.pending if step - p["last_step"] <= self.scfg.confirm_window
        ]

    def observe(self, feat: ObjectFeatures, frame: np.ndarray, step: int) -> dict:
        """One scheduled experience; returns decision diagnostics (not the oracle event type)."""
        self.observations += 1
        ind = self._indicators(feat)
        self._expire_pending(step)
        triggered = False
        kind = "none"
        bucket = "other"
        before_c = int(len(self.inner.color_protos))
        before_s = int(len(self.inner.shape_protos))
        before_comp = len(self.inner.composition)
        policy = self.policy
        if policy == "always":
            triggered = True
            kind = "always_update"
        elif policy == "fixed":
            if ind["composition_novel"]:
                triggered = True
                bucket = "composition"
                kind = "fixed_comp_trigger"
            elif ind["novelty"] > self.scfg.fixed_threshold:
                triggered = True
                bucket = "novelty"
                kind = "fixed_novelty_trigger"
        else:  # multi_indicator
            if not np.isfinite(ind["novelty"]):
                triggered = True
                bucket = "bootstrap"
                kind = "bootstrap"
            elif ind["novelty"] <= self.scfg.known_threshold:
                if ind["composition_novel"]:
                    triggered = True
                    bucket = "composition"
                    kind = "multi_composition"
                else:
                    triggered = False
                    kind = "skipped_familiar"
            elif ind["novelty"] <= 1.0 and not ind["composition_novel"]:
                triggered = True
                bucket = "variation"
                kind = "multi_local_variation"
            else:
                # high attribute novelty: require repeated similar evidence
                best = None
                bestd = float("inf")
                for p in self.pending:
                    dc = float(np.linalg.norm(p["color"] - feat.color)) / self.inner.cfg.color_tol
                    ds = float(np.linalg.norm(p["shape"] - feat.shape)) / self.inner.cfg.shape_tol
                    d = max(dc, ds)
                    if d < bestd:
                        bestd = d
                        best = p
                if best is not None and bestd <= self.scfg.pending_match_tol:
                    best["count"] += 1
                    best["last_step"] = step
                    best["color"] = best["color"] + (feat.color - best["color"]) / best["count"]
                    best["shape"] = best["shape"] + (feat.shape - best["shape"]) / best["count"]
                    if best["count"] >= self.scfg.confirm_count:
                        self.pending = [p for p in self.pending if p is not best]
                        triggered = True
                        bucket = "confirmed_anomaly"
                        kind = "multi_new_concept"
                    else:
                        triggered = False
                        bucket = "pending"
                        kind = "multi_pending_repeat"
                else:
                    self.pending.append(
                        {
                            "color": feat.color.astype(np.float32).copy(),
                            "shape": feat.shape.astype(np.float32).copy(),
                            "count": 1,
                            "first_step": step,
                            "last_step": step,
                            "frame": np.asarray(frame, dtype=np.uint8).copy() if frame is not None else None,
                        }
                    )
                    triggered = False
                    bucket = "pending"
                    kind = "multi_pending_new"

        created_color = created_shape = new_combo = False
        if triggered:
            self.inner.learn(feat, frame)
            created_color = len(self.inner.color_protos) > before_c
            created_shape = len(self.inner.shape_protos) > before_s
            new_combo = len(self.inner.composition) > before_comp
            self.triggered += 1
            self.trigger_counts[bucket] = self.trigger_counts.get(bucket, 0) + 1
            self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
        else:
            self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
        return {
            "triggered": triggered,
            "kind": kind,
            "bucket": bucket,
            "indicators": ind,
            "created_color": created_color,
            "created_shape": created_shape,
            "new_combo": new_combo,
            "pending_count": len(self.pending),
        }

    def prototype_counts(self) -> tuple[int, int]:
        return self.inner.prototype_counts()

    def stats(self) -> dict:
        out = dict(self.inner.stats())
        out.update(
            {
                "policy": self.policy,
                "observations": self.observations,
                "triggered": self.triggered,
                "trigger_counts": dict(self.trigger_counts),
                "kind_counts": dict(self.kind_counts),
                "pending_remaining": len(self.pending),
            }
        )
        return out
