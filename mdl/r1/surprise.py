"""R5 mechanism-level surprise monitor on OPAL features.

Keeps signals separate (no opaque scalar):
  * attribute novelty (normalized nearest-prototype distance),
  * assignment uncertainty / margins from second-nearest prototypes,
  * composition novelty (unseen colour x shape cell),
  * historical high-novelty frequency and unresolved pending count.
The multi-indicator scheduler from Phase 0D supplies decisions A-E:
  A known -> skip update
  B normal variation -> local matched-prototype update
  C new combination -> composition update
  D unknown -> pending candidate (no immediate concept)
  E persistent anomaly -> confirmed concept/update after repeated evidence
Prediction-error and active-information-value are separate mechanisms
(reported from the R2 encoder / Phase 0D active-probe experiment), not fused
into this single number.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import numpy as np


DECISION_BY_KIND = {
    "skipped_familiar": "A_known",
    "multi_local_variation": "B_normal_variation",
    "multi_composition": "C_new_combination",
    "multi_pending_new": "D_unknown_pending",
    "multi_pending_repeat": "D_unknown_pending",
    "multi_new_concept": "E_persistent_anomaly_confirmed",
    "bootstrap": "bootstrap",
    "none": "A_known",
}


def decision_from_kind(kind: str) -> str:
    return DECISION_BY_KIND.get(kind, "other")


@dataclass
class Signals:
    color_ratio: float
    shape_ratio: float
    novelty: float
    color_margin_norm: float
    shape_margin_norm: float
    uncertainty: float
    composition_novel: bool
    history_pending: int
    history_high_novelty_rate: float


class SurpriseMonitor:
    def __init__(self, window: int = 20):
        self.window = int(window)
        self.recent_novelty: deque[float] = deque(maxlen=self.window)
        self.rows: list[dict] = []

    def signals(self, learner, feat, pending_count: int = 0) -> Signals:
        """Compute separate pre-update signals from an OPAL learner (no mutation)."""
        a = learner.assign(feat)
        has_c = a["color_idx"] is not None
        has_s = a["shape_idx"] is not None
        cr = float(a["color_dist"]) / learner.cfg.color_tol if has_c else float("inf")
        sr = float(a["shape_dist"]) / learner.cfg.shape_tol if has_s else float("inf")
        cm = float(a["color_margin"]) / learner.cfg.color_tol if has_c else float("inf")
        sm = float(a["shape_margin"]) / learner.cfg.shape_tol if has_s else float("inf")
        # ambiguity is high when the nearest prototype has a small margin over the second.
        unc = max(0.0, 1.0 - min(cm, sm)) if np.isfinite(min(cm, sm)) else 0.0
        comp_novel = bool(has_c and has_s and (int(a["color_idx"]), int(a["shape_idx"])) not in learner.composition)
        hi_hist = float(np.mean([v > 1.0 for v in self.recent_novelty])) if self.recent_novelty else 0.0
        return Signals(
            color_ratio=cr,
            shape_ratio=sr,
            novelty=max(cr, sr),
            color_margin_norm=cm,
            shape_margin_norm=sm,
            uncertainty=float(unc),
            composition_novel=comp_novel,
            history_pending=int(pending_count),
            history_high_novelty_rate=hi_hist,
        )

    def record(self, event_type: str, decision: str, signals: Signals, info: dict, novelty_for_history: float) -> None:
        self.recent_novelty.append(float(novelty_for_history) if np.isfinite(novelty_for_history) else 99.0)
        self.rows.append(
            {
                "event_type": event_type,
                "decision": decision,
                "kind": info.get("kind"),
                "triggered": bool(info.get("triggered")),
                "created_color": bool(info.get("created_color")),
                "created_shape": bool(info.get("created_shape")),
                "signals": {
                    "novelty": round(float(signals.novelty), 4),
                    "color_ratio": round(float(signals.color_ratio), 4),
                    "shape_ratio": round(float(signals.shape_ratio), 4),
                    "color_margin_norm": None if not np.isfinite(signals.color_margin_norm) else round(float(signals.color_margin_norm), 4),
                    "shape_margin_norm": None if not np.isfinite(signals.shape_margin_norm) else round(float(signals.shape_margin_norm), 4),
                    "uncertainty": round(float(signals.uncertainty), 4),
                    "composition_novel": bool(signals.composition_novel),
                    "history_pending": int(signals.history_pending),
                    "history_high_novelty_rate": round(float(signals.history_high_novelty_rate), 4),
                },
            }
        )

    def summary(self, seeds=None) -> dict:
        by_event = {}
        for et in sorted(set(r["event_type"] for r in self.rows)):
            rows = [r for r in self.rows if r["event_type"] == et]
            nov = np.asarray([r["signals"]["novelty"] for r in rows if np.isfinite(r["signals"]["novelty"])])
            unc = np.asarray([r["signals"]["uncertainty"] for r in rows])
            hist = np.asarray([r["signals"]["history_high_novelty_rate"] for r in rows])
            pend = np.asarray([r["signals"]["history_pending"] for r in rows])
            by_event[et] = {
                "n": len(rows),
                "decisions": dict(Counter(r["decision"] for r in rows)),
                "triggered": int(sum(r["triggered"] for r in rows)),
                "new_color_protos": int(sum(r["created_color"] for r in rows)),
                "new_shape_protos": int(sum(r["created_shape"] for r in rows)),
                "novelty_mean": round(float(nov.mean()), 4) if len(nov) else None,
                "novelty_median": round(float(np.median(nov)), 4) if len(nov) else None,
                "uncertainty_mean": round(float(unc.mean()), 4),
                "history_pending_mean": round(float(pend.mean()), 4),
                "history_high_novelty_mean": round(float(hist.mean()), 4),
            }
        return {"n_observations": len(self.rows), "seeds": seeds, "by_event": by_event}
