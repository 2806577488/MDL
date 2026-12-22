"""Fixed, non-learning position-only candidate-history builder (no Oracle IDs).

Reads DetectionObservation (appearance features/visible geometry/time) only.
True identities/plan/ledger are never arguments to build_history().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..evaluation.metrics import linear_sum_assignment
from .oracle_observation import DetectionObservation
from .protocol import MAX_MATCH_DISTANCE_PX, AMBIGUITY_MARGIN_PX


@dataclass(frozen=True)
class MatchCandidate:
    key: str
    features: tuple[np.ndarray, ...]       # chronological prior visible observations
    positions: tuple[tuple[float, float], ...]
    times: tuple[int, ...]


@dataclass(frozen=True)
class QueryInput:
    query_id: str
    t: int
    feature: np.ndarray
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    width: int
    height: int
    visible_pixels: int
    frame_ref: str
    timestamp: int
    candidates: tuple[MatchCandidate, ...]


@dataclass
class TrackState:
    key: str
    observations: list[DetectionObservation] = field(default_factory=list)
    created_t: int = 0


@dataclass
class HistoryBuildResult:
    tracks: list[TrackState]
    queries: list[QueryInput]
    query_candidate_obs_ids: dict[str, dict[str, list[str]]]
    query_obs_id: dict[str, str]
    track_obs_ids: dict[str, list[str]]


def _predict_center(obs_list: list[DetectionObservation], t: int) -> tuple[float, float]:
    if not obs_list:
        raise ValueError("empty track")
    last = obs_list[-1]
    if len(obs_list) < 2:
        return last.center
    prev = obs_list[-2]
    dt = last.t - prev.t
    if dt <= 0:
        return last.center
    vx = (last.center[0] - prev.center[0]) / dt
    vy = (last.center[1] - prev.center[1]) / dt
    horizon = t - last.t
    return last.center[0] + vx * horizon, last.center[1] + vy * horizon


def _candidate_from_track(track: TrackState) -> MatchCandidate:
    return MatchCandidate(
        key=track.key,
        features=tuple(np.asarray(o.feature, dtype=np.float32).copy() for o in track.observations),
        positions=tuple((float(o.center[0]), float(o.center[1])) for o in track.observations),
        times=tuple(int(o.t) for o in track.observations),
    )


def build_history(detections_by_frame: list[list[DetectionObservation]], *, key_prefix: str = "") -> HistoryBuildResult:
    """Position-only tracker: constant-velocity predicted center + fixed distance gate.

    Ambiguous matches (second eligible track within margin) are not forced:
    the detection starts a new opaque track; old tracks remain in the library.
    """
    tracks: dict[str, TrackState] = {}
    next_id = 0
    queries: list[QueryInput] = []
    q_snap: dict[str, dict[str, list[str]]] = {}
    q_obs: dict[str, str] = {}
    for t, dets in enumerate(detections_by_frame):
        existing = list(tracks.values())
        if t >= 1 and existing:
            candidates = tuple(_candidate_from_track(tr) for tr in existing)
            snap = {tr.key: [o.obs_id for o in tr.observations] for tr in existing}
            for d in dets:
                qid = f"q:{d.obs_id}"
                queries.append(QueryInput(
                    query_id=qid, t=int(t), feature=np.asarray(d.feature, dtype=np.float32).copy(),
                    center=(float(d.center[0]), float(d.center[1])), bbox=tuple(d.bbox),
                    width=int(d.width), height=int(d.height), visible_pixels=int(d.visible_pixels),
                    frame_ref=d.frame_ref, timestamp=int(d.timestamp), candidates=candidates,
                ))
                q_snap[qid] = {k: list(v) for k, v in snap.items()}
                q_obs[qid] = d.obs_id
        # --- position-only association (no IDs/shape/color/radius/features) ---
        matched_dets: set[int] = set()
        if existing and dets:
            cost = np.zeros((len(existing), len(dets)), dtype=float)
            for i, tr in enumerate(existing):
                pred = _predict_center(tr.observations, t)
                for j, d in enumerate(dets):
                    cost[i, j] = float(np.hypot(pred[0] - d.center[0], pred[1] - d.center[1]))
            # rectangular assignment: rows<=cols
            if len(existing) <= len(dets):
                cols = linear_sum_assignment(cost)
                pairs = [(i, int(c)) for i, c in enumerate(cols)]
            else:
                cols = linear_sum_assignment(cost.T)
                pairs = [(int(r), j) for j, r in enumerate(cols)]
            for i, j in pairs:
                if cost[i, j] > MAX_MATCH_DISTANCE_PX:
                    continue
                # uncertainty-aware association: second eligible track within margin -> don't force
                eligible = sorted(float(cost[k, j]) for k in range(len(existing)) if cost[k, j] <= MAX_MATCH_DISTANCE_PX)
                if len(eligible) >= 2 and (eligible[1] - eligible[0]) <= AMBIGUITY_MARGIN_PX:
                    continue
                tr = existing[i]
                tr.observations.append(dets[j])
                matched_dets.add(j)
        for j, d in enumerate(dets):
            if j in matched_dets:
                continue
            key = f"{key_prefix}h{next_id}"; next_id += 1
            tracks[key] = TrackState(key=key, observations=[d], created_t=int(t))
    track_obs = {k: [o.obs_id for o in tr.observations] for k, tr in tracks.items()}
    return HistoryBuildResult(tracks=list(tracks.values()), queries=queries,
                              query_candidate_obs_ids=q_snap, query_obs_id=q_obs,
                              track_obs_ids=track_obs)


def build_seed_history(dataset) -> HistoryBuildResult:
    """Build per-episode histories independently (no cross-episode memory); namespace opaque track keys."""
    tracks = []; queries = []; q_snap = {}; q_obs = {}; track_obs = {}
    for ep in dataset:
        r = build_history(ep.detections_by_frame, key_prefix=f"e{ep.index}:")
        tracks.extend(r.tracks); queries.extend(r.queries)
        q_snap.update(r.query_candidate_obs_ids); q_obs.update(r.query_obs_id)
        track_obs.update(r.track_obs_ids)
    return HistoryBuildResult(tracks=tracks, queries=queries, query_candidate_obs_ids=q_snap,
                              query_obs_id=q_obs, track_obs_ids=track_obs)


def candidate_window(candidate: MatchCandidate, k: int) -> tuple[tuple[np.ndarray, ...], tuple[tuple[float, float], ...], tuple[int, ...]]:
    """Last k prior visible observations (chronological); never pads/fabricates frames."""
    k = max(1, int(k))
    return (tuple(candidate.features[-k:]), tuple(candidate.positions[-k:]), tuple(candidate.times[-k:]))
