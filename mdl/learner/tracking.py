"""Online nearest-centroid tracking over perceived objects (visible-only)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..perception import Percept


@dataclass(frozen=True)
class TrackerConfig:
    gate_px: float = 10.0


class OnlineTracker:
    """Greedy nearest-centroid association with a distance gate.

    New tracks receive fresh ids; a track not matched in the current frame is
    dropped (the v0 world has no disappear/reappear events).
    """

    def __init__(self, config: TrackerConfig = TrackerConfig()):
        self.config = config
        self.next_id = 1
        self.tracks: dict[int, Percept] = {}

    def update(self, percepts: list[Percept]) -> list[int]:
        assigned: list[int | None] = [None] * len(percepts)
        used: set[int] = set()
        if self.tracks:
            pairs = []
            for tid, last in self.tracks.items():
                for j, p in enumerate(percepts):
                    d = math.hypot(p.cx - last.cx, p.cy - last.cy)
                    if d <= self.config.gate_px:
                        pairs.append((d, tid, j))
            pairs.sort(key=lambda q: (q[0], q[1], q[2]))
            for d, tid, j in pairs:
                if tid in used or assigned[j] is not None:
                    continue
                used.add(tid)
                assigned[j] = tid
        new_tracks: dict[int, Percept] = {}
        for tid, last in self.tracks.items():
            if tid not in used:
                continue
            j = next(j for j, a in enumerate(assigned) if a == tid)
            new_tracks[tid] = percepts[j]
        for j, p in enumerate(percepts):
            tid = assigned[j]
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                assigned[j] = tid
            new_tracks[tid] = p
        self.tracks = new_tracks
        return [int(a) for a in assigned]  # type: ignore[arg-type]
