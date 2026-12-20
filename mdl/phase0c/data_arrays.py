"""In-memory arrays for Phase 0C data (numpy; no torch import here)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..dataset import load_split
from ..perception import load_rgb


@dataclass
class LoadedSplit:
    name: str
    frames: np.ndarray  # (N,H,W,3) uint8
    sensors: np.ndarray  # (N,3) float32: effector x, effector y, holding
    cur: np.ndarray  # (T,) int64 frame index at t
    nxt: np.ndarray  # (T,) int64 frame index at t+1
    actions: np.ndarray  # (T,8) float32 one-hot
    episodes: list[dict] = field(default_factory=list)  # id,start,n_frames,actions_idx,holding...
    has_holding: bool = True

    def __len__(self) -> int:
        return int(self.cur.shape[0])


def load_split_arrays(split_dir: str | Path, name: str) -> LoadedSplit:
    eps = load_split(split_dir)
    frames: list[np.ndarray] = []
    sensors: list[list[float]] = []
    cur: list[int] = []
    nxt: list[int] = []
    actions: list[np.ndarray] = []
    episodes: list[dict] = []
    has_holding = True
    for ep in eps:
        start = len(frames)
        holdings = ep.get("holdings", [None] * len(ep["frames"]))
        if any(h is None for h in holdings):
            has_holding = False
            holdings = [0 if h is None else h for h in holdings]
        for fp, eff, hold in zip(ep["frames"], ep["sensors"], holdings):
            frames.append(load_rgb(fp))
            sensors.append([float(eff[0]), float(eff[1]), float(hold)])
        actions_idx = []
        for t, a in enumerate(ep["actions"]):
            cur.append(start + t)
            nxt.append(start + t + 1)
            actions.append(np.asarray(a, dtype=np.float32))
            actions_idx.append(int(np.argmax(a)))
        episodes.append(
            {
                "episode_id": ep["episode_id"],
                "start": start,
                "n_frames": len(ep["frames"]),
                "action_ids": actions_idx,
            }
        )
    if not frames:
        raise ValueError(f"empty split: {split_dir}")
    return LoadedSplit(
        name=name,
        frames=np.stack(frames, axis=0),
        sensors=np.asarray(sensors, dtype=np.float32),
        cur=np.asarray(cur, dtype=np.int64),
        nxt=np.asarray(nxt, dtype=np.int64),
        actions=np.stack(actions, axis=0) if actions else np.zeros((0, 8), dtype=np.float32),
        episodes=episodes,
        has_holding=has_holding,
    )


def concat_loaded(parts: list[LoadedSplit], name: str) -> LoadedSplit:
    offset = 0
    frames, sensors, cur, nxt, actions, episodes = [], [], [], [], [], []
    for part in parts:
        frames.append(part.frames)
        sensors.append(part.sensors)
        cur.append(part.cur + offset)
        nxt.append(part.nxt + offset)
        actions.append(part.actions)
        for ep in part.episodes:
            e = dict(ep)
            e["start"] = ep["start"] + offset
            e["source"] = part.name
            episodes.append(e)
        offset += part.frames.shape[0]
    return LoadedSplit(
        name=name,
        frames=np.concatenate(frames, axis=0),
        sensors=np.concatenate(sensors, axis=0),
        cur=np.concatenate(cur, axis=0),
        nxt=np.concatenate(nxt, axis=0),
        actions=np.concatenate(actions, axis=0),
        episodes=episodes,
        has_holding=all(p.has_holding for p in parts),
    )


def slice_episodes(part: LoadedSplit, episode_indices: list[int], name: str) -> LoadedSplit:
    """A small subset of episodes, re-indexed (for quick evaluation / tests)."""
    frames_l, sensors_l, cur_l, nxt_l, actions_l, eps = [], [], [], [], [], []
    offset = 0
    for i in episode_indices:
        ep = part.episodes[i]
        s, n = ep["start"], ep["n_frames"]
        frames_l.append(part.frames[s : s + n])
        sensors_l.append(part.sensors[s : s + n])
        cur_l.append(np.arange(0, n - 1, dtype=np.int64) + offset)
        nxt_l.append(np.arange(1, n, dtype=np.int64) + offset)
        # find transitions belonging to this episode via cur range
        sel = (part.cur >= s) & (part.cur < s + n - 1)
        actions_l.append(part.actions[sel])
        e = dict(ep)
        e["start"] = offset
        eps.append(e)
        offset += n
    return LoadedSplit(
        name=name,
        frames=np.concatenate(frames_l, axis=0),
        sensors=np.concatenate(sensors_l, axis=0),
        cur=np.concatenate(cur_l, axis=0),
        nxt=np.concatenate(nxt_l, axis=0),
        actions=np.concatenate(actions_l, axis=0),
        episodes=eps,
        has_holding=part.has_holding,
    )
