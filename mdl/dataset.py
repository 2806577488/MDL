"""Helpers for reading the *visible* dataset tree.  No oracle access here."""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_spec(visible_dir: str | Path) -> dict:
    with (Path(visible_dir) / "spec.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split(split_dir: str | Path) -> list[dict]:
    """Return episodes as ordered frame paths, effector sensors and actions.

    Only keys present in the visible dataset are read.
    """
    split_dir = Path(split_dir)
    rows = read_jsonl(split_dir / "transitions.jsonl")
    episodes: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        ep = row["episode_id"]
        if ep not in episodes:
            episodes[ep] = []
            order.append(ep)
        episodes[ep].append(row)
    out = []
    for ep in order:
        rows = sorted(episodes[ep], key=lambda r: r["step"])
        frames = [split_dir / rows[0]["observation"]]
        sensors = [rows[0]["sensors"]["effector"]]
        holdings = [rows[0]["sensors"].get("holding")]  # None for v0.1 data
        actions = []
        for r in rows:
            frames.append(split_dir / r["next_observation"])
            sensors.append(r["next_sensors"]["effector"])
            holdings.append(r["next_sensors"].get("holding"))
            actions.append(r["action"])
        out.append(
            {
                "episode_id": ep,
                "frames": frames,
                "sensors": sensors,
                "holdings": holdings,
                "actions": actions,
            }
        )
    return out
