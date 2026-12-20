"""Q1-R2.1 evaluation probe pools (independent of all experience episodes)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from ..r1.probes import render_probe_frame, ProbePool
from ..world import COLOR_RGB, SHAPES, BG_RGB
from .experience import NEW_BG, UNSEEN_BG

COLORS = ("red", "blue", "green", "yellow")
SHAPES4 = tuple(SHAPES)
Q1_PROBE_SEEDS = {
    "probe_fit": 23001, "base": 23002, "position": 23003, "size": 23004,
    "rotation": 23005, "background": 23006, "background_unseen": 23007,
    "noise": 23008, "occlusion": 23009,
}


def _make(name: str, seed: int, n_per_combo: int, *, radii=(5, 7, 9), angles=(0.0,), bg_mode="standard", edge=False, noise=0.0, occlude=False) -> ProbePool:
    rng = random.Random(seed)
    frames, meta = [], []
    for color in COLORS:
        for shape in SHAPES4:
            for k in range(n_per_combo):
                if bg_mode == "standard":
                    bgn = rng.choice(("dark", "slate", "light"))
                    bgrgb = None
                elif bg_mode == "novel":
                    bgn = rng.choice(tuple(NEW_BG))
                    bgrgb = NEW_BG[bgn]
                elif bg_mode == "unseen":
                    bgn = rng.choice(tuple(UNSEEN_BG))
                    bgrgb = UNSEEN_BG[bgn]
                else:
                    raise ValueError(bg_mode)
                fr, m = render_probe_frame(
                    color, shape, int(rng.choice(radii)), rng=rng,
                    bg_name=bgn, bg_rgb=bgrgb,
                    angle=float(rng.choice(angles)), noise_sigma=float(noise),
                    occlude=occlude, edge_position=edge,
                )
                m.update({"suite": name, "pool_index": len(frames)})
                frames.append(fr)
                meta.append(m)
    return ProbePool(name=name, frames=np.stack(frames, axis=0).astype(np.uint8), meta=meta)


def build_q1_probe_pools(n_per_combo: int = 10, seed_offset: int = 0) -> dict[str, ProbePool]:
    s = {k: v + seed_offset for k, v in Q1_PROBE_SEEDS.items()}
    return {
        "probe_fit": _make("probe_fit", s["probe_fit"], n_per_combo),
        "base": _make("base", s["base"], n_per_combo),
        "position": _make("position", s["position"], n_per_combo, edge=True),
        "size": _make("size", s["size"], n_per_combo, radii=(4, 6, 8, 10, 11)),
        "rotation": _make("rotation", s["rotation"], n_per_combo, angles=(-20.0, 20.0)),
        "background": _make("background", s["background"], n_per_combo, bg_mode="novel"),
        "background_unseen": _make("background_unseen", s["background_unseen"], n_per_combo, bg_mode="unseen"),
        "noise": _make("noise", s["noise"], n_per_combo, noise=8.0),
        "occlusion": _make("occlusion", s["occlusion"], n_per_combo, occlude=True),
    }


Q1_TEST_SUITES = ("base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion")
Q1_PRIMARY_SUITES = ("base", "background", "size", "position")


def pool_frames(pools: dict[str, ProbePool], names=None) -> tuple[list[str], np.ndarray]:
    names = list(pools) if names is None else list(names)
    return names, np.concatenate([pools[n].frames for n in names], axis=0)
