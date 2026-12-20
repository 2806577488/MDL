"""R2 evaluation probe pools rendered from the preserved 2-D world.

Only raw frames + oracle metadata are produced here.  Oracle labels are used
solely by evaluation/linear readouts; no learner receives them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from ..world import BG_RGB, COLOR_RGB, SHAPES, World, WorldObject, center_bounds

R1_COLORS = ("red", "blue", "green", "yellow")
R1_SHAPES = SHAPES  # circle, square, triangle, diamond
NOVEL_BG_RGB = {
    "teal": (22, 86, 92),
    "sand": (196, 176, 132),
    "plum": (92, 34, 82),
}
NOVEL_COLOR_RGB = {
    "purple": (150, 62, 180),
    "cyan": (50, 180, 196),
    "orange": (238, 132, 40),
    "magenta": (212, 70, 140),
}
NOVEL_SHAPES = ("cross", "hexagon")
OCCLUDER_RGB = (152, 126, 94)
PROBE_SEEDS = {
    "probe_fit": 9301,
    "base": 9302,
    "position": 9303,
    "size": 9304,
    "rotation": 9305,
    "background": 9306,
    "noise": 9307,
    "occlusion": 9308,
    "novel_color": 9309,
    "novel_shape": 9310,
}
PROBE_SUITES = (
    "base",
    "position",
    "size",
    "rotation",
    "background",
    "noise",
    "occlusion",
)


@dataclass
class ProbePool:
    name: str
    frames: np.ndarray  # (N, 80, 80, 3) uint8
    meta: list[dict]

    def __len__(self) -> int:
        return int(len(self.meta))


def _occluder_for_object(rng: random.Random, x: float, y: float, radius: float):
    """Return one vertical bar covering roughly a quarter-to-third of an object."""
    side = 1 if rng.random() < 0.5 else -1
    w = max(1.5, 0.36 * radius)
    x0 = x + side * 0.18 * radius
    x1 = x + side * (0.18 * radius + 2.0 * w)
    xa, xb = sorted((x0, x1))
    ya, yb = y - 1.35 * radius, y + 1.35 * radius
    rgb = OCCLUDER_RGB if rng.random() < 0.5 else (104, 98, 88)
    return (int(max(0, min(79, round(xa)))), int(max(0, min(79, round(ya)))), int(max(0, min(80, round(xb)))), int(max(0, min(80, round(yb)))), rgb)


def render_probe_frame(
    color_name: str | None,
    shape_name: str,
    radius: int,
    *,
    rng: random.Random,
    color_rgb: tuple[int, int, int] | None = None,
    bg_name: str = "dark",
    bg_rgb: tuple[int, int, int] | None = None,
    angle: float = 0.0,
    noise_sigma: float = 0.0,
    occlude: bool = False,
    edge_position: bool = False,
) -> tuple[np.ndarray, dict]:
    """Render one probe frame; return uint8 image and oracle-only metadata."""
    if color_rgb is None:
        if color_name is None:
            raise ValueError("color_name or color_rgb is required")
        color_rgb = COLOR_RGB[color_name]
    if bg_rgb is None:
        bg_rgb = BG_RGB.get(bg_name, bg_name)
    lo, hi = center_bounds(radius)
    if edge_position:
        # Near-corner positions inside the valid margin.
        x = lo if rng.random() < 0.5 else hi
        y = lo if rng.random() < 0.5 else hi
    else:
        x = rng.uniform(lo, hi)
        y = rng.uniform(lo, hi)
    obj = WorldObject(
        track_id=0,
        shape=shape_name,
        color=color_name or "novel",
        radius=int(radius),
        x=float(x),
        y=float(y),
        rgb=tuple(int(c) for c in color_rgb),
        angle=float(angle),
    )
    occluders = []
    if occlude:
        occluders.append(_occluder_for_object(rng, x, y, radius))
    w = World(
        objects=[obj],
        fx=40.0,
        fy=40.0,
        attached=None,
        bg_name=bg_name,
        bg_rgb=tuple(int(c) for c in bg_rgb),
        occluders=occluders,
    )
    frame = w.render()
    if noise_sigma > 0:
        r = np.random.default_rng(rng.getrandbits(32))
        frame = np.clip(frame.astype(np.float32) + r.normal(0.0, noise_sigma, frame.shape), 0, 255).astype(np.uint8)
    meta = {
        "color": color_name,
        "shape": shape_name,
        "combo": f"{color_name}_{shape_name}",
        "radius": int(radius),
        "angle": float(angle),
        "background": bg_name if bg_rgb is None else str(bg_name),
        "noise_sigma": float(noise_sigma),
        "occluded": bool(occlude),
        "edge_position": bool(edge_position),
    }
    return frame, meta


def _make_pool(name: str, seed: int, *, colors=("red", "blue", "green", "yellow"), shapes=R1_SHAPES, novel_color_rgb=None, n_per_combo=10, radius_choices=(5, 7, 9), bg_names=("dark", "slate", "light"), novel_bg=False, angle_choices=(0.0,), noise_sigma=0.0, occlude=False, edge_position=False, noise_mode=None) -> ProbePool:
    rng = random.Random(seed)
    frames, meta = [], []
    for ci, color in enumerate(colors):
        for si, shape in enumerate(shapes):
            for k in range(n_per_combo):
                radius = int(rng.choice(radius_choices))
                angle = float(rng.choice(angle_choices))
                if novel_bg:
                    bgn = rng.choice(tuple(NOVEL_BG_RGB))
                    bg_rgb = NOVEL_BG_RGB[bgn]
                else:
                    bgn = rng.choice(bg_names)
                    bg_rgb = None
                ns = float(noise_sigma)
                if noise_mode == "noise":
                    ns = 8.0
                rgb = None
                if novel_color_rgb is not None:
                    rgb = novel_color_rgb[color]
                frame, m = render_probe_frame(
                    color,
                    shape,
                    radius,
                    rng=rng,
                    color_rgb=rgb,
                    bg_name=bgn,
                    bg_rgb=bg_rgb,
                    angle=angle,
                    noise_sigma=ns,
                    occlude=occlude,
                    edge_position=edge_position,
                )
                m.update({"suite": name, "pool_index": len(frames)})
                frames.append(frame)
                meta.append(m)
    return ProbePool(name=name, frames=np.stack(frames, axis=0).astype(np.uint8), meta=meta)


def build_probe_pools(n_per_combo: int = 10, seed_offset: int = 0) -> dict[str, ProbePool]:
    """Fixed, deterministic R2 probe suites (separate seeds from experience bank)."""
    pools = {}
    pools["probe_fit"] = _make_pool("probe_fit", PROBE_SEEDS["probe_fit"] + seed_offset, n_per_combo=n_per_combo)
    pools["base"] = _make_pool("base", PROBE_SEEDS["base"] + seed_offset, n_per_combo=n_per_combo)
    pools["position"] = _make_pool(
        "position", PROBE_SEEDS["position"] + seed_offset, n_per_combo=n_per_combo, edge_position=True
    )
    pools["size"] = _make_pool(
        "size", PROBE_SEEDS["size"] + seed_offset, n_per_combo=n_per_combo, radius_choices=(4, 6, 8, 10, 11)
    )
    pools["rotation"] = _make_pool(
        "rotation", PROBE_SEEDS["rotation"] + seed_offset, n_per_combo=n_per_combo, angle_choices=(-20.0, 20.0)
    )
    pools["background"] = _make_pool(
        "background", PROBE_SEEDS["background"] + seed_offset, n_per_combo=n_per_combo, novel_bg=True
    )
    pools["noise"] = _make_pool(
        "noise", PROBE_SEEDS["noise"] + seed_offset, n_per_combo=n_per_combo, noise_mode="noise"
    )
    pools["occlusion"] = _make_pool(
        "occlusion", PROBE_SEEDS["occlusion"] + seed_offset, n_per_combo=n_per_combo, occlude=True
    )
    pools["novel_color"] = _make_pool(
        "novel_color",
        PROBE_SEEDS["novel_color"] + seed_offset,
        colors=tuple(NOVEL_COLOR_RGB),
        shapes=("circle", "square", "triangle", "diamond"),
        novel_color_rgb=NOVEL_COLOR_RGB,
        n_per_combo=n_per_combo,
    )
    pools["novel_shape"] = _make_pool(
        "novel_shape",
        PROBE_SEEDS["novel_shape"] + seed_offset,
        colors=("red", "blue", "green", "yellow"),
        shapes=NOVEL_SHAPES,
        n_per_combo=n_per_combo,
        radius_choices=(5, 7, 9),
    )
    return pools


def pool_arrays(pools: dict[str, ProbePool], names=None) -> tuple[list[str], np.ndarray]:
    """Stack selected probe pools into one uint8 tensor array, preserving order."""
    names = list(pools) if names is None else list(names)
    frames = np.concatenate([pools[n].frames for n in names], axis=0)
    return names, frames
