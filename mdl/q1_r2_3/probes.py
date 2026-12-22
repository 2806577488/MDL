"""Independent evaluation probe pools for Q1-R2.3 (canonical default camera)."""

from __future__ import annotations

import math
import random

import numpy as np

from ..r1.probes import ProbePool
from ..world import BG_RGB, COLOR_RGB
from .camera import CameraEnv, CameraObject, CameraScene, CameraState, project_scene
from .experience import NEW_BG, UNSEEN_BG
from .protocol import PROBE_BASE_SEEDS, PROBE_N_PER_COMBO, ZOOM_IN_FACTOR
from ..world import ALL_COMBOS, TRAIN_COMBOS

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("circle", "square", "triangle", "diamond")
PROBE_SUITE_NAMES = ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion")


def _background(meta: dict) -> tuple[int, int, int]:
    name = str(meta["background"])
    if name in BG_RGB:
        return tuple(int(c) for c in BG_RGB[name])
    if name in NEW_BG:
        return tuple(int(c) for c in NEW_BG[name])
    if name in UNSEEN_BG:
        return tuple(int(c) for c in UNSEEN_BG[name])
    raise KeyError(name)


def _make_probe_scene(
    rng: random.Random, *, color: str, shape: str, radius: int, angle: float,
    bg_name: str, bg_rgb, edge_position: bool = False, occlude: bool = False,
) -> CameraScene:
    margin = 1.3 * radius + 2.0
    lo, hi = 40.0 + margin, 120.0 - margin
    if edge_position:
        x = lo if rng.random() < 0.5 else hi
        y = lo if rng.random() < 0.5 else hi
    else:
        x = rng.uniform(lo, hi)
        y = rng.uniform(lo, hi)
    obj = CameraObject(
        shape=shape, color=color, radius=int(radius), x=float(x), y=float(y),
        angle=float(angle), rgb=tuple(int(c) for c in COLOR_RGB[color]),
    )
    occluders = []
    if occlude:
        side = 1 if rng.random() < 0.5 else -1
        w = max(1.5, 0.36 * radius)
        x0 = x + side * 0.18 * radius
        x1 = x + side * (0.18 * radius + 2.0 * w)
        xa, xb = sorted((x0, x1))
        ya, yb = y - 1.35 * radius, y + 1.35 * radius
        rgb = (152, 126, 94) if rng.random() < 0.5 else (104, 98, 88)
        occluders.append((
            int(max(0, min(159, round(xa)))), int(max(0, min(159, round(ya)))),
            int(max(1, min(160, round(xb)))), int(max(1, min(160, round(yb)))), rgb,
        ))
    return CameraScene(obj=obj, bg_name=bg_name, bg_rgb=tuple(int(c) for c in bg_rgb), occluders=occluders)


def _make_pool(
    name: str, seed: int, n_per_combo: int, *, radii=(5, 7, 9), angles=(0.0,),
    bg_mode: str = "standard", edge_position: bool = False, noise_sigma: float = 0.0,
    occlude: bool = False, view: str = "default", zoom: float = 0.75,
) -> ProbePool:
    rng = random.Random(seed)
    frames, meta = [], []
    for color in COLORS:
        for shape in SHAPES:
            for _ in range(n_per_combo):
                if bg_mode == "standard":
                    bg_name = rng.choice(("dark", "slate", "light"))
                    bg_rgb = None
                elif bg_mode == "novel":
                    bg_name = rng.choice(tuple(NEW_BG.keys()))
                    bg_rgb = NEW_BG[bg_name]
                elif bg_mode == "unseen":
                    bg_name = rng.choice(tuple(UNSEEN_BG.keys()))
                    bg_rgb = UNSEEN_BG[bg_name]
                else:
                    raise ValueError(bg_mode)
                if bg_rgb is None:
                    bg_rgb = BG_RGB[bg_name]
                radius = int(rng.choice(radii))
                angle = float(rng.choice(angles))
                scene = _make_probe_scene(
                    rng, color=color, shape=shape, radius=radius, angle=angle,
                    bg_name=bg_name, bg_rgb=bg_rgb, edge_position=edge_position, occlude=occlude,
                )
                if view == "default":
                    camera = CameraState()
                elif view == "zoomed":
                    camera = CameraState(
                        pan_x=(scene.obj.x - 80.0) / 40.0,
                        pan_y=(scene.obj.y - 80.0) / 40.0,
                        zoom=float(zoom),
                    )
                elif view == "oracle_fit":
                    _base_img, base_mask, _base_occ = project_scene(scene, CameraState())
                    ys0, xs0 = np.where(base_mask)
                    bbox_side = float(max(int(xs0.max() - xs0.min() + 1), int(ys0.max() - ys0.min() + 1)))
                    desired_span = max(10.0, min(80.0, bbox_side * 1.16))
                    zfit = 0.0 if desired_span >= 80.0 else math.log(80.0 / desired_span) / math.log(ZOOM_IN_FACTOR)
                    camera = CameraState(
                        pan_x=(scene.obj.x - 80.0) / 40.0,
                        pan_y=(scene.obj.y - 80.0) / 40.0,
                        zoom=float(min(1.0, max(0.0, zfit))),
                    )
                else:
                    raise ValueError(f"unknown probe view {view!r}")
                img, _mask, _occ = project_scene(scene, camera)
                if noise_sigma > 0:
                    nrng = np.random.default_rng(rng.getrandbits(32))
                    img = np.clip(img.astype(np.float32) + nrng.normal(0.0, float(noise_sigma), img.shape), 0, 255).astype(np.uint8)
                meta.append({
                    "color": color, "shape": shape, "combo": f"{color}_{shape}",
                    "radius": radius, "angle": angle, "background": bg_name,
                    "noise_sigma": float(noise_sigma), "occluded": bool(occlude),
                    "edge_position": bool(edge_position), "suite": name, "pool_index": len(frames),
                    "probe_view": view, "probe_zoom": float(zoom) if view == "zoomed" else 0.0,
                    "heldout_combo": bool((shape, color) not in set(TRAIN_COMBOS)),
                })
                frames.append(img)
    return ProbePool(name=name, frames=np.stack(frames, axis=0).astype(np.uint8), meta=meta)


def build_probe_pools(n_per_combo: int = PROBE_N_PER_COMBO, seed_offset: int = 0, *, view: str = "default", zoom: float = 0.75) -> dict[str, ProbePool]:
    s = {k: v + int(seed_offset) for k, v in PROBE_BASE_SEEDS.items()}
    return {
        "probe_fit": _make_pool("probe_fit", s["probe_fit"], n_per_combo, view=view, zoom=zoom),
        "base": _make_pool("base", s["base"], n_per_combo, view=view, zoom=zoom),
        "position": _make_pool("position", s["position"], n_per_combo, edge_position=True, view=view, zoom=zoom),
        "size": _make_pool("size", s["size"], n_per_combo, radii=(4, 6, 8, 10, 11), view=view, zoom=zoom),
        "rotation": _make_pool("rotation", s["rotation"], n_per_combo, angles=(-20.0, 20.0), view=view, zoom=zoom),
        "background": _make_pool("background", s["background"], n_per_combo, bg_mode="novel", view=view, zoom=zoom),
        "background_unseen": _make_pool("background_unseen", s["background_unseen"], n_per_combo, bg_mode="unseen", view=view, zoom=zoom),
        "noise": _make_pool("noise", s["noise"], n_per_combo, noise_sigma=8.0, view=view, zoom=zoom),
        "occlusion": _make_pool("occlusion", s["occlusion"], n_per_combo, occlude=True, view=view, zoom=zoom),
    }
