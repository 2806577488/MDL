"""R2.4 independent probes: Full Frame, Canonical Object, and a shape-roll functional task."""

from __future__ import annotations

import random

import numpy as np

from ..q1_r2_2.regions import _crop_square
from ..q1_r2_3.camera import CameraEnv, CameraObject, CameraScene, CameraState, project_scene
from ..q1_r2_3.experience import NEW_BG, UNSEEN_BG
from ..q1_r2_3.probes import COLORS, SHAPES, _background, _make_probe_scene
from ..r1.probes import ProbePool
from ..world import BG_RGB, COLOR_RGB
from .protocol import (
    PROBE_BASE_SEEDS, PROBE_N_PER_COMBO, FUNCTIONAL_FIT_BASE, FUNCTIONAL_TEST_BASE,
)

ROLL_BY_SHAPE = {"circle": "6", "square": "2", "triangle": "3", "diamond": "4"}
ROLL_CLASSES = ("2", "3", "4", "6")
PROBE_NAMES = ("probe_fit", "base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion")


def _make_pool_r24(name: str, seed: int, n_per_combo: int, *, radii=(5, 7, 9), angles=(0.0,),
                   bg_mode="standard", edge_position=False, noise_sigma=0.0, occlude=False) -> tuple[ProbePool, ProbePool]:
    rng = random.Random(seed)
    full_frames, canonical_frames, meta = [], [], []
    for color in COLORS:
        for shape in SHAPES:
            for _ in range(n_per_combo):
                if bg_mode == "standard":
                    bg_name = rng.choice(("dark", "slate", "light")); bg_rgb = BG_RGB[bg_name]
                elif bg_mode == "novel":
                    bg_name = rng.choice(tuple(NEW_BG.keys())); bg_rgb = NEW_BG[bg_name]
                elif bg_mode == "unseen":
                    bg_name = rng.choice(tuple(UNSEEN_BG.keys())); bg_rgb = UNSEEN_BG[bg_name]
                else:
                    raise ValueError(bg_mode)
                radius = int(rng.choice(radii)); angle = float(rng.choice(angles))
                scene = _make_probe_scene(
                    rng, color=color, shape=shape, radius=radius, angle=angle,
                    bg_name=bg_name, bg_rgb=bg_rgb, edge_position=edge_position, occlude=occlude,
                )
                full, obj_mask, _occ = project_scene(scene, CameraState())
                if noise_sigma > 0:
                    nrng = np.random.default_rng(rng.getrandbits(32))
                    full = np.clip(full.astype(np.float32) + nrng.normal(0.0, float(noise_sigma), full.shape), 0, 255).astype(np.uint8)
                canonical = _crop_square(full, obj_mask, out_size=80, pad_scale=1.16).astype(np.uint8)
                m = {
                    "color": color, "shape": shape, "combo": f"{color}_{shape}",
                    "radius": radius, "angle": angle, "background": bg_name,
                    "noise_sigma": float(noise_sigma), "occluded": bool(occlude),
                    "edge_position": bool(edge_position), "suite": name, "pool_index": len(full_frames),
                    "roll_class": ROLL_BY_SHAPE[shape],
                }
                meta.append(m); full_frames.append(full.copy()); canonical_frames.append(canonical)
    full_pool = ProbePool(name=f"{name}_full", frames=np.stack(full_frames).astype(np.uint8), meta=list(meta))
    canon_pool = ProbePool(name=f"{name}_canonical", frames=np.stack(canonical_frames).astype(np.uint8), meta=list(meta))
    return full_pool, canon_pool


def build_probe_views(n_per_combo: int = PROBE_N_PER_COMBO, seed_offset: int = 0) -> tuple[dict[str, ProbePool], dict[str, ProbePool]]:
    """Same independent objects/conditions, two evaluation views: full 80x80 or oracle-crop standardized."""
    s = {k: v + int(seed_offset) for k, v in PROBE_BASE_SEEDS.items()}
    specs = {
        "probe_fit": {}, "base": {}, "position": {"edge_position": True},
        "size": {"radii": (4, 6, 8, 10, 11)},
        "rotation": {"angles": (-20.0, 20.0)},
        "background": {"bg_mode": "novel"},
        "background_unseen": {"bg_mode": "unseen"},
        "noise": {"noise_sigma": 8.0},
        "occlusion": {"occlude": True},
    }
    full, canon = {}, {}
    for name in PROBE_NAMES:
        fp, cp = _make_pool_r24(name, s[name], n_per_combo, **specs[name])
        full[name] = fp; canon[name] = cp
    return full, canon


def _functional_pool(name: str, seed: int, n_per_combo: int, *, test_view: bool) -> ProbePool:
    rng = random.Random(int(seed))
    frames, meta = [], []
    zooms = (0.35, 0.6, 0.85)
    jitters = ((0.14, -0.10), (-0.16, 0.12), (0.10, 0.16), (-0.12, -0.14))
    for color in COLORS:
        for shape in SHAPES:
            for _ in range(n_per_combo):
                radius = int(rng.choice((5, 7, 9)))
                angle = float(rng.choice((0.0, 30.0, 60.0, 90.0)))
                if test_view:
                    bg_name = rng.choice(tuple(UNSEEN_BG.keys())); bg_rgb = UNSEEN_BG[bg_name]
                else:
                    bg_name = rng.choice(("dark", "slate", "light")); bg_rgb = BG_RGB[bg_name]
                scene = _make_probe_scene(
                    rng, color=color, shape=shape, radius=radius, angle=angle,
                    bg_name=bg_name, bg_rgb=bg_rgb, edge_position=False, occlude=False,
                )
                if test_view:
                    # Unseen combinations of zoom and object-relative pan offsets.
                    z = float(zooms[len(frames) % len(zooms)])
                    jx, jy = jitters[(len(frames) // len(zooms)) % len(jitters)]
                    o = scene.obj
                    cam = CameraState(
                        pan_x=(o.x - 80.0) / 40.0 + jx,
                        pan_y=(o.y - 80.0) / 40.0 + jy,
                        zoom=z,
                    )
                else:
                    cam = CameraState()
                img, mask, _occ = project_scene(scene, cam)
                meta.append({
                    "color": color, "shape": shape, "combo": f"{color}_{shape}", "radius": radius,
                    "angle": angle, "background": bg_name, "suite": name, "pool_index": len(frames),
                    "roll_class": ROLL_BY_SHAPE[shape], "heldout_combo": False,
                    "camera_state": cam.to_dict(), "test_view": bool(test_view),
                    "noise_sigma": 0.0, "occluded": False,
                })
                frames.append(img)
    return ProbePool(name=name, frames=np.stack(frames).astype(np.uint8), meta=meta)


def build_functional_pools(n_per_combo: int = PROBE_N_PER_COMBO, seed_offset: int = 0) -> tuple[ProbePool, ProbePool]:
    """Shape-related roll-category readout: fit on standard full views, test on unseen pan/zoom + new backgrounds."""
    fit = _functional_pool("functional_fit", FUNCTIONAL_FIT_BASE + int(seed_offset), n_per_combo, test_view=False)
    test = _functional_pool("functional_test", FUNCTIONAL_TEST_BASE + int(seed_offset), n_per_combo, test_view=True)
    return fit, test
