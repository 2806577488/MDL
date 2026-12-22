"""Supplementary Task 5 object-instance continuity probes across camera views.

This is a post-freeze supplementary evaluation of the already-trained Test
encoders (no training, no controller change, not used for any threshold).
"""

from __future__ import annotations

import random

import numpy as np

from ..q1_r2_3.camera import CameraState, project_scene
from ..q1_r2_3.experience import NEW_BG
from ..q1_r2_3.probes import COLORS, SHAPES, _make_probe_scene
from ..world import BG_RGB, COLOR_RGB


def build_continuity_probes(seed: int = 48001, n_per_combo: int = 4, views: int = 3) -> dict:
    rng = random.Random(int(seed))
    frames, meta = [], []
    for color in COLORS:
        for shape in SHAPES:
            for inst in range(n_per_combo):
                radius = int(rng.choice((5, 7, 9)))
                angle = float(rng.choice((0.0, 30.0, 60.0, 90.0)))
                obj_id = f"{color}_{shape}_{inst}"
                for v in range(views):
                    bg_name = rng.choice(("dark", "slate", "light", "teal", "sand", "plum"))
                    bg_rgb = BG_RGB[bg_name] if bg_name in BG_RGB else NEW_BG[bg_name]
                    scene = _make_probe_scene(
                        rng, color=color, shape=shape, radius=radius, angle=angle,
                        bg_name=bg_name, bg_rgb=bg_rgb, edge_position=False, occlude=False,
                    )
                    o = scene.obj
                    z = (0.35, 0.65, 0.9)[v % 3]
                    jx, jy = rng.choice(((-0.15, 0.1), (0.15, -0.1), (0.05, 0.15), (-0.1, -0.15)))
                    cam = CameraState(pan_x=(o.x - 80.0) / 40.0 + jx, pan_y=(o.y - 80.0) / 40.0 + jy, zoom=z)
                    img, _mask, _occ = project_scene(scene, cam)
                    frames.append(img)
                    meta.append({"instance_id": obj_id, "shape": shape, "color": color,
                                 "radius": radius, "angle": angle, "view": v, "background": bg_name,
                                 "camera_state": cam.to_dict()})
    return {"frames": np.stack(frames).astype(np.uint8), "meta": meta}


def continuity_metrics(emb: np.ndarray, meta: list[dict]) -> dict:
    """Nearest-neighbour identity continuity across view/background changes."""
    x = np.asarray(emb, dtype=np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(axis=1)
    ids = [m["instance_id"] for m in meta]
    same = np.array([ids[i] == ids[int(j)] for i, j in enumerate(nn)], dtype=bool)
    # hard distractors: other instances with the same (shape,color) pair
    hard_ok = []
    for i, m in enumerate(meta):
        mask = np.array([(k != i and ids[k] != ids[i] and meta[k]["shape"] == m["shape"] and meta[k]["color"] == m["color"]) for k in range(len(meta))])
        if mask.any():
            hard_ok.append(bool(ids[int(np.argmax(np.where(mask, sim[i], -np.inf)))] == ids[i]))
        else:
            hard_ok.append(True)
    return {
        "n_frames": len(ids), "n_instances": len(set(ids)),
        "top1_same_instance": round(float(same.mean()), 4),
        "top1_chance": round(1.0 / (len(set(ids)) - 1), 4),
        "top1_same_instance_hard_distractors": round(float(np.mean(hard_ok)), 4),
        "top1_same_instance_count": int(same.sum()),
    }
