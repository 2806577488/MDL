"""Label-free perception front-end for the visible RGB frames.

This is a *hand-designed baseline*, not a learned visual encoder.  It uses no
oracle information: the background is estimated from frame borders, foreground
is defined by colour distance, objects are connected components, and a shape
is a contrast-normalised, position/size-invariant silhouette descriptor.

The baseline intentionally fixes the perceptual axes (colour, silhouette shape,
size, position).  It therefore validates the benchmark and pipeline only; it
does not show that a system discovers these axes by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


@dataclass
class Percept:
    cx: float
    cy: float
    area: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 inclusive (pixels)
    color: np.ndarray  # (3,) float32, median RGB
    shape: np.ndarray  # (S*S,) float32 in [0,1], flattened normalized silhouette
    equivalent_radius: float  # sqrt(area / pi), a continuous size feature


@dataclass(frozen=True)
class PerceptionConfig:
    fg_threshold: float = 25.0
    min_area: int = 6
    descriptor_size: int = 16


def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def estimate_background(img: np.ndarray) -> np.ndarray:
    """Median colour of the outermost 1-pixel border.  Objects keep a margin."""
    border = np.concatenate(
        [img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]], axis=0
    )
    return np.median(border.astype(np.float32), axis=0)


def _components(fg: np.ndarray) -> list[list[tuple[int, int]]]:
    """4-connected components of a boolean mask (returns pixel coordinate lists)."""
    H, W = fg.shape
    visited = np.zeros_like(fg, dtype=bool)
    flat = fg.ravel()
    comps: list[list[tuple[int, int]]] = []
    for start in np.flatnonzero(flat):
        if visited.flat[start]:
            continue
        visited.flat[start] = True
        stack = [int(start)]
        pix: list[int] = []
        while stack:
            p = stack.pop()
            pix.append(p)
            y, x = divmod(p, W)
            if y > 0:
                q = p - W
                if flat[q] and not visited.flat[q]:
                    visited.flat[q] = True
                    stack.append(q)
            if y + 1 < H:
                q = p + W
                if flat[q] and not visited.flat[q]:
                    visited.flat[q] = True
                    stack.append(q)
            if x > 0:
                q = p - 1
                if flat[q] and not visited.flat[q]:
                    visited.flat[q] = True
                    stack.append(q)
            if x + 1 < W:
                q = p + 1
                if flat[q] and not visited.flat[q]:
                    visited.flat[q] = True
                    stack.append(q)
        comps.append([divmod(int(p), W) for p in pix])
    return comps


def detect_objects(img: np.ndarray, cfg: PerceptionConfig = PerceptionConfig()) -> list[Percept]:
    """Detect object candidates in one RGB frame.  Deterministic, no labels."""
    img = np.asarray(img)
    bg = estimate_background(img)
    diff = img.astype(np.float32) - bg[None, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    fg = dist > cfg.fg_threshold
    H, W = fg.shape
    out: list[Percept] = []
    S = cfg.descriptor_size
    for pix in _components(fg):
        area = len(pix)
        if area < cfg.min_area:
            continue
        ys = np.fromiter((p[0] for p in pix), dtype=np.int32, count=area)
        xs = np.fromiter((p[1] for p in pix), dtype=np.int32, count=area)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        crop = fg[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
        im = Image.fromarray(crop, mode="L").resize((S, S), resample=Image.Resampling.BOX)
        shape = (np.asarray(im, dtype=np.float32) / 255.0).reshape(-1).copy()
        color = np.median(img[ys, xs].astype(np.float32), axis=0)
        out.append(
            Percept(
                cx=float(xs.mean()),
                cy=float(ys.mean()),
                area=area,
                bbox=(x0, y0, x1, y1),
                color=color.astype(np.float32),
                shape=shape,
                equivalent_radius=float(np.sqrt(area / np.pi)),
            )
        )
    out.sort(key=lambda p: (round(p.cy, 3), round(p.cx, 3)))
    return out
