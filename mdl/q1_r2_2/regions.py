"""Input-region operations for Q1-R2.2 conditions A/B/C.

Only ``oracle_crop_frame`` and ``oracle_probe_mask`` read hidden truth.  They are
restricted to the B diagnostic.  ``CTF-1`` reads only learner-visible pixels and
previous learner-visible masks; it is an explicit engineering-prior region
proposer, not a learned object-discovery network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image

from ..q1.experience import NEW_BG, UNSEEN_BG
from ..world import BG_RGB, COLOR_RGB, shape_mask


def mask_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _crop_square(
    frame: np.ndarray,
    mask: np.ndarray,
    out_size: int = 80,
    pad_scale: float = 1.16,
) -> np.ndarray:
    """Square crop around the mask's tight bbox (per-frame, no state)."""
    bbox = mask_bbox(mask)
    h, w = frame.shape[:2]
    if bbox is None:
        return np.asarray(Image.fromarray(frame).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)
    x0, y0, x1, y1 = bbox
    side = int(math.ceil(max(x1 - x0, y1 - y0) * float(pad_scale)))
    side = max(2, min(side, max(h, w)))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    sx0 = int(round(cx - side / 2.0))
    sy0 = int(round(cy - side / 2.0))
    # Shift the window rather than shrinking it when it extends beyond the canvas.
    sx0 = max(0, min(sx0, w - side))
    sy0 = max(0, min(sy0, h - side))
    crop = frame[sy0:sy0 + side, sx0:sx0 + side]
    if crop.shape[1] != side:
        pad = np.zeros((side, side, 3), dtype=np.uint8)
        pad[:crop.shape[0], :crop.shape[1]] = crop
        crop = pad
    res = Image.fromarray(np.ascontiguousarray(crop)).resize((out_size, out_size), Image.BILINEAR)
    return np.asarray(res, dtype=np.uint8)


def oracle_truth_mask(truth_step: dict) -> np.ndarray:
    objs = truth_step.get("objects", [])
    if len(objs) != 1:
        raise ValueError(f"expected exactly one oracle object, got {len(objs)}")
    o = objs[0]
    return shape_mask(str(o["shape"]), float(o["radius"]), float(o["x"]), float(o["y"]), float(o.get("angle", 0.0)))


def oracle_crop_frame(frame: np.ndarray, truth_step: dict, out_size: int = 80, pad_scale: float = 1.16) -> np.ndarray:
    """Oracle-assisted crop for condition B ONLY (diagnostic, never a learner input)."""
    return _crop_square(frame, oracle_truth_mask(truth_step), out_size=out_size, pad_scale=pad_scale)


_PROBE_BG = {**BG_RGB, **NEW_BG, **UNSEEN_BG}


def oracle_probe_mask(frame: np.ndarray, meta: dict) -> np.ndarray:
    """Oracle-only visible-object mask for evaluation probe scoring.

    Uses the known RGB seed of the rendered probe and rejects occluders/noise by
    a generous max-channel colour proximity threshold.  Never given to A/B/C
    learners; used only by the evaluator to score region IoU/recall.
    """
    rgb = np.asarray(COLOR_RGB[meta["color"]], dtype=np.float32)
    delta = np.abs(frame.astype(np.float32) - rgb[None, None, :]).max(axis=2)
    return delta <= 48.0


def oracle_crop_probe_frame(frame: np.ndarray, meta: dict, out_size: int = 80) -> np.ndarray:
    return _crop_square(frame, oracle_probe_mask(frame, meta), out_size=out_size, pad_scale=1.16)


def _dilate(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="edge")
    return p[1:-1, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, 1:-1] | p[2:, 1:-1]


def _erode(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="edge")
    return p[1:-1, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1]


def _open_close(mask: np.ndarray) -> np.ndarray:
    # Opening removes isolated pixels; closing fills one-pixel gaps/notches.
    return _erode(_dilate(_dilate(_erode(mask))))


def _components(mask: np.ndarray) -> list[tuple[np.ndarray, int]]:
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[np.ndarray, int]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            pts = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            cm = np.zeros((h, w), dtype=bool)
            ys = np.asarray([p[0] for p in pts]); xs = np.asarray([p[1] for p in pts])
            cm[ys, xs] = True
            comps.append((cm, len(pts)))
    return comps


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 0.0


@dataclass
class RegionProposal:
    mask: np.ndarray
    bbox: Optional[tuple[int, int, int, int]]
    crop: np.ndarray
    candidate_count: int
    valid: bool
    selection: str


def ctf_propose_frame(
    frame: np.ndarray,
    *,
    prev_mask: Optional[np.ndarray] = None,
    prev_frame: Optional[np.ndarray] = None,
    tau: float = 25.0,
    min_area: int = 12,
    out_size: int = 80,
    pad_scale: float = 1.16,
) -> RegionProposal:
    """CTF-1 causal temporal foreground region proposer (engineering prior).

    Reads only the current learner-visible frame, optional previous visible
    frame/mask.  No oracle, labels, shape names or object identities.
    """
    f = frame.astype(np.float32)
    border = np.concatenate([
        f[:2].reshape(-1, 3), f[-2:].reshape(-1, 3),
        f[:, :2].reshape(-1, 3), f[:, -2:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    fg = np.abs(f - bg[None, None, :]).max(axis=2) > float(tau)
    fg = _open_close(fg)
    comps = [(m, a) for m, a in _components(fg) if a >= int(min_area)]
    if not comps:
        crop = _crop_square(frame, np.zeros(fg.shape, dtype=bool), out_size=out_size, pad_scale=pad_scale)
        return RegionProposal(mask=np.zeros(fg.shape, dtype=bool), bbox=None, crop=crop, candidate_count=0, valid=False, selection="fallback_full")
    if prev_mask is not None and len(comps) > 1:
        motion = None
        if prev_frame is not None:
            motion = np.abs(f - prev_frame.astype(np.float32)).max(axis=2) > 12.0
        def score(item):
            m, a = item
            s = 0.7 * _iou(m, prev_mask)
            if motion is not None:
                s += 0.3 * _iou(m, motion)
            return (s, a)
        chosen, _ = max(comps, key=score)
        selection = "temporal_continuity"
    else:
        chosen, _ = max(comps, key=lambda item: item[1])
        selection = "largest_component"
    crop = _crop_square(frame, chosen, out_size=out_size, pad_scale=pad_scale)
    return RegionProposal(mask=chosen, bbox=mask_bbox(chosen), crop=crop, candidate_count=len(comps), valid=True, selection=selection)


def ctf_crop_episode(episode: dict, *, out_size: int = 80) -> tuple[list[np.ndarray], list[RegionProposal]]:
    """Run CTF-1 through one continuous episode using only learner visible fields."""
    frames = np.asarray(episode["frames"], dtype=np.uint8)
    crops: list[np.ndarray] = []
    proposals: list[RegionProposal] = []
    prev_mask = None
    prev_frame = None
    for t in range(len(frames)):
        p = ctf_propose_frame(frames[t], prev_mask=prev_mask, prev_frame=prev_frame, out_size=out_size)
        crops.append(p.crop)
        proposals.append(p)
        prev_mask = p.mask if p.valid else prev_mask
        prev_frame = frames[t]
    return crops, proposals


def ctf_crop_frame(frame: np.ndarray, *, out_size: int = 80) -> RegionProposal:
    """Single-frame CTF-1 proposal used for independent probe evaluation."""
    return ctf_propose_frame(frame, prev_mask=None, prev_frame=None, out_size=out_size)


def region_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    inter = int((pred & target).sum())
    union = int((pred | target).sum())
    target_area = int(target.sum())
    pred_area = int(pred.sum())
    pm = mask_bbox(pred); tm = mask_bbox(target)
    if pm is not None and tm is not None:
        pc = np.asarray([(pm[0] + pm[2] - 1) / 2.0, (pm[1] + pm[3] - 1) / 2.0])
        tc = np.asarray([(tm[0] + tm[2] - 1) / 2.0, (tm[1] + tm[3] - 1) / 2.0])
        center_abs_err = float(np.linalg.norm(pc - tc))
        center_dx = float(pc[0] - tc[0]); center_dy = float(pc[1] - tc[1])
    else:
        center_dx = center_dy = float("nan"); center_abs_err = float("nan")
    return {
        "iou": float(inter / union) if union else 0.0,
        "recall": float(inter / target_area) if target_area else 0.0,
        "precision": float(inter / pred_area) if pred_area else 0.0,
        "pred_area": pred_area,
        "target_area": target_area,
        "center_abs_err_px": center_abs_err,
        "center_dx_px": center_dx,
        "center_dy_px": center_dy,
    }
