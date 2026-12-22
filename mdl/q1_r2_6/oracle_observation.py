"""Oracle visible-mask object observations for Q1-R2.6.

Oracle supplies localization/appearance crops only. DetectionObservation objects
contain no identity, plan, shape/color/radius, true velocity or future fields.
Oracle identity/plan ledger is a separate object used only by the independent
evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .protocol import NEUTRAL_RGB, CROP_SIZE_S3, PREVIEW_SIZE, MIN_VISIBLE_PIXELS


def mask_geometry(visible_mask: np.ndarray) -> dict:
    m = np.asarray(visible_mask, dtype=bool)
    ys, xs = np.where(m)
    if len(xs) == 0:
        raise ValueError("visible_mask is empty")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return {"center": (float(xs.mean()), float(ys.mean())), "bbox": (x0, y0, x1, y1),
            "width": int(x1 - x0), "height": int(y1 - y0), "visible_pixels": int(len(xs))}


def masked_crop80(frame: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    """Neutral background outside visible_mask, square pad, bilinear to 80x80.

    Only visible_mask is accepted. full_mask is never read or filled.
    """
    frame = np.asarray(frame, dtype=np.uint8)
    m = np.asarray(visible_mask, dtype=bool)
    if frame.shape[:2] != m.shape:
        raise ValueError("mask/frame shape mismatch")
    masked = np.empty_like(frame)
    masked[:, :, :] = np.asarray(NEUTRAL_RGB, dtype=np.uint8)
    masked[m] = frame[m]
    ys, xs = np.where(m)
    if len(xs) == 0:
        return np.asarray(Image.fromarray(masked).resize((CROP_SIZE_S3, CROP_SIZE_S3), Image.BILINEAR), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    region = masked[y0:y1, x0:x1]
    h, w = region.shape[:2]
    side = max(h, w)
    square = np.empty((side, side, 3), dtype=np.uint8)
    square[:, :, :] = np.asarray(NEUTRAL_RGB, dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    square[oy:oy + h, ox:ox + w] = region
    return np.asarray(Image.fromarray(square).resize((CROP_SIZE_S3, CROP_SIZE_S3), Image.BILINEAR), dtype=np.uint8)


def preview16(crop80: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(crop80, dtype=np.uint8)).resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.BILINEAR), dtype=np.uint8)


@dataclass(frozen=True)
class DetectionObservation:
    """Matcher-facing observation only: no true ID / semantic / plan / future fields."""
    obs_id: str
    frame_ref: str
    timestamp: int
    t: int
    feature: np.ndarray            # frozen S3, 64-d L2
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    width: int
    height: int
    visible_pixels: int
    crop16_preview: np.ndarray     # for audit/visual traceability, not a feature branch


def _encode_s3(model, crop80: np.ndarray, device: str) -> np.ndarray:
    import torch
    from ..r1.perception import frames_to_tensor
    model.eval()
    with torch.no_grad():
        x = frames_to_tensor(np.asarray(crop80, dtype=np.uint8)[None], device)
        e = model.encode(x)[0].detach().float().cpu().numpy()
    return e / max(float(np.linalg.norm(e)), 1e-8)


@dataclass
class EpisodeObservationData:
    episode_id: str
    seed: int
    index: int
    detections_by_frame: list[list[DetectionObservation]]   # builder-only view
    ledger: dict[str, dict[str, Any]]                         # evaluator-only: obs_id -> oracle info
    episode_oracle: dict[str, Any]                            # evaluator-only: plan/visibility/initial objects


def extract_episode_observations(ep: dict, *, model, device: str, seed: int, index: int) -> EpisodeObservationData:
    episode_id = ep["episode_id"]
    frames = ep["frames"]
    plan = ep["oracle"]["plan"]  # ledger/evaluator only
    initial = ep["oracle"]["objects_initial"]
    initial_by_id = {int(o["track_id"]): {"track_id": int(o["track_id"]), "shape": str(o["shape"]),
                                          "color": str(o["color"]), "radius": float(o["radius"])} for o in initial}
    dets_by_frame: list[list[DetectionObservation]] = []
    ledger: dict[str, dict[str, Any]] = {}
    visibility: dict[str, dict[int, int]] = {str(int(o["track_id"])): {} for o in initial}
    for t in range(len(frames)):
        frame = frames[t]
        truth = ep["oracle"]["truth"][t]["objects"]
        raw = []
        for o in truth:
            vis_px = int(o["visible_pixels"])
            visibility.setdefault(str(int(o["track_id"])), {})[t] = vis_px
            if vis_px < MIN_VISIBLE_PIXELS:
                continue
            mask = np.asarray(o["visible_mask"], dtype=bool)
            geom = mask_geometry(mask)
            crop = masked_crop80(frame, mask)
            feat = _encode_s3(model, crop, device)
            raw.append((geom, feat, crop, o))
        # deterministic geometry ordering; no true IDs / labels in sort key
        raw.sort(key=lambda x: (round(x[0]["center"][1], 6), round(x[0]["center"][0], 6),
                                x[0]["visible_pixels"], x[0]["bbox"]))
        dets = []
        for j, (geom, feat, crop, o) in enumerate(raw):
            obs_id = f"s{seed}:e{index}:t{t}:d{j}"
            frame_ref = ep.get("observation_references", [f"{episode_id}#frame-{t:03d}"])[t]
            ts = int(ep.get("observation_timestamps", [int(seed) * 100 + t])[t])
            dets.append(DetectionObservation(
                obs_id=obs_id, frame_ref=str(frame_ref), timestamp=ts, t=t, feature=feat,
                center=geom["center"], bbox=geom["bbox"], width=geom["width"], height=geom["height"],
                visible_pixels=geom["visible_pixels"], crop16_preview=preview16(crop),
            ))
            tid = int(o["track_id"])
            ledger[obs_id] = {"episode_id": episode_id, "true_track_id": tid, "initial_appearance": initial_by_id.get(tid, {}),
                              "plan": plan, "seed": int(seed), "index": int(index), "t": t,
                              "frame_ref": str(frame_ref), "timestamp": ts, "visible_pixels": geom["visible_pixels"],
                              "center": geom["center"], "bbox": geom["bbox"]}
        dets_by_frame.append(dets)
    episode_oracle = {
        "episode_id": episode_id, "seed": int(seed), "index": int(index), "plan": plan,
        "initial_objects": {str(k): v for k, v in initial_by_id.items()}, "visibility": visibility, "n_frames": len(frames),
    }
    return EpisodeObservationData(episode_id=episode_id, seed=int(seed), index=int(index),
                                  detections_by_frame=dets_by_frame, ledger=ledger, episode_oracle=episode_oracle)


def count_observations(dataset: list[EpisodeObservationData]) -> int:
    return sum(len(fr) for ep in dataset for fr in ep.detections_by_frame)


def preview_bytes(preview: np.ndarray) -> bytes:
    return np.ascontiguousarray(preview, dtype=np.uint8).tobytes()
