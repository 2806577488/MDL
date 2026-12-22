"""Deterministic pan/zoom camera over an independent 160x160 toy scene.

The camera changes only where/how the same physical object is viewed.  Camera
actions never mutate the object's world state.  Rendering is vectorised from
the object geometry, so zooming gives true image resolution rather than
upsampling an old 80x80 frame.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .protocol import (
    DEFAULT_CENTER, DEFAULT_PAN, DEFAULT_ZOOM, PAN_SCALE, PAN_STEP, SCENE_SIZE,
    VIEW_SIZE, ZOOM_IN_FACTOR, ZOOM_MAX, ZOOM_MIN, ZOOM_OUT_FACTOR, ZOOM_STEP,
    BASE_SPAN,
)


def _numeric(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"camera action {name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"camera action {name} must be finite")
    return out


def normalize_action(action: Mapping[str, Any]) -> dict[str, float]:
    """Validate and copy a camera delta.  Bounds are [-1, 1] for all three axes."""
    if not isinstance(action, Mapping):
        raise ValueError("camera action must be a mapping with pan_x, pan_y, zoom")
    if set(action.keys()) != {"pan_x", "pan_y", "zoom"}:
        raise ValueError("camera action must have exactly pan_x, pan_y, zoom")
    out = {k: _numeric(action[k], k) for k in ("pan_x", "pan_y", "zoom")}
    for k, v in out.items():
        if not (-1.0 <= v <= 1.0):
            raise ValueError(f"camera action {k}={v} outside [-1, 1]")
    return out


ZERO_ACTION = {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0}


def is_stop_action(action: Mapping[str, Any]) -> bool:
    a = normalize_action(action)
    return a["pan_x"] == 0.0 and a["pan_y"] == 0.0 and a["zoom"] == 0.0


def clip01(value: float, lo: float, hi: float) -> float:
    return float(lo if value < lo else hi if value > hi else value)


def view_span(zoom: float) -> float:
    """Observation span in world units for zoom in [-1, 1].

    zoom>=0 magnifies by up to 4x (span 20 at zoom=1); zoom<0 widens up to
    160 (whole scene at zoom=-1).
    """
    z = clip01(float(zoom), ZOOM_MIN, ZOOM_MAX)
    if z >= 0.0:
        return float(BASE_SPAN / (ZOOM_IN_FACTOR ** z))
    return float(BASE_SPAN / (ZOOM_OUT_FACTOR ** z))


def camera_geometry(pan_x: float, pan_y: float, zoom: float) -> dict[str, Any]:
    """Map normalized camera state to clipped scene-centre coordinates and view bounds."""
    span = view_span(zoom)
    # A normalized pan unit moves the view centre by PAN_SCALE world units.
    cx_des = DEFAULT_CENTER + float(pan_x) * PAN_SCALE
    cy_des = DEFAULT_CENTER + float(pan_y) * PAN_SCALE
    half = span / 2.0
    cx = clip01(cx_des, half, SCENE_SIZE - half)
    cy = clip01(cy_des, half, SCENE_SIZE - half)
    # Store the sensor state that actually corresponds to the clipped centre.
    actual_pan_x = (cx - DEFAULT_CENTER) / PAN_SCALE if span < SCENE_SIZE - 1e-9 else 0.0
    actual_pan_y = (cy - DEFAULT_CENTER) / PAN_SCALE if span < SCENE_SIZE - 1e-9 else 0.0
    return {
        "pan_x": float(actual_pan_x), "pan_y": float(actual_pan_y), "zoom": float(zoom),
        "center_x": float(cx), "center_y": float(cy), "span": float(span),
        "view_bounds": [float(cx - half), float(cy - half), float(cx + half), float(cy + half)],
    }


@dataclass
class CameraState:
    pan_x: float = DEFAULT_PAN
    pan_y: float = DEFAULT_PAN
    zoom: float = DEFAULT_ZOOM

    def __post_init__(self) -> None:
        for name, val in (("pan_x", self.pan_x), ("pan_y", self.pan_y), ("zoom", self.zoom)):
            if not math.isfinite(float(val)):
                raise ValueError(f"camera state {name} must be finite")
        self.pan_x = clip01(float(self.pan_x), -1.0, 1.0)
        self.pan_y = clip01(float(self.pan_y), -1.0, 1.0)
        self.zoom = clip01(float(self.zoom), ZOOM_MIN, ZOOM_MAX)
        g = camera_geometry(self.pan_x, self.pan_y, self.zoom)
        # canonical clipped state
        self.pan_x, self.pan_y = g["pan_x"], g["pan_y"]

    def to_dict(self) -> dict[str, float]:
        return {"pan_x": float(self.pan_x), "pan_y": float(self.pan_y), "zoom": float(self.zoom)}

    def geometry(self) -> dict[str, Any]:
        return camera_geometry(self.pan_x, self.pan_y, self.zoom)

    def clone(self) -> "CameraState":
        return CameraState(self.pan_x, self.pan_y, self.zoom)


def advance_camera(state: CameraState, action: Mapping[str, Any]) -> tuple[CameraState, dict[str, Any]]:
    """Apply one validated camera delta; return the new state and a visible event."""
    a = normalize_action(action)
    before = state.to_dict()
    span_before = view_span(state.zoom)
    desired_zoom = clip01(state.zoom + a["zoom"] * ZOOM_STEP, ZOOM_MIN, ZOOM_MAX)
    desired_pan_x = clip01(state.pan_x + a["pan_x"] * PAN_STEP, -1.0, 1.0)
    desired_pan_y = clip01(state.pan_y + a["pan_y"] * PAN_STEP, -1.0, 1.0)
    new = CameraState(desired_pan_x, desired_pan_y, desired_zoom)
    after = new.to_dict()
    changed = any(abs(after[k] - before[k]) > 1e-12 for k in ("pan_x", "pan_y", "zoom"))
    if all(a[k] == 0.0 for k in ("pan_x", "pan_y", "zoom")):
        outcome = "stopped"
    elif changed:
        outcome = "moved"
    else:
        outcome = "blocked"
    event = {
        "step_index": None,
        "action": a,
        "camera_state_before": before,
        "camera_state_after": after,
        "span_before": float(span_before),
        "span_after": float(view_span(new.zoom)),
        "changed_pose": bool(changed),
        "outcome": outcome,
    }
    return new, event


def _object_mask_coords(shape: str, dx: np.ndarray, dy: np.ndarray, radius: float, angle: float) -> np.ndarray:
    """Same four-shape geometry as mdl.world.shape_mask, evaluated on any coordinate grid."""
    r = float(radius)
    if angle % 360.0 != 0.0:
        rad = math.radians(float(angle))
        c, s = math.cos(rad), math.sin(rad)
        dx, dy = dx * c + dy * s, -dx * s + dy * c
    if shape == "circle":
        return dx * dx + dy * dy <= r * r
    if shape == "square":
        half = 0.886 * r
        return (np.abs(dx) <= half) & (np.abs(dy) <= half)
    if shape == "triangle":
        top, bottom = -1.1 * r, 1.1 * r
        t = (dy - top) / (bottom - top)
        halfw = 1.25 * r
        return (dy >= top) & (dy <= bottom) & (np.abs(dx) <= halfw * t + 0.01)
    if shape == "diamond":
        return np.abs(dx) + np.abs(dy) <= 1.18 * r
    raise ValueError(f"unknown camera shape: {shape!r}")


@dataclass
class CameraObject:
    shape: str
    color: str
    radius: int
    x: float
    y: float
    angle: float
    rgb: tuple[int, int, int]
    track_id: int = 1

    def clone(self) -> "CameraObject":
        return CameraObject(**self.__dict__)


@dataclass
class CameraScene:
    obj: CameraObject
    bg_name: str
    bg_rgb: tuple[int, int, int]
    occluders: list[tuple[int, int, int, int, tuple[int, int, int]]] = field(default_factory=list)
    scene_width: float = SCENE_SIZE

    def clone(self) -> "CameraScene":
        return copy.deepcopy(self)

    def object_truth(self) -> dict[str, Any]:
        o = self.obj
        return {
            "track_id": int(o.track_id), "shape": o.shape, "color": o.color,
            "radius": int(o.radius), "x": float(o.x), "y": float(o.y),
            "position": [float(o.x) / SCENE_SIZE, float(o.y) / SCENE_SIZE],
            "angle": float(o.angle), "rgb": [int(c) for c in o.rgb],
        }


def _view_coordinates(camera: CameraState) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    g = camera.geometry()
    cx, cy, span = g["center_x"], g["center_y"], g["span"]
    xs = (np.arange(VIEW_SIZE, dtype=np.float32) + 0.5) / VIEW_SIZE - 0.5
    ys = (np.arange(VIEW_SIZE, dtype=np.float32) + 0.5) / VIEW_SIZE - 0.5
    X = cx + xs[None, :] * span
    Y = cy + ys[:, None] * span
    return X, Y, g


def project_scene(scene: CameraScene, camera: CameraState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the camera view and return (RGB, object_mask_before_occluder, occluder_mask)."""
    X, Y, _g = _view_coordinates(camera)
    img = np.empty((VIEW_SIZE, VIEW_SIZE, 3), dtype=np.uint8)
    img[:, :] = np.asarray(scene.bg_rgb, dtype=np.uint8)
    o = scene.obj
    mask = _object_mask_coords(o.shape, X - o.x, Y - o.y, float(o.radius), float(o.angle))
    img[mask] = np.asarray(o.rgb, dtype=np.uint8)
    occ_mask = np.zeros((VIEW_SIZE, VIEW_SIZE), dtype=bool)
    for x0, y0, x1, y1, rgb in scene.occluders:
        zm = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
        img[zm] = np.asarray(rgb, dtype=np.uint8)
        occ_mask |= zm
    return img, mask, occ_mask


def render_view(scene: CameraScene, camera: CameraState) -> np.ndarray:
    img, _mask, _occ = project_scene(scene, camera)
    return img.copy()


class CameraEnv:
    """Stateful camera-control environment; camera actions never alter the object."""

    def __init__(self, scene: CameraScene, *, episode_id: str = "camera-episode",
                 camera: CameraState | None = None, step_index: int = 0):
        if not isinstance(scene, CameraScene):
            raise TypeError("scene must be a CameraScene")
        self.scene = scene
        self.episode_id = str(episode_id)
        self.camera = (camera or CameraState()).clone()
        self.step_index = int(step_index)

    def clone(self) -> "CameraEnv":
        return CameraEnv(self.scene.clone(), episode_id=self.episode_id, camera=self.camera.clone(), step_index=self.step_index)

    def render(self) -> np.ndarray:
        return render_view(self.scene, self.camera)

    def camera_sensor(self) -> dict[str, float]:
        return self.camera.to_dict()

    def truth(self) -> dict[str, Any]:
        """ORACLE-ONLY: object state, physical camera geometry and visible pixel counts."""
        img, mask, occ = project_scene(self.scene, self.camera)
        g = self.camera.geometry()
        visible = mask & ~occ
        ys, xs = np.where(mask)
        bbox = None if len(xs) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        return {
            "episode_id": self.episode_id,
            "step_index": int(self.step_index),
            "objects": [self.scene.object_truth()],
            "bg_name": self.scene.bg_name,
            "bg_rgb": [int(c) for c in self.scene.bg_rgb],
            "occluders": [[int(x0), int(y0), int(x1), int(y1), [int(c) for c in rgb]] for x0, y0, x1, y1, rgb in self.scene.occluders],
            "camera": {
                "state": self.camera.to_dict(),
                "center": [float(g["center_x"]), float(g["center_y"])],
                "span": float(g["span"]),
                "view_bounds": list(g["view_bounds"]),
            },
            "object_pixels_in_view": int(mask.sum()),
            "visible_object_pixels": int(visible.sum()),
            "occluded_object_pixels": int((mask & occ).sum()),
            "object_bbox_in_view": bbox,
            "object_in_view": bool(mask.any()),
        }

    def step(self, action: Mapping[str, Any]) -> dict[str, Any]:
        new_camera, event = advance_camera(self.camera, action)
        event["step_index"] = int(self.step_index)
        self.camera = new_camera
        self.step_index += 1
        return {
            "frame": self.render(),
            "camera_state_sensor": self.camera.to_dict(),
            "events": event,
        }


def visibility_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool); b = np.asarray(mask_b, dtype=bool)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 0.0
