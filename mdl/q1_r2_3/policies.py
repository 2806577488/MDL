"""Camera-action policies for Q1-R2.3.

A=fixed view (zero deltas), B=preset scan path, C=random primitives,
D=reconstruction-uncertainty active controller.

Only D reads model outputs.  None of the policies reads object truth, track_id,
shape/colour labels or oracle coordinates.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .camera import normalize_action, ZERO_ACTION, view_span
from .protocol import (
    EPISODE_STEPS, TRAIN_RANDOM_AMPLITUDES, UNSEEN_RANDOM_AMPLITUDES, PAN_STEP, ZOOM_STEP,
    VIEW_SIZE,
)


# B: presets over the central 44x44 object-centre region in the 160x160 scene.
# State after each action: zoom .5 at centre; four quadrants at pan (.+/- .5, .+/- .5);
# return centre at zoom .5; final centre at zoom 1.
PRESET_ACTIONS: tuple[dict[str, float], ...] = (
    {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.5},
    {"pan_x": 0.5, "pan_y": 0.0, "zoom": 0.0},
    {"pan_x": 0.0, "pan_y": 0.5, "zoom": 0.0},
    {"pan_x": -1.0, "pan_y": 0.0, "zoom": 0.0},
    {"pan_x": 0.0, "pan_y": -1.0, "zoom": 0.0},
    {"pan_x": 1.0, "pan_y": 0.0, "zoom": 0.0},
    {"pan_x": -0.5, "pan_y": 0.5, "zoom": 0.0},
    {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.5},
)


def fixed_actions(n_steps: int = EPISODE_STEPS) -> list[dict[str, float]]:
    return [dict(ZERO_ACTION) for _ in range(n_steps)]


def preset_actions(n_steps: int = EPISODE_STEPS) -> list[dict[str, float]]:
    if n_steps != len(PRESET_ACTIONS):
        raise ValueError(f"preset path is frozen for {len(PRESET_ACTIONS)} steps, got {n_steps}")
    return [dict(a) for a in PRESET_ACTIONS]


def random_actions(rng: random.Random, n_steps: int = EPISODE_STEPS, *, unseen: bool = False) -> list[dict[str, float]]:
    """Random action primitives; unseen=True uses amplitude values absent from training."""
    amps = UNSEEN_RANDOM_AMPLITUDES if unseen else TRAIN_RANDOM_AMPLITUDES
    out = []
    for _ in range(n_steps):
        kind = rng.choice(("stop", "pan_x", "pan_y", "zoom"))
        if kind == "stop":
            out.append(dict(ZERO_ACTION))
            continue
        a = dict(ZERO_ACTION)
        a[kind] = float(rng.choice(amps)) * float(rng.choice((-1.0, 1.0)))
        out.append(a)
    return out


def _box_smooth(a: np.ndarray, radius: int = 2) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if radius <= 0:
        return a.copy()
    p = np.pad(a, radius, mode="edge")
    # cumulative-sum box filter (no third-party image dependency)
    k = 2 * radius + 1
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / float(k * k)


def _novelty_map(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float32)
    border = np.concatenate([
        f[:2].reshape(-1, 3), f[-2:].reshape(-1, 3),
        f[:, :2].reshape(-1, 3), f[:, -2:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    return np.abs(f - bg[None, None, :]).max(axis=2)


def saliency_from_error(frame: np.ndarray, err: np.ndarray, *, novelty_weight: float = 0.35) -> dict[str, Any]:
    """Combine model reconstruction residual with a low-level novelty fallback.

    The reconstruction residual is the primary uncertainty signal; the
    bottom-up novelty term only stabilises early episodes before the S3 encoder
    has learned a useful reconstruction.  Both are computed from visible pixels
    only; this is a generic attention prior, not an object label.
    """
    e = _box_smooth(err, 2)
    med = float(np.median(e))
    e_rel = np.maximum(e - med, 0.0)
    n = _box_smooth(_novelty_map(frame), 2)
    n_rel = np.maximum(n - float(np.median(n)), 0.0)

    def _norm(x):
        m = float(x.max())
        return x / m if m > 1e-9 else np.zeros_like(x)

    # The reconstruction residual is trusted only when it separates a
    # high-error region from the uniform background.  An untrained decoder can
    # produce nearly uniform noise (peak/median ~= 1); then the generic novelty
    # map is the only usable information signal.
    err_ratio = float(e.max()) / (float(med) + 1e-6)
    if err_ratio >= 2.0 and float(e_rel.max()) > 1e-9:
        sal = _norm(e_rel) + float(novelty_weight) * _norm(n_rel)
    else:
        sal = n_rel
        if float(sal.max()) <= 1e-9:
            sal = _norm(e_rel)
    if float(sal.max()) <= 1e-9:
        sal = np.ones_like(sal, dtype=np.float64)
    thr = 0.5 * float(sal.max())
    w = np.maximum(sal - thr, 0.0)
    if float(w.sum()) <= 1e-9:
        w = sal
    ys, xs = np.indices(sal.shape, dtype=np.float64)
    sw = float(w.sum())
    cx = float((w * xs).sum() / sw)
    cy = float((w * ys).sum() / sw)
    area_frac = float((sal >= thr).mean())
    var_x = float((w * (xs - cx) ** 2).sum() / sw)
    var_y = float((w * (ys - cy) ** 2).sum() / sw)
    return {
        "cx": cx, "cy": cy, "area_frac": area_frac,
        "spread_px": float(math.sqrt(max(0.0, var_x + var_y))),
        "peak": float(sal.max()),
        "err_ratio": float(err_ratio),
        "used_reconstruction_uncertainty": bool(err_ratio >= 2.0 and float(e_rel.max()) > 1e-9),
    }


def reconstruction_error_map(frame: np.ndarray, model: Any, decoder: Any, device: str) -> np.ndarray:
    """Per-pixel RGB MSE between input frame and the model's S3 reconstruction."""
    import torch
    from ..r1.perception import frames_to_tensor

    with torch.no_grad():
        x = frames_to_tensor(np.asarray(frame, dtype=np.uint8)[None], device)
        e = model.encode(x)
        rgb_logits, _mask_logits = decoder(e)
        recon = torch.sigmoid(rgb_logits)[0].permute(1, 2, 0).detach().cpu().numpy()
    return ((recon - np.asarray(frame, dtype=np.float32) / 255.0) ** 2).mean(axis=2)


@dataclass
class ActiveDecision:
    action: dict[str, float]
    stop_now: bool
    info: dict[str, Any]


class UncertaintyActivePolicy:
    """D: uncertainty-footprint camera controller (engineering controller).

    - At the initial view, locate the model's reconstruction residual / generic
      novelty mass and measure its apparent diameter.
    - Choose a target zoom so the selected object-like region would span about
      ``target_diameter_px`` pixels (a fixed coverage target, not a label).
    - Pan toward its centroid, zoom when centred, and stop once the target
      zoom is reached.  It does not keep re-acquiring after zoom, which avoids
      saliency oscillation when the object nearly fills the view.

    It never sees object truth, object identity, shape/colour names or oracle
    coordinates.  The camera state sensor is device feedback, not object truth.
    """

    name = "D_uncertainty"

    def __init__(self, *, center_tol_px: float = 4.0, target_diameter_px: float = 58.0,
                 pan_gain: float = 1.0, zoom_step_max: float = 0.5,
                 novelty_weight: float = 0.35, device: str = "cuda"):
        self.center_tol_px = float(center_tol_px)
        self.target_diameter_px = float(target_diameter_px)
        self.pan_gain = float(pan_gain)
        self.zoom_step_max = float(zoom_step_max)
        self.novelty_weight = float(novelty_weight)
        self.device = device
        self.target_zoom: float | None = None

    def decide(self, frame: np.ndarray, camera_state: Mapping[str, float], model: Any, decoder: Any) -> ActiveDecision:
        err = reconstruction_error_map(frame, model, decoder, self.device)
        info = saliency_from_error(frame, err, novelty_weight=self.novelty_weight)
        if self.target_zoom is None:
            area_px = max(float(info["area_frac"]) * float(VIEW_SIZE * VIEW_SIZE), 4.0)
            approx_diameter = 2.0 * math.sqrt(area_px / math.pi)
            # 4^z = desired_diameter / approximate_diameter, z clipped to [0,1].
            self.target_zoom = float(np.clip(
                math.log(max(self.target_diameter_px, 1.0) / max(approx_diameter, 1.0)) / math.log(4.0),
                0.0, 1.0,
            ))
            info["approx_diameter_px"] = float(approx_diameter)
            info["target_zoom"] = float(self.target_zoom)
        dx = info["cx"] - (VIEW_SIZE - 1) / 2.0
        dy = info["cy"] - (VIEW_SIZE - 1) / 2.0
        zoom = float(camera_state["zoom"])
        span = view_span(zoom)
        target = float(self.target_zoom)
        if zoom >= target - 1e-6:
            info["choice"] = "stop_target_scale_reached"
            return ActiveDecision(dict(ZERO_ACTION), True, info)
        # Coarse centring is done once, in the initial full view where the
        # saliency footprint is small and reliable.  After zooming, do not
        # re-pan on small saliency shifts; zoom toward the chosen target scale
        # and stop.
        if zoom <= 1e-6 and (abs(dx) > self.center_tol_px or abs(dy) > self.center_tol_px):
            # World displacement per unit pan-normalized action = PAN_SCALE*PAN_STEP.
            # Image offset dx corresponds to dx*span/VIEW_SIZE world units.
            ax = float(np.clip(dx * span / (VIEW_SIZE * 40.0 * PAN_STEP) * self.pan_gain, -1.0, 1.0))
            ay = float(np.clip(dy * span / (VIEW_SIZE * 40.0 * PAN_STEP) * self.pan_gain, -1.0, 1.0))
            action = {"pan_x": ax, "pan_y": ay, "zoom": 0.0}
            info["choice"] = "pan_to_uncertainty"
            return ActiveDecision(action, False, info)
        delta_zoom = float(min(self.zoom_step_max, max(0.05, target - zoom)))
        info["choice"] = "zoom_in_centred"
        return ActiveDecision({"pan_x": 0.0, "pan_y": 0.0, "zoom": delta_zoom}, False, info)


POLICY_DEFAULT_ZERO = dict(ZERO_ACTION)
