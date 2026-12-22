"""Audited decomposition of the original Q1-R2.3 D controller.

The original ``UncertaintyActivePolicy.decide`` is kept unchanged in
``mdl.q1_r2_3.policies`` as the frozen reference.  This module exposes:

* ``ZoomController``: target-zoom decision from the first-frame saliency
  footprint, followed by zoom increments until the target is reached.
* ``PanController``: coarse centring pan(s) at the initial (zoom=0) view.
* ``CombinedActiveController``: original arbitration (target reached -> stop;
  otherwise zoom==0 and off-centre -> pan; otherwise zoom).  With both parts
  enabled it must reproduce the original D action at every decision.
* ``ZoomOnlyController`` / ``PanOnlyController``: the frozen ablations.

All decisions use only the current visible frame, the device camera state and
the current model's reconstruction error.  No oracle object truth is an input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..q1_r2_3.camera import ZERO_ACTION, view_span
from ..q1_r2_3.policies import reconstruction_error_map, saliency_from_error
from .protocol import PROTOCOL_VERSION

VIEW = 80.0


@dataclass
class ControllerDecision:
    action: dict[str, float]
    stop_now: bool
    info: dict[str, Any]


def _zero() -> dict[str, float]:
    return dict(ZERO_ACTION)


def _analyze(frame, camera_state, model, decoder, *, device: str, novelty_weight: float):
    err = reconstruction_error_map(frame, model, decoder, device)
    info = saliency_from_error(frame, err, novelty_weight=novelty_weight)
    info["zoom_state"] = float(camera_state["zoom"])
    return info


class ZoomController:
    """Zoom decision only: fixed target scale from the initial saliency footprint."""

    def __init__(self, *, device: str = "cuda", novelty_weight: float = 0.35,
                 target_diameter_px: float = 58.0, zoom_step_max: float = 0.5):
        self.device = str(device)
        self.novelty_weight = float(novelty_weight)
        self.target_diameter_px = float(target_diameter_px)
        self.zoom_step_max = float(zoom_step_max)
        self.target_zoom: float | None = None

    def decide_from_info(self, info: dict[str, Any], camera_state: Mapping[str, float]) -> ControllerDecision:
        if self.target_zoom is None:
            area_px = max(float(info["area_frac"]) * VIEW * VIEW, 4.0)
            approx_diameter = 2.0 * math.sqrt(area_px / math.pi)
            self.target_zoom = float(np.clip(
                math.log(max(self.target_diameter_px, 1.0) / max(approx_diameter, 1.0)) / math.log(4.0),
                0.0, 1.0,
            ))
            info["approx_diameter_px"] = float(approx_diameter)
            info["target_zoom"] = float(self.target_zoom)
        target = float(self.target_zoom)
        zoom = float(camera_state["zoom"])
        if zoom >= target - 1e-6:
            info["choice"] = "stop_target_scale_reached"
            return ControllerDecision(_zero(), True, info)
        dz = float(min(self.zoom_step_max, max(0.05, target - zoom)))
        info["choice"] = "zoom_in_to_target"
        return ControllerDecision({"pan_x": 0.0, "pan_y": 0.0, "zoom": dz}, False, info)


class PanController:
    """Pan decision only: coarse centring at the initial full-scene view."""

    def __init__(self, *, center_tol_px: float = 4.0, pan_gain: float = 1.0):
        self.center_tol_px = float(center_tol_px)
        self.pan_gain = float(pan_gain)

    def decide_from_info(self, info: dict[str, Any], camera_state: Mapping[str, float]) -> ControllerDecision:
        dx = float(info["cx"]) - (VIEW - 1.0) / 2.0
        dy = float(info["cy"]) - (VIEW - 1.0) / 2.0
        zoom = float(camera_state["zoom"])
        span = view_span(zoom)
        if zoom <= 1e-6 and (abs(dx) > self.center_tol_px or abs(dy) > self.center_tol_px):
            ax = float(np.clip(dx * span / (VIEW * 40.0 * 1.0) * self.pan_gain, -1.0, 1.0))
            ay = float(np.clip(dy * span / (VIEW * 40.0 * 1.0) * self.pan_gain, -1.0, 1.0))
            info["choice"] = "pan_to_uncertainty"
            return ControllerDecision({"pan_x": ax, "pan_y": ay, "zoom": 0.0}, False, info)
        info["choice"] = "pan_idle"
        return ControllerDecision(_zero(), False, info)


class CombinedActiveController:
    """Original D behavior via ZoomController + PanController arbitration."""

    def __init__(self, *, device: str = "cuda", novelty_weight: float = 0.35,
                 target_diameter_px: float = 58.0, zoom_step_max: float = 0.5,
                 center_tol_px: float = 4.0, pan_gain: float = 1.0):
        self.device = str(device)
        self.novelty_weight = float(novelty_weight)
        self.zoom = ZoomController(device=device, novelty_weight=novelty_weight,
                                   target_diameter_px=target_diameter_px, zoom_step_max=zoom_step_max)
        self.pan = PanController(center_tol_px=center_tol_px, pan_gain=pan_gain)
        self.zoom_independent = zoom_step_max != 0.5 or target_diameter_px != 58.0

    def decide(self, frame, camera_state, model, decoder) -> ControllerDecision:
        info = _analyze(frame, camera_state, model, decoder,
                        device=self.device, novelty_weight=self.novelty_weight)
        zdec = self.zoom.decide_from_info(info, camera_state)
        if zdec.stop_now:
            return ControllerDecision(_zero(), True, info)
        pdec = self.pan.decide_from_info(info, camera_state)
        if pdec.action["pan_x"] != 0.0 or pdec.action["pan_y"] != 0.0:
            info["choice"] = "pan_to_uncertainty"
            return ControllerDecision(pdec.action, False, info)
        info["choice"] = "zoom_in_centred"
        return ControllerDecision(zdec.action, False, info)


class ZoomOnlyController:
    """B: use the zoom rule; all pan actions are forced to zero."""

    def __init__(self, *, device: str = "cuda", novelty_weight: float = 0.35,
                 target_diameter_px: float = 58.0, zoom_step_max: float = 0.5):
        self.device = str(device); self.novelty_weight = float(novelty_weight)
        self.zoom = ZoomController(device=device, novelty_weight=novelty_weight,
                                   target_diameter_px=target_diameter_px, zoom_step_max=zoom_step_max)

    def decide(self, frame, camera_state, model, decoder) -> ControllerDecision:
        info = _analyze(frame, camera_state, model, decoder,
                        device=self.device, novelty_weight=self.novelty_weight)
        dec = self.zoom.decide_from_info(info, camera_state)
        if dec.action["pan_x"] != 0.0 or dec.action["pan_y"] != 0.0:
            dec.action = _zero()
        return dec


class PanOnlyController:
    """C: use the pan rule; all zoom actions are forced to zero."""

    def __init__(self, *, device: str = "cuda", novelty_weight: float = 0.35,
                 center_tol_px: float = 4.0, pan_gain: float = 1.0):
        self.device = str(device); self.novelty_weight = float(novelty_weight)
        self.pan = PanController(center_tol_px=center_tol_px, pan_gain=pan_gain)

    def decide(self, frame, camera_state, model, decoder) -> ControllerDecision:
        info = _analyze(frame, camera_state, model, decoder,
                        device=self.device, novelty_weight=self.novelty_weight)
        dec = self.pan.decide_from_info(info, camera_state)
        dec.action = {"pan_x": float(dec.action["pan_x"]), "pan_y": float(dec.action["pan_y"]), "zoom": 0.0}
        if dec.action["pan_x"] == 0.0 and dec.action["pan_y"] == 0.0:
            dec.stop_now = True
        return dec
