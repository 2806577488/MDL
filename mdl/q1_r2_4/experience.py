"""R2.4 unified five-strategy camera episodes on independent seed blocks."""

from __future__ import annotations

import copy
import math
import random
from collections import Counter

import numpy as np

from ..q1_r2_3.camera import (
    CameraEnv, CameraObject, CameraScene, CameraState, ZERO_ACTION, normalize_action,
    _object_mask_coords, camera_geometry, view_span,
)
from ..q1_r2_3.experience import NEW_BG, UNSEEN_BG
from ..world import ALL_COMBOS, BG_RGB, COLOR_RGB, TRAIN_COMBOS
from .controllers import CombinedActiveController, PanOnlyController, ZoomOnlyController
from .protocol import (
    STRATEGIES, DIAG_SEEDS, FORMAL_SEEDS, SEED_BLOCK, TRAIN_OFFSET, VAL_OFFSET,
    TEST_OFFSET, N_TRAIN, N_VAL, N_TEST, N_STEPS, N_OBS,
)

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("circle", "square", "triangle", "diamond")
BASE_BG = ("dark", "slate", "light")
ALL_BG = ("dark", "slate", "light", "teal", "sand", "plum")


def scene_seed_table(run_seed: int) -> dict[str, tuple[int, ...]]:
    base = int(run_seed) * SEED_BLOCK
    return {
        "train": tuple(base + TRAIN_OFFSET + i for i in range(N_TRAIN)),
        "val": tuple(base + VAL_OFFSET + i for i in range(N_VAL)),
        "test": tuple(base + TEST_OFFSET + i for i in range(N_TEST)),
    }


def _background_pools(split: str, episode_index: int) -> list[tuple[str, tuple[int, int, int]]]:
    names = BASE_BG if (split == "train" and int(episode_index) < 240) else ALL_BG
    out = []
    for name in names:
        rgb = BG_RGB[name] if name in BG_RGB else NEW_BG[name]
        out.append((name, tuple(int(c) for c in rgb)))
    return out


def make_scene_r24(episode_seed: int, split: str, episode_index: int) -> CameraScene:
    """Independent R2.4 scene generator; same distribution as R2.3 with index-phased training backgrounds."""
    rng = random.Random(int(episode_seed))
    combos = TRAIN_COMBOS if split == "train" else ALL_COMBOS
    shape, color = combos[rng.randrange(len(combos))]
    radius = int(rng.choice((5, 7, 9)))
    angle = float(rng.choice((0.0, 30.0, 60.0, 90.0)))
    margin = 1.3 * radius + 2.0
    lo, hi = 40.0 + margin, 120.0 - margin
    x = float(rng.uniform(lo, hi)); y = float(rng.uniform(lo, hi))
    bg_name, bg_rgb = rng.choice(_background_pools(split, int(episode_index)))
    obj = CameraObject(shape=shape, color=color, radius=radius, x=x, y=y, angle=angle,
                       rgb=tuple(int(c) for c in COLOR_RGB[color]))
    return CameraScene(obj=obj, bg_name=str(bg_name), bg_rgb=tuple(int(c) for c in bg_rgb))


def full_projected_object_area_px(truth: dict, cache: dict | None = None) -> int:
    """Oracle-only projected object area in view pixels before viewport clipping/occlusion."""
    o = truth["objects"][0]
    span = float(truth["camera"]["span"])
    cx, cy = (float(v) for v in truth["camera"]["center"])
    key = (str(o["shape"]), int(o["radius"]), round(float(o["angle"]), 4), round(span, 4),
           round(float(truth["camera"]["center"][0]), 4), round(float(truth["camera"]["center"][1]), 4))
    if cache is not None and key in cache:
        return int(cache[key])
    # 240x240 grid at the camera's exact pixel spacing and phase (indices
    # -80..159); the j=0..79 subset is identical to the 80x80 view grid, so
    # fully-visible object pixel counts match object_pixels_in_view exactly.
    step = span / 80.0
    offset = (np.arange(-80.0, 160.0, dtype=np.float32) - 39.5) * step
    X = cx + offset[None, :]
    Y = cy + offset[:, None]
    mask = _object_mask_coords(str(o["shape"]), X - float(o["x"]), Y - float(o["y"]), float(o["radius"]), float(o["angle"]))
    area = int(mask.sum())  # each cell is one view-pixel area
    if cache is not None:
        cache[key] = area
    return area


def _enrich_truth(truth: list[dict]) -> None:
    cache: dict = {}
    for tr in truth:
        o = tr["objects"][0]
        full_area = full_projected_object_area_px(tr, cache=cache)
        bbox = tr.get("object_bbox_in_view")
        if bbox is not None:
            center = [round((bbox[0] + bbox[2] - 1) / 2.0 / 79.0, 5),
                      round((bbox[1] + bbox[3] - 1) / 2.0 / 79.0, 5)]
        else:
            center = None
        vis = int(tr.get("visible_object_pixels", 0))
        tr["r24"] = {
            "object_id": f"track-{int(o['track_id'])}",
            "object_bbox": bbox,
            "object_area": full_area,
            "object_area_in_view": int(tr.get("object_pixels_in_view", 0)),
            "object_shape": str(o["shape"]),
            "object_color": str(o["color"]),
            "object_visible_pixels": vis,
            "object_visible_fraction": round(float(vis / max(full_area, 1)), 6),
            "object_center": center,
            "camera_true_state": dict(tr["camera"]["state"]),
            "camera_true_center": list(tr["camera"]["center"]),
            "camera_true_span": float(tr["camera"]["span"]),
            "object_occluded_pixels": int(tr.get("occluded_object_pixels", 0)),
            "object_occluded_fraction": round(float(tr.get("occluded_object_pixels", 0) / max(full_area, 1)), 6),
        }


def generate_episode_r24(
    episode_seed: int,
    split: str,
    episode_index: int,
    strategy: str,
    *,
    model=None,
    decoder=None,
    device: str = "cuda",
    matched_zoom: float | None = None,
    n_steps: int = N_STEPS,
    actions_override: list[dict] | None = None,
    episode_id: str | None = None,
) -> dict:
    """Generate one continuous 8-action/9-observation episode for one of five strategies.

    Visible experience includes observation_references and logical
    observation_timestamps; oracle truth is separate and only for evaluation.
    """
    if strategy not in STRATEGIES and strategy != "replay":
        raise ValueError(strategy)
    scene = make_scene_r24(episode_seed, split, episode_index)
    eid = str(episode_id) if episode_id is not None else f"{split}-{episode_seed}-{strategy}"
    initial_camera = CameraState(0.0, 0.0, float(matched_zoom)) if strategy == "E_matched_zoom" else CameraState()
    if strategy == "E_matched_zoom" and matched_zoom is None and actions_override is None:
        raise ValueError("E_matched_zoom requires matched_zoom")
    env = CameraEnv(scene, episode_id=eid, camera=initial_camera)
    obs = env.render()
    truth = [env.truth()]
    frames = [obs.copy()]
    actions, states, events, decision_info = [], [env.camera.to_dict()], [], []
    if actions_override is not None:
        if len(actions_override) != n_steps:
            raise ValueError("actions_override length mismatch")
        fixed = [normalize_action(a) for a in actions_override]
    else:
        fixed = None
    controller = None
    if fixed is None:
        if strategy == "B_zoom_only":
            controller = ZoomOnlyController(device=device)
        elif strategy == "C_pan_only":
            controller = PanOnlyController(device=device)
        elif strategy == "D_combo":
            controller = CombinedActiveController(device=device)
        elif strategy not in ("A_fixed", "E_matched_zoom"):
            raise ValueError(strategy)
    stopped = False
    for t in range(n_steps):
        if fixed is not None:
            action = dict(fixed[t])
        elif strategy in ("A_fixed", "E_matched_zoom") or stopped:
            action = dict(ZERO_ACTION)
        else:
            if model is None or decoder is None:
                raise ValueError(f"strategy {strategy} requires model and decoder")
            dec = controller.decide(obs, env.camera.to_dict(), model, decoder)
            action = normalize_action(dec.action)
            decision_info.append({"step": t, "choice": dec.info.get("choice"), "stop_now": bool(dec.stop_now),
                                  "target_zoom": dec.info.get("target_zoom"), "area_frac": dec.info.get("area_frac"),
                                  "cx": dec.info.get("cx"), "cy": dec.info.get("cy"),
                                  "approx_diameter_px": dec.info.get("approx_diameter_px"),
                                  "used_reconstruction_uncertainty": dec.info.get("used_reconstruction_uncertainty")})
            if dec.stop_now:
                stopped = True
        res = env.step(action)
        actions.append(dict(action)); states.append(res["camera_state_sensor"]); events.append(res["events"])
        obs = res["frame"]; frames.append(obs.copy()); truth.append(env.truth())
    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    _enrich_truth(truth)
    refs = [f"{eid}#frame-{t:03d}" for t in range(n_steps + 1)]
    timestamps = [int(episode_seed) * 100 + t for t in range(n_steps + 1)]
    o = scene.obj
    return {
        "episode_id": eid, "seed": int(episode_seed), "split": split, "index": int(episode_index),
        "strategy": strategy, "n_steps": int(n_steps),
        "initial_frame": frames_arr[0].copy(), "frames": frames_arr,
        "camera_actions": actions, "camera_states": states, "events": events,
        "observation_references": refs, "observation_timestamps": timestamps,
        "decision_info": decision_info,
        "oracle": {
            "shape": o.shape, "color": o.color, "combo": f"{o.color}_{o.shape}",
            "radius": int(o.radius), "angle": float(o.angle), "heldout_combo": bool((o.shape, o.color) not in set(TRAIN_COMBOS)),
            "initial_truth": truth[0], "truth": truth, "strategy": strategy,
            "matched_zoom": float(matched_zoom) if strategy == "E_matched_zoom" else None,
        },
    }


def replay_episode_r24(episode_seed, split, episode_index, strategy, actions, *, matched_zoom=None, episode_id=None) -> dict:
    return generate_episode_r24(
        episode_seed, split, episode_index, strategy, actions_override=actions,
        matched_zoom=matched_zoom, episode_id=episode_id,
    )


LEARNER_KEYS = (
    "episode_id", "seed", "split", "index", "n_steps", "initial_frame", "frames",
    "camera_actions", "camera_states", "events", "observation_references", "observation_timestamps",
)


def learner_view_r24(ep: dict) -> dict:
    return {k: copy.deepcopy(ep[k]) for k in LEARNER_KEYS if k in ep}


def as_transitions_r24(ep: dict) -> list[dict]:
    out = []
    for t in range(ep["n_steps"]):
        out.append({
            "episode_id": ep["episode_id"], "step": t,
            "camera_action": copy.deepcopy(ep["camera_actions"][t]),
            "observation_reference": ep["observation_references"][t],
            "next_observation_reference": ep["observation_references"][t + 1],
            "camera_state": copy.deepcopy(ep["camera_states"][t + 1]),
            "camera_state_before": copy.deepcopy(ep["camera_states"][t]),
            "observation_timestamp": ep["observation_timestamps"][t + 1],
            "outcome": ep["events"][t]["outcome"],
            "observation": ep["frames"][t], "next_observation": ep["frames"][t + 1],
        })
    return out


def budget_summary_r24(bank: list[dict]) -> dict:
    n = len(bank)
    actions = sum(len(ep["camera_actions"]) for ep in bank)
    frames = sum(len(ep["frames"]) for ep in bank)
    stops = sum(sum(1 for a in ep["camera_actions"] if all(a[k] == 0.0 for k in ("pan_x", "pan_y", "zoom"))) for ep in bank)
    return {
        "episodes": n, "camera_action_slots": actions, "real_camera_actions_executed": actions,
        "initial_observations": n, "followup_observations": frames - n, "total_observations": frames,
        "stop_actions": int(stops), "actions_per_episode": sorted(set(len(ep["camera_actions"]) for ep in bank)),
        "observations_per_episode": sorted(set(len(ep["frames"]) for ep in bank)),
    }
