"""Unified camera experience episodes, learner-visible fields and replay."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter

import numpy as np

from ..q1.experience import NEW_BG, UNSEEN_BG
from ..world import ALL_COMBOS, BG_RGB, COLOR_RGB, TRAIN_COMBOS
from .camera import (
    CameraEnv, CameraObject, CameraScene, CameraState, ZERO_ACTION, normalize_action,
    project_scene, view_span,
)
from .policies import (
    PRESET_ACTIONS, UncertaintyActivePolicy, fixed_actions, preset_actions, random_actions,
)
from .protocol import EPISODE_STEPS, SCENE_SIZE, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, VIEW_SIZE

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("circle", "square", "triangle", "diamond")
BG_FOR_TRAINING_EARLY = ("dark", "slate", "light")
BG_FOR_TRAINING_LATE = ("dark", "slate", "light", "teal", "sand", "plum")


def split_seeds(split: str) -> tuple[int, ...]:
    return {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "test": TEST_SEEDS}[split]


def _background_pool(split: str, seed: int) -> list[tuple[str, tuple[int, int, int]]]:
    if split == "train" and int(seed) - TRAIN_SEEDS[0] < 240:
        names = BG_FOR_TRAINING_EARLY
    else:
        names = BG_FOR_TRAINING_LATE
    out = []
    for name in names:
        rgb = BG_RGB[name] if name in BG_RGB else NEW_BG[name]
        out.append((name, tuple(int(c) for c in rgb)))
    return out


def make_scene(seed: int, split: str) -> CameraScene:
    """Deterministic single-object camera scene; object is fully inside the default view."""
    rng = random.Random(int(seed))
    combos = TRAIN_COMBOS if split == "train" else ALL_COMBOS
    shape, color = combos[rng.randrange(len(combos))]
    radius = int(rng.choice((5, 7, 9)))
    angle = float(rng.choice((0.0, 30.0, 60.0, 90.0)))
    margin = 1.3 * radius + 2.0
    lo, hi = 40.0 + margin, 120.0 - margin
    x = float(rng.uniform(lo, hi))
    y = float(rng.uniform(lo, hi))
    bg_pool = _background_pool(split, int(seed))
    bg_name, bg_rgb = rng.choice(bg_pool)
    obj = CameraObject(
        shape=shape, color=color, radius=radius, x=x, y=y, angle=angle,
        rgb=tuple(int(c) for c in COLOR_RGB[color]),
    )
    return CameraScene(obj=obj, bg_name=str(bg_name), bg_rgb=tuple(int(c) for c in bg_rgb))


def _d_actions_for_episode(seed: int, split: str, *, model, decoder, device: str, policy: UncertaintyActivePolicy):
    raise RuntimeError("D actions must be generated causally through generate_episode; this helper is intentionally unused")


def generate_episode(
    seed: int,
    split: str,
    policy: str = "A_fixed",
    *,
    model=None,
    decoder=None,
    device: str = "cuda",
    actions_override: list[dict] | None = None,
    unseen_random: bool = False,
    n_steps: int = EPISODE_STEPS,
    episode_id: str | None = None,
) -> dict:
    """Generate one continuous camera episode.

    Every action (including stop) produces a new observation and is counted.
    A/B/C are deterministic functions of the seed/policy; D's action at t uses
    only observations up to t and the current model (never future frames/oracle).
    """
    scene = make_scene(seed, split)
    env = CameraEnv(scene, episode_id=str(episode_id) if episode_id is not None else f"{split}-{seed}-{policy}")
    obs = env.render()
    truth = [env.truth()]
    frames = [obs.copy()]
    camera_states = [env.camera.to_dict()]
    actions: list[dict] = []
    events: list[dict] = []
    decision_info: list[dict] = []
    if actions_override is not None:
        if len(actions_override) != n_steps:
            raise ValueError(f"actions_override must have {n_steps} actions")
        fixed = [normalize_action(a) for a in actions_override]
    else:
        fixed = None
    if policy == "C_random" and fixed is None:
        c_rng = random.Random(int(seed) * 1000003 + 7001)
        c_actions = random_actions(c_rng, n_steps, unseen=bool(unseen_random))
    else:
        c_actions = None
    if policy == "D_uncertainty" and fixed is None:
        controller = UncertaintyActivePolicy(device=device)
    else:
        controller = None
    stopped = False
    for t in range(n_steps):
        if fixed is not None:
            action = fixed[t]
        elif policy == "A_fixed":
            action = dict(ZERO_ACTION)
        elif policy == "B_preset":
            action = dict(PRESET_ACTIONS[t] if t < len(PRESET_ACTIONS) else ZERO_ACTION)
        elif policy == "C_random":
            action = c_actions[t]
        elif policy == "D_uncertainty":
            if stopped:
                action = dict(ZERO_ACTION)
                decision_info.append({"step": t, "choice": "stopped_repeat"})
            else:
                if model is None or decoder is None:
                    raise ValueError("D_uncertainty requires a trained model and S3 decoder")
                dec = controller.decide(obs, env.camera.to_dict(), model, decoder)
                action = normalize_action(dec.action)
                decision_info.append({"step": t, **dec.info, "action": action})
                if dec.stop_now:
                    stopped = True
        elif policy == "replay":
            raise ValueError("replay policy requires actions_override")
        else:
            raise ValueError(f"unknown camera policy {policy!r}")
        res = env.step(action)
        actions.append(dict(action))
        events.append(res["events"])
        obs = res["frame"]
        frames.append(obs.copy())
        camera_states.append(res["camera_state_sensor"])
        truth.append(env.truth())
    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    o = scene.obj
    return {
        "episode_id": env.episode_id,
        "seed": int(seed),
        "split": split,
        "policy": policy,
        "n_steps": n_steps,
        "initial_frame": frames_arr[0].copy(),
        "frames": frames_arr,
        "camera_actions": actions,
        "camera_states": camera_states,
        "events": events,
        "decision_info": decision_info,
        "oracle": {
            "shape": o.shape, "color": o.color, "combo": f"{o.color}_{o.shape}",
            "radius": int(o.radius), "angle": float(o.angle),
            "heldout_combo": bool((o.shape, o.color) not in set(TRAIN_COMBOS)),
            "initial_truth": truth[0],
            "truth": truth,
            "policy": policy,
        },
    }


def replay_episode(seed: int, split: str, actions: list[dict], *, n_steps: int = EPISODE_STEPS, episode_id: str | None = None) -> dict:
    """Regenerate an episode from its seed and recorded camera-action sequence."""
    return generate_episode(seed, split, "replay", actions_override=actions, n_steps=n_steps, episode_id=episode_id)


LEARNER_KEYS = (
    "episode_id", "seed", "split", "n_steps", "initial_frame", "frames",
    "camera_actions", "camera_states", "events",
)


def learner_view(ep: dict) -> dict:
    """Learner-facing fields only; oracle, decision_info and truth are dropped."""
    return {k: copy.deepcopy(ep[k]) for k in LEARNER_KEYS if k in ep}


def as_transitions(ep: dict) -> list[dict]:
    """Taskbook-style transition view (learner-visible only)."""
    out = []
    for t in range(ep["n_steps"]):
        out.append({
            "episode_id": ep["episode_id"], "step": t,
            "observation": ep["frames"][t], "next_observation": ep["frames"][t + 1],
            "camera_action": copy.deepcopy(ep["camera_actions"][t]),
            "camera_state_sensor": copy.deepcopy(ep["camera_states"][t + 1]),
            "camera_state_before": copy.deepcopy(ep["camera_states"][t]),
            "outcome": ep["events"][t]["outcome"],
        })
    return out


def budget_summary(bank: list[dict]) -> dict:
    actions = sum(len(ep["camera_actions"]) for ep in bank)
    frames = sum(len(ep["frames"]) for ep in bank)
    n = len(bank)
    stops = sum(sum(1 for a in ep["camera_actions"] if all(a[k] == 0.0 for k in ("pan_x", "pan_y", "zoom"))) for ep in bank)
    return {
        "episodes": n,
        "camera_action_slots": actions,
        "real_camera_actions_executed": actions,
        "initial_observations": n,
        "followup_observations": frames - n,
        "total_observations": frames,
        "stop_actions": int(stops),
        "actions_per_episode": sorted(set(len(ep["camera_actions"]) for ep in bank)),
        "observations_per_episode": sorted(set(len(ep["frames"]) for ep in bank)),
    }


def summarize_bank(bank: list[dict]) -> dict:
    policy = Counter(ep["policy"] for ep in bank)
    action_names = Counter()
    outcomes = Counter()
    object_in_view = 0
    visible_pixels = []
    pixels_in_view = []
    total_frames = 0
    zero_view_frames = 0
    stop_first_steps = []
    for ep in bank:
        for a in ep["camera_actions"]:
            for k in ("pan_x", "pan_y", "zoom"):
                if a[k] != 0.0:
                    action_names[k] += 1
                    break
            else:
                action_names["stop"] += 1
        for ev in ep["events"]:
            outcomes[ev["outcome"]] += 1
        stopped_at = None
        for t in range(ep["n_steps"]):
            if all(ep["camera_actions"][t][k] == 0.0 for k in ("pan_x", "pan_y", "zoom")):
                if stopped_at is None and ep["policy"] == "D_uncertainty":
                    stopped_at = t
        if stopped_at is not None:
            stop_first_steps.append(stopped_at)
        for t, tr in enumerate(ep["oracle"]["truth"]):
            total_frames += 1
            if tr["object_in_view"]:
                object_in_view += 1
            else:
                zero_view_frames += 1
            visible_pixels.append(int(tr["visible_object_pixels"]))
            pixels_in_view.append(int(tr["object_pixels_in_view"]))
    vis = np.asarray(visible_pixels, dtype=np.float64)
    inv = np.asarray(pixels_in_view, dtype=np.float64)
    return {
        "budget": budget_summary(bank),
        "policies": dict(policy),
        "actions_that_change_camera": dict(action_names),
        "outcomes": dict(outcomes),
        "frames_with_object_in_view": int(object_in_view),
        "frames_without_object_in_view": int(zero_view_frames),
        "total_frames": int(total_frames),
        "object_visible_pixels": {
            "mean": round(float(vis.mean()), 4), "median": round(float(np.median(vis)), 4),
            "min": int(vis.min()), "max": int(vis.max()),
            "mean_fraction_of_view": round(float(vis.mean() / (VIEW_SIZE * VIEW_SIZE)), 5),
        },
        "object_pixels_in_view": {
            "mean": round(float(inv.mean()), 4), "median": round(float(np.median(inv)), 4),
            "min": int(inv.min()), "max": int(inv.max()),
            "mean_fraction_of_view": round(float(inv.mean() / (VIEW_SIZE * VIEW_SIZE)), 5),
        },
        "D_stop_first_step_counts": dict(Counter(stop_first_steps)) if stop_first_steps else {},
    }


def bank_sha256(bank: list[dict]) -> str:
    h = hashlib.sha256()
    for ep in bank:
        h.update(np.asarray(ep["frames"], dtype=np.uint8).tobytes())
        h.update(json.dumps(ep["camera_actions"], sort_keys=True).encode())
        h.update(json.dumps(ep["camera_states"], sort_keys=True).encode())
    return h.hexdigest()
