"""R3: continuous interactive experience streams (learner frames + oracle sidecar).

An experience episode is a short sequence of interaction observations::

    frames[t], sensors[t]  --(agent action actions[t])-->  frames[t+1], sensors[t+1]

with ``t = 0 .. n_steps - 1`` and ``len(frames) == len(sensors) == n_steps + 1``.
``frames[t]`` is always the decision-time observation presented before action
``t`` (for ``t < n_steps``); ``frames[n_steps]`` is the final observation.

External appearance changes (background changes) are *not* agent actions.
They are scheduled before a middle step ``t`` (``1 <= t <= n_steps - 1``) with
probability ``bg_change_prob``; each applied change is recorded in
``external_changes`` as ``{"before_step": t, "kind": "background", "from":
{name, rgb}, "to": {name, rgb}}``.  A change is applied after the result of
action ``t-1`` and before observation index ``t`` is captured, so
``frames[t]`` / ``sensors[t]`` / ``oracle["truth"][t]`` are re-rendered with
the new appearance.  ``backgrounds[t]`` and ``background_rgb[t]`` describe the
appearance at observation index ``t``.

Learner-facing top-level keys (see ``LEARNER_KEYS``) contain no colour or
shape names and no ground-truth coordinates.  Semantic/ground-truth metadata
lives only under ``oracle`` and is for evaluation / summarisation, never for
learner training.  Actions are sampled by a hold-aware random exploration
policy that consumes only the visible ``holding`` sensor and a seeded
``random.Random``.
"""

from __future__ import annotations

import random
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from ..world import BG_RGB, COLORS, SHAPES, SIZE_RADII
from .env import InteractiveEnv, R1_ACTION_NAMES, normalize_background

DEFAULT_BACKGROUNDS = ("dark", "slate", "light")

# Action ids follow R1_ACTION_NAMES:
#   (noop, left, right, up, down, grasp, grow, shrink, push, rotate)
HOLD_AWARE_PROBS: dict[bool, tuple[float, ...]] = {
    # not holding: grasp .45, push .25, 4 moves .20 (each .05), rotate .05, noop .05
    False: (0.05, 0.05, 0.05, 0.05, 0.05, 0.45, 0.00, 0.00, 0.25, 0.05),
    # holding: 4 moves .35 (each .0875), grow .15, shrink .15, rotate .15,
    #          push .05, noop .05, grasp(release) .10
    True: (0.05, 0.0875, 0.0875, 0.0875, 0.0875, 0.10, 0.15, 0.15, 0.05, 0.15),
}
for _holding, _probs in HOLD_AWARE_PROBS.items():
    assert len(_probs) == len(R1_ACTION_NAMES)
    assert abs(sum(_probs) - 1.0) < 1e-12

LEARNER_KEYS = (
    "episode_id",
    "seed",
    "n_steps",
    "initial_frame",
    "frames",
    "actions",
    "sensors",
    "events",
    "backgrounds",
    "background_rgb",
    "external_changes",
)
ORACLE_KEY = "oracle"

_ALLOWED_EXTRA_KWARGS = ("color_jitter", "bg_jitter", "radii", "angles")


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _num_key(value: float) -> str:
    return str(round(float(value), 6))


def hold_aware_action(holding: bool, rng: random.Random) -> int:
    """Sample one action id from the hold-aware exploration policy.

    Uses only the boolean ``holding`` state and the supplied ``rng``.
    """
    probs = HOLD_AWARE_PROBS[bool(holding)]
    u = rng.random()
    cumulative = 0.0
    last_positive = 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last_positive = i
        cumulative += p
        if u < cumulative:
            return i
    return last_positive


def _normalize_backgrounds(backgrounds: Any) -> list[tuple[str, tuple[int, int, int]]]:
    if backgrounds is None:
        backgrounds = DEFAULT_BACKGROUNDS
    if isinstance(backgrounds, str):
        backgrounds = (backgrounds,)
    pairs = [normalize_background(b) for b in backgrounds]
    if not pairs:
        raise ValueError("backgrounds must contain at least one background")
    return pairs


def generate_episode(
    seed: int,
    n_steps: int = 8,
    episode_id: Optional[str] = None,
    backgrounds: Iterable[Any] = DEFAULT_BACKGROUNDS,
    bg_change_prob: float = 0.6,
    start_attached_prob: float = 0.5,
    **kwargs: Any,
) -> dict:
    """Generate one deterministic continuous-interaction experience episode.

    Parameters
    ----------
    seed:
        Master seed.  Same seed + same arguments => byte-identical episode.
    n_steps:
        Number of agent actions (>= 0); the episode has ``n_steps + 1`` frames.
    episode_id:
        Defaults to ``f"episode-{seed}"``.
    backgrounds:
        Iterable of background specs: ``BG_RGB`` names, ``(name, rgb)`` pairs
        (novel named backgrounds) or bare ``(r, g, b)`` triples.  The initial
        background is drawn uniformly from this list; external changes also
        pick from it (always switching to a different entry).
    bg_change_prob:
        Probability, per middle step ``t = 1 .. n_steps-1``, that the
        background is changed externally before step ``t``.
    start_attached_prob:
        Probability that the single generated object starts attached.
    **kwargs:
        Optional generator knobs forwarded to
        ``InteractiveEnv.make_single_object``: ``color_jitter``, ``bg_jitter``,
        ``radii``, ``angles``.

    Returns
    -------
    dict
        Learner-facing keys (``LEARNER_KEYS``): ``episode_id``, ``seed``,
        ``n_steps``, ``initial_frame``, ``frames`` (n_steps+1 uint8
        (80,80,3)), ``actions`` (n_steps ints), ``sensors`` (n_steps+1 float32
        (3,)), ``events`` (n_steps outcome dicts), ``backgrounds`` (names per
        observation), ``background_rgb`` (triples per observation),
        ``external_changes`` (list of background interventions).
        Oracle-only sidecar under ``"oracle"``: ``initial_truth``,
        ``final_truth``, ``truth`` (one per observation) and ``initial_state``.
    """
    seed = int(seed)
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}")
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}")
    try:
        bg_change_prob = float(bg_change_prob)
    except (TypeError, ValueError) as exc:
        raise ValueError("bg_change_prob must be in [0, 1]") from exc
    if not (np.isfinite(bg_change_prob) and 0.0 <= bg_change_prob <= 1.0):
        raise ValueError(f"bg_change_prob must be in [0, 1], got {bg_change_prob!r}")
    try:
        start_attached_prob = float(start_attached_prob)
    except (TypeError, ValueError) as exc:
        raise ValueError("start_attached_prob must be in [0, 1]") from exc
    if not (np.isfinite(start_attached_prob) and 0.0 <= start_attached_prob <= 1.0):
        raise ValueError(
            f"start_attached_prob must be in [0, 1], got {start_attached_prob!r}"
        )
    unknown = sorted(set(kwargs) - set(_ALLOWED_EXTRA_KWARGS))
    if unknown:
        raise TypeError(
            "generate_episode got unexpected keyword argument(s): "
            + ", ".join(repr(k) for k in unknown)
        )
    bg_pairs = _normalize_backgrounds(backgrounds)
    resolved_id = f"episode-{seed}" if episode_id is None else str(episode_id)

    env = InteractiveEnv.make_single_object(
        seed,
        episode_id=resolved_id,
        start_attached_prob=start_attached_prob,
        backgrounds=bg_pairs,
        **kwargs,
    )
    # Independent JSON-friendly snapshot for replay (oracle side only).
    initial_state = env.state_dict()

    bg_rng = random.Random(f"{seed}:r1-bg")
    act_rng = random.Random(f"{seed}:r1-actions")

    frames: list[np.ndarray] = [env.render()]
    sensors: list[np.ndarray] = [env.sensors()]
    truth: list[dict] = [env.truth()]
    bg_names: list[str] = [str(env.world.bg_name)]
    bg_rgbs: list[list[int]] = [[int(c) for c in env.world.bg_rgb]]
    actions: list[int] = []
    events: list[dict] = []
    external_changes: list[dict] = []

    for t in range(n_steps):
        # External appearance intervention strictly before middle step t.
        if t >= 1 and bg_rng.random() < bg_change_prob:
            cur_name = str(env.world.bg_name)
            cur_rgb = tuple(int(c) for c in env.world.bg_rgb)
            options = [
                p for p in bg_pairs if p[0] != cur_name and tuple(p[1]) != cur_rgb
            ]
            if options:
                new_name, new_rgb = bg_rng.choice(options)
                env.set_background((new_name, new_rgb))
                external_changes.append(
                    {
                        "before_step": int(t),
                        "kind": "background",
                        "from": {"name": cur_name, "rgb": [int(c) for c in cur_rgb]},
                        "to": {
                            "name": str(new_name),
                            "rgb": [int(c) for c in new_rgb],
                        },
                    }
                )
                # Observation index t is the decision-time observation after
                # this external change: re-render / re-sense so the recorded
                # sequence stays consistent with what the policy acted on.
                frames[t] = env.render()
                sensors[t] = env.sensors()
                truth[t] = env.truth()
                bg_names[t] = str(env.world.bg_name)
                bg_rgbs[t] = [int(c) for c in env.world.bg_rgb]

        # Hold-aware exploration uses ONLY the visible holding sensor + rng.
        holding = bool(float(sensors[t][2]) > 0.5)
        action = hold_aware_action(holding, act_rng)
        result = env.step(action)
        actions.append(int(action))
        events.append(result["events"])
        frames.append(result["frame"])
        sensors.append(result["sensors"])
        truth.append(env.truth())
        bg_names.append(str(env.world.bg_name))
        bg_rgbs.append([int(c) for c in env.world.bg_rgb])

    return {
        "episode_id": resolved_id,
        "seed": seed,
        "n_steps": n_steps,
        "initial_frame": frames[0].copy(),
        "frames": frames,
        "actions": actions,
        "sensors": sensors,
        "events": events,
        "backgrounds": bg_names,
        "background_rgb": bg_rgbs,
        "external_changes": external_changes,
        "oracle": {
            "initial_truth": truth[0],
            "final_truth": truth[-1],
            "truth": truth,
            "initial_state": initial_state,
        },
    }


def generate_experience_bank(
    seeds: Iterable[int], n_steps: int = 8, **kwargs: Any
) -> list[dict]:
    """Simple wrapper: ``[generate_episode(seed, n_steps=n_steps, **kwargs) ...]``."""
    return [
        generate_episode(int(seed), n_steps=n_steps, **kwargs) for seed in seeds
    ]


def learner_view(episode: Mapping[str, Any]) -> dict:
    """Return only the learner-facing keys of an episode (drops ``oracle``)."""
    return {k: episode[k] for k in LEARNER_KEYS if k in episode}


def check_episode_consistency(episode: Mapping[str, Any]) -> dict:
    """Forward replay check for one generated episode.

    Rebuilds the env from ``oracle.initial_state``, applies the recorded
    external background changes before their steps, and checks that at every
    observation index the re-rendered frame / sensors / oracle truth equal the
    recorded ones, and that every replayed step's events equal the recorded
    events.  Returns a small JSON-friendly report.
    """
    actions = list(episode["actions"])
    events = list(episode["events"])
    frames = list(episode["frames"])
    sensors = list(episode["sensors"])
    oracle_truth = list(episode["oracle"]["truth"])
    n = len(actions)
    lengths_ok = (
        len(frames) == n + 1
        and len(sensors) == n + 1
        and len(events) == n
        and len(oracle_truth) == n + 1
        and len(episode.get("backgrounds", [])) == n + 1
        and len(episode.get("background_rgb", [])) == n + 1
    )
    issues: list[str] = []
    if not lengths_ok:
        issues.append("length mismatch between frames/sensors/events/truth")
    changes: dict[int, list[dict]] = {}
    for c in episode.get("external_changes", []):
        t = int(c.get("before_step", -1))
        changes.setdefault(t, []).append(c)
        if not (1 <= t <= max(n - 1, 0)):
            issues.append(f"external change before_step={t} outside 1..{n - 1}")

    frames_equal = sensors_equal = events_equal = truth_equal = lengths_ok
    n_observations = n_transitions = 0
    if lengths_ok:
        env = InteractiveEnv.from_state_dict(episode["oracle"]["initial_state"])
        for t in range(n + 1):
            for c in changes.get(t, []):
                env.set_background((c["to"]["name"], tuple(c["to"]["rgb"])))
            n_observations += 1
            if not np.array_equal(env.render(), frames[t]):
                frames_equal = False
                issues.append(f"frame mismatch at observation {t}")
            if not np.array_equal(env.sensors(), sensors[t]):
                sensors_equal = False
                issues.append(f"sensors mismatch at observation {t}")
            if env.truth() != oracle_truth[t]:
                truth_equal = False
                issues.append(f"oracle truth mismatch at observation {t}")
            if t == n:
                break
            out = env.step(actions[t])
            n_transitions += 1
            if out["events"] != events[t]:
                events_equal = False
                issues.append(f"events mismatch at step {t}")

    ok = bool(
        lengths_ok and frames_equal and sensors_equal and events_equal and truth_equal
        and not issues
    )
    return {
        "ok": ok,
        "n_steps": int(n),
        "n_observations_checked": int(n_observations),
        "n_transitions_checked": int(n_transitions),
        "lengths_ok": bool(lengths_ok),
        "frames_equal": bool(frames_equal),
        "sensors_equal": bool(sensors_equal),
        "events_equal": bool(events_equal),
        "oracle_truth_equal": bool(truth_equal),
        "n_issues": len(issues),
        "first_mismatch": issues[0] if issues else None,
    }


def summarize_bank(bank: Sequence[Mapping[str, Any]]) -> dict:
    """Aggregate a bank of episodes (oracle-side report; never learner input)."""
    n_episodes = len(bank)
    action_counts = {name: 0 for name in R1_ACTION_NAMES}
    outcome_counts: dict[str, int] = {}
    failure_outcome_counts: dict[str, int] = {}
    outcome_by_action: dict[str, dict[str, int]] = {}
    n_success = n_failure = n_transitions = n_frames = 0
    lengths_ok = holding_ok = bg_pixel_ok = True

    bg_name_counts: dict[str, int] = {}
    bg_rgb_counts: dict[str, int] = {}
    initial_bg_name_counts: dict[str, int] = {}
    initial_bg_rgb_counts: dict[str, int] = {}
    total_bg_changes = 0
    episodes_with_change = 0
    changes_by_step: dict[str, int] = {}
    change_pair_counts: dict[str, int] = {}

    color_counts = {c: 0 for c in COLORS}
    shape_counts = {s: 0 for s in SHAPES}
    radius_counts: dict[str, int] = {}
    angle_counts: dict[str, int] = {}
    combo_counts = {f"{s}|{c}": 0 for s in SHAPES for c in COLORS}
    initial_attached = 0
    object_count_counts: dict[str, int] = {}

    for ep in bank:
        frames = ep["frames"]
        sensors = ep["sensors"]
        events = ep["events"]
        actions = ep["actions"]
        n = len(actions)
        if not (
            len(frames) == n + 1
            and len(sensors) == n + 1
            and len(events) == n
            and len(ep["oracle"]["truth"]) == n + 1
        ):
            lengths_ok = False
        n_transitions += n
        n_frames += len(frames)

        for action in actions:
            action_counts[R1_ACTION_NAMES[int(action)]] += 1

        for t in range(n):
            ev = events[t]
            outcome = str(ev.get("outcome", "missing"))
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
            aname = str(ev.get("action_name", R1_ACTION_NAMES[int(actions[t])]))
            by = outcome_by_action.setdefault(aname, {})
            by[outcome] = by.get(outcome, 0) + 1
            if ev.get("success"):
                n_success += 1
            else:
                n_failure += 1
                failure_outcome_counts[outcome] = (
                    failure_outcome_counts.get(outcome, 0) + 1
                )
            if t < len(sensors) and t + 1 < len(sensors):
                if bool(float(sensors[t][2]) > 0.5) != (
                    ev.get("attached_before") is not None
                ):
                    holding_ok = False
                if bool(float(sensors[t + 1][2]) > 0.5) != (
                    ev.get("attached_after") is not None
                ):
                    holding_ok = False

        m = min(len(frames), len(ep.get("backgrounds", [])), len(ep.get("background_rgb", [])))
        for t in range(m):
            name = str(ep["backgrounds"][t])
            rgb = tuple(int(c) for c in ep["background_rgb"][t])
            bg_name_counts[name] = bg_name_counts.get(name, 0) + 1
            rgb_key = f"{rgb[0]},{rgb[1]},{rgb[2]}"
            bg_rgb_counts[rgb_key] = bg_rgb_counts.get(rgb_key, 0) + 1
            if tuple(int(c) for c in frames[t][0, 0]) != rgb:
                bg_pixel_ok = False
        if ep.get("backgrounds"):
            name0 = str(ep["backgrounds"][0])
            rgb0 = tuple(int(c) for c in ep["background_rgb"][0])
            initial_bg_name_counts[name0] = initial_bg_name_counts.get(name0, 0) + 1
            rgb0_key = f"{rgb0[0]},{rgb0[1]},{rgb0[2]}"
            initial_bg_rgb_counts[rgb0_key] = initial_bg_rgb_counts.get(rgb0_key, 0) + 1

        ext = list(ep.get("external_changes", []))
        if ext:
            episodes_with_change += 1
        for c in ext:
            total_bg_changes += 1
            step_key = str(c.get("before_step"))
            changes_by_step[step_key] = changes_by_step.get(step_key, 0) + 1
            pair_key = f'{c["from"]["name"]}->{c["to"]["name"]}'
            change_pair_counts[pair_key] = change_pair_counts.get(pair_key, 0) + 1

        initial_truth = ep["oracle"]["initial_truth"]
        objs = initial_truth.get("objects", [])
        object_count_counts[str(len(objs))] = object_count_counts.get(str(len(objs)), 0) + 1
        if initial_truth.get("attached") is not None:
            initial_attached += 1
        for o in objs:
            color = str(o["color"])
            shape = str(o["shape"])
            color_counts[color] = color_counts.get(color, 0) + 1
            shape_counts[shape] = shape_counts.get(shape, 0) + 1
            radius_counts[_num_key(o["radius"])] = (
                radius_counts.get(_num_key(o["radius"]), 0) + 1
            )
            angle_counts[_num_key(o["angle"])] = (
                angle_counts.get(_num_key(o["angle"]), 0) + 1
            )
            combo_counts[f"{shape}|{color}"] = (
                combo_counts.get(f"{shape}|{color}", 0) + 1
            )

    coverage_complete = {
        "colors": all(color_counts.get(c, 0) > 0 for c in COLORS),
        "shapes": all(shape_counts.get(s, 0) > 0 for s in SHAPES),
        "radii": all(radius_counts.get(_num_key(r), 0) > 0 for r in SIZE_RADII),
        "angles": all(angle_counts.get(_num_key(a), 0) > 0 for a in (0.0, 30.0)),
        "combos": all(
            combo_counts.get(f"{s}|{c}", 0) > 0 for s in SHAPES for c in COLORS
        ),
        "standard_backgrounds": all(
            initial_bg_name_counts.get(name, 0) > 0 for name in BG_RGB
        ),
    }
    return {
        "n_episodes": int(n_episodes),
        "n_transitions": int(n_transitions),
        "n_frames": int(n_frames),
        "n_initial_frames": int(n_episodes),
        "action_counts": action_counts,
        "action_probs": {
            name: _rate(count, n_transitions) for name, count in action_counts.items()
        },
        "n_success": int(n_success),
        "n_failure": int(n_failure),
        "success_rate": _rate(n_success, n_transitions),
        "failure_rate": _rate(n_failure, n_transitions),
        "outcome_counts": outcome_counts,
        "failure_outcome_counts": failure_outcome_counts,
        "outcome_by_action": outcome_by_action,
        "external_background_changes": {
            "total": int(total_bg_changes),
            "episodes_with_change": int(episodes_with_change),
            "episode_change_rate": _rate(episodes_with_change, n_episodes),
            "by_before_step": changes_by_step,
            "transition_counts": change_pair_counts,
        },
        "backgrounds_observed": {
            "name_counts_over_observations": bg_name_counts,
            "rgb_counts_over_observations": bg_rgb_counts,
            "unique_rgb": [
                [int(x) for x in key.split(",")]
                for key in sorted(
                    bg_rgb_counts,
                    key=lambda s: tuple(int(x) for x in s.split(",")),
                )
            ],
            "initial_name_counts": initial_bg_name_counts,
            "initial_rgb_counts": initial_bg_rgb_counts,
        },
        "oracle": {
            "basis": "initial_truth.objects per episode (oracle-only; never learner input)",
            "color_counts": color_counts,
            "shape_counts": shape_counts,
            "radius_counts": radius_counts,
            "angle_counts": angle_counts,
            "combo_counts": combo_counts,
            "combos_covered": int(sum(1 for v in combo_counts.values() if v > 0)),
            "n_combos": len(combo_counts),
            "combos_missing": [
                [s, c]
                for s in SHAPES
                for c in COLORS
                if combo_counts.get(f"{s}|{c}", 0) == 0
            ],
            "initial_attached_count": int(initial_attached),
            "initial_attached_rate": _rate(initial_attached, n_episodes),
            "object_count_by_episode": object_count_counts,
            "coverage_complete": coverage_complete,
        },
        "checks": {
            "lengths_ok": bool(lengths_ok),
            "holding_sensor_consistent": bool(holding_ok),
            "background_pixels_consistent": bool(bg_pixel_ok),
            "all_ok": bool(lengths_ok and holding_ok and bg_pixel_ok),
        },
    }


__all__ = [
    "DEFAULT_BACKGROUNDS",
    "HOLD_AWARE_PROBS",
    "LEARNER_KEYS",
    "ORACLE_KEY",
    "hold_aware_action",
    "generate_episode",
    "generate_experience_bank",
    "learner_view",
    "check_episode_consistency",
    "summarize_bank",
]
