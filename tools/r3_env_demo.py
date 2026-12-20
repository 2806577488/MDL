"""R3 demo: build the 100-episode continuous-interaction bank and write its summary.

Writes ``MDL/runs/r1/r3_env_summary.json`` (deterministic apart from nothing:
no timestamps) and prints a short console report.  This summary is an
oracle-side report for the R3 write-up, never learner training input.

Usage (from MDL)::

    python tools/r3_env_demo.py
    python tools/r3_env_demo.py --episodes 100 --steps 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.r1.env import (  # noqa: E402
    PUSH,
    R1_ACTION_NAMES,
    ROTATE,
    InteractiveEnv,
    paired_intervention,
)
from mdl.r1.experience import (  # noqa: E402
    check_episode_consistency,
    generate_experience_bank,
    summarize_bank,
)
from mdl.world import LEFT, NOOP  # noqa: E402

SUMMARY_FORMAT = "mdl-r1-r3-env-summary-v1"


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def _pair_record(
    label: str,
    seed: int,
    initial: InteractiveEnv,
    actions_a: list[int],
    actions_b: list[int],
    make_kwargs: dict | None = None,
) -> dict:
    res = paired_intervention(initial, actions_a, actions_b)
    a, b = res["a"], res["b"]
    diff_mask = a["frames"][1] != b["frames"][1]
    return {
        "label": label,
        "seed": int(seed),
        "make_kwargs": dict(make_kwargs or {}),
        "initial_truth": res["initial_truth"],
        "actions_a": [int(x) for x in a["actions"]],
        "actions_b": [int(x) for x in b["actions"]],
        "followup_actions_identical": bool(a["actions"][1:] == b["actions"][1:]),
        "initial_frames_byte_identical": bool(
            np.array_equal(res["initial_frame"], a["frames"][0])
            and np.array_equal(a["frames"][0], b["frames"][0])
        ),
        "initial_frame_sha256": _sha256(res["initial_frame"]),
        "first_action_frames_identical": bool(
            np.array_equal(a["frames"][1], b["frames"][1])
        ),
        "first_action_bytes_differing": int(np.count_nonzero(diff_mask)),
        "first_action_pixels_differing": int(np.count_nonzero(np.any(diff_mask, axis=-1))),
        "branch_a_outcomes": [str(e["outcome"]) for e in a["events"]],
        "branch_b_outcomes": [str(e["outcome"]) for e in b["events"]],
        "branch_a_success": [bool(e["success"]) for e in a["events"]],
        "branch_b_success": [bool(e["success"]) for e in b["events"]],
        "branch_a_failures": int(sum(1 for e in a["events"] if not e["success"])),
        "branch_b_failures": int(sum(1 for e in b["events"] if not e["success"])),
        "branch_a_event_outline": [
            {
                "action_id": int(e["action_id"]),
                "action_name": str(e["action_name"]),
                "outcome": str(e["outcome"]),
                "success": bool(e["success"]),
            }
            for e in a["events"]
        ],
        "branch_b_event_outline": [
            {
                "action_id": int(e["action_id"]),
                "action_name": str(e["action_name"]),
                "outcome": str(e["outcome"]),
                "success": bool(e["success"]),
            }
            for e in b["events"]
        ],
        "sensors_a": [[round(float(v), 6) for v in s] for s in a["sensors"]],
        "sensors_b": [[round(float(v), 6) for v in s] for s in b["sensors"]],
        "frame_sha256_a": [_sha256(f) for f in a["frames"]],
        "frame_sha256_b": [_sha256(f) for f in b["frames"]],
    }


def _find_seed(predicate, limit: int = 500) -> int:
    for seed in range(limit):
        if predicate(seed):
            return seed
    raise RuntimeError("no suitable demo seed found")


def _make_pair_examples() -> list[dict]:
    push_actions = [PUSH, NOOP, LEFT, NOOP]
    noop_actions = [NOOP, NOOP, LEFT, NOOP]
    rotate_actions = [ROTATE, NOOP, LEFT, NOOP]

    def _push_ok(seed: int) -> bool:
        initial = InteractiveEnv.make_single_object(seed)
        if initial.world.attached is not None:
            return False
        return initial.clone().step(PUSH)["events"]["outcome"] == "moved"

    seed_push = _find_seed(_push_ok)
    push_example = _pair_record(
        "push_moved_vs_noop",
        seed_push,
        InteractiveEnv.make_single_object(seed_push),
        push_actions,
        noop_actions,
    )

    def _rotate_attached_ok(seed: int) -> bool:
        initial = InteractiveEnv.make_single_object(seed, start_attached_prob=1.0)
        if initial.world.objects[0].shape == "circle":
            return False  # circle rotation is visually invariant
        res = paired_intervention(initial, rotate_actions, push_actions)
        return (
            res["a"]["events"][0]["outcome"] == "rotated"
            and res["b"]["events"][0]["outcome"] == "busy_holding"
            and not np.array_equal(res["a"]["frames"][1], res["b"]["frames"][1])
        )

    seed_attached = _find_seed(_rotate_attached_ok)
    attached_example = _pair_record(
        "rotate_rotated_vs_push_busy_holding",
        seed_attached,
        InteractiveEnv.make_single_object(seed_attached, start_attached_prob=1.0),
        rotate_actions,
        push_actions,
        make_kwargs={"start_attached_prob": 1.0},
    )

    def _rotate_fail_ok(seed: int) -> bool:
        initial = InteractiveEnv.make_single_object(seed)
        if initial.world.attached is not None:
            return False
        res = paired_intervention(initial, rotate_actions, noop_actions)
        return (
            res["a"]["events"][0]["outcome"] == "no_object_held"
            and not res["a"]["events"][0]["success"]
            and res["b"]["events"][0]["outcome"] == "noop"
            and np.array_equal(res["a"]["frames"][1], res["b"]["frames"][1])
        )

    seed_fail = _find_seed(_rotate_fail_ok)
    failed_example = _pair_record(
        "rotate_no_object_held_vs_noop",
        seed_fail,
        InteractiveEnv.make_single_object(seed_fail),
        rotate_actions,
        noop_actions,
    )

    return [push_example, attached_example, failed_example]


def build_summary(
    n_episodes: int = 100,
    n_steps: int = 8,
    seed_start: int = 0,
    backgrounds: tuple = ("dark", "slate", "light"),
    bg_change_prob: float = 0.6,
    start_attached_prob: float = 0.5,
) -> dict:
    seeds = list(range(int(seed_start), int(seed_start) + int(n_episodes)))
    gen_kwargs = dict(
        n_steps=int(n_steps),
        backgrounds=tuple(backgrounds),
        bg_change_prob=float(bg_change_prob),
        start_attached_prob=float(start_attached_prob),
    )
    bank = generate_experience_bank(seeds, **gen_kwargs)
    summary = summarize_bank(bank)

    # -- forward replay consistency: recorded episode == rebuilt env rollout --
    checks = [check_episode_consistency(ep) for ep in bank]
    forward = {
        "method": (
            "Rebuild env from oracle.initial_state, apply each recorded external "
            "background change before its step, then compare every re-rendered "
            "frame / sensor vector / oracle truth at each observation index and "
            "every replayed step's events with the recorded episode."
        ),
        "all_ok": bool(all(c["ok"] for c in checks)),
        "episodes_checked": int(len(checks)),
        "observations_checked": int(sum(c["n_observations_checked"] for c in checks)),
        "transitions_checked": int(sum(c["n_transitions_checked"] for c in checks)),
        "all_lengths_ok": bool(all(c["lengths_ok"] for c in checks)),
        "all_frames_equal": bool(all(c["frames_equal"] for c in checks)),
        "all_sensors_equal": bool(all(c["sensors_equal"] for c in checks)),
        "all_events_equal": bool(all(c["events_equal"] for c in checks)),
        "all_oracle_truth_equal": bool(all(c["oracle_truth_equal"] for c in checks)),
        "n_failed_episodes": int(sum(1 for c in checks if not c["ok"])),
        "failed_episode_ids": [
            ep["episode_id"] for ep, c in zip(bank, checks) if not c["ok"]
        ],
    }

    # -- determinism: regenerate the whole bank from the same seeds/params --
    bank2 = generate_experience_bank(seeds, **gen_kwargs)
    repro = {
        "episodes_compared": int(len(bank)),
        "all_initial_frames_byte_identical": bool(
            all(
                np.array_equal(a["initial_frame"], b["initial_frame"])
                for a, b in zip(bank, bank2)
            )
        ),
        "all_frames_byte_identical": bool(
            all(
                np.array_equal(fa, fb)
                for a, b in zip(bank, bank2)
                for fa, fb in zip(a["frames"], b["frames"])
            )
        ),
        "all_sensors_identical": bool(
            all(
                np.array_equal(sa, sb)
                for a, b in zip(bank, bank2)
                for sa, sb in zip(a["sensors"], b["sensors"])
            )
        ),
        "all_actions_identical": bool(
            all(a["actions"] == b["actions"] for a, b in zip(bank, bank2))
        ),
        "all_events_identical": bool(
            all(a["events"] == b["events"] for a, b in zip(bank, bank2))
        ),
        "all_backgrounds_identical": bool(
            all(
                a["backgrounds"] == b["backgrounds"]
                and a["background_rgb"] == b["background_rgb"]
                for a, b in zip(bank, bank2)
            )
        ),
        "all_external_changes_identical": bool(
            all(a["external_changes"] == b["external_changes"] for a, b in zip(bank, bank2))
        ),
        "all_oracle_identical": bool(
            all(a["oracle"] == b["oracle"] for a, b in zip(bank, bank2))
        ),
    }
    repro["all_identical"] = bool(all(bool(v) for v in repro.values() if isinstance(v, bool)))

    return {
        "format": SUMMARY_FORMAT,
        "generated_by": "tools/r3_env_demo.py",
        "note": (
            "Oracle-side R3 demo summary for reporting only; never learner input. "
            "Frames/sensors/actions are the learner-visible experience; "
            "oracle fields (colour/shape/etc.) are isolated in mdl.r1.experience."
        ),
        "params": {
            "seed_start": int(seed_start),
            "n_episodes": int(n_episodes),
            "seed_first": seeds[0] if seeds else None,
            "seed_last": seeds[-1] if seeds else None,
            "n_steps": int(n_steps),
            "backgrounds": [
                b if isinstance(b, str) else {"name": b[0], "rgb": list(b[1])}
                for b in backgrounds
            ],
            "bg_change_prob": float(bg_change_prob),
            "start_attached_prob": float(start_attached_prob),
        },
        "actions": list(R1_ACTION_NAMES),
        "extended_action_ids": {"push": PUSH, "rotate": ROTATE},
        "summary": summary,
        "forward_consistency": forward,
        "reproducibility": repro,
        "paired_interventions": _make_pair_examples(),
    }


def _print_report(data: dict, out_path: Path, elapsed: float) -> None:
    s = data["summary"]
    p = data["params"]
    print("R3 environment demo summary ->", out_path)
    print(
        f"episodes={s['n_episodes']} (seeds {p['seed_first']}..{p['seed_last']}) "
        f"steps={s['n_transitions']} n_steps={p['n_steps']} "
        f"frames={s['n_frames']} (initial frames={s['n_initial_frames']})"
    )
    print("actions:", ", ".join(f"{k}={v}" for k, v in s["action_counts"].items()))
    print(
        f"success={s['n_success']} ({s['success_rate']:.4f})  "
        f"failure={s['n_failure']} ({s['failure_rate']:.4f})"
    )
    print("outcomes:", ", ".join(f"{k}={v}" for k, v in sorted(s["outcome_counts"].items())))
    print(
        "failure outcomes:",
        ", ".join(f"{k}={v}" for k, v in sorted(s["failure_outcome_counts"].items())),
    )
    bgc = s["external_background_changes"]
    print(
        f"external background changes: total={bgc['total']} "
        f"episodes_with_change={bgc['episodes_with_change']} "
        f"episode_change_rate={bgc['episode_change_rate']:.4f}"
    )
    o = s["oracle"]
    cov = o["coverage_complete"]
    print(
        f"oracle coverage: colors={cov['colors']} shapes={cov['shapes']} "
        f"radii={cov['radii']} angles={cov['angles']} "
        f"combos={o['combos_covered']}/{o['n_combos']} "
        f"standard_backgrounds={cov['standard_backgrounds']}"
    )
    print(
        f"initial_attached={o['initial_attached_count']}/{s['n_episodes']} "
        f"({o['initial_attached_rate']:.2f}); checks all_ok={s['checks']['all_ok']}"
    )
    fc = data["forward_consistency"]
    print(
        f"forward consistency: all_ok={fc['all_ok']} episodes={fc['episodes_checked']} "
        f"observations={fc['observations_checked']} transitions={fc['transitions_checked']} "
        f"failed={fc['n_failed_episodes']}"
    )
    rp = data["reproducibility"]
    print(
        f"reproducibility: all_identical={rp['all_identical']} "
        f"episodes_compared={rp['episodes_compared']}"
    )
    for ex in data["paired_interventions"]:
        print(
            f"pair [{ex['label']}] seed={ex['seed']}: "
            f"a={ex['branch_a_outcomes']} b={ex['branch_b_outcomes']} "
            f"first_frames_equal={ex['first_action_frames_identical']} "
            f"bytes_differing_after_first={ex['first_action_bytes_differing']}"
        )
    print(f"wrote {out_path} ({elapsed:.2f}s)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--bg-change-prob", type=float, default=0.6)
    ap.add_argument("--start-attached-prob", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "r1" / "r3_env_summary.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    data = build_summary(
        n_episodes=args.episodes,
        n_steps=args.steps,
        seed_start=args.seed_start,
        bg_change_prob=args.bg_change_prob,
        start_attached_prob=args.start_attached_prob,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _print_report(data, out, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
