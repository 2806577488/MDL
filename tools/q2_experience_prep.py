"""Q2 (P2): generate a small multi-object experience demo and verify the data plumbing.

PREPARATION ONLY — no relational learner is trained or evaluated here.  The
script generates 24 deterministic multi-object episodes x 8 steps plus one
paired-intervention example (2 branches, shared initial state, push vs noop),
then writes only a small JSON summary to ``runs/q2/q2_experience_summary.json``
(no frames / PNGs are written).

Run from the MDL directory with the bundled Python:

    python tools/q2_experience_prep.py
    python -m unittest tests.test_q2_experience_prep -v
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q2 import multi_experience as q2  # noqa: E402
from mdl.world import DOWN, LEFT, NOOP, RIGHT, UP, shape_mask  # noqa: E402
from mdl.r1.env import PUSH  # noqa: E402

DEMO_N_EPISODES = 24
DEMO_N_STEPS = 8
PAIR_ID = "q2-pair-demo"
PAIR_BRANCHES = (
    {"name": "push_then_common", "actions": [PUSH, LEFT, RIGHT, UP, DOWN, NOOP, NOOP, NOOP]},
    {"name": "noop_then_common", "actions": [NOOP, LEFT, RIGHT, UP, DOWN, NOOP, NOOP, NOOP]},
)

FORBIDDEN_LEARNER_KEYS = {
    "oracle", "truth", "objects", "initial_state", "initial_truth", "final_truth",
    "relations", "relation_events", "occlusion", "occlusion_plan", "attribution",
    "events_full", "track_id", "shape", "color", "radius", "angle", "position",
    "attached", "attached_before", "attached_after", "rgb", "state_valid",
    "min_gap_ok", "adjacent", "x", "y", "occluders",
}

LIMITATIONS = [
    "No gravity, support, stacking or support-from-occluder physics exists in this 2D world; support/being-supported is NOT implemented (design only, needs environment extension).",
    "No object-object collision response, contact force, object-object pushing or occlusion-as-support exists; only effector-object reach contact, grasp/release, carry, push, grow/shrink and rotate are real.",
    "'contact'/'separation' are geometric proxies: object-object 'adjacent' = extent gap <= 4 px (World.relation_truth), effector 'contact' = centre distance <= radius + 2.5 px; they are not force feedback.",
    "World carry does not collision-check against other objects; min-gap violations are real recorded world outcomes (oracle state_valid=false) and are counted, not hidden or repaired.",
    "Paired rollouts copy one initial state but each branch's initial and follow-up observations/actions are counted as real budget; copies are not free.",
    "No relational learner was trained or evaluated; no relation/causal learning claim is made; Q1 pass/fail is a separate gate not evaluated by this script.",
    "The angle/position/occlusion truth, attribution and object identities are oracle-only; learner_view drops them.",
]


def _walk(obj, key=None, path=()):
    yield key, obj, path
    if isinstance(obj, np.ndarray):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, k, path + (str(k),))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk(v, None, path + (str(i),))


def _strip_arrays(obj):
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, dict):
        return {k: _strip_arrays(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_arrays(v) for v in obj]
    return obj


def _learner_violations(item, label):
    """Scan a learner view for oracle keys / semantic labels (returns list)."""
    learner = q2.learner_view(item)
    violations = []
    items = list(_walk(learner))
    for key, value, path in items:
        if key is not None and key in FORBIDDEN_LEARNER_KEYS:
            violations.append({"item": label, "path": "/".join(path), "key": key})
        if isinstance(value, str) and value in {"circle", "square", "triangle", "diamond", "red", "blue", "green", "yellow"}:
            violations.append({"item": label, "path": "/".join(path), "value": value})
    blob = json.dumps(_strip_arrays(learner), sort_keys=True)
    for needle in ('"oracle"', '"track_id"', '"relations"', '"occlusion"', '"attribution"'):
        if needle in blob:
            violations.append({"item": label, "needle": needle})
    return violations


def _episode_equal(a, b):
    if not (np.array_equal(a["frames"], b["frames"]) and np.array_equal(a["sensors"], b["sensors"])):
        return False
    for key in ("actions", "events", "backgrounds", "background_rgb", "external_changes", "oracle"):
        if a[key] != b[key]:
            return False
    return True


def _pair_equal(a, b):
    if not (np.array_equal(a["initial_frame"], b["initial_frame"]) and np.array_equal(a["initial_sensors"], b["initial_sensors"])):
        return False
    if len(a["branches"]) != len(b["branches"]):
        return False
    for ba, bb in zip(a["branches"], b["branches"]):
        for key in ("name", "pair_id", "actions", "events", "backgrounds", "background_rgb", "external_changes", "oracle"):
            if ba[key] != bb[key]:
                return False
        if not (np.array_equal(ba["frames"], bb["frames"]) and np.array_equal(ba["sensors"], bb["sensors"])):
            return False
    return True


def _build_pair():
    branches = [
        {"name": b["name"], "actions": list(b["actions"])} for b in PAIR_BRANCHES
    ]
    return q2.run_paired_intervention(q2.make_controlled_pair_env(), branches, pair_id=PAIR_ID)


def _render_visible_object_count(ep):
    """How many initial oracle objects are actually visible with their own rgb in frame 0."""
    truth = ep["oracle"]["truth"][0]
    frame = ep["frames"][0]
    visible = 0
    for obj in truth["objects"]:
        mask = shape_mask(obj["shape"], float(obj["radius"]), float(obj["x"]), float(obj["y"]), float(obj.get("angle", 0.0)))
        if np.all(frame[mask] == np.array(obj["rgb"], dtype=np.uint8)):
            visible += 1
    return visible


def build_report(n_episodes=DEMO_N_EPISODES, n_steps=DEMO_N_STEPS):
    seeds = list(range(int(n_episodes)))
    episodes = [q2.generate_multi_episode(seed, n_steps=n_steps) for seed in seeds]
    pair = _build_pair()
    summary = q2.summarize_episodes(episodes, [pair])

    # ---- determinism (regenerate everything from scratch) -----------------
    episodes_again = [q2.generate_multi_episode(seed, n_steps=n_steps) for seed in seeds]
    episodes_identical = sum(1 for a, b in zip(episodes, episodes_again) if _episode_equal(a, b))
    pair_again = _build_pair()
    pair_identical = bool(_pair_equal(pair, pair_again))

    # ---- forward replay ----------------------------------------------------
    replay_reports = [q2.check_episode_consistency(ep) for ep in episodes]
    pair_replay = q2.check_pair_consistency(pair)

    # ---- JSON roundtrip + replay ------------------------------------------
    roundtrip_ok = 0
    for ep in episodes:
        restored = q2.episode_from_serializable(json.loads(json.dumps(q2.episode_to_serializable(ep))))
        roundtrip_ok += int(q2.check_episode_consistency(restored)["ok"])
    pair_restored = q2.paired_from_serializable(json.loads(json.dumps(q2.to_jsonable(pair))))
    pair_roundtrip = q2.check_pair_consistency(pair_restored)

    # ---- oracle isolation ---------------------------------------------------
    violations = []
    for index, ep in enumerate(episodes):
        violations.extend(_learner_violations(ep, f"episode-{index}"))
    violations.extend(_learner_violations(pair, "pair"))
    for branch in pair["branches"]:
        violations.extend(_learner_violations(branch, f"pair/{branch['name']}"))
    oracle_present = sum(1 for ep in episodes if isinstance(ep.get("oracle"), dict))
    oracle_present += int(isinstance(pair.get("oracle"), dict))
    oracle_present += sum(1 for b in pair["branches"] if isinstance(b.get("oracle"), dict))

    # ---- rendering / real action effects -----------------------------------
    episodes_all_objects_visible = sum(
        1
        for ep in episodes
        if _render_visible_object_count(ep) == len(ep["oracle"]["initial_truth"]["objects"])
    )
    transitions_with_frame_change = 0
    transitions_with_oracle_object_motion = 0
    push_results: Counter = Counter()
    grasp_results: Counter = Counter()
    for ep in episodes:
        for t in range(len(ep["actions"])):
            if not np.array_equal(ep["frames"][t], ep["frames"][t + 1]):
                transitions_with_frame_change += 1
            attr = ep["oracle"]["attribution"][t]
            if attr["moved"] or attr["resized"] or attr["rotated"]:
                transitions_with_oracle_object_motion += 1
            ev = ep["events"][t]
            if "push" in ev:
                push_results[str(ev["push"]["result"])] += 1
            if "grasp" in ev:
                grasp_results[str(ev["grasp"]["result"])] += 1

    # ---- pair demo evidence -------------------------------------------------
    a, b = pair["branches"]
    per_branch_budget = q2.paired_budget(pair)["per_branch"]
    pair_entry = summary["paired"]["entries"][0]
    pair_detail = {
        "pair_id": PAIR_ID,
        "controlled_scene": "make_controlled_pair_env(): circle(red,r5)@(31.75,40), square(blue,r5)@(48.25,40), effector@(41.25,40); extent gap 3.5 px (adjacent), legal placement",
        "branches": [
            {
                "name": branch["name"],
                "actions": list(branch["actions"]),
                "budget": per_branch_budget[i],
                "first_action_visible_event": branch["events"][0],
                "adjacent_at_observation_0": bool(branch["oracle"]["relations"][0]["pairs"][0]["adjacent"]),
                "adjacent_at_observation_1": bool(branch["oracle"]["relations"][1]["pairs"][0]["adjacent"]),
                "extent_gap_px_at_observation_1": branch["oracle"]["relations"][1]["pairs"][0]["extent_gap_px"],
                "step0_relation_event": branch["oracle"]["relation_events"][0]["pairs"][0]["event"],
                "step0_attribution_moved": branch["oracle"]["attribution"][0]["moved"],
            }
            for i, branch in enumerate(pair["branches"])
        ],
        "initial_frames_identical": pair_entry["initial_frames_identical"],
        "initial_sensors_identical": pair_entry["initial_sensors_identical"],
        "initial_states_identical": pair_entry["initial_states_identical"],
        "initial_truths_identical": pair_entry["initial_truths_identical"],
        "first_actions_differ": pair_entry["first_actions_differ"],
        "frame_divergence_counts_by_step": pair_entry["frame_divergence_counts_by_step"],
        "relation_divergence_counts_by_step": pair_entry["relation_divergence_counts_by_step"],
        "obs1_frame_diff_pixels": int(np.any(a["frames"][1] != b["frames"][1], axis=-1).sum()),
        "obs1_sensor_diff": [round(float(x), 6) for x in (a["sensors"][1] - b["sensors"][1])],
    }

    ep_budget = summary["budget"]["episodes"]
    pair_budget = summary["budget"]["paired_branches"]
    combined_budget = summary["budget"]["combined"]

    def _headline(b):
        return {
            k: b[k]
            for k in (
                "episodes", "actions", "initial_observations", "followup_observations",
                "total_observations", "unique_initial_states",
            )
        } | ({"n_branches": b["n_branches"]} if "n_branches" in b else {})

    budget_headline = {
        "independent_episodes": _headline(ep_budget),
        "paired_branches": _headline(pair_budget),
        "combined": _headline(combined_budget),
        "note": "each paired branch is counted as one rollout/episode; its initial + follow-up observations and actions are all counted even though the initial state is shared",
    }
    budget_ok = bool(
        ep_budget["episodes"] == n_episodes
        and ep_budget["actions"] == summary["actions"]["count"]
        and ep_budget["initial_observations"] == n_episodes
        and ep_budget["followup_observations"] == ep_budget["actions"]
        and combined_budget["episodes"] == ep_budget["episodes"] + pair_budget["episodes"]
        and combined_budget["actions"] == ep_budget["actions"] + pair_budget["actions"]
        and combined_budget["initial_observations"] == ep_budget["initial_observations"] + pair_budget["initial_observations"]
        and combined_budget["followup_observations"] == ep_budget["followup_observations"] + pair_budget["followup_observations"]
        and pair_budget["episodes"] == 2
        and pair_budget["initial_observations"] == 2
        and pair_budget["followup_observations"] == 16
        and pair_budget["actions"] == 16
        and pair_budget["unique_initial_states"] == 1
        and [row["episodes"] for row in per_branch_budget] == [1, 1]
        and [row["initial_observations"] for row in per_branch_budget] == [1, 1]
        and [row["followup_observations"] for row in per_branch_budget] == [8, 8]
    )

    determinism_ok = bool(episodes_identical == n_episodes and pair_identical)
    replay_ok = bool(
        all(r["ok"] for r in replay_reports)
        and pair_replay["ok"]
        and sum(r["n_observations_checked"] for r in replay_reports) == n_episodes * (n_steps + 1)
        and sum(r["n_transitions_checked"] for r in replay_reports) == n_episodes * n_steps
    )
    roundtrip_all_ok = bool(roundtrip_ok == n_episodes and pair_roundtrip["ok"])
    isolation_ok = bool(not violations and oracle_present == n_episodes + 1 + 2)
    rendering_ok = bool(
        episodes_all_objects_visible == n_episodes
        and transitions_with_frame_change > 0
        and transitions_with_oracle_object_motion > 0
        and pair_detail["obs1_frame_diff_pixels"] > 0
        and pair_entry["any_frame_divergence"]
        and pair_entry["any_relation_divergence"]
        and pair_entry["first_actions_differ"]
        and pair_detail["branches"][0]["step0_relation_event"] == "separation"
        and pair_detail["branches"][1]["step0_relation_event"] == "contact_persisted"
    )

    verification = {
        "all_ok": bool(determinism_ok and replay_ok and roundtrip_all_ok and isolation_ok and rendering_ok and budget_ok),
        "determinism": {
            "ok": determinism_ok,
            "episodes_checked": n_episodes,
            "episodes_identical": int(episodes_identical),
            "pair_checked": 1,
            "pair_identical": bool(pair_identical),
            "fields_compared": ["frames", "sensors", "actions", "events", "backgrounds", "background_rgb", "external_changes", "oracle"],
        },
        "replay": {
            "ok": replay_ok,
            "episodes_checked": n_episodes,
            "episodes_ok": int(sum(1 for r in replay_reports if r["ok"])),
            "observations_checked": int(sum(r["n_observations_checked"] for r in replay_reports)),
            "transitions_checked": int(sum(r["n_transitions_checked"] for r in replay_reports)),
            "pair_ok": bool(pair_replay["ok"]),
            "pair_observations_checked": int(sum(r["n_observations_checked"] for r in pair_replay["per_branch"])),
            "pair_transitions_checked": int(sum(r["n_transitions_checked"] for r in pair_replay["per_branch"])),
        },
        "serialization_roundtrip": {
            "ok": roundtrip_all_ok,
            "episodes_roundtrip_replay_ok": int(roundtrip_ok),
            "episodes_checked": n_episodes,
            "pair_roundtrip_replay_ok": bool(pair_roundtrip["ok"]),
        },
        "oracle_isolation": {
            "ok": isolation_ok,
            "episodes_checked": n_episodes,
            "pair_objects_checked": 3,
            "oracle_sidecars_present": int(oracle_present),
            "violations": violations,
        },
        "rendering_and_actions": {
            "ok": rendering_ok,
            "episodes_all_initial_objects_visible_in_frame0": int(episodes_all_objects_visible),
            "episodes_checked": n_episodes,
            "transitions_with_frame_change": int(transitions_with_frame_change),
            "transitions_with_oracle_object_motion": int(transitions_with_oracle_object_motion),
            "push_outcomes": {k: int(v) for k, v in sorted(push_results.items())},
            "grasp_outcomes": {k: int(v) for k, v in sorted(grasp_results.items())},
            "push_moved_events": int(push_results.get("moved", 0)),
            "grasp_attached_events": int(grasp_results.get("attached", 0)),
            "failure_events": int(summary["actions"]["failure_count"]),
            "pair_initial_frames_identical": bool(pair_entry["initial_frames_identical"]),
            "pair_obs1_frame_diff_pixels": int(pair_detail["obs1_frame_diff_pixels"]),
            "pair_relation_divergence": bool(pair_entry["any_relation_divergence"]),
            "ok_basis": "all initial objects rendered; >0 real frame/object changes; paired branches identical at t0 and differ in frame+relation after the first action; push branch separates adjacent objects while noop persists",
        },
        "budget": {
            "ok": budget_ok,
            "combined_equals_independent_plus_paired": bool(
                combined_budget["episodes"] == ep_budget["episodes"] + pair_budget["episodes"]
                and combined_budget["actions"] == ep_budget["actions"] + pair_budget["actions"]
            ),
        },
    }

    demo = {
        "seeds": seeds,
        "n_episodes": int(n_episodes),
        "n_steps": int(n_steps),
        "n_objects_rule": "2 or 3 drawn from the scene RNG (n_objects=None)",
        "generation_defaults": {
            "layout": "mixed (near/spread per episode)",
            "backgrounds": list(q2.DEFAULT_BACKGROUNDS),
            "bg_change_prob": 0.3,
            "occluder_prob": 0.5,
            "full_occlusion_prob": 0.35,
            "start_attached_prob": 0.2,
            "near_effector_prob": 0.75,
            "adjacency_gap_px": q2.ADJACENCY_GAP_PX,
        },
        "pair": {
            "pair_id": PAIR_ID,
            "branches": [{"name": b["name"], "actions": list(b["actions"])} for b in PAIR_BRANCHES],
            "note": "experimenter-specified first action (push vs noop), identical 7 follow-up actions; action selection for random episodes uses only visible holding + RNG",
        },
        "frames_written_to_disk": 0,
        "frames_in_memory_bytes": int(sum(ep["frames"].nbytes for ep in episodes)),
        "sensors_in_memory_bytes": int(sum(ep["sensors"].nbytes for ep in episodes)),
        "episodes_serialized_to_disk": 0,
    }

    report = {
        "schema": "mdl-q2-experience-prep-demo-v1",
        "title": "Q2 (P2) multi-object experience preparation demo",
        "preparation_only": True,
        "relation_learning_run": False,
        "relational_learning_claimed": False,
        "status": "preparation data/interface implemented, run and self-verified; formal relation learning NOT run; not a relation-learning result",
        "demo": demo,
        "budget_headline": budget_headline,
        "summary": summary,
        "pair_demo": pair_detail,
        "verification": verification,
        "limitations": LIMITATIONS,
        "reproduce": {
            "cwd": "MDL",
            "demo": "python tools/q2_experience_prep.py",
            "tests": "python -m unittest tests.test_q2_experience_prep -v",
            "note": "use the bundled Python (numpy + Pillow, no torch needed); Q2 data is separate from the Q1 single-object budget",
        },
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the Q2 multi-object experience preparation demo summary (JSON only).")
    parser.add_argument("--n-episodes", type=int, default=DEMO_N_EPISODES)
    parser.add_argument("--n-steps", type=int, default=DEMO_N_STEPS)
    parser.add_argument("--out", default=None, help="output JSON path (default: runs/q2/q2_experience_summary.json under MDL)")
    args = parser.parse_args(argv)
    if args.n_episodes < 1:
        parser.error("--n-episodes must be >= 1")
    if args.n_steps < 0:
        parser.error("--n-steps must be >= 0")
    report = build_report(args.n_episodes, args.n_steps)
    out_path = Path(args.out) if args.out else ROOT / "runs" / "q2" / "q2_experience_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    v = report["verification"]
    bh = report["budget_headline"]
    s = report["summary"]
    print("Q2 experience preparation demo (PREPARATION ONLY; no relation learning run)")
    print("all_ok:", v["all_ok"])
    print("independent episodes budget:", bh["independent_episodes"])
    print("paired branches budget:", bh["paired_branches"])
    print("combined budget:", bh["combined"])
    print("objects initial counts:", s["objects"]["n_objects_initial_counts"], "total:", s["objects"]["total_initial_objects"])
    print("combos distinct:", s["objects"]["distinct_combos"], "/", s["objects"]["n_standard_combos"])
    print("actions:", s["actions"]["count"], "success:", s["actions"]["success_count"], "failure:", s["actions"]["failure_count"])
    print("outcomes:", s["actions"]["outcome_counts"])
    print("relations:", {k: s["relations"][k] for k in ("adjacent_pair_observations", "episodes_with_adjacent_pair", "episodes_with_contact_onset", "episodes_with_separation", "state_invalid_observations")})
    print("pair_event_counts:", s["relations"]["pair_event_counts"])
    print("occlusion:", s["occlusion"])
    print("external:", s["external"])
    print("pair:", {k: report["pair_demo"][k] for k in ("initial_frames_identical", "first_actions_differ", "obs1_frame_diff_pixels", "relation_divergence_counts_by_step")})
    print("verification:", {k: (vv.get("ok") if isinstance(vv, dict) else vv) for k, vv in v.items() if k != "all_ok"})
    print("written:", out_path)
    return 0 if v["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
