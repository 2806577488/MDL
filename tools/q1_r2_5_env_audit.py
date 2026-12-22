"""Stage A: audit Q1-R2.5 multi-object continuous experience, identifiability and oracle isolation."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_5.env import (
    generate_episode, learner_view, replay_exact, scene_seed_table, _all_keys, budget_summary,
)
from mdl.q1_r2_5.protocol import PROTOCOL_VERSION, ENV_AUDIT_SEEDS, EVENT_PLANS
from mdl.q1_r2_5.env import LEARNER_FORBIDDEN_KEYS


def _deep_equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def main() -> int:
    out_path = ROOT / "runs/q1_r2_5/env_audit.json"; out_path.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    plan_counts = Counter(); n_counts = Counter(); events = Counter(); duplicate_counts = 0; twin_cases = 0
    ambiguous_episodes = 0; ambiguity_visual_equal = 0; ambiguity_candidate_ok = 0
    crossing_overlap_cases = 0; crossing_cases = 0; replay_ok = 0; deterministic_ok = 0
    isolation_ok = 0; fixed_camera_ok = 0; budget_ok = 0; candidate_singleton_ok = 0
    visible_fraction_bad = 0
    for seed in ENV_AUDIT_SEEDS:
        table = scene_seed_table(seed)
        for split, idxs in (("train", range(0, 27)), ("val", range(0, 27)), ("test", range(0, 27))):
            for index in idxs:
                ep = generate_episode(table[split][index], split, index)
                plan = ep["oracle"]["plan"]; plan_counts[plan] += 1
                n = ep["oracle"]["n_objects_true"]; n_counts[n] += 1
                evtags = set().union(*[set(e) for e in ep["oracle"]["events"]])
                for k in ("rotation", "resize", "partial_occlusion", "full_occlusion", "offscreen", "reappear", "crossing", "background_change", "ambiguous"):
                    if k in evtags: events[k] += 1
                # duplicate-appearance pairs
                init = ep["oracle"]["objects_initial"]
                dup = sum(1 for i in range(len(init)) for j in range(i + 1, len(init))
                          if (init[i]["shape"], init[i]["color"], init[i]["radius"]) == (init[j]["shape"], init[j]["color"], init[j]["radius"]))
                if dup:
                    duplicate_counts += 1; twin_cases += 1
                # visibility fraction sanity
                for tr in ep["oracle"]["truth"]:
                    for o in tr["objects"]:
                        if o["visible_fraction"] > 1.0001 or o["visible_fraction"] < 0.0:
                            visible_fraction_bad += 1
                # learner isolation / fixed camera / budget
                lv = learner_view(ep)
                forbidden = _all_keys(lv) & (LEARNER_FORBIDDEN_KEYS | {"oracle", "truth"})
                if not forbidden: isolation_ok += 1
                if all(s["camera"] == {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "fixed": True} for s in ep["sensors"]) and all(
                        tr["camera_true_state"] == {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0, "fixed": True} for tr in ep["oracle"]["truth"]):
                    fixed_camera_ok += 1
                b = budget_summary([ep])
                if b["actions_per_episode"] == [8] and b["observations_per_episode"] == [9] and len(ep["frames"]) == 9:
                    budget_ok += 1
                # oracle identity candidates: clear non-ambiguous cases singleton
                if plan != "ambiguous_swap":
                    if all(len(o["candidate_ids"]) == 1 for tr in ep["oracle"]["truth"] for o in tr["objects"]):
                        candidate_singleton_ok += 1
                # crossing has actual mask overlap at some step
                if plan == "crossing":
                    crossing_cases += 1
                    if any(rel.get("full_mask_overlap_pixels", 0) > 0 for tr in ep["oracle"]["truth"] for rel in tr["relations"]):
                        crossing_overlap_cases += 1
                # ambiguity: visually identical under hidden swap and candidate sets kept
                if plan == "ambiguous_swap":
                    ambiguous_episodes += 1
                    ep_no = generate_episode(table[split][index], split, index, swap_ambiguous=False)
                    same_frames = bool(np.array_equal(ep["frames"], ep_no["frames"]))
                    if same_frames: ambiguity_visual_equal += 1
                    # candidate sets after spatial occlusion start (t>=2) contain both original ids; targets are same-appearance twins
                    init_ids = sorted(o["track_id"] for o in ep["oracle"]["objects_initial"])
                    ok = init_ids == [0, 1] and all(set(tr["objects"][0]["candidate_ids"]) == {0, 1} and set(tr["objects"][1]["candidate_ids"]) == {0, 1} for tr in ep["oracle"]["truth"][2:])
                    if same_frames and ok: ambiguity_candidate_ok += 1
                # determinism + replay (subset)
                if index < 3 and split == "train":
                    ep2 = generate_episode(table[split][index], split, index)
                    if np.array_equal(ep["frames"], ep2["frames"]) and ep["actions"] == ep2["actions"] and _deep_equal(ep["oracle"]["truth"], ep2["oracle"]["truth"]):
                        deterministic_ok += 1
                    if replay_exact(ep): replay_ok += 1
                cases.append({"split": split, "index": int(index), "seed": int(table[split][index]), "plan": plan,
                              "n_objects": n, "has_twins": bool(dup), "tags": sorted(evtags)})
    # aggregate
    n_cases = len(cases)
    events["movement"] = n_cases
    all_plans = all(plan_counts[p] > 0 for p in EVENT_PLANS)
    all_events = all(events[k] > 0 for k in ("movement", "rotation", "resize", "partial_occlusion", "full_occlusion", "offscreen", "reappear", "crossing", "background_change", "ambiguous"))
    report = {
        "format": "mdl-q1-r2.5-env-audit-v1", "protocol": PROTOCOL_VERSION, "audit_seeds": list(ENV_AUDIT_SEEDS),
        "n_cases": n_cases, "plan_counts": dict(plan_counts), "n_objects_counts": dict(n_counts),
        "event_presence_counts": dict(events), "duplicate_appearance_episode_count": duplicate_counts,
        "crossing_cases": crossing_cases, "crossing_with_mask_overlap": crossing_overlap_cases,
        "ambiguous_episodes": ambiguous_episodes, "ambiguous_visual_equal_under_hidden_swap": ambiguity_visual_equal,
        "ambiguous_candidate_set_correct": ambiguity_candidate_ok,
        "isolation_ok": isolation_ok, "fixed_camera_ok": fixed_camera_ok, "budget_ok": budget_ok,
        "visible_fraction_range_violations": visible_fraction_bad,
        "clear_case_oracle_candidate_singleton_ok": candidate_singleton_ok,
        "determinism_checked": 6, "determinism_ok": deterministic_ok, "replay_checked": 6, "replay_ok": replay_ok,
        "all_plans_present": all_plans, "all_event_types_present": all_events,
    }
    report["all_checks_ok"] = bool(all_plans and all_events and duplicate_counts > 0 and crossing_cases > 0
                                   and crossing_overlap_cases == crossing_cases and ambiguous_episodes > 0
                                   and ambiguity_visual_equal == ambiguous_episodes and ambiguity_candidate_ok == ambiguous_episodes
                                   and isolation_ok == n_cases and fixed_camera_ok == n_cases and budget_ok == n_cases
                                   and visible_fraction_bad == 0 and candidate_singleton_ok == n_cases - ambiguous_episodes
                                   and deterministic_ok == 6 and replay_ok == 6)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[env-audit] n_cases", n_cases, "all_checks_ok", report["all_checks_ok"])
    print("plans", dict(plan_counts)); print("n_objects", dict(n_counts)); print("events", dict(events))
    print("ambiguity", ambiguity_visual_equal, ambiguity_candidate_ok, "/", ambiguous_episodes, "crossing overlap", crossing_overlap_cases, "/", crossing_cases)
    print("wrote", out_path)
    return 0 if report["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
