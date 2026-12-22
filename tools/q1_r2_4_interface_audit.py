"""Verify R2.4 five-strategy interface: shared scenes, equal budgets, traceability, replay and isolation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_4.experience import (
    budget_summary_r24, generate_episode_r24, learner_view_r24, replay_episode_r24,
    scene_seed_table,
)
from mdl.q1_r2_4.protocol import DIAG_SEEDS, PROTOCOL_VERSION, STRATEGIES


def _keys(obj):
    if isinstance(obj, dict):
        out = set(obj.keys())
        for v in obj.values():
            out |= _keys(v)
        return out
    if isinstance(obj, (list, tuple)):
        out = set()
        for v in obj:
            out |= _keys(v)
        return out
    return set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_4/stage1/interface_audit.json"))
    args = ap.parse_args()
    model, decoder, _ = load_camera_checkpoint(ROOT / "runs/q1_r2_3/dev/D_uncertainty/seed-1001.pt", device=args.device)
    table = scene_seed_table(DIAG_SEEDS[0])
    report = {"format": "mdl-q1-r2.4-interface-audit-v1", "protocol": PROTOCOL_VERSION,
              "provisional_e_zoom_for_interface_audit_only": 0.5,
              "note": "E is run here with temporary zoom 0.5 solely to validate zero-action interface; actual frozen z* comes from Stage1 validation selection."}
    results = []
    for split, n in (("train", 3), ("val", 3), ("test", 3)):
        for i in range(n):
            seed = table[split][i]
            eps = {}
            for st in STRATEGIES:
                eps[st] = generate_episode_r24(
                    seed, split, i, st,
                    model=model if st in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                    decoder=decoder if st in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                    device=args.device, matched_zoom=0.5 if st == "E_matched_zoom" else None,
                )
            init_objects = {st: eps[st]["oracle"]["initial_truth"]["objects"][0] for st in STRATEGIES}
            init_bg = {st: eps[st]["oracle"]["initial_truth"]["bg_rgb"] for st in STRATEGIES}
            shared_scene = all(v == init_objects["A_fixed"] for v in init_objects.values()) and all(v == init_bg["A_fixed"] for v in init_bg.values())
            initial_frames_ad = all(np.array_equal(eps[st]["frames"][0], eps["A_fixed"]["frames"][0]) for st in ("B_zoom_only", "C_pan_only", "D_combo"))
            budgets = {st: budget_summary_r24([eps[st]]) for st in STRATEGIES}
            equal_budget = all(b["camera_action_slots"] == 8 and b["total_observations"] == 9 for b in budgets.values())
            trace_ok = True; refs_ok = True; isolation_ok = True; invariants_ok = True
            for st, ep in eps.items():
                if len(ep["observation_references"]) != 9 or len(ep["observation_timestamps"]) != 9:
                    refs_ok = False
                if len(ep["camera_states"]) != 9:
                    refs_ok = False
                lv = learner_view_r24(ep)
                forbidden = _keys(lv) & {"oracle", "truth", "decision_info", "object_shape", "object_color", "object_center", "camera_true_state", "strategy"}
                if forbidden:
                    isolation_ok = False
                for t in range(8):
                    a = ep["camera_actions"][t]
                    if st == "B_zoom_only" and (a["pan_x"] != 0.0 or a["pan_y"] != 0.0):
                        invariants_ok = False
                    if st == "C_pan_only" and a["zoom"] != 0.0:
                        invariants_ok = False
                    if st in ("A_fixed", "E_matched_zoom") and any(a[k] != 0.0 for k in ("pan_x", "pan_y", "zoom")):
                        invariants_ok = False
                    ev = ep["events"][t]
                    if ev["action"] != a or ev["camera_state_before"] != ep["camera_states"][t] or ev["camera_state_after"] != ep["camera_states"][t + 1]:
                        trace_ok = False
                # replay exact
                rep = replay_episode_r24(seed, split, i, st, ep["camera_actions"], matched_zoom=0.5 if st == "E_matched_zoom" else None, episode_id=ep["episode_id"])
                if not (np.array_equal(ep["frames"], rep["frames"]) and ep["camera_states"] == rep["camera_states"] and ep["events"] == rep["events"] and ep["oracle"]["truth"] == rep["oracle"]["truth"]):
                    trace_ok = False
            results.append({
                "split": split, "index": i, "seed": int(seed), "shared_scene": bool(shared_scene),
                "initial_frames_A_to_D_identical": bool(initial_frames_ad), "equal_budget": bool(equal_budget),
                "traceability_and_replay": bool(trace_ok), "learner_observation_refs": bool(refs_ok),
                "oracle_isolation": bool(isolation_ok), "ablation_action_invariants": bool(invariants_ok),
            })
            print(split, i, "shared", shared_scene, "budget", equal_budget, "trace", trace_ok, "isolation", isolation_ok, "invariants", invariants_ok)
    report["cases"] = results
    report["all_ok"] = all(all(r[k] for k in ("shared_scene", "initial_frames_A_to_D_identical", "equal_budget", "traceability_and_replay", "learner_observation_refs", "oracle_isolation", "ablation_action_invariants")) for r in results)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[interface-audit] all_ok=", report["all_ok"], "cases=", len(results), "wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
