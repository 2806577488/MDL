"""Task 1 audit: camera control geometry, determinism, replay, isolation and budgets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.camera import CameraEnv, CameraState, advance_camera, view_span, camera_geometry, ZERO_ACTION
from mdl.q1_r2_3.experience import (
    budget_summary, generate_episode, replay_episode, summarize_bank, make_scene,
)
from mdl.q1_r2_3.protocol import (
    SCENE_SIZE, VIEW_SIZE, PAN_SCALE, PAN_STEP, ZOOM_STEP, BASE_SPAN,
    TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, STRATEGIES,
)


def _object_state(tr: dict) -> dict:
    o = tr["objects"][0]
    return {k: o[k] for k in ("shape", "color", "radius", "x", "y", "angle", "rgb")}


def _frame_only_background(frame: np.ndarray, bg_rgb: list[int]) -> bool:
    return bool(np.all(frame == np.asarray(bg_rgb, dtype=np.uint8)[None, None, :]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "runs/q1_r2_3"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"format": "mdl-q1-r2.3-camera-audit-v1", "protocol": "mdl-q1-r2.3-v1.0"}
    out["geometry"] = {
        "scene_size": SCENE_SIZE, "view_size": VIEW_SIZE, "pan_scale": PAN_SCALE,
        "pan_step_per_action_unit": PAN_STEP, "zoom_step_per_action_unit": ZOOM_STEP,
        "zoom_table": {str(z): {"span": round(view_span(z), 4), "geometry": camera_geometry(0.0, 0.0, z)} for z in (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0)},
    }
    # --- independent action legality, state replay, object immutability, traceability ---
    checks = {"replay_equal": 0, "replay_total": 0, "object_unchanged": 0, "trace_ok": 0, "episodes_total": 0,
              "out_of_view_frames": 0, "out_of_view_clean_background": 0}
    policy_summaries = {}
    policy_examples = {}
    for policy in ("A_fixed", "B_preset", "C_random"):
        bank = []
        for split, seeds in (("train", TRAIN_SEEDS), ("val", VAL_SEEDS), ("test", TEST_SEEDS)):
            for seed in seeds:
                ep = generate_episode(seed, split, policy, unseen_random=(policy == "C_random" and split != "train"))
                bank.append(ep)
        policy_summaries[policy] = summarize_bank(bank)
        # Full replay on every C_random episode and a deterministic stride of A/B.
        for i, ep in enumerate(bank):
            checks["episodes_total"] += 1
            if policy == "C_random":
                do_replay = True
            else:
                do_replay = i % 50 == 0
            if do_replay:
                checks["replay_total"] += 1
                rep = replay_episode(ep["seed"], ep["split"], ep["camera_actions"], episode_id=ep["episode_id"])
                if (np.array_equal(ep["frames"], rep["frames"]) and ep["camera_states"] == rep["camera_states"]
                        and ep["events"] == rep["events"] and ep["oracle"]["truth"] == rep["oracle"]["truth"]):
                    checks["replay_equal"] += 1
            obj0 = _object_state(ep["oracle"]["truth"][0])
            if all(_object_state(tr) == obj0 for tr in ep["oracle"]["truth"]):
                checks["object_unchanged"] += 1
            ok_trace = True
            for t in range(ep["n_steps"]):
                ev = ep["events"][t]
                if (ev["action"] != ep["camera_actions"][t] or ev["camera_state_before"] != ep["camera_states"][t]
                        or ev["camera_state_after"] != ep["camera_states"][t + 1]):
                    ok_trace = False
                tr = ep["oracle"]["truth"][t]
                if not tr["object_in_view"]:
                    checks["out_of_view_frames"] += 1
                    if _frame_only_background(ep["frames"][t], tr["bg_rgb"]):
                        checks["out_of_view_clean_background"] += 1
            # final frame is also audited
            tr_last = ep["oracle"]["truth"][-1]
            if not tr_last["object_in_view"]:
                checks["out_of_view_frames"] += 1
                if _frame_only_background(ep["frames"][-1], tr_last["bg_rgb"]):
                    checks["out_of_view_clean_background"] += 1
            if ok_trace:
                checks["trace_ok"] += 1
        if policy == "C_random":
            checks["unseen_val_amplitudes_present"] = sorted({
                abs(a[k]) for ep in bank if ep["split"] != "train" for a in ep["camera_actions"]
                for k in ("pan_x", "pan_y", "zoom") if a[k] != 0.0
            })
        # compact example (visible-only fields + a few oracle diagnostics for the report)
        ep0 = bank[0]
        policy_examples[policy] = {
            "seed": ep0["seed"], "camera_actions": ep0["camera_actions"],
            "camera_states": ep0["camera_states"],
            "unique_frames": len({ep0["frames"][i].tobytes() for i in range(len(ep0["frames"]))}),
            "visible_pixels_per_observation": [int(tr["visible_object_pixels"]) for tr in ep0["oracle"]["truth"]],
            "object_in_view_per_observation": [bool(tr["object_in_view"]) for tr in ep0["oracle"]["truth"]],
            "outcomes": [ev["outcome"] for ev in ep0["events"]],
        }
    # --- invalid action / edge clamp checks ---
    env = CameraEnv(make_scene(TRAIN_SEEDS[0], "train"))
    before = env.truth(); f0 = env.render()
    invalid = []
    for bad in (
        {"pan_x": 1.01, "pan_y": 0.0, "zoom": 0.0},
        {"pan_x": 0.0, "pan_y": 0.0, "zoom": -2.0},
        {"pan_x": float("nan"), "pan_y": 0.0, "zoom": 0.0},
        {"pan_x": 0.0, "pan_y": 0.0},
    ):
        try:
            env.step(bad)
            invalid.append({"action": str(bad), "raised": False})
        except ValueError:
            invalid.append({"action": str(bad), "raised": True})
    edge_state, edge_event = advance_camera(CameraState(0.0, 0.0, -1.0), {"pan_x": 1.0, "pan_y": 0.0, "zoom": 0.0})
    out["contracts"] = {
        "counts": checks,
        "invalid_action_checks": invalid,
        "invalid_action_env_unchanged": bool(np.array_equal(env.render(), f0) and env.truth() == before),
        "zoom_out_full_scene_blocks_pan": {"state": edge_state.to_dict(), "outcome": edge_event["outcome"]},
        "stop_frame_equals_previous": bool(np.array_equal(env.step(ZERO_ACTION)["frame"], env.render())),
        "budget_per_strategy": {
            "train": {"episodes": len(TRAIN_SEEDS), "camera_action_slots": len(TRAIN_SEEDS) * 8, "observations": len(TRAIN_SEEDS) * 9},
            "val": {"episodes": len(VAL_SEEDS), "camera_action_slots": len(VAL_SEEDS) * 8, "observations": len(VAL_SEEDS) * 9},
            "test": {"episodes": len(TEST_SEEDS), "camera_action_slots": len(TEST_SEEDS) * 8, "observations": len(TEST_SEEDS) * 9},
        },
    }
    out["policy_summaries"] = policy_summaries
    out["policy_examples"] = policy_examples
    out["all_contracts_ok"] = bool(
        checks["replay_equal"] == checks["replay_total"] and
        checks["object_unchanged"] == checks["episodes_total"] and
        checks["trace_ok"] == checks["episodes_total"] and
        checks["out_of_view_frames"] == checks["out_of_view_clean_background"] and
        all(x["raised"] for x in invalid) and
        out["contracts"]["invalid_action_env_unchanged"]
    )
    path = out_dir / "camera_audit.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[camera-audit] all_contracts_ok=", out["all_contracts_ok"], "counts=", checks)
    for p, s in policy_summaries.items():
        print("[camera-audit]", p, "budget=", s["budget"], "visible_px=", s["object_visible_pixels"], "in_view=", s["frames_with_object_in_view"], "/", s["total_frames"])
    print("[camera-audit] wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
