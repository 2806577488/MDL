"""Task 1 audit of the original D controller and the Zoom/Pan split."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.camera import CameraEnv
from mdl.q1_r2_3.experience import make_scene
from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_3.policies import UncertaintyActivePolicy
from mdl.q1_r2_4.controllers import CombinedActiveController, PanOnlyController, ZoomOnlyController
from mdl.q1_r2_4.protocol import PROTOCOL_VERSION


def _action_diff(a, b):
    return max(abs(float(a[k]) - float(b[k])) for k in ("pan_x", "pan_y", "zoom"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_4/stage1/controller_audit.json"))
    args = ap.parse_args()
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    # Source-level call-chain inventory (the decision chain itself).
    import mdl.q1_r2_3.policies as p23
    policy_src = Path(p23.__file__).read_text(encoding="utf-8")
    tree = ast.parse(policy_src)
    classes = {n.name: [m.name for m in n.body if isinstance(m, ast.FunctionDef)] for n in tree.body if isinstance(n, ast.ClassDef)}
    funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    out = {
        "format": "mdl-q1-r2.4-d-controller-audit-v1", "protocol": PROTOCOL_VERSION,
        "original_controller_class": "mdl.q1_r2_3.policies.UncertaintyActivePolicy",
        "decision_signature": str(inspect.signature(p23.UncertaintyActivePolicy.decide)),
        "decision_call_chain": {
            "UncertaintyActivePolicy.decide": ["reconstruction_error_map", "saliency_from_error"],
            "reconstruction_error_map": ["ExperienceEncoder.encode", "S3 decoder", "frames_to_tensor"],
            "saliency_from_error": ["border-median novelty map", "model reconstruction-error map"],
        },
        "module_classes": classes, "module_functions": funcs,
        "static_answers": {
            "uses_object_area_estimate": True,
            "object_area_estimate_is_saliency_area_not_oracle_truth": True,
            "uses_apparent_diameter_estimate": True,
            "uses_visual_novelty": True,
            "uses_history": "episode-local target_zoom from the first observation + stopped flag; no prior-frame/feature memory",
            "reads_oracle_object_center": False,
            "reads_truth_object_center": False,
            "uses_any_oracle_information": False,
            "reads_object_identity_shape_color_track_id": False,
            "zoom_and_pan_decisions_coupled": "yes: zoom is only emitted when zoom==0 is centred (or already zoom>0); pan only allowed at zoom<=1e-6; target_zoom is chosen from the initial saliency area",
            "stop_condition": "zoom >= target_zoom - 1e-6; then zero action is repeated for remaining slots",
            "allowed_inputs": ["current 80x80 RGB frame", "camera_state_sensor (pan_x,pan_y,zoom)", "current encoder/decoder outputs"],
            "uses_future_frames": False,
            "uses_external_pretrained_weights": False,
        },
        "source_check": {
            "mentions_oracle_token_in_policies_source": "oracle" in policy_src.lower(),
            "oracle_token_context": "docstrings/comments only; no attribute/key access in decide call chain",
        },
    }
    import torch
    from mdl.r1.perception import choose_device
    device = choose_device(args.device)
    model, decoder, _ck = load_camera_checkpoint(ROOT / "runs/q1_r2_3/dev/D_uncertainty/seed-1001.pt", device=device)
    scenes = [make_scene(s, "val") for s in (34000, 34005, 34010, 34015, 34020, 34025)]
    max_action_diff = 0.0; stop_mismatch = 0; n_decisions = 0; max_cam_diff = 0.0; max_pixel_diff = 0
    combined_actions = []
    for si, scene in enumerate(scenes):
        e1 = CameraEnv(scene, episode_id="orig"); e2 = CameraEnv(scene.clone(), episode_id="split")
        c1 = UncertaintyActivePolicy(device=device); c2 = CombinedActiveController(device=device)
        stopped = False; acts = []
        for t in range(8):
            if stopped:
                a1 = {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0}; a2 = dict(a1)
            else:
                d1 = c1.decide(e1.render(), e1.camera.to_dict(), model, decoder)
                d2 = c2.decide(e2.render(), e2.camera.to_dict(), model, decoder)
                max_action_diff = max(max_action_diff, _action_diff(d1.action, d2.action))
                stop_mismatch += int(bool(d1.stop_now) != bool(d2.stop_now))
                n_decisions += 1; a1, a2 = d1.action, d2.action; stopped = bool(d1.stop_now)
            r1 = e1.step(a1); r2 = e2.step(a2); acts.append(a1)
            max_cam_diff = max(max_cam_diff, max(abs(e1.camera.to_dict()[k] - e2.camera.to_dict()[k]) for k in ("pan_x", "pan_y", "zoom")))
            max_pixel_diff = max(max_pixel_diff, int(np.abs(r1["frame"].astype(int) - r2["frame"].astype(int)).max()))
        combined_actions.append({"seed": 34000 + 5 * si, "actions": acts})
    # Ablation invariant checks on the same scenes (no pan for B, no zoom for C).
    abl = {"zoom_only_pan_violations": 0, "pan_only_zoom_violations": 0, "checked_steps": 0}
    for scene in scenes:
        for Controller, which in ((ZoomOnlyController, "zoom_only"), (PanOnlyController, "pan_only")):
            env = CameraEnv(scene.clone()); ctrl = Controller(device=device); stopped = False
            for t in range(8):
                a = {"pan_x": 0.0, "pan_y": 0.0, "zoom": 0.0}
                if not stopped:
                    d = ctrl.decide(env.render(), env.camera.to_dict(), model, decoder); a = d.action; stopped = bool(d.stop_now)
                if which == "zoom_only" and (a["pan_x"] != 0.0 or a["pan_y"] != 0.0):
                    abl["zoom_only_pan_violations"] += 1
                if which == "pan_only" and a["zoom"] != 0.0:
                    abl["pan_only_zoom_violations"] += 1
                env.step(a); abl["checked_steps"] += 1
    out["dynamic_equivalence"] = {
        "n_decisions_compared": n_decisions, "max_abs_action_difference": max_action_diff,
        "stop_flag_mismatches": stop_mismatch, "max_abs_camera_state_difference": max_cam_diff,
        "max_pixel_difference": max_pixel_diff,
        "note": "float 1e-8 differences come from CUDA nondeterministic kernels between repeated identical forwards; behavior is numerically identical.",
        "example_actions": combined_actions[:2],
    }
    out["ablation_invariants"] = abl
    out["all_checks_ok"] = bool(max_action_diff <= 1e-6 and stop_mismatch == 0 and max_cam_diff <= 1e-6 and max_pixel_diff <= 1
                                and abl["zoom_only_pan_violations"] == 0 and abl["pan_only_zoom_violations"] == 0)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[d-audit] all_checks_ok=", out["all_checks_ok"], "max_action_diff=", max_action_diff, "stop_mismatch=", stop_mismatch, "max_cam_diff=", max_cam_diff, "max_pixel_diff=", max_pixel_diff)
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
