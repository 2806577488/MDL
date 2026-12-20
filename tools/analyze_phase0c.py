"""Compute the pre-registered Phase 0C criteria from reports/phase0c_report.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyze(run: Path) -> dict:
    r = json.loads((run / "reports" / "phase0c_report.json").read_text(encoding="utf-8"))
    p = r["prediction"]
    act = p["base_test"]["action"]
    no = p["base_test"]["no_action"]
    ia = p["interventions_test"]["action"]
    ino = p["interventions_test"]["no_action"]
    out = {"P1": {}, "P2": {}, "P3": {}, "diagnostics": {}}
    c1 = {"action_mse_changed": act["mse_changed_region"], "copy_mse_changed": act["copy_mse_changed_region"],
          "ratio_action_over_copy": act["mse_changed_region"] / act["copy_mse_changed_region"]}
    c1["pass"] = c1["ratio_action_over_copy"] < 0.8
    out["P1"] = c1

    c2 = {
        "interventions_action_mse_changed": ia["mse_changed_region"],
        "interventions_no_action_mse_changed": ino["mse_changed_region"],
        "ratio_action_over_no_action": ia["mse_changed_region"] / ino["mse_changed_region"],
        "pass_single_step_vs_no_action": ia["mse_changed_region"] < 0.9 * ino["mse_changed_region"],
    }
    for name in ("action", "no_action"):
        cf = r["counterfactual"][name]
        c2[f"mean_counterfactual_cosine_{name}"] = _mean(
            [v.get("mean_direction_cosine_pred_vs_true") for v in cf.values()]
        )
        c2[f"counterfactual_{name}"] = {
            k: {"n": v["n_pairs_with_true_visual_difference"], "cos": v["mean_direction_cosine_pred_vs_true"],
                "frac_pred_diff": v["fraction_of_pairs_model_predicts_some_difference"]}
            for k, v in cf.items()
        }
    c2["pass_counterfactual_cosine"] = (c2["mean_counterfactual_cosine_action"] or 0.0) > 0.10
    c2["pass"] = c2["pass_single_step_vs_no_action"] and c2["pass_counterfactual_cosine"]
    out["P2"] = c2

    pr = r["probes"]["action"]["attributes"]["h"]
    ev = pr["eval"]["base_test"]
    loo_shape = [v for v in pr.get("leave_one_color_out_shape_acc", {}).values() if v is not None]
    loo_color = [v for v in pr.get("leave_one_shape_out_color_acc", {}).values() if v is not None]
    ident = r["probes"]["action"]["identity"]["base_test"]["h"]
    checks = {
        "color_acc>=0.90": ev.get("color_acc", 0) >= 0.90,
        "shape_acc>=0.90": ev.get("shape_acc", 0) >= 0.90,
        "both_acc>=0.80": ev.get("both_acc", 0) >= 0.80,
        "unseen_combo_both>=0.70": (ev.get("unseen_combo", {}).get("both_acc") or 0) >= 0.70,
        "leave_one_color_out_shape_mean>=0.70": (sum(loo_shape) / len(loo_shape) if loo_shape else 0) >= 0.70,
        "leave_one_shape_out_color_mean>=0.70": (sum(loo_color) / len(loo_color) if loo_color else 0) >= 0.70,
        "identity_top1>=0.90": (ident.get("top1_same_object_acc") or 0) >= 0.90,
    }
    out["P3"] = {
        "color_acc": ev.get("color_acc"),
        "shape_acc": ev.get("shape_acc"),
        "both_acc": ev.get("both_acc"),
        "unseen_combo_both_acc": ev.get("unseen_combo", {}).get("both_acc"),
        "unseen_combo_color_acc": ev.get("unseen_combo", {}).get("color_acc"),
        "unseen_combo_shape_acc": ev.get("unseen_combo", {}).get("shape_acc"),
        "leave_one_color_out_shape_acc": pr.get("leave_one_color_out_shape_acc"),
        "leave_one_shape_out_color_acc": pr.get("leave_one_shape_out_color_acc"),
        "identity_top1": ident.get("top1_same_object_acc"),
        "identity_moving_top1": ident.get("moving_subset", {}).get("top1_same_object_acc"),
        "checks": checks,
        "pass": all(checks.values()),
    }
    out["verdict"] = {
        "P1": out["P1"]["pass"],
        "P2": out["P2"]["pass"],
        "P3": out["P3"]["pass"],
        "all_three_pass": out["P1"]["pass"] and out["P2"]["pass"] and out["P3"]["pass"],
    }
    # Diagnostics: all-pixel and rollout headlines
    out["diagnostics"] = {
        "all_pixel_mse": {"base_action": act["mse_all"], "base_copy": act["copy_mse_all"], "base_no_action": no["mse_all"]},
        "rollout_base_action_changed_mse": {
            k: v["mse_changed_region"] for k, v in r["rollout"]["base_test"]["action"].items()
        },
        "rollout_base_action_all_mse": {
            k: v["mse_all"] for k, v in r["rollout"]["base_test"]["action"].items()
        },
        "g2_changed_mse_action_vs_copy": {
            suite: {
                "action": r["prediction"][suite]["action"]["mse_changed_region"],
                "copy": r["prediction"][suite]["action"]["copy_mse_changed_region"],
                "no_action": r["prediction"][suite]["no_action"]["mse_changed_region"],
                "holding_acc": r["prediction"][suite]["action"]["holding_acc"],
            }
            for suite in [k for k in r["prediction"] if k.startswith("g2_")]
        },
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs/phase0c/seed-20261220"))
    args = ap.parse_args()
    out = analyze(Path(args.run))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
