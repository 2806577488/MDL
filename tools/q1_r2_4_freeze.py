"""Freeze Q1-R2.4 parameters, matched zoom and decision thresholds after Stage1."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q1_r2_4.protocol import (
    PROTOCOL_VERSION, DIAG_SEEDS, FORMAL_SEEDS, DIAG_PROBE_OFFSET, TEST_PROBE_OFFSET,
    STRATEGIES, N_TRAIN, N_VAL, N_TEST, N_STEPS, N_OBS, STEPS_PER_EPISODE, TOTAL_STEPS,
    BATCH_SIZE, LR, WEIGHT_DECAY, PRACTICAL_DIFF_PP, MATCHED_ZOOM_GRID,
)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    stage1 = ROOT / "runs/q1_r2_4/stage1"
    mz = json.loads((stage1 / "matched_zoom.json").read_text(encoding="utf-8"))
    summary = json.loads((stage1 / "summary.json").read_text(encoding="utf-8"))
    if set(summary["policies"]) != set(STRATEGIES):
        raise SystemExit("Stage1 does not have all five strategies; refusing to freeze")
    if any(summary["policies"][s]["n_seeds"] != 2 for s in STRATEGIES):
        raise SystemExit("Stage1 does not have exactly two seeds for every strategy")
    ia = json.loads((stage1 / "interface_audit.json").read_text(encoding="utf-8"))
    ca = json.loads((stage1 / "controller_audit.json").read_text(encoding="utf-8"))
    if not ia.get("all_ok") or not ca.get("all_checks_ok"):
        raise SystemExit("Stage1 interface/controller audit failed; refusing to freeze")
    z = float(mz["matched_zoom"])
    frozen = {
        "format": "mdl-q1-r2.4-frozen-v1", "protocol": PROTOCOL_VERSION,
        "frozen_after_stage1_before_formal_test": True,
        "diagnostic_seeds": list(DIAG_SEEDS), "formal_test_seeds": list(FORMAL_SEEDS),
        "matched_zoom": z, "matched_zoom_selection_policy": "min |median_E(visible px among visible frames) - median_D(visible px among visible frames)| on Stage1 validation; grid 0..1 step .05; tie -> smaller zoom",
        "matched_zoom_selection_observation_caution": mz["best"],
        "strategies": list(STRATEGIES),
        "budget_per_run": {"train_episodes": N_TRAIN, "train_action_slots": N_TRAIN * N_STEPS, "train_observations": N_TRAIN * N_OBS,
                           "val_episodes": N_VAL, "val_action_slots": N_VAL * N_STEPS, "val_observations": N_VAL * N_OBS,
                           "test_episodes": N_TEST, "test_action_slots": N_TEST * N_STEPS, "test_observations": N_TEST * N_OBS},
        "training": {"steps": TOTAL_STEPS, "updates_per_episode": STEPS_PER_EPISODE, "batch_size": BATCH_SIZE,
                     "lr": LR, "weight_decay": WEIGHT_DECAY, "replay_samples_per_model": TOTAL_STEPS * BATCH_SIZE,
                     "encoder_params": 494336, "human_semantic_labels_training": 0, "external_pretrained_weights": 0,
                     "simulated_experiences": 0, "gpu_augmented_observations": 0},
        "probe_offsets": {"stage1": DIAG_PROBE_OFFSET, "test": TEST_PROBE_OFFSET},
        "evaluation": {
            "views": ["Full Frame View (default camera, independent full frames)", "Canonical Object View (Oracle bbox crop maxside*1.16 -> 80x80, eval only)"],
            "primary_representation_metric": "Canonical Object View base shape balanced accuracy (mean over formal seeds)",
            "functional_task": "roll category {2,3,4,6} readout fit on functional_fit; test on unseen zoom {0.35,0.60,0.85} x pan jitters + rust/navy backgrounds",
        },
        "decision_rules": {
            "practical_diff_pp": PRACTICAL_DIFF_PP,
            "pairwise_requires_paired_ci95_lower_gt_0": True,
            "Q1_zoom_sufficiency": {
                "fixed_zoom_explains_or_exceeds_D": "Canonical shape BA: D - E <= 5pp (paired CI lower > -5pp considered statistically compatible);",
                "dynamic_zoom_value_over_fixed": "B - E >= 5pp with paired CI lower > 0; and B close to D within 5pp for 'zoom-only suffices';",
                "otherwise": "report no evidence that zoom alone explains D; dynamic pan/zoom combination remains a candidate explanation",
            },
            "Q2_pan_independent_value": "C - A >= 5pp with paired CI lower > 0",
            "Q3_combination_value": "D - max(B,C) >= 5pp with paired CI lower > 0",
            "Q4_dynamic_controller_value": "D - E >= 5pp with paired CI lower > 0; even if true, D is an engineered controller, not a learned policy",
            "representation_reuse_requirements_for_D": {
                "canonical_shape_auroc_mean_min": 0.65, "canonical_kmeans_shape_ari_mean_min": 0.15,
                "canonical_four_suite_retrieval_mean_min": 0.25, "canonical_knn_shape_base_mean_min": 0.40,
                "functional_roll_class_ba_mean_min": 0.35, "functional_roll_class_ba_ci95_lower_gt": 0.25,
            },
            "end_to_end_claim_requirement": {
                "full_frame_base_shape_ba_mean_min": 0.50,
                "full_frame_D_minus_best_nonactive_pp_min": 5.0,
                "paired_ci95_lower_gt_zero": True,
            },
            "stop_triggers": [
                "E (fixed matched zoom) is within 5pp of D and explains most of D's Canonical shape-BA gain, or B is within 5pp of D with B-E>=5pp",
                "C-A <5pp or paired CI lower <=0: no clear independent pan value",
                "D's Full Frame base shape BA <0.50 or D's Full Frame advantage over best nonactive <5pp/CI inconsistent: advantage only in Oracle-centered view -> stop current active-observation route",
                "D's Canonical AUROC<0.65 or ARI<0.15 or retrieval4<0.25: linearly readable shape but geometry/retrieval unsupported -> stop",
                "functional roll-class readout BA CI lower not above 0.25 or mean<0.35: no functional reuse evidence -> stop/do not claim stable representation",
                "seed inconsistency: any primary pairwise claim not consistent in >=4/5 seeds or CI spans 0",
            ],
        },
        "stage1_diagnostic_summary": {
            "note": "Stage1 is diagnostic only (2 seeds); formal Test seeds are independent 2501-2505 and no Test data was read before this freeze.",
            "per_strategy": {s: {
                "full_base_shape_ba": summary["policies"][s]["full"]["means"]["suites"]["base"]["shape_ba"],
                "canonical_base_shape_ba": summary["policies"][s]["canonical"]["means"]["suites"]["base"]["shape_ba"],
                "canonical_auroc": summary["policies"][s]["canonical"]["means"]["geometry"]["shape_auroc_score_-cos"],
                "canonical_shape_ari": summary["policies"][s]["canonical"]["means"]["geometry"]["kmeans4_shape_ari"],
                "functional_roll_ba": summary["policies"][s]["functional"]["roll_class_balanced_accuracy_ci"]["mean"],
                "efficiency_train_visible_pixels_mean": summary["policies"][s]["efficiency"]["train"]["visible_pixels_mean_ci"]["mean"],
                "efficiency_train_visible_rate": summary["policies"][s]["efficiency"]["train"]["observation_visible_rate_ci"]["mean"],
            } for s in STRATEGIES},
            "hash_of_stage1_summary": _sha(stage1 / "summary.json"),
            "hash_of_matched_zoom": _sha(stage1 / "matched_zoom.json"),
        },
        "source_hashes": {
            p: _sha(ROOT / p) for p in (
                "mdl/q1_r2_4/controllers.py", "mdl/q1_r2_4/experience.py", "mdl/q1_r2_3/policies.py",
                "mdl/q1_r2_3/camera.py", "mdl/q1_r2_4/model.py", "mdl/q1_r2_4/probes.py",
                "mdl/q1_r2_4/evaluate.py", "mdl/q1_r2_4/efficiency.py",
            )
        },
    }
    out = stage1 / "FROZEN.json"
    out.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[freeze] matched_zoom=", z, "wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
