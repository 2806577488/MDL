"""Apply the frozen Q1-R2.5 Stage B -> Stage C gates (dev seeds 2601/2602)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_5.protocol import GATES, DIAG_SEEDS, PRIMARY_GROUPS, PROTOCOL_VERSION


def main() -> int:
    base = ROOT / "runs/q1_r2_5/dev"
    sm = json.loads((base / "eval/summary.json").read_text(encoding="utf-8"))
    meth = sm["methods"]
    d1 = json.loads((base / "eval/D_motion/seed-2601.json").read_text(encoding="utf-8"))
    d2 = json.loads((base / "eval/D_motion/seed-2602.json").read_text(encoding="utf-8"))
    A = meth["A_global"]; D = meth["D_motion"]; B = meth["B_ctf1"]; C = meth["C_oracle"]
    raw_rank1 = D["raw_rank1"]  # same evaluator baseline under both seeds
    checks = {}
    # G1
    g1 = {
        "d_recall": D["region_recall"], "d_recall_pass": D["region_recall"] >= GATES["G1_region"]["d_recall_min"],
        "d_iou": D["region_iou"], "d_iou_pass": D["region_iou"] >= GATES["G1_region"]["d_iou_min"],
        "d_minus_a_recall": round(D["region_recall"] - A["region_recall"], 4),
        "d_minus_a_recall_pass": (D["region_recall"] - A["region_recall"]) >= GATES["G1_region"]["d_over_a_recall_min"],
        "d_minus_a_iou": round(D["region_iou"] - A["region_iou"], 4),
        "d_minus_a_iou_pass": (D["region_iou"] - A["region_iou"]) >= GATES["G1_region"]["d_over_a_iou_min"],
    }
    g1["passed"] = all(g1[k] for k in ("d_recall_pass", "d_iou_pass", "d_minus_a_recall_pass", "d_minus_a_iou_pass"))
    checks["G1_region"] = g1
    # G2
    g2 = {
        "d_rank1": D["rank1"], "d_rank1_pass": D["rank1"] >= GATES["G2_identity"]["d_rank1_min"],
        "d_auroc": D["auroc"], "d_auroc_pass": D["auroc"] >= GATES["G2_identity"]["d_auroc_min"],
        "d_coverage": D["identity_coverage"], "d_coverage_pass": D["identity_coverage"] >= GATES["G2_identity"]["d_coverage_min"],
        "raw_rank1": raw_rank1, "d_minus_raw_rank1": round(D["rank1"] - raw_rank1, 4),
        "d_minus_raw_pass": (D["rank1"] - raw_rank1) >= GATES["G2_identity"]["d_over_raw_rank1_min"],
        "a_rank1": A["rank1"], "d_minus_a_rank1": round(D["rank1"] - A["rank1"], 4),
        "d_minus_a_pass": (D["rank1"] - A["rank1"]) >= GATES["G2_identity"]["d_over_a_rank1_min"],
    }
    g2["passed"] = all(g2[k] for k in ("d_rank1_pass", "d_auroc_pass", "d_coverage_pass", "d_minus_raw_pass", "d_minus_a_pass"))
    checks["G2_identity"] = g2
    # G3
    s_cos = float(np.mean([d1["identity_d_or_global"]["same_minus_diff_cos"], d2["identity_d_or_global"]["same_minus_diff_cos"]]))
    g3 = {
        "d_hard_rank1": D["hard_rank1"], "d_hard_rank1_pass": D["hard_rank1"] >= GATES["G3_similar"]["d_hard_rank1_min"],
        "d_hard_auroc": D["hard_auroc"], "d_hard_auroc_pass": D["hard_auroc"] >= GATES["G3_similar"]["d_hard_auroc_min"],
        "id_switch_rate": D["id_switch_rate"], "id_switch_pass": D["id_switch_rate"] <= GATES["G3_similar"]["d_id_switch_max"],
        "same_minus_diff_cos": round(s_cos, 5), "same_minus_diff_pass": s_cos >= GATES["G3_similar"]["same_minus_diff_cos_min"],
    }
    g3["passed"] = all(g3[k] for k in ("d_hard_rank1_pass", "d_hard_auroc_pass", "id_switch_pass", "same_minus_diff_pass"))
    checks["G3_similar"] = g3
    # G4
    g4 = {
        "history_recovery": D["history_recovery"], "recovery_pass": D["history_recovery"] >= GATES["G4_history"]["d_recovery_min"],
        "appearance_only_recovery": D["appearance_only_recovery"], "history_minus_appearance_only": round(D["history_recovery"] - D["appearance_only_recovery"], 4),
        "over_appearance_pass": (D["history_recovery"] - D["appearance_only_recovery"]) >= GATES["G4_history"]["d_over_appearance_only_min"],
        "identity_coverage": D["identity_coverage"], "coverage_pass": D["identity_coverage"] >= GATES["G4_history"]["d_coverage_min"],
    }
    g4["passed"] = all(g4[k] for k in ("recovery_pass", "over_appearance_pass", "coverage_pass"))
    checks["G4_history"] = g4
    # G5
    g5 = {
        "forced_stable_singleton_rate": D["ambiguous_forced_stable"], "forced_pass": D["ambiguous_forced_stable"] <= GATES["G5_uncertainty"]["forced_stable_singleton_max"],
        "candidate_retention_rate": D["ambiguous_candidate_retention"], "retention_pass": D["ambiguous_candidate_retention"] >= GATES["G5_uncertainty"]["candidate_retention_min"],
        "clear_stable_coverage": D["clean_stable_coverage"], "clear_coverage_pass": D["clean_stable_coverage"] >= GATES["G5_uncertainty"]["clear_stable_coverage_min"],
        "clear_wrong_confident_rate": D["wrong_confident_clear"], "wrong_confident_pass": D["wrong_confident_clear"] <= GATES["G5_uncertainty"]["clear_wrong_confident_max"],
    }
    g5["passed"] = all(g5[k] for k in ("forced_pass", "retention_pass", "clear_coverage_pass", "wrong_confident_pass"))
    checks["G5_uncertainty"] = g5
    # G6
    rec1, rec2 = d1["region"]["object_recall_iou050"], d2["region"]["object_recall_iou050"]
    both_primary = bool(rec1 >= GATES["G1_region"]["d_recall_min"] and rec2 >= GATES["G1_region"]["d_recall_min"]
                        and d1["identity_d_or_global"]["rank1"] >= GATES["G2_identity"]["d_rank1_min"]
                        and d2["identity_d_or_global"]["rank1"] >= GATES["G2_identity"]["d_rank1_min"]
                        and d1["identity_d_or_global"]["auroc"] >= GATES["G2_identity"]["d_auroc_min"]
                        and d2["identity_d_or_global"]["auroc"] >= GATES["G2_identity"]["d_auroc_min"])
    seed_diff = max(abs(rec1 - rec2), abs(d1["identity_d_or_global"]["rank1"] - d2["identity_d_or_global"]["rank1"]))
    groups_pass = {}
    for grp in PRIMARY_GROUPS:
        g1g = d1["group_metrics"].get(grp, {}); g2g = d2["group_metrics"].get(grp, {})
        ok = all((g1g.get("recall_iou050", 0) >= GATES["G6_stability"]["groups_recall_min"] and
                  g1g.get("rank1") is not None and g1g.get("rank1") >= GATES["G6_stability"]["groups_rank1_min"] and
                  g2g.get("recall_iou050", 0) >= GATES["G6_stability"]["groups_recall_min"] and
                  g2g.get("rank1") is not None and g2g.get("rank1") >= GATES["G6_stability"]["groups_rank1_min"]) for _ in [0])
        groups_pass[grp] = bool(ok)
    n_groups_pass = sum(groups_pass.values())
    g6 = {
        "d_seed_region_recall": [rec1, rec2], "d_seed_rank1": [d1["identity_d_or_global"]["rank1"], d2["identity_d_or_global"]["rank1"]],
        "both_seeds_primary_pass": both_primary, "seed_abs_diff_max": round(float(seed_diff), 4),
        "seed_diff_pass": seed_diff <= GATES["G6_stability"]["seed_abs_diff_max"],
        "groups_pass": groups_pass, "groups_pass_count": int(n_groups_pass),
        "groups_count_pass": n_groups_pass >= GATES["G6_stability"]["groups_min_count"],
    }
    g6["passed"] = bool(g6["both_seeds_primary_pass"] and g6["seed_diff_pass"] and g6["groups_count_pass"])
    checks["G6_stability"] = g6
    all_passed = all(checks[g]["passed"] for g in checks)
    gate = {
        "format": "mdl-q1-r2.5-stage-b-gate-v1", "protocol": PROTOCOL_VERSION,
        "dev_seeds": list(DIAG_SEEDS), "frozen_thresholds": GATES,
        "checks": checks, "all_gates_passed": bool(all_passed),
        "formal_test_authorized": False, "formal_test_run": False,
        "stop_reason": "Stage B gates failed; per protocol Stage C formal Test is not run; no threshold changed, no extra architecture/data.",
        "baselines_diagnostic": {"A_global": A, "B_ctf1": B, "C_oracle_not_ranked": C, "D_motion": D},
        "note": "C is oracle diagnostic only and excluded from ranking. A region discovery is by fixed grid (recall 0), identity uses grid-cell readout; gate still fails against A/raw because D identity Rank-1 is far lower and coverage <0.60.",
    }
    out = base / "gate_stage_b.json"
    out.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[stage-b-gate] all_gates_passed=", all_passed, "wrote", out)
    for g in checks: print(g, checks[g]["passed"], {k: v for k, v in checks[g].items() if k.endswith("pass") or k in ("groups_pass_count", "seed_abs_diff_max")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
