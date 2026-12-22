"""Pure Q1-R2.3 stage-gate logic (numpy only; importable without torch)."""

from __future__ import annotations

import numpy as np

from .protocol import GATE_TASK2_DEV
from .stats_r23 import summarize

PRIMARY_FOUR = ("background", "size", "position", "rotation")


def gate_task2_result(agg: dict, per_seed_base: dict, baseline_aggs: dict[str, dict]) -> dict:
    """Frozen Task 2 development gate: D must beat A and the best non-active (B/C)."""
    s = agg["suites"]
    base_vals = [float(v) for v in per_seed_base.values()]
    b = summarize(base_vals)
    base = float(s["base"]["shape_ba"])
    a_base = float(baseline_aggs["A_fixed"]["suites"]["base"]["shape_ba"])
    bc_base = max(float(baseline_aggs[x]["suites"]["base"]["shape_ba"]) for x in ("B_preset", "C_random"))
    retrieval_mean = float(np.mean([s[x]["retrieval_combo_top1"] for x in PRIMARY_FOUR]))
    checks = {
        "shape_ba_base_mean": base >= GATE_TASK2_DEV["shape_ba_base_mean_min"],
        "seed_base_ge_50_count": sum(v >= 0.50 for v in base_vals) >= GATE_TASK2_DEV["seed_base_ge_50_count_min"],
        "shape_ba_base_ci_low": b["ci95_low"] is not None and b["ci95_low"] > GATE_TASK2_DEV["shape_ba_base_ci_low_min"],
        "knn_shape_base_mean": s["base"]["knn_shape_ba"] >= GATE_TASK2_DEV["knn_shape_base_mean_min"],
        "shape_pair_auroc_mean": agg["geometry"]["shape_auroc_score_-cos"] >= GATE_TASK2_DEV["shape_pair_auroc_mean_min"],
        "kmeans_shape_ari_mean": agg["geometry"]["kmeans4_shape_ari"] >= GATE_TASK2_DEV["kmeans_shape_ari_mean_min"],
        "background_shape_ba_mean": s["background"]["shape_ba"] >= GATE_TASK2_DEV["background_shape_ba_mean_min"],
        "size_shape_ba_mean": s["size"]["shape_ba"] >= GATE_TASK2_DEV["size_shape_ba_mean_min"],
        "position_shape_ba_mean": s["position"]["shape_ba"] >= GATE_TASK2_DEV["position_shape_ba_mean_min"],
        "retrieval_four_mean": retrieval_mean >= GATE_TASK2_DEV["retrieval_four_mean_min"],
        "d_minus_a_pp": (base - a_base) * 100.0 >= GATE_TASK2_DEV["d_minus_a_pp_min"],
        "d_minus_best_nonactive_pp": (base - bc_base) * 100.0 >= GATE_TASK2_DEV["d_minus_best_nonactive_pp_min"],
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "values": {
            "base_shape_ba": base, "base_ci95_low": b["ci95_low"], "base_seed_values": base_vals,
            "a_base_shape_ba": a_base, "best_bc_base_shape_ba": bc_base,
            "retrieval_four_mean": round(retrieval_mean, 4),
        },
    }
