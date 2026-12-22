"""Pure stage-gate logic (numpy only; importable without torch)."""

from __future__ import annotations

import numpy as np

from .protocol import FORMAL_GATES, GATE_B, GATE_C
from .stats import summarize

PRIMARY_FOUR = ("background", "size", "position", "rotation")


def roll_unseen_mean(agg_or_rep: dict) -> float:
    s = agg_or_rep["suites"]
    return float(np.mean([s[x]["roll_ba"] for x in ("background_unseen", "size", "position")]))


def _center_corr(tracking: dict) -> float:
    if "center_corr_x" in tracking and "center_corr_y" in tracking:
        return min(float(tracking["center_corr_x"]), float(tracking["center_corr_y"]))
    return float(tracking["center_corr_flattened"])


def gate_b_result(agg: dict) -> tuple[bool, dict]:
    s = agg["suites"]
    checks = {
        "shape_ba_base": s["base"]["shape_ba"] >= GATE_B["shape_ba_base_min"],
        "shape_ba_each_cross": all(s[x]["shape_ba"] >= GATE_B["shape_ba_each_cross_min"] for x in ("background", "size", "position")),
        "knn_shape_base": s["base"]["knn_shape_ba"] >= GATE_B["knn_shape_base_min"],
        "shape_pair_auroc": agg["geometry"]["shape_auroc_score_-cos"] >= GATE_B["shape_pair_auroc_min"],
        "kmeans_shape_ari": agg["geometry"]["kmeans4_shape_ari"] >= GATE_B["kmeans_shape_ari_min"],
        "retrieval_mean": float(np.mean([s[x]["retrieval_combo_top1"] for x in PRIMARY_FOUR])) >= GATE_B["retrieval_mean_min"],
    }
    return all(checks.values()), checks


def gate_c_result(agg: dict, region: dict) -> tuple[bool, dict]:
    if region is None:
        raise ValueError("region discovery metrics are mandatory for the C gate")
    s = agg["suites"]
    tracking = region["episode_tracking"]
    checks = {
        "shape_ba_base": s["base"]["shape_ba"] >= GATE_C["shape_ba_base_min"],
        "shape_ba_background": s["background"]["shape_ba"] >= GATE_C["shape_ba_background_min"],
        "shape_ba_size": s["size"]["shape_ba"] >= GATE_C["shape_ba_size_min"],
        "shape_ba_position": s["position"]["shape_ba"] >= GATE_C["shape_ba_position_min"],
        "shape_ba_rotation": s["rotation"]["shape_ba"] >= GATE_C["shape_ba_rotation_min"],
        "knn_shape_base": s["base"]["knn_shape_ba"] >= GATE_C["knn_shape_base_min"],
        "shape_pair_auroc": agg["geometry"]["shape_auroc_score_-cos"] >= GATE_C["shape_pair_auroc_min"],
        "kmeans_shape_ari": agg["geometry"]["kmeans4_shape_ari"] >= GATE_C["kmeans_shape_ari_min"],
        "retrieval_mean": float(np.mean([s[x]["retrieval_combo_top1"] for x in PRIMARY_FOUR])) >= GATE_C["retrieval_mean_min"],
        "roll_unseen_mean": roll_unseen_mean(agg) >= GATE_C["roll_unseen_mean_min"],
        "region_iou_mean": region["probe_primary"]["iou_mean"] >= GATE_C["region_iou_mean_min"],
        "region_recall_mean": region["probe_primary"]["recall_mean"] >= GATE_C["region_recall_min"],
        "center_tracking_corr": _center_corr(tracking) >= GATE_C["center_tracking_corr_min"],
        "center_tracking_mae": tracking["center_mae_px_mean"] <= GATE_C["center_tracking_mae_px_max"],
    }
    return all(checks.values()), checks


def formal_gate_result(
    agg: dict,
    *,
    per_seed_base: dict,
    raw_retrieval_mean: float,
    roll_shuffle_mean: float,
    retention_by_seed: dict,
    region: dict,
) -> dict:
    """Evaluate frozen formal thresholds (unit-tested on synthetic inputs only)."""
    s = agg["suites"]
    base_vals = [float(v) for v in per_seed_base.values()]
    ci_low = summarize(base_vals)["ci95_low"]
    retrieval_mean = float(np.mean([s[x]["retrieval_combo_top1"] for x in PRIMARY_FOUR]))
    roll_mean = roll_unseen_mean(agg)
    tracking = region["episode_tracking"]
    checks = {
        "shape_ba_base_mean": s["base"]["shape_ba"] >= FORMAL_GATES["shape_ba_base_mean_min"],
        "shape_ba_base_ci_low": ci_low > FORMAL_GATES["shape_ba_base_ci_low_min"],
        "seed_base_ge_50_count": sum(v >= 0.50 for v in base_vals) >= FORMAL_GATES["seed_base_ge_50_count_min"],
        "shape_ba_background_mean": s["background"]["shape_ba"] >= FORMAL_GATES["shape_ba_background_mean_min"],
        "shape_ba_size_mean": s["size"]["shape_ba"] >= FORMAL_GATES["shape_ba_size_mean_min"],
        "shape_ba_position_mean": s["position"]["shape_ba"] >= FORMAL_GATES["shape_ba_position_mean_min"],
        "shape_ba_rotation_mean": s["rotation"]["shape_ba"] >= FORMAL_GATES["shape_ba_rotation_mean_min"],
        "knn_shape_base_mean": s["base"]["knn_shape_ba"] >= FORMAL_GATES["knn_shape_base_mean_min"],
        "shape_pair_auroc_mean": agg["geometry"]["shape_auroc_score_-cos"] >= FORMAL_GATES["shape_pair_auroc_mean_min"],
        "kmeans_shape_ari_mean": agg["geometry"]["kmeans4_shape_ari"] >= FORMAL_GATES["kmeans_shape_ari_mean_min"],
        "retrieval_mean": retrieval_mean >= FORMAL_GATES["retrieval_mean_min"],
        "retrieval_advantage_over_raw": retrieval_mean >= raw_retrieval_mean + FORMAL_GATES["retrieval_advantage_over_raw_min"],
        "roll_unseen_mean": roll_mean >= FORMAL_GATES["roll_unseen_mean_min"],
        "roll_minus_chance": roll_mean - 0.25 >= FORMAL_GATES["roll_minus_chance_min"],
        "roll_minus_shuffle": roll_mean - roll_shuffle_mean >= FORMAL_GATES["roll_minus_shuffle_min"],
        "online_retention_and_bg_gap": all(
            bool(v.get("retention_ok")) and bool(v.get("bg_gap_ok")) for v in retention_by_seed.values()
        ) and len(retention_by_seed) == 5,
        "region_iou_mean": region["probe_primary"]["iou_mean"] >= FORMAL_GATES["region_iou_mean_min"],
        "region_recall_mean": region["probe_primary"]["recall_mean"] >= FORMAL_GATES["region_recall_mean_min"],
        "center_tracking_corr": _center_corr(tracking) >= FORMAL_GATES["center_tracking_corr_min"],
        "center_tracking_mae": tracking["center_mae_px_mean"] <= FORMAL_GATES["center_tracking_mae_px_max"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "values": {
            "base_shape_mean": s["base"]["shape_ba"], "base_ci95_low": ci_low,
            "seed_base_ge_50_count": sum(v >= 0.50 for v in base_vals),
            "retrieval_mean": round(retrieval_mean, 4), "raw_retrieval_mean": round(float(raw_retrieval_mean), 4),
            "roll_unseen_mean": round(roll_mean, 4), "roll_shuffle_mean": round(float(roll_shuffle_mean), 4),
        },
    }
