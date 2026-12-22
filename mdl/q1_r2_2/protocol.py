"""Frozen constants for Q1-R2.2.

The values here are intentionally small and explicit so reports, trainers and
tests all refer to one source of truth.
"""

from __future__ import annotations

PROTOCOL_VERSION = "mdl-q1-r2.2-v1.0"

# Independent training seeds.  A/B diagnostics use the same five seeds as the
# preserved Q1-R2.1 formal run; development (validation) evaluation is done on
# validation probes, never on the held-out Test probes.
DEV_SEEDS = (1001, 1002, 1003, 1004, 1005)
FORMAL_SEEDS = (1101, 1102, 1103, 1104, 1105)
SEEDS = FORMAL_SEEDS

N_STEPS = 8
TRAIN_EPISODES = 300
VAL_EPISODES = 100
TEST_EPISODES = 120

# Learning conditions: frozen Q1 S3_SIL architecture and objective.
STEPS = 900
BATCH_SIZE = 64
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-4
ENCODER_EMBED_DIM = 64

# Probe seeds: development uses +1000 offset; formal Test uses offset 0.
DEV_PROBE_OFFSET = 1000
TEST_PROBE_OFFSET = 0
PROBE_N_PER_COMBO = 10

# Stage-gate thresholds for Oracle-crop condition B (development validation).
# These are frozen before any A/B training.  They require independent evidence
# (linear probe, non-parametric readout, geometry) rather than one accuracy.
GATE_B = {
    "shape_ba_base_min": 0.65,
    "shape_ba_each_cross_min": 0.55,
    "knn_shape_base_min": 0.60,
    "shape_pair_auroc_min": 0.75,
    "kmeans_shape_ari_min": 0.30,
    "retrieval_mean_min": 0.40,
}

# Stage-gate thresholds for the single autonomous C candidate (development).
GATE_C = {
    "shape_ba_base_min": 0.55,
    "shape_ba_background_min": 0.45,
    "shape_ba_size_min": 0.45,
    "shape_ba_position_min": 0.45,
    "shape_ba_rotation_min": 0.35,
    "knn_shape_base_min": 0.50,
    "shape_pair_auroc_min": 0.70,
    "kmeans_shape_ari_min": 0.20,
    "retrieval_mean_min": 0.25,
    "roll_unseen_mean_min": 0.40,
    "region_iou_mean_min": 0.45,
    "region_recall_min": 0.50,
    "center_tracking_corr_min": 0.80,
    "center_tracking_mae_px_max": 8.0,
}

# Formal test criteria (only reached if C passes development gate).
FORMAL_GATES = {
    "shape_ba_base_mean_min": 0.50,
    "shape_ba_rotation_mean_min": 0.35,
    "shape_ba_background_mean_min": 0.40,
    "shape_ba_size_mean_min": 0.40,
    "shape_ba_position_mean_min": 0.40,
    "shape_ba_base_ci_low_min": 0.30,
    "seed_base_ge_50_count_min": 4,
    "knn_shape_base_mean_min": 0.40,
    "shape_pair_auroc_mean_min": 0.65,
    "kmeans_shape_ari_mean_min": 0.15,
    "roll_unseen_mean_min": 0.50,
    "roll_minus_chance_min": 0.20,
    "roll_minus_shuffle_min": 0.15,
    "retrieval_mean_min": 0.40,
    "retrieval_advantage_over_raw_min": 0.10,
    "online_final_retention_ratio_min": 0.85,
    "region_iou_mean_min": 0.50,
    "region_recall_mean_min": 0.55,
    "center_tracking_corr_min": 0.80,
    "center_tracking_mae_px_max": 8.0,
}

STATUS = {
    "not_started": "尚未开始",
    "implemented": "已实现",
    "run": "已运行",
    "verified": "已通过独立测试",
    "partial": "部分成功",
    "failed": "失败",
    "stopped": "阶段门停止",
    "not_implemented": "尚未实现",
}
