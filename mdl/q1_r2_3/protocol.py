"""Frozen constants for Q1-R2.3.

The protocol document mirrors these values.  In particular, all four primary
strategies receive exactly the same scene seeds, 8 camera-action slots and 9
observations per episode; only their camera-action choices differ.
"""

from __future__ import annotations

PROTOCOL_VERSION = "mdl-q1-r2.3-v1.0"

# Camera/scene geometry (world units; view is 80x80 pixels).
SCENE_SIZE = 160.0
VIEW_SIZE = 80
DEFAULT_CENTER = 80.0
PAN_SCALE = 40.0
# One unit of normalized action changes the normalized camera state by this
# amount (clipped to [-1, 1]); A uses zero actions, B/C magnitudes stay in
# {-1, -0.5, 0, 0.5, 1} during training.
PAN_STEP = 1.0
ZOOM_STEP = 1.0
ZOOM_MAX = 1.0
ZOOM_MIN = -1.0
BASE_SPAN = 80.0
ZOOM_IN_FACTOR = 4.0       # zoom=+1 -> span 20 (4x magnify); zoom is continuous
ZOOM_OUT_FACTOR = 2.0      # zoom=-1 -> span 160 (whole scene)
DEFAULT_PAN = 0.0
DEFAULT_ZOOM = 0.0
N_MAX_ACTIONS = 8
EPISODE_STEPS = N_MAX_ACTIONS

# Four primary same-budget strategies (A/B/C/D).
STRATEGIES = ("A_fixed", "B_preset", "C_random", "D_uncertainty")
PRIMARY_STRATEGIES = STRATEGIES

# Episode / probe seeds.  These are independent from all Q1-R2.1/R2.2 seeds.
TRAIN_SEEDS = tuple(range(30000, 30300))
# Validation seeds were moved to a fresh range after interface/policy pilots;
# pilots exposed 31000-31099 and probe offset +1000.  They are excluded from
# the final pre-registered dev evaluation.
VAL_SEEDS = tuple(range(34000, 34100))
TEST_SEEDS = tuple(range(32000, 32120))
N_TRAIN = len(TRAIN_SEEDS)
N_VAL = len(VAL_SEEDS)
N_TEST = len(TEST_SEEDS)

# Probe pools: independent of episodes; DEV uses +1000 offset.
PROBE_BASE_SEEDS = {
    "probe_fit": 33001,
    "base": 33002,
    "position": 33003,
    "size": 33004,
    "rotation": 33005,
    "background": 33006,
    "background_unseen": 33007,
    "noise": 33008,
    "occlusion": 33009,
}
# +2000 gives probe seeds 35001-35009, untouched by the pilot checks that used
# offset +1000.  Test probes remain offset 0.
DEV_PROBE_OFFSET = 2000
TEST_PROBE_OFFSET = 0
PROBE_N_PER_COMBO = 10
PROBE_SUITES = ("base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion")

# Model seeds (model initialisation / random replay order), independent of scene seeds.
DEV_MODEL_SEEDS = (1001, 1002, 1003, 1004, 1005)
TEST_MODEL_SEEDS = (1101, 1102, 1103, 1104, 1105)

# Representation learner: frozen Q1 S3_SIL objective and architecture.
ENCODER_CHANNELS = (32, 64, 96, 128)
ENCODER_EMBED_DIM = 64
ENCODER_HIDDEN_DIM = 256
ENCODER_NUM_ACTIONS = 11
STEPS_PER_EPISODE = 3
TOTAL_STEPS = 900
BATCH_SIZE = 64
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-4
REPLAY_SAMPLES = TOTAL_STEPS * BATCH_SIZE
CHECKPOINT_EVERY = 60

# Camera action primitives used by C_random.  Training uses only these
# amplitudes; calibration validation uses unseen amplitudes.
TRAIN_RANDOM_AMPLITUDES = (0.5, 1.0)
UNSEEN_RANDOM_AMPLITUDES = (0.125, 0.375, 0.625, 0.875)

# Development gates for Task 2 (determined before running the full dev sweep).
# D must beat the strongest non-active baseline, not merely beat chance.
GATE_TASK2_DEV = {
    "shape_ba_base_mean_min": 0.50,
    "seed_base_ge_50_count_min": 4,
    "shape_ba_base_ci_low_min": 0.30,
    "knn_shape_base_mean_min": 0.45,
    "shape_pair_auroc_mean_min": 0.65,
    "kmeans_shape_ari_mean_min": 0.15,
    "background_shape_ba_mean_min": 0.40,
    "size_shape_ba_mean_min": 0.40,
    "position_shape_ba_mean_min": 0.40,
    "retrieval_four_mean_min": 0.25,
    "d_minus_a_pp_min": 15.0,
    "d_minus_best_nonactive_pp_min": 5.0,
}

# Task 3 dev gate (sensorimotor calibration).  Evaluated on validation episodes
# with previously unseen camera action amplitudes.
GATE_TASK3_DEV = {
    "next_frame_mse_improvement_over_copy_min": 0.20,
    "camera_state_mae_max": 0.05,
    "change_magnitude_corr_min": 0.70,
}

# Task 4 dev gate (cross-view object continuity), only evaluated if Task 2 passes.
GATE_TASK4_DEV = {
    "cross_view_same_object_top1_min": 0.50,
    "cross_view_shape_ba_min": 0.40,
    "same_object_cos_median_margin_min": 0.02,
}

# Test gates are frozen versions of the development thresholds; Task 2/3/4
# formal Test is run only if the corresponding development gate passed.
GATE_TASK2_TEST = dict(GATE_TASK2_DEV)
GATE_TASK3_TEST = dict(GATE_TASK3_DEV)
GATE_TASK4_TEST = dict(GATE_TASK4_DEV)

STATUSES = {
    "implemented": "已实现",
    "run": "已运行",
    "verified": "已验证",
    "partial": "部分成功",
    "failed": "失败",
    "not_implemented": "尚未实现",
    "gated_off": "阶段门未通过，未进入",
}
