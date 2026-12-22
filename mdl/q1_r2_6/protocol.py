"""Frozen Q1-R2.6 V2.0 constants (docs/q1_r2_6/Q1-R2.6-PROTOCOL.md)."""

from __future__ import annotations

PROTOCOL_VERSION = "mdl-q1-r2.6-v2.0"

DEV_SEEDS = (2601, 2602)
FORBIDDEN_TEST_SEEDS = (2701, 2702, 2703, 2704, 2705)
N_VAL = 100

K_VALUES = (1, 2, 4, 6)
PRIMARY_K = 6
FEATURE = "s3"
NEUTRAL_RGB = (128, 128, 128)
CROP_SIZE_S3 = 80
PREVIEW_SIZE = 16

EVENT_PLANS = (
    "move", "rotate_scale", "partial_occlusion", "full_occlusion",
    "leave_return", "crossing", "background_change", "multi_motion", "ambiguous_swap",
)
RECOVERY_PLANS = ("full_occlusion", "leave_return")
GAP_BUCKETS = ("1", "2", "3", "4+")
MIN_VISIBLE_PIXELS = 12

# Fixed position-only candidate-history builder.
MAX_MATCH_DISTANCE_PX = 8.0
AMBIGUITY_MARGIN_PX = 2.0

# Frozen uncertainty candidate-set rules.
TAU_COSINE = 0.02
TAU_FUSED = 0.10

# Episode-cluster paired bootstrap.
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261231

# Frozen diagnostic/result thresholds.
MIN_GAIN_PP = 10.0
TRACK_PURITY_MIN = 0.90
MIXED_TRACK_MAX = 0.10

ACCEPTED_ENCODER = "A_global"
