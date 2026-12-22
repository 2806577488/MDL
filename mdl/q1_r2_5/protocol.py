"""Frozen structural constants for Q1-R2.5 (see docs/q1_r2_5/Q1-R2.5-PROTOCOL.md)."""

from __future__ import annotations

PROTOCOL_VERSION = "mdl-q1-r2.5-v1.0"

DIAG_SEEDS = (2601, 2602)
FORMAL_SEEDS = (2701, 2702, 2703, 2704, 2705)
ENV_AUDIT_SEEDS = (2591, 2592)

SEED_BLOCK = 1000
N_TRAIN = 300
N_VAL = 100
N_TEST = 120
TRAIN_OFFSET = 0
VAL_OFFSET = 300
TEST_OFFSET = 400
N_STEPS = 8
N_OBS = 9
OBS_SIZE = 80
MAX_OBJECTS = 3
MAX_SLOTS = 4  # D: three object slots + one background slot

SHAPES = ("circle", "square", "triangle", "diamond")
COLORS = ("red", "blue", "green", "yellow")
RADII = (4, 5, 6, 7)
EVENT_PLANS = (
    "move", "rotate_scale", "partial_occlusion", "full_occlusion",
    "leave_return", "crossing", "background_change", "multi_motion", "ambiguous_swap",
)
N_PLANS = len(EVENT_PLANS)

# global low-level impulse: (dx px, dy px, dtheta deg); fixed bank, no policy learning.
ACTION_BANK = (
    (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.5, 0.0),
    (0.0, -0.5, 0.0), (0.0, 0.0, 15.0), (0.0, 0.0, -15.0), (0.5, 0.5, 0.0),
)

AE_TRAIN_STEPS = 900
AE_UPDATES_PER_EPISODE = 3
AE_BATCH_FRAMES = 32
AE_REPLAY_SAMPLES = AE_TRAIN_STEPS * AE_BATCH_FRAMES
SLOT_K_OBJECTS = 3
SLOT_K_TOTAL = 4
SLOT_DIM = 64
SLOT_FEATURE_GRID = 20
SLOT_BATCH_PAIRS = 16
SLOT_TRANSITION_WEIGHT = 0.25
SLOT_RECON_WEIGHT = 1.0
SLOT_ALPHA_ENTROPY_WEIGHT = 0.01

MATCH_IOU_THRESHOLD = 0.30
REGION_RECALL_IOU = 0.50
OBJECT_MIN_VISIBLE_PIXELS = 12
MEMORY_AGE = 6
TRACK_MATCH_THRESHOLD = 0.80
TRACK_EMBED_WEIGHT = 1.0
TRACK_MOTION_WEIGHT = 0.35
TRACK_MARGIN_THRESHOLD = 0.08

# Stage B -> Stage C gates (frozen before any Q1-R2.5 run; see protocol §4).
GATES = {
    "G1_region": {"d_recall_min": 0.55, "d_iou_min": 0.45, "d_over_a_recall_min": 0.20, "d_over_a_iou_min": 0.15},
    "G2_identity": {"d_rank1_min": 0.65, "d_auroc_min": 0.80, "d_over_raw_rank1_min": 0.10, "d_over_a_rank1_min": 0.15, "d_coverage_min": 0.60},
    "G3_similar": {"d_hard_rank1_min": 0.60, "d_hard_auroc_min": 0.75, "d_id_switch_max": 0.30, "same_minus_diff_cos_min": 0.10},
    "G4_history": {"d_recovery_min": 0.60, "d_over_appearance_only_min": 0.10, "d_coverage_min": 0.50},
    "G5_uncertainty": {"forced_stable_singleton_max": 0.20, "candidate_retention_min": 0.80, "clear_stable_coverage_min": 0.50, "clear_wrong_confident_max": 0.15},
    "G6_stability": {"both_seeds_primary": True, "seed_abs_diff_max": 0.15, "groups_recall_min": 0.35, "groups_rank1_min": 0.40, "groups_min_count": 4, "groups_evaluated": 5},
}
PRIMARY_GROUPS = ("move", "rotate_scale", "partial_occlusion", "full_occlusion", "multi_motion")
