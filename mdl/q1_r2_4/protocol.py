"""Frozen structural constants for Q1-R2.4.

Numerical test decision thresholds and the E matched zoom are frozen after the
two-seed diagnostic stage in Q1-R2.4-FREEZE.md; this file only fixes the
experimental structure, seed derivation and budget.
"""

from __future__ import annotations

PROTOCOL_VERSION = "mdl-q1-r2.4-v1.0"

STRATEGIES = ("A_fixed", "B_zoom_only", "C_pan_only", "D_combo", "E_matched_zoom")
STRATEGY_LABELS = {
    "A_fixed": "A 固定视角",
    "B_zoom_only": "B 仅缩放",
    "C_pan_only": "C 仅移动",
    "D_combo": "D 组合主动（原 D）",
    "E_matched_zoom": "E 固定匹配缩放",
}

# Random seeds are the unit of independent experience streams.
DIAG_SEEDS = (2401, 2402)
FORMAL_SEEDS = (2501, 2502, 2503, 2504, 2505)

# For each run seed s: train = [s*1000+0, s*1000+299],
# val = [s*1000+300, s*1000+399], test = [s*1000+400, s*1000+519].
SEED_BLOCK = 1000
N_TRAIN = 300
N_VAL = 100
N_TEST = 120
TRAIN_OFFSET = 0
VAL_OFFSET = 300
TEST_OFFSET = 400
N_STEPS = 8
N_OBS = 9

# Evaluation probe seeds: R2.3 base probe seeds + fresh offsets not used before.
PROBE_BASE_SEEDS = {
    "probe_fit": 33001, "base": 33002, "position": 33003, "size": 33004,
    "rotation": 33005, "background": 33006, "background_unseen": 33007,
    "noise": 33008, "occlusion": 33009,
}
DIAG_PROBE_OFFSET = 5000       # 38001-38009
TEST_PROBE_OFFSET = 6000       # 39001-39009
PROBE_N_PER_COMBO = 10
PROBE_SUITES = ("base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion")
FUNCTIONAL_FIT_BASE = 46001
FUNCTIONAL_TEST_BASE = 46002
FUNCTIONAL_OFFSET_DIAG = 5000
FUNCTIONAL_OFFSET_TEST = 6000

# Representation learner: identical Q1-R2.3 encoder/S3_SIL configuration.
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

# Matched zoom search (frozen selection rule; selected value is frozen after
# the two-seed diagnostic in runs/q1_r2_4/stage1/matched_zoom.json).
MATCHED_ZOOM_GRID = tuple(round(0.05 * i, 2) for i in range(21))

# Max practical effect size used in the post-diagnostic interpretation rules.
# Thresholds themselves are frozen in Q1-R2.4-FREEZE.md after diagnostic stage.
PRACTICAL_DIFF_PP = 5.0
