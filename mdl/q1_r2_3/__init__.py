"""Q1-R2.3: active perception and viewpoint-control learning.

Additive package.  It does not modify Q1-R2.1/Q1-R2.2 environments, results or
checkpoints.  Oracle object truth is kept outside learner-facing fields.
"""

from .protocol import PROTOCOL_VERSION, STRATEGIES, VIEW_SIZE, EPISODE_STEPS

__all__ = ["PROTOCOL_VERSION", "STRATEGIES", "VIEW_SIZE", "EPISODE_STEPS"]
