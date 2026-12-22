"""Q1-R2.2: object discovery, experience decomposition and failure localisation.

This package is additive.  It never rewrites the Q1-R2.1 protocol, results or
checkpoints.  All oracle-assisted code paths are explicitly labelled and are
kept out of the zero-supervision candidate.
"""

from .protocol import PROTOCOL_VERSION, FORMAL_SEEDS, DEV_SEEDS

__all__ = ["PROTOCOL_VERSION", "FORMAL_SEEDS", "DEV_SEEDS"]
