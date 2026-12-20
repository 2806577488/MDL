"""Q3: cognitive-uncertainty tracking and calibration on OPAL hand features.

This package is deliberately separate from the R2 learnable representation
(``mdl/r1``).  It wraps the existing Phase 0D ``OnlinePrototypeLearner``
without modifying it and adds:

* per-prototype Welford mean / variance, support counts, bounded update history
  and bounded experience provenance (raw stream indices);
* a pending / confirmation mechanism for high-novelty observations;
* an explicit ledger of known unknowns: possible new concepts, unexplained
  experiences, unverified hypotheses, rejected anomalies and tentative
  concept boundaries;
* state save/load/restore.

``mdl.q3.calibration`` holds oracle-side metric and active EIG probing helpers.
"""

from .uncertainty import ProtoStats, UncertaintyConfig, UncertaintyOPAL  # noqa: F401

__all__ = ["ProtoStats", "UncertaintyConfig", "UncertaintyOPAL"]
