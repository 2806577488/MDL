"""MDL Phase-0/1 prototype: a meaning-environment generator, a label-free
baseline learner, and an oracle-side evaluator.

The oracle side (``mdl.world``, ``mdl.generate``, ``mdl.evaluation``) must never
be imported by code under ``mdl.learner``.  See ``docs/ARCHITECTURE.md``.
"""

__version__ = "0.1.0"
FORMAT_VERSION = "mdl-phase0-v0.1"
