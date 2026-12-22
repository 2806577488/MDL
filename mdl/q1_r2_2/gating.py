"""Hard phase-gate guards (B must pass before C; C before formal Test).

Guards do not trust a bare ``passed`` boolean.  They validate the frozen
protocol, exact five seeds, the 900-step budget, all individual checks, and
explicit authorization.  Exploratory C results are never accepted.
"""

from __future__ import annotations

import json
from pathlib import Path

from .protocol import DEV_SEEDS, PROTOCOL_VERSION, STEPS


def _read_gate(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def validate_gate_record(gate: dict | None, *, kind: str) -> tuple[bool, list[str]]:
    """Return whether a gate record proves a complete, authorized dev result."""
    reasons: list[str] = []
    if gate is None:
        return False, [f"{kind} gate record missing"]
    if gate.get("gate") != f"{kind}_dev":
        reasons.append(f"{kind} gate kind mismatch")
    if gate.get("protocol") != PROTOCOL_VERSION:
        reasons.append(f"{kind} protocol mismatch")
    if gate.get("passed") is not True:
        reasons.append(f"frozen {kind} gate passed=false")
    checks = gate.get("checks")
    if not isinstance(checks, dict) or not checks or not all(v is True for v in checks.values()):
        reasons.append(f"{kind} gate checks missing or not all true")
    if gate.get("seeds") != list(DEV_SEEDS):
        reasons.append(f"{kind} gate seeds are not exactly the frozen five DEV_SEEDS")
    if gate.get("steps") != STEPS or gate.get("n_seeds") != len(DEV_SEEDS):
        reasons.append(f"{kind} gate budget mismatch (needs 900 steps x 5 seeds)")
    if gate.get("exploratory") is True:
        reasons.append(f"{kind} gate is exploratory-only and cannot authorize a stage")
    if gate.get("authorized") is not True:
        reasons.append(f"{kind} gate is not authorized")
    if gate.get("valid_for_stage_gate") is not True:
        reasons.append(f"{kind} gate was marked invalid for stage gating")
    return len(reasons) == 0, reasons


def formal_test_allowed(root: Path) -> tuple[bool, list[str]]:
    """Formal Test requires BOTH a valid B gate and a valid non-exploratory C gate."""
    reasons: list[str] = []
    b = _read_gate(root / "runs/q1_r2_2/dev/gate_b.json")
    c = _read_gate(root / "runs/q1_r2_2/dev/gate_c.json")
    ok_b, rb = validate_gate_record(b, kind="B")
    ok_c, rc = validate_gate_record(c, kind="C")
    reasons.extend(f"B: {r}" for r in rb)
    reasons.extend(f"C: {r}" for r in rc)
    return ok_b and ok_c, reasons


def c_development_allowed(root: Path) -> tuple[bool, list[str]]:
    b = _read_gate(root / "runs/q1_r2_2/dev/gate_b.json")
    ok, reasons = validate_gate_record(b, kind="B")
    if ok:
        return True, []
    return False, [r + "; C_ctf1 may only be re-run as explicitly flagged exploratory work" for r in reasons]
