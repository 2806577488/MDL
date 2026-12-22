"""Aggregate Q1-R2.2 diagnostic results into a single auditable summary.

This tool deliberately does NOT compute or claim a formal Test result.  Under
the frozen protocol B failed its all-pass gate, so C development and Test are
not authorized.  C_ctf1 development artifacts are summarised only with the
explicit exploratory/unauthorized label.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q1_r2_2.protocol import FORMAL_SEEDS
from mdl.q1_r2_2.gating import c_development_allowed, formal_test_allowed


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _seed_base(summary: dict) -> dict:
    return {
        seed: {
            "base_shape_ba": rec["metrics"]["suites"]["base"]["shape_ba"],
            "background_shape_ba": rec["metrics"]["suites"]["background"]["shape_ba"],
            "knn_shape_base": rec["metrics"]["suites"]["base"]["knn_shape_ba"],
            "roll_unseen": round(sum(rec["metrics"]["suites"][x]["roll_ba"] for x in ("background_unseen", "size", "position")) / 3.0, 4),
        }
        for seed, rec in summary["seeds"].items()
    }


def main() -> int:
    dev = ROOT / "runs/q1_r2_2/dev"
    out: dict = {
        "format": "mdl-q1-r2.2-final-summary-v1",
        "protocol": "mdl-q1-r2.2-v1.0",
        "compliance_status": "B_FROZEN_GATE_FAILED_C_NOT_AUTHORIZED_FORMAL_TEST_NOT_RUN",
        "conditions": {},
    }
    for condition in ("A_full_scene", "B_oracle_crop", "C_ctf1"):
        s = _load(dev / f"{condition}_summary.json")
        if s is None:
            continue
        entry = {
            "display_status": (
                "baseline_reference_run" if condition == "A_full_scene" else
                "oracle_diagnostic_partial_success_gate_failed" if condition == "B_oracle_crop" else
                "unauthorized_exploratory_only_not_valid_evidence"
            ),
            "oracle_assisted": s.get("oracle_assisted"),
            "zero_oracle_candidate": s.get("zero_oracle_candidate"),
            "seeds": _seed_base(s),
            "aggregate": s["aggregate"],
            "gate": s.get("gate"),
        }
        if condition == "C_ctf1":
            entry["exploratory_only"] = True
            entry["authorized_by_frozen_protocol"] = False
            entry["region_discovery"] = s.get("region_discovery")
            entry["retention"] = {seed: rec.get("retention") for seed, rec in s["seeds"].items()}
        out["conditions"][condition] = entry
    out["gate_b"] = _load(dev / "gate_b.json")
    out["gate_c_computed_but_not_authorized"] = _load(dev / "C_ctf1_unauthorized_gate.json")
    out["d1_review"] = _load(dev / "review_d1_revoked.json")
    cg, cgr = c_development_allowed(ROOT)
    fg, fgr = formal_test_allowed(ROOT)
    out["guards"] = {
        "c_development_allowed": cg,
        "c_development_refusal_reasons": cgr,
        "formal_test_allowed": fg,
        "formal_test_refusal_reasons": fgr,
        "note": "Guards verify protocol, exact five dev seeds, 900 steps, all checks true, and explicit non-exploratory authorization.",
    }
    out["formal_test"] = {
        "authorized": False,
        "run": False,
        "complete_seed_results": 0,
        "official_checkpoints": 0,
        "evidence_allowed": False,
        "aborted_attempt_dir": "runs/q1_r2_2/aborted_formal_attempt",
        "note": "Formal Test was started only after the invalid D1 decision and was stopped before any complete seed result/checkpoint. It is quarantined and is not a formal Test run.",
    }
    out["baseline_audit_flags"] = {
        k: v for k, v in (_load(ROOT / "runs/q1_r2_2/baseline_audit.json") or {}).get("baseline_reload", {}).items()
        if k in ("all_configs_ok", "all_metrics_reproduced_within_1e4", "max_abs_metric_diff_all", "n_metrics_compared_total")
    }
    # Count diagnostic checkpoints only; never describe them as formal Test checkpoints.
    out["diagnostic_checkpoints"] = {
        c: len(list((dev / c).glob("seed-*.pt"))) for c in ("A_full_scene", "B_oracle_crop", "C_ctf1")
    }
    path = ROOT / "runs/q1_r2_2/summary.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("wrote", path)
    print("gate_b:", out["gate_b"].get("passed") if out.get("gate_b") else None,
          "C dev authorized:", False,
          "formal Test run:", out["formal_test"]["run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
