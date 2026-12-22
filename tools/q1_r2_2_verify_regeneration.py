"""Fixed-seed regeneration, baseline reload, and stage-gate guard verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1.experience import generate_q1_bank
from mdl.q1_r2_2.audit import reload_baseline
from mdl.q1_r2_2.gating import c_development_allowed, formal_test_allowed


def bank_digest(bank: list[dict]) -> str:
    h = hashlib.sha256()
    for ep in bank:
        h.update(np.asarray(ep["frames"], dtype=np.uint8).tobytes())
        h.update(np.asarray(ep["sensors"], dtype=np.float32).tobytes())
        h.update(np.asarray(ep["actions"], dtype=np.int64).tobytes())
        h.update(json.dumps(ep["events"], ensure_ascii=False, sort_keys=True).encode("utf-8"))
        h.update(json.dumps(ep["backgrounds"], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def learner_digest(bank: list[dict]) -> str:
    h = hashlib.sha256()
    for ep in bank:
        keys = ("episode_id", "seed", "split", "n_steps", "frames", "actions", "sensors", "events", "backgrounds", "background_rgb", "external_changes")
        for k in keys:
            v = ep[k]
            if isinstance(v, np.ndarray):
                h.update(k.encode()); h.update(v.tobytes())
            else:
                h.update(k.encode()); h.update(json.dumps(v, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_2/regeneration_record.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out_path = Path(args.out)
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else None
    banks = {split: generate_q1_bank(split) for split in ("train", "val", "test")}
    banks2 = {split: generate_q1_bank(split) for split in ("train", "val", "test")}
    digest = {}
    for split in ("train", "val", "test"):
        d1, d2 = bank_digest(banks[split]), bank_digest(banks2[split])
        l1, l2 = learner_digest(banks[split]), learner_digest(banks2[split])
        digest[split] = {
            "episodes": len(banks[split]),
            "frames": int(sum(len(ep["frames"]) for ep in banks[split])),
            "actions": int(sum(len(ep["actions"]) for ep in banks[split])),
            "episode_bank_sha256": d1,
            "two_generations_equal": bool(d1 == d2),
            "learner_view_sha256": l1,
            "learner_view_two_generations_equal": bool(l1 == l2),
            "missing_oracle_in_learner_keys": all("oracle" not in ep for ep in banks[split]),
        }
    c_allowed, c_reasons = c_development_allowed(ROOT)
    f_allowed, f_reasons = formal_test_allowed(ROOT)
    rec = {
        "format": "mdl-q1-r2.2-regeneration-record-v1",
        "protocol": "mdl-q1-r2.2-v1.0",
        "digests": digest,
        "gate_b_passed": (json.loads((ROOT / "runs/q1_r2_2/dev/gate_b.json").read_text(encoding="utf-8")).get("passed") if (ROOT / "runs/q1_r2_2/dev/gate_b.json").exists() else None),
        "c_development_allowed": c_allowed,
        "c_development_refusal_reasons": c_reasons,
        "formal_test_allowed": f_allowed,
        "formal_test_refusal_reasons": f_reasons,
        "dev_checkpoint_counts": {c: len(list((ROOT / f"runs/q1_r2_2/dev/{c}").glob("seed-*.pt"))) for c in ("A_full_scene", "B_oracle_crop", "C_ctf1")},
        "formal_checkpoint_dir_exists": (ROOT / "runs/q1_r2_2/formal").exists(),
        "aborted_formal_attempt_present": (ROOT / "runs/q1_r2_2/aborted_formal_attempt/ABORTED.md").exists(),
    }
    if not args.skip_baseline:
        b = reload_baseline(ROOT, device=args.device)
        rec["baseline_reload"] = {
            "all_configs_ok": b["all_configs_ok"],
            "all_metrics_reproduced_within_1e4": b["all_metrics_reproduced_within_1e4"],
            "max_abs_metric_diff_all": b["max_abs_metric_diff_all"],
            "n_metrics_compared_total": b["n_metrics_compared_total"],
            "base_shape_values": b["aggregates"]["base.shape_ba"]["values"],
            "base_shape_mean": b["aggregates"]["base.shape_ba"]["mean"],
        }
    if prev is not None:
        rec["matches_previous_record"] = bool(
            prev.get("digests") == digest and
            (("baseline_reload" not in rec) or (prev.get("baseline_reload", {}).get("base_shape_values") == rec["baseline_reload"]["base_shape_values"]))
        )
    rec["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("wrote", out_path)
    print("digests equal across two generations:", all(v["two_generations_equal"] and v["learner_view_two_generations_equal"] for v in digest.values()))
    print("C dev allowed:", c_allowed, "formal Test allowed:", f_allowed, "matches_previous:", rec.get("matches_previous_record"))
    if "baseline_reload" in rec:
        print("baseline flags:", rec["baseline_reload"]["all_configs_ok"], rec["baseline_reload"]["all_metrics_reproduced_within_1e4"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
