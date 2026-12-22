"""Fixed-seed Q1-R2.5 environment regeneration/replay check (verification only)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_5.env import generate_episode, replay_exact, scene_seed_table
from mdl.q1_r2_5.protocol import ENV_AUDIT_SEEDS, EVENT_PLANS, PROTOCOL_VERSION


def _digest(ep):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ep["frames"]).tobytes())
    h.update(json.dumps(ep["actions"], sort_keys=True).encode())
    # hash oracle summaries including masks via their byte counts + visible pixels
    for t, tr in enumerate(ep["oracle"]["truth"]):
        for o in tr["objects"]:
            h.update(str((t, o["track_id"], o["x"], o["y"], o["angle"], o["radius"], o["visible_pixels"], o["candidate_ids"])).encode())
            h.update(np.ascontiguousarray(o["visible_mask"]).tobytes())
    return h.hexdigest()


def main() -> int:
    out_path = ROOT / "runs/q1_r2_5/regeneration_record.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    table = scene_seed_table(ENV_AUDIT_SEEDS[0])
    cases = []
    for i, plan in enumerate(EVENT_PLANS):
        ep = generate_episode(table["val"][i], "val", i)
        ep2 = generate_episode(table["val"][i], "val", i)
        same = _digest(ep) == _digest(ep2) and replay_exact(ep)
        cases.append({"plan": plan, "seed": int(table["val"][i]), "digest": _digest(ep),
                      "same_generation_and_replay": bool(same), "actions": len(ep["actions"]), "observations": len(ep["frames"]),
                      "objects": ep["oracle"]["n_objects_true"]})
    # environment audit record presence
    audit = json.loads((ROOT / "runs/q1_r2_5/env_audit.json").read_text(encoding="utf-8"))
    formal_test_dir = ROOT / "runs/q1_r2_5/test"
    rec = {
        "format": "mdl-q1-r2.5-regeneration-v1", "protocol": PROTOCOL_VERSION,
        "audit_seed": list(ENV_AUDIT_SEEDS), "cases": cases,
        "all_equal_and_replay": all(c["same_generation_and_replay"] for c in cases),
        "env_audit_all_checks_ok": bool(audit.get("all_checks_ok")),
        "formal_test_dir_exists": formal_test_dir.exists(),
        "frozen_record_exists": (ROOT / "runs/q1_r2_5/dev/FROZEN.json").exists(),
        "note": "verification renders only; no model training/optimization. Formal Test not run because Stage B gates failed.",
    }
    rec["generated_digest"] = hashlib.sha256("".join(c["digest"] for c in cases).encode()).hexdigest()
    rec["matches_previous_record"] = bool(prev.get("generated_digest") == rec["generated_digest"]) if prev else None
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2.5-regeneration] all_equal_and_replay=", rec["all_equal_and_replay"], "matches_previous=", rec["matches_previous_record"],
          "formal_test_dir_exists=", rec["formal_test_dir_exists"], "frozen_exists=", rec["frozen_record_exists"])
    return 0 if rec["all_equal_and_replay"] and rec["env_audit_all_checks_ok"] and not rec["formal_test_dir_exists"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
