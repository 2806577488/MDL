"""Fixed-seed camera regeneration, replay and stage-gate status record."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.experience import budget_summary, generate_episode, replay_episode
from mdl.q1_r2_3.protocol import TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, PROTOCOL_VERSION


def bank_digest(bank: list[dict]) -> str:
    h = hashlib.sha256()
    for ep in bank:
        h.update(np.asarray(ep["frames"], dtype=np.uint8).tobytes())
        h.update(json.dumps(ep["camera_actions"], sort_keys=True).encode())
        h.update(json.dumps(ep["camera_states"], sort_keys=True).encode())
        h.update(json.dumps(ep["events"], sort_keys=True).encode())
        h.update(json.dumps(ep["oracle"]["truth"], sort_keys=True).encode())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs/q1_r2_3/regeneration_record.json"))
    args = ap.parse_args()
    out_path = Path(args.out)
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else None
    bank1 = [generate_episode(s, "train", "C_random") for s in TRAIN_SEEDS]
    bank2 = [generate_episode(s, "train", "C_random") for s in TRAIN_SEEDS]
    d1, d2 = bank_digest(bank1), bank_digest(bank2)
    # Replay a spread of episodes (first/middle/last and both preset/random pairs).
    replay_ok = True
    for i in (0, 1, 77, 150, 222, 299):
        ep = bank1[i]
        rep = replay_episode(ep["seed"], ep["split"], ep["camera_actions"], episode_id=ep["episode_id"])
        ok = (np.array_equal(rep["frames"], ep["frames"]) and rep["camera_states"] == ep["camera_states"]
              and rep["events"] == ep["events"] and rep["oracle"]["truth"] == ep["oracle"]["truth"])
        replay_ok = replay_ok and ok
    gate2_path = ROOT / "runs/q1_r2_3/dev/gate_task2.json"
    gate2 = json.loads(gate2_path.read_text(encoding="utf-8")) if gate2_path.exists() else None
    gate3_path = ROOT / "runs/q1_r2_3/dev/gate_task3.json"
    gate3 = json.loads(gate3_path.read_text(encoding="utf-8")) if gate3_path.exists() else None
    rec = {
        "format": "mdl-q1-r2.3-regeneration-record-v1", "protocol": PROTOCOL_VERSION,
        "train_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]], "val_seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]],
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "budget_per_policy_model_replicate": budget_summary(bank1),
        "regeneration_run_not_for_learning": {
            "passes_used_by_this_tool_invocation": 2,
            "episodes_per_pass": 2 * len(TRAIN_SEEDS),
            "actions_per_pass": 2 * len(TRAIN_SEEDS) * 8,
            "observations_per_pass": 2 * len(TRAIN_SEEDS) * 9,
            "note": "These are verification re-renders, not training observations; a full two-invocation audit therefore re-renders the train spec four times. All are counted separately and no gradient update used them.",
        },
        "C_random_train_digest_pass1": d1, "C_random_train_digest_pass2": d2,
        "two_generations_equal": d1 == d2,
        "replay_checked": 6, "replay_all_equal": bool(replay_ok),
        "gate_task2": gate2, "task3_dev_gate": gate3,
        "formal_test_run": (ROOT / "runs/q1_r2_3/test").exists() and bool(gate2 and gate2.get("passed")),
        "note": "Does not generate additional formal observations; it regenerates the already-defined train seeds for reproducibility only and compares byte hashes. No Python bitwise torch training reproducibility is claimed.",
    }
    if prev is not None:
        rec["matches_previous_record"] = bool(
            prev.get("C_random_train_digest_pass1") == d1 and prev.get("two_generations_equal") == (d1 == d2) and rec["replay_all_equal"]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("wrote", out_path, "two_generations_equal", d1 == d2, "replay_all_equal", replay_ok, "matches_previous", rec.get("matches_previous_record"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
