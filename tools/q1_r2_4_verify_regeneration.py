"""Fixed-seed regeneration/replay check for Q1-R2.4 (verification only, not training)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_3.model import load_camera_checkpoint
from mdl.q1_r2_4.experience import generate_episode_r24, replay_episode_r24, scene_seed_table
from mdl.q1_r2_4.protocol import STRATEGIES, DIAG_SEEDS, FORMAL_SEEDS, PROTOCOL_VERSION


def _digest(ep):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ep["frames"]).tobytes())
    h.update(json.dumps(ep["camera_actions"], sort_keys=True).encode())
    h.update(json.dumps(ep["camera_states"], sort_keys=True).encode())
    h.update(json.dumps(ep["events"], sort_keys=True, default=str).encode())
    h.update(json.dumps(ep["oracle"]["truth"], sort_keys=True, default=str).encode())
    return h.hexdigest()


def main() -> int:
    out_path = ROOT / "runs/q1_r2_4/regeneration_record.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    frozen_path = ROOT / "runs/q1_r2_4/stage1/FROZEN.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    z = float(frozen["matched_zoom"])
    # CPU forward avoids CUDA kernel nondeterminism; this checkpoint is only a deterministic
    # decision source for B/C/D regeneration, not used as a Q1-R2.4 trained policy.
    model, decoder, _ = load_camera_checkpoint(ROOT / "runs/q1_r2_3/dev/D_uncertainty/seed-1001.pt", device="cpu")
    table = scene_seed_table(DIAG_SEEDS[1])["val"]
    cases = []
    for strat in STRATEGIES:
        for idx in (0, 1):
            seed = table[idx]
            kw = dict(model=model if strat in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                      decoder=decoder if strat in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                      device="cpu", matched_zoom=z if strat == "E_matched_zoom" else None)
            e1 = generate_episode_r24(seed, "val", idx, strat, **kw)
            e2 = generate_episode_r24(seed, "val", idx, strat, **kw)
            rep = replay_episode_r24(seed, "val", idx, strat, e1["camera_actions"],
                                     matched_zoom=z if strat == "E_matched_zoom" else None, episode_id=e1["episode_id"])
            d1, d2 = _digest(e1), _digest(e2)
            same = d1 == d2 and d1 == _digest(rep)
            same_arrays = (np.array_equal(e1["frames"], e2["frames"]) and e1["camera_actions"] == e2["camera_actions"]
                           and e1["camera_states"] == e2["camera_states"] and e1["events"] == e2["events"]
                           and e1["oracle"]["truth"] == e2["oracle"]["truth"]
                           and np.array_equal(e1["frames"], rep["frames"]) and e1["camera_states"] == rep["camera_states"]
                           and e1["events"] == rep["events"] and e1["oracle"]["truth"] == rep["oracle"]["truth"])
            cases.append({"strategy": strat, "seed": int(seed), "index": idx, "digest": d1,
                          "two_generations_equal": bool(d1 == d2), "replay_equal": bool(d1 == _digest(rep)),
                          "arrays_exact_equal": bool(same_arrays), "budget": {"actions": len(e1["camera_actions"]), "observations": len(e1["frames"])},
                          "same_scene_as_A": bool(e1["oracle"]["initial_truth"]["objects"] == generate_episode_r24(seed, "val", idx, "A_fixed")["oracle"]["initial_truth"]["objects"])})
    # Verify formal test record presence and completeness (does not run training).
    test_dir = ROOT / "runs/q1_r2_4/test"
    formal = {"test_summary_exists": (test_dir / "summary.json").exists(),
              "test_seeds": list(FORMAL_SEEDS), "all_strategy_seed_records": 0, "expected": len(STRATEGIES) * len(FORMAL_SEEDS)}
    if formal["test_summary_exists"]:
        sm = json.loads((test_dir / "summary.json").read_text(encoding="utf-8"))
        formal["summary_seeds"] = sm.get("seeds")
        formal["all_strategy_seed_records"] = sum(
            1 for s in STRATEGIES for seed in FORMAL_SEEDS
            if (test_dir / s / f"seed-{seed}_metrics.json").exists() and (test_dir / s / f"seed-{seed}.pt").exists()
        )
        formal["summary_has_all_five"] = set(sm.get("policies", {})) == set(STRATEGIES)
    rec = {
        "format": "mdl-q1-r2.4-regeneration-v1", "protocol": PROTOCOL_VERSION,
        "matched_zoom": z, "seed_set": list(DIAG_SEEDS), "split": "val", "cases": cases,
        "two_generations_equal": all(c["two_generations_equal"] for c in cases),
        "replay_all_equal": all(c["replay_equal"] for c in cases),
        "arrays_all_exact_equal": all(c["arrays_exact_equal"] for c in cases),
        "same_scene_as_A_all": all(c["same_scene_as_A"] for c in cases),
        "regeneration_run_not_for_learning": {
            "episodes_per_invocation": len(cases), "actions_per_episode": 8, "observations_per_episode": 9,
            "note": "Each strategy/index is regenerated twice plus replay: verification renders only; never used for training.",
        },
        "formal_test_record_check": formal,
        "generated_digest": hashlib.sha256("".join(c["digest"] for c in cases).encode()).hexdigest(),
    }
    rec["matches_previous_record"] = bool(prev.get("generated_digest") == rec["generated_digest"]) if prev else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[regeneration] two_generations_equal=", rec["two_generations_equal"], "replay_all_equal=", rec["replay_all_equal"],
          "arrays_all_exact_equal=", rec["arrays_all_exact_equal"], "same_scene_as_A_all=", rec["same_scene_as_A_all"],
          "matches_previous_record=", rec["matches_previous_record"])
    print("[regeneration] formal_record", formal)
    return 0 if (rec["two_generations_equal"] and rec["replay_all_equal"] and rec["arrays_all_exact_equal"] and rec["same_scene_as_A_all"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
