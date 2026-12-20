"""R5: separated surprise signals and decisions A-E on the Phase 0D scheduler stream.

This is a mechanism validation on OPAL features.  Active-probing evidence comes
from the Phase 0D active experiment; R2 prediction-error signals are separate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.phase0d.streams import SCHED_EVENT_TYPES, SchedulingStream, sched_warmup_stream
from mdl.phase0d.features import single_object_features
from mdl.phase0d.opal import OpalConfig
from mdl.phase0d.scheduler import SchedulerConfig, SurpriseScheduledLearner
from mdl.r1.surprise import SurpriseMonitor, decision_from_kind


def run_seed(seed: int) -> dict:
    cfg = OpalConfig()
    scfg = SchedulerConfig()
    warm = sched_warmup_stream(seed)
    sstream = SchedulingStream(seed)
    learner = SurpriseScheduledLearner("multi_indicator", config=cfg, sched_config=scfg)
    for i in range(warm.length):
        fr, _ = warm.experience(i)
        f = single_object_features(fr)
        if f is not None:
            learner.warmup(f, fr)
    mon = SurpriseMonitor(window=20)
    for i in range(sstream.length):
        fr, truth = sstream.experience(i)
        f = single_object_features(fr)
        if f is None:
            continue
        sig = mon.signals(learner.inner, f, pending_count=len(learner.pending))
        info = learner.observe(f, fr, i)
        dec = decision_from_kind(info["kind"])
        mon.record(truth["event_type"], dec, sig, info, sig.novelty)
    return {
        "seed": seed,
        "warmup_prototype_counts": learner.prototype_counts(),
        "final_prototype_counts": learner.prototype_counts(),
        "final_stats": learner.stats(),
        "monitor": mon.summary(seeds=[seed]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[401, 402, 403])
    ap.add_argument("--out", default=str(ROOT / "runs/r1/r5_surprise_results.json"))
    args = ap.parse_args()
    res = {"format": "mdl-phase0d-r1-r5-v0.1", "kind": "separated_surprise_signals_on_OPAL", "seeds": args.seeds, "runs": {}}
    for s in args.seeds:
        r = run_seed(s)
        res["runs"][str(s)] = r
        print(f"[r5] seed {s} protos={r['final_prototype_counts']} stats_triggered={r['final_stats']['triggered']}")
        for et, d in r["monitor"]["by_event"].items():
            print(f"  {et:<12s} n={d['n']:4d} nov={d['novelty_mean']} unc={d['uncertainty_mean']} decisions={d['decisions']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r5] wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
