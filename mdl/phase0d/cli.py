"""CLI for Phase 0D experiments (CPU-only)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .experiments import (
    CONTINUAL_SEEDS,
    FORMAL_SEEDS,
    SCHEDULER_SEEDS,
    run_continual_seed,
    run_scheduler_seed,
    run_seed,
)
from .eval import build_eval_pools


def _log(msg: str) -> None:
    print(msg, flush=True)


def cmd_run(args) -> int:
    pools = build_eval_pools()
    out = Path(args.out)
    _log(f"[phase0d] running seed {args.seed} -> {out}")
    res = run_seed(args.seed, out, pools)
    inc = res["incremental"]
    for cp in inc["checkpoints"]:
        if "stage1" in cp["evals"]:
            ev = cp["evals"]["stage1"]
        else:
            ev = cp["evals"]["stage2"]
        _log(
            f"[phase0d] step {cp['step']:4d} ({cp['segment']:<16s}) "
            f"protos={cp['prototype_counts']} all colour/shape/both="
            f"{ev['color_acc']}/{ev['shape_acc']}/{ev['both_acc']}"
        )
    _log(f"[phase0d] resume hash equal: {res['resume']['hashes_equal']}; replay identical: {res['replay']['frames_byte_identical']}")
    return 0


def cmd_run_all(args) -> int:
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        out = out_root / f"seed-{seed}"
        cmd = [
            sys.executable, "-m", "mdl.phase0d", "run", "--seed", str(seed), "--out", str(out)
        ]
        _log(f"[phase0d] launch: {' '.join(cmd)}")
        rc = subprocess.call(cmd)
        if rc != 0:
            return rc
    return 0


def cmd_sched(args) -> int:
    pools = build_eval_pools()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run_scheduler_seed(args.seed, pools)
    (out / f"scheduler_seed-{args.seed}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    for p in res["protocol"]["policies"]:
        d = res["policies"][p]
        ev = d["final_eval"]["stage2"]
        print(
            f"[sched:{p}] seed={args.seed} triggered={d['final_eval']['stats']['triggered']} "
            f"protos={d['final_eval']['stats']['color_prototypes']}/{d['final_eval']['stats']['shape_prototypes']} "
            f"acc C/S/B={ev['color_acc']}/{ev['shape_acc']}/{ev['both_acc']} "
            f"update_ms={d['total_update_ms']}"
        )
    return 0


def cmd_sched_all(args) -> int:
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        cmd_sched(argparse.Namespace(seed=seed, out=str(out_root)))
    return 0


def cmd_cont(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        res = run_continual_seed(seed)
        (out / f"continual_seed-{seed}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
        )
        last = res["checkpoints"][-1]
        for name in ("local", "full_refit"):
            ev = last[name]["evals"]["vocab4_all"]
            print(
                f"[continual:{name}] seed={seed} protos={last[name]['prototype_counts']} comp={last[name]['composition_cells']} "
                f"acc C/S/B={ev['color_acc']}/{ev['shape_acc']}/{ev['both_acc']}"
            )
    return 0


def cmd_active(args) -> int:
    from .active import ACTIVE_SEEDS, run_active_all

    res = run_active_all(tuple(args.seeds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    for p, s in res["policies"].items():
        print(f"[active:{p}] mean_actions={s['mean_actions']} by_family={s['mean_actions_by_family']} success={s['success_rate']} accuracy={s['accuracy']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mdl.phase0d", description="Phase 0D low-resource online learning experiments")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run 0D-2/0D-3 experiments for one seed")
    r.add_argument("--seed", type=int, default=101)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)
    ra = sub.add_parser("run-all", help="run each formal seed in a fresh process")
    ra.add_argument("--out-root", default="runs/phase0d")
    ra.add_argument("--seeds", type=int, nargs="+", default=list(FORMAL_SEEDS))
    ra.set_defaults(func=cmd_run_all)
    sc = sub.add_parser("sched", help="run 0D-4 scheduler comparison for one seed")
    sc.add_argument("--seed", type=int, default=401)
    sc.add_argument("--out", default="runs/phase0d")
    sc.set_defaults(func=cmd_sched)
    sca = sub.add_parser("sched-all", help="run 0D-4 scheduler seeds")
    sca.add_argument("--out-root", default="runs/phase0d")
    sca.add_argument("--seeds", type=int, nargs="+", default=list(SCHEDULER_SEEDS))
    sca.set_defaults(func=cmd_sched_all)
    ct = sub.add_parser("continual", help="run 0D-6 continual-learning seeds")
    ct.add_argument("--out", default="runs/phase0d")
    ct.add_argument("--seeds", type=int, nargs="+", default=list(CONTINUAL_SEEDS))
    ct.set_defaults(func=cmd_cont)
    ac = sub.add_parser("active", help="run 0D-5 active exploration experiment")
    ac.add_argument("--seeds", type=int, nargs="+", default=[801, 802, 803])
    ac.add_argument("--out", default="runs/phase0d/active_exploration.json")
    ac.set_defaults(func=cmd_active)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
