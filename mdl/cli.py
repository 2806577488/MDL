"""Command line interface: generate -> learn -> evaluate -> report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

from .dataset import load_split
from .evaluation import evaluate
from .generate import GenConfig, generate_dataset
from .learner import ConceptConfig, fit_concepts


def _log(msg: str) -> None:
    print(msg, flush=True)


def cmd_generate(args) -> int:
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        if not args.force:
            raise SystemExit(f"output directory is not empty: {out} (use --force to clean it)")
        shutil.rmtree(out)
    cfg = GenConfig(
        seed=args.seed,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
        steps_min=args.steps_min,
        steps_max=args.steps_max,
    )
    summary = generate_dataset(out, cfg, progress=_log)
    _log(json.dumps(summary["splits"], indent=2))
    return 0


def cmd_learn(args) -> int:
    cfg = ConceptConfig(color_tol=args.color_tol, shape_tol=args.shape_tol)
    model = fit_concepts(args.visible, cfg, progress=_log)
    model.save(args.model_artifact)
    _log(
        f"[learn] color prototypes: {len(model.color_prototypes)}; "
        f"shape prototypes: {len(model.shape_prototypes)}; artifact: {args.model_artifact}"
    )
    return 0


def cmd_evaluate(args) -> int:
    report = evaluate(args.run, args.model, args.out, progress=_log)
    _log(json.dumps({"dataset": report["dataset"]["counts"], "object_level": report["object_level"]}, indent=2))
    return 0


def cmd_replay(args) -> int:
    """Visible-only replay smoke check: read back frames and transitions."""
    eps = load_split(Path(args.visible) / args.split)
    limit = args.limit if args.limit > 0 else len(eps)
    shown = 0
    for ep in eps[:limit]:
        shapes = []
        for fp in ep["frames"]:
            with Image.open(fp) as img:
                shapes.append(f"{img.size[0]}x{img.size[1]}:{img.mode}")
        shapes_str = ", ".join(sorted(set(shapes)))
        print(
            f"{ep['episode_id']}: steps={len(ep['actions'])}, frames={len(ep['frames'])}, "
            f"actions={len(ep['actions'][0])}-dim one-hot, images=[{shapes_str}]"
        )
        shown += 1
    print(f"replayed {shown} episode(s) from {args.split} (visible data only)")
    return 0


def cmd_run(args) -> int:
    run = Path(args.run)
    if run.exists() and any(run.iterdir()):
        if not args.force:
            raise SystemExit(f"run directory is not empty: {run} (use --force to clean it)")
        shutil.rmtree(run)
    cfg = GenConfig(seed=args.seed, n_train=args.train, n_val=args.val, n_test=args.test)
    _log("[run] phase 1/3: generate visible data + oracle")
    generate_dataset(run, cfg, progress=_log)
    _log("[run] phase 2/3: learn from visible/ only (no labels)")
    model = fit_concepts(run / "visible", progress=_log)
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    model.save(artifacts / "model.json")
    _log("[run] phase 3/3: oracle-side evaluation")
    report = evaluate(run, artifacts / "model.json", args.out or artifacts, progress=_log)
    _log(f"[run] report: {(args.out or artifacts)}/eval_report.md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mdl", description="MDL Phase-0/1 meaning-environment prototype")
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate visible dataset + hidden oracle")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=20261220)
    g.add_argument("--train", type=int, default=500)
    g.add_argument("--val", type=int, default=100)
    g.add_argument("--test", type=int, default=120)
    g.add_argument("--steps-min", type=int, default=12)
    g.add_argument("--steps-max", type=int, default=18)
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_generate)

    l = sub.add_parser("learn", help="fit label-free prototype concepts from visible/")
    l.add_argument("--visible", required=True)
    l.add_argument("--model-artifact", required=True)
    l.add_argument("--color-tol", type=float, default=25.0)
    l.add_argument("--shape-tol", type=float, default=2.5)
    l.set_defaults(func=cmd_learn)

    e = sub.add_parser("evaluate", help="score a learned model against oracle")
    e.add_argument("--run", required=True, help="run directory containing visible/ and oracle/")
    e.add_argument("--model", required=True)
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_evaluate)

    r = sub.add_parser("replay", help="read back the visible dataset (no oracle)")
    r.add_argument("--visible", required=True)
    r.add_argument("--split", default="train", choices=["train", "val", "test"])
    r.add_argument("--limit", type=int, default=3)
    r.set_defaults(func=cmd_replay)

    a = sub.add_parser("run", help="generate -> learn -> evaluate in one fresh run directory")
    a.add_argument("--run", required=True)
    a.add_argument("--seed", type=int, default=20261220)
    a.add_argument("--train", type=int, default=500)
    a.add_argument("--val", type=int, default=100)
    a.add_argument("--test", type=int, default=120)
    a.add_argument("--out", default=None, help="report directory (default: <run>/artifacts)")
    a.add_argument("--force", action="store_true")
    a.set_defaults(func=cmd_run)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
