"""Phase 0C CLI: data -> train action/no_action -> evaluate -> report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from ..generate import GenConfig
from .data import (
    G2_SUITES,
    InterventionConfig,
    generate_base_v2,
    generate_g2_suite,
    generate_interventions,
)
from .data_arrays import load_split_arrays
from .train import TrainConfig, train_model


def _log(msg: str) -> None:
    print(msg, flush=True)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def generate_all_data(root: Path, args) -> dict:
    data = root / "data"
    if data.exists() and any(data.iterdir()):
        if not args.force:
            raise SystemExit(f"data directory not empty: {data} (use --force to rebuild)")
        shutil.rmtree(data)
    data.mkdir(parents=True, exist_ok=True)
    _log("[phase0c:data] base v2 (same seed-20261220 scenes + holding sensor)")
    base_cfg = GenConfig(seed=args.seed, n_train=args.train, n_val=args.val, n_test=args.test)
    base = generate_base_v2(data / "base", base_cfg, progress=_log)
    _log("[phase0c:data] minimal-pair interventions")
    icfg = InterventionConfig(
        seed=args.seed + 1,
        n_train=args.interv_train,
        n_val=args.interv_val,
        n_test=args.interv_test,
        steps=args.interv_steps,
    )
    inter = generate_interventions(data / "interventions", icfg, progress=_log)
    g2 = {}
    for suite in G2_SUITES:
        _log(f"[phase0c:data] G2 suite {suite}")
        g2[suite] = generate_g2_suite(
            data / suite, suite, GenConfig(seed=args.seed), n_scenes=args.g2_scenes, progress=_log
        )
    manifest = {
        "format": "mdl-phase0c-v0.1",
        "seed": args.seed,
        "data_root": str(data),
        "base": base,
        "interventions": inter,
        "g2": g2,
    }
    _write_json(data / "manifest.json", manifest)
    return manifest


def _load_train_val(root: Path):
    tr = Path(root) / "data"
    base_train = load_split_arrays(tr / "base/visible/train", "base_train")
    inter_train = load_split_arrays(tr / "interventions/visible/train", "interventions_train")
    base_val = load_split_arrays(tr / "base/visible/val", "base_val")
    inter_val = load_split_arrays(tr / "interventions/visible/val", "interventions_val")
    return [base_train, inter_train], [base_val, inter_val]


def train_one(root: Path, name: str, args, train_splits=None, val_splits=None) -> dict:
    if train_splits is None:
        train_splits, val_splits = _load_train_val(root)
    cfg = TrainConfig(
        seed=args.train_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        use_action=(name == "action"),
        device=args.device,
        limit_train=args.limit_train,
    )
    _log(f"[phase0c:train] model={name}, use_action={cfg.use_action}")
    return train_model(train_splits, val_splits, Path(root) / "models" / name, cfg, progress=_log)


def evaluate_all(root: Path, args) -> dict:
    import torch

    from .evaluate import ROLLOUT_HORIZON, evaluate_model, load_eval_data, render_report_markdown
    from .model import load_checkpoint
    from .train import resolve_device

    root = Path(root)
    device = resolve_device(args.device)
    _log(f"[phase0c:eval] loading data (device={device})")
    data = load_eval_data(root, include_train=True)
    evals = {}
    for name in ("action", "no_action"):
        model_path = root / "models" / name / "model.pt"
        if not model_path.is_file():
            raise SystemExit(f"missing model: {model_path}")
        model, meta = load_checkpoint(model_path, map_location=str(device))
        model.to(device)
        _log(f"[phase0c:eval] evaluating model={name}")
        evals[name] = evaluate_model(
            model, data, device, progress=_log, with_probes=not args.no_probes
        )
        _write_json(root / "models" / name / "eval_metrics.json", evals[name])

    def merge_by_dataset(section: str):
        a = evals["action"][section]
        b = evals["no_action"][section]
        out = {}
        for k in a:
            out[k] = {"action": a[k], "no_action": b.get(k)}
        return out

    prediction = merge_by_dataset("prediction")
    # rollout["g2"] is nested {suite: {horizon: ...}}; merge by suite
    rollout_out = {
        "base_test": {"action": evals["action"]["rollout"]["base_test"], "no_action": evals["no_action"]["rollout"]["base_test"]},
        "interventions_test": {"action": evals["action"]["rollout"]["interventions_test"], "no_action": evals["no_action"]["rollout"]["interventions_test"]},
        "g2": {
            suite: {"action": evals["action"]["rollout"]["g2"][suite], "no_action": evals["no_action"]["rollout"]["g2"][suite]}
            for suite in G2_SUITES
        },
    }
    summaries = {}
    for name in ("action", "no_action"):
        s = json.loads((root / "models" / name / "train_summary.json").read_text(encoding="utf-8"))
        summaries[name] = {
            "best_epoch": s["best_epoch"],
            "best_val": s["best_val"],
            "params": s["params"],
            "elapsed_sec": s["elapsed_sec"],
            "train_config": s["train_config"],
            "model_config": s["model_config"],
        }
    cfg = summaries["action"]["train_config"]
    data_manifest = (
        json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
        if (root / "data" / "manifest.json").is_file()
        else {}
    )
    hand_probes = None
    if not args.no_probes:
        from .hand_baseline import hand_probe_suite

        _log("[phase0c:eval] E3 hand-feature probes (separate control)")
        hand_probes = hand_probe_suite(root, progress=_log)
    probes_section = {
        "action": evals["action"]["probes"],
        "no_action": evals["no_action"]["probes"],
    }
    if hand_probes is not None:
        probes_section["hand"] = hand_probes
    report = {
        "format": "mdl-phase0c-v0.1",
        "setup": {
            "seed": getattr(args, "seed", None) or data_manifest.get("seed"),
            "device": str(device),
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "params": summaries["action"]["params"],
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "lr": cfg["lr"],
            "patience": cfg["patience"],
            "train_seed": cfg.get("train_seed", cfg.get("seed")),
        },
        "models": summaries,
        "prediction": prediction,
        "rollout": rollout_out,
        "counterfactual": {
            "action": evals["action"]["counterfactual"],
            "no_action": evals["no_action"]["counterfactual"],
        },
        "probes": probes_section,
        "dataset": data_manifest,
        "elapsed_sec": {
            "action": evals["action"]["elapsed_sec"],
            "no_action": evals["no_action"]["elapsed_sec"],
        },
        "caveats": [
            "This is the first Phase 0C neural baseline, not evidence of general concept formation or meaning.",
            "Training uses only visible frames, action, effector and a 0/1 holding proprioception sensor. No oracle labels or hand-crafted colour/shape features enter training.",
            "The baseline encoder is a small convolutional network trained only on next-frame prediction + current-frame reconstruction; no contrastive, variance/covariance or action-free regulariser was used.",
            "G2 suites are evaluation-only transfer tests, never used for training or model selection. G3 interventions are minimal pairs from identical initial states.",
            "Linear probes are fit after training on frozen features using oracle labels; they are evaluation instruments, not part of the learned representation.",
            "Oracle isolation remains logical (separate trees/process input), not OS-level permission isolation.",
        ],
    }
    outdir = root / "reports"
    outdir.mkdir(parents=True, exist_ok=True)
    _write_json(outdir / "phase0c_report.json", report)
    (outdir / "phase0c_report.md").write_text(render_report_markdown(report), encoding="utf-8", newline="\n")
    _log(f"[phase0c:eval] report: {outdir / 'phase0c_report.md'}")
    return report


def _add_data_args(p: argparse.ArgumentParser, defaults: bool = True) -> None:
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--train", type=int, default=500)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--test", type=int, default=120)
    p.add_argument("--interv-train", type=int, default=300)
    p.add_argument("--interv-val", type=int, default=60)
    p.add_argument("--interv-test", type=int, default=100)
    p.add_argument("--interv-steps", type=int, default=5)
    p.add_argument("--g2-scenes", type=int, default=24)


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit-train", type=int, default=0, help="debug only: use at most N train transitions per split per epoch")


def cmd_data(args) -> int:
    root = Path(args.run)
    generate_all_data(root, args)
    return 0


def cmd_train(args) -> int:
    root = Path(args.run)
    train_one(root, args.name, args)
    return 0


def cmd_eval(args) -> int:
    evaluate_all(Path(args.run), args)
    return 0


def cmd_run(args) -> int:
    root = Path(args.run)
    if root.exists() and any(root.iterdir()):
        if not args.force:
            raise SystemExit(f"run directory not empty: {root} (use --force to rebuild)")
        # Only remove directories this command owns to avoid deleting unrelated user files.
        for sub in ("data", "models", "reports"):
            p = root / sub
            if p.exists():
                shutil.rmtree(p)
    t0 = time.time()
    generate_all_data(root, args)
    train_splits, val_splits = _load_train_val(root)
    for name in ("action", "no_action"):
        train_one(root, name, args, train_splits, val_splits)
    evaluate_all(root, args)
    _log(f"[phase0c:run] finished in {round(time.time() - t0, 1)} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mdl.phase0c", description="Phase 0C pixel representation learning")
    sub = ap.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="generate base v2 + interventions + G2 suites")
    d.add_argument("--run", required=True)
    d.add_argument("--force", action="store_true")
    _add_data_args(d)
    d.set_defaults(func=cmd_data)

    t = sub.add_parser("train", help="train one pixel model (action or no_action)")
    t.add_argument("--run", required=True)
    t.add_argument("--name", choices=["action", "no_action"], required=True)
    _add_train_args(t)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate both trained models and write report")
    e.add_argument("--run", required=True)
    e.add_argument("--device", default="auto")
    e.add_argument("--no-probes", action="store_true")
    e.set_defaults(func=cmd_eval)

    r = sub.add_parser("run", help="data -> train both -> evaluate")
    r.add_argument("--run", required=True)
    r.add_argument("--force", action="store_true")
    _add_data_args(r)
    _add_train_args(r)
    r.set_defaults(func=cmd_run)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
