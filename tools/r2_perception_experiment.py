"""R2 main experiment: train an experience-driven encoder and evaluate representations.

Run with the torch-enabled venv (CUDA if available):
    .venv\\Scripts\\python.exe tools\\r2_perception_experiment.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.r1.probes import build_probe_pools, PROBE_SEEDS, NOVEL_BG_RGB
from mdl.r1.perception import (
    EncoderConfig,
    Phase0CFeatureEncoder,
    choose_device,
    encode_frames,
    encode_raw_pixel_downsample,
    load_encoder_checkpoint,
    representation_report,
    save_encoder_checkpoint,
    torch_available,
    train_temporal_encoder,
)
from mdl.r1.experience import generate_experience_bank, summarize_bank


def _mem_info():
    try:
        from mdl.phase0d.bench import process_memory_bytes
        return process_memory_bytes()
    except Exception:
        return {"available": False}


def encode_all(model, pools, device):
    return {name: encode_frames(model, pool.frames, device=device, batch_size=64) for name, pool in pools.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--steps-per-episode", type=int, default=8)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--adapt-episodes", type=int, default=120)
    ap.add_argument("--adapt-steps", type=int, default=160)
    ap.add_argument("--adapt-lr", type=float, default=3e-4)
    ap.add_argument("--out-dir", default=str(ROOT / "runs/r1"))
    ap.add_argument("--rec-weight", type=float, default=0.5)
    ap.add_argument("--action-weight", type=float, default=0.5)
    ap.add_argument("--cov-weight", type=float, default=0.0)
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--edge-weight", type=float, default=0.0)
    ap.add_argument("--embed-dim", type=int, default=64)
    args = ap.parse_args()

    if not torch_available():
        raise SystemExit("PyTorch is required; use .venv\\Scripts\\python.exe")
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device("auto")
    t_all = time.perf_counter()
    print(f"[r2] torch={torch.__version__} device={device} cuda={torch.cuda.is_available()}", flush=True)

    # 1) Experience bank from the R3 interactive environment (no labels; no static image dataset).
    base_seeds = list(range(args.seed, args.seed + args.episodes))
    t0 = time.perf_counter()
    bank = generate_experience_bank(
        base_seeds,
        n_steps=args.steps_per_episode,
        backgrounds=("dark", "slate", "light"),
        bg_change_prob=0.6,
        start_attached_prob=0.5,
    )
    bank_sec = time.perf_counter() - t0
    bank_summary = summarize_bank(bank)
    print(f"[r2] bank episodes={len(bank)} sec={bank_sec:.2f}s actions={bank_summary.get('action_counts')} outcomes={bank_summary.get('outcome_counts')}", flush=True)

    # 2) Probe pools (independent seeds); oracle labels used only in readout evaluation.
    t0 = time.perf_counter()
    pools = build_probe_pools()
    print(f"[r2] probe pools in {time.perf_counter()-t0:.2f}s: { {k: len(v) for k, v in pools.items()} }", flush=True)

    # 3) Train encoder with temporal-consistency InfoNCE (raw pixels only).
    cfg = EncoderConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        embed_dim=args.embed_dim,
        rec_weight=args.rec_weight,
        action_weight=args.action_weight,
        cov_weight=args.cov_weight,
        focal_gamma=args.focal_gamma,
        edge_weight=args.edge_weight,
    )
    model, train_summary = train_temporal_encoder(bank, cfg, device=device, seed=args.seed, log_every=100)
    ckpt_path = out_dir / "perception_encoder.pt"
    save_encoder_checkpoint(ckpt_path, model, train_summary, extra={"scope": "base", "bank_seeds": [args.seed, args.seed + args.episodes - 1]})
    print(f"[r2] base training done in {train_summary['elapsed_sec']}s params={train_summary['params']}", flush=True)

    # 4) Representations: R1 encoder; raw-pixel downsample baseline; Phase 0C CNN global pooled features.
    results = {
        "format": "mdl-phase0d-r1-r2-v0.1",
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_total_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024, 1) if torch.cuda.is_available() else None,
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
        },
        "encoder_config": {**cfg.__dict__, "channels": list(cfg.channels)},
        "bank": {"n_episodes": len(bank), "generation_sec": round(bank_sec, 3), "summary": bank_summary},
        "train": train_summary,
        "representations": {},
    }
    results["representations"]["r1_experience_encoder"] = {}
    emb_base = encode_all(model, pools, device)
    results["representations"]["r1_experience_encoder"]["report"] = representation_report(emb_base, pools)

    raw_embs = {name: encode_raw_pixel_downsample(pool.frames, 16) for name, pool in pools.items()}
    results["representations"]["raw_pixel_16x16"] = {"report": representation_report(raw_embs, pools)}

    phase0c_ckpt = ROOT / "runs/phase0c/seed-20261220/models/action/model.pt"
    phase0c = Phase0CFeatureEncoder(phase0c_ckpt, device=device)
    p0c_embs = {name: phase0c.encode_frames(pool.frames, batch_size=32) for name, pool in pools.items()}
    results["representations"]["phase0c_globalpool_hz"] = {"report": representation_report(p0c_embs, pools)}
    for name, res in results["representations"].items():
        rep = res["report"]
        print(f"[r2] {name}: base C/S/B={rep['suites']['base']['color_acc']}/{rep['suites']['base']['shape_acc']}/{rep['suites']['base']['both_acc']} effective_rank={rep['embedding_stats']['effective_rank_probe_fit']}", flush=True)
        for suite in ("position", "size", "rotation", "background", "noise", "occlusion"):
            s = rep["suites"][suite]
            print(f"[r2]   {suite}: C/S/B={s['color_acc']}/{s['shape_acc']}/{s['both_acc']}", flush=True)
        print(f"[r2]   OOD: {rep.get('ood_vs_known_base')}", flush=True)
    # save base probe embeddings for downstream R4 reuse (small npz)
    np.savez_compressed(out_dir / "r2_probe_embeddings.npz", **{f"base_{k}": v for k, v in emb_base.items()})

    # 5) Online/continual update on shifted experiences: novel backgrounds (teal/sand/plum).
    shift_bg = (("teal", NOVEL_BG_RGB["teal"]), ("sand", NOVEL_BG_RGB["sand"]), ("plum", NOVEL_BG_RGB["plum"]))
    shift_seeds = list(range(args.seed + 5000, args.seed + 5000 + args.adapt_episodes))
    t0 = time.perf_counter()
    shift_bank = generate_experience_bank(
        shift_seeds,
        n_steps=args.steps_per_episode,
        backgrounds=shift_bg,
        bg_change_prob=0.8,
        start_attached_prob=0.5,
    )
    shift_gen_sec = time.perf_counter() - t0
    shift_summary = summarize_bank(shift_bank)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    adapted, adapt_summary = train_temporal_encoder(
        shift_bank,
        cfg,
        device=device,
        steps=args.adapt_steps,
        lr=args.adapt_lr,
        init_state=init_state,
        seed=args.seed + 777,
        log_every=40,
    )
    save_encoder_checkpoint(out_dir / "perception_encoder_adapted.pt", adapted, adapt_summary, extra={"scope": "adapted_novel_background", "shift_seeds": [shift_seeds[0], shift_seeds[-1]], "init_from": ckpt_path.name})
    emb_after = encode_all(adapted, pools, device)
    results["adaptation"] = {
        "shift": {
            "backgrounds": [list(x[1]) for x in shift_bg],
            "n_episodes": len(shift_bank),
            "generation_sec": round(shift_gen_sec, 3),
            "summary": shift_summary,
            "train": adapt_summary,
        },
        "before": {"report": representation_report(emb_base, pools)},
        "after": {"report": representation_report(emb_after, pools)},
    }
    print("[r2] adaptation before/after background suite:", flush=True)
    for phase in ("before", "after"):
        rep = results["adaptation"][phase]["report"]
        s = rep["suites"]["background"]
        b = rep["suites"]["base"]
        print(f"[r2]   {phase}: background C/S/B={s['color_acc']}/{s['shape_acc']}/{s['both_acc']} | base both={b['both_acc']} | rank={rep['embedding_stats']['effective_rank_probe_fit']}", flush=True)
    np.savez_compressed(out_dir / "r2_probe_embeddings_adapted.npz", **{f"adapted_{k}": v for k, v in emb_after.items()})

    results["memory"] = _mem_info()
    results["elapsed_total_sec"] = round(time.perf_counter() - t_all, 2)
    out_path = out_dir / "r2_perception_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[r2] wrote", out_path, "elapsed", results["elapsed_total_sec"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
