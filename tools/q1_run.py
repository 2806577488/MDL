"""Q1-R2.1 runner: validation -> candidate freeze -> formal C/D -> baselines.

Must be run with the torch-enabled .venv.  Real interactions are fixed by
mdl.q1.experience; this script never generates extra train episodes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mdl.r1.perception import EncoderConfig, ExperienceEncoder, choose_device, encode_frames, load_encoder_checkpoint
from mdl.r1.probes import ProbePool
from mdl.q1.eval import (
    ROLL_BY_SHAPE, ROLL_CLASSES, encode_for_method, evaluate_representation, hand_features_frames,
    load_q1_encoder, raw_downsample_frames, shuffle_ablation_score, _linear_cka,
)
from mdl.q1.experience import Q1_TRAIN_SEEDS, Q1_VAL_SEEDS, Q1_TEST_SEEDS, generate_q1_bank, flatten_bank, summarize_q1_bank, budget_summary
from mdl.q1.probes import build_q1_probe_pools, Q1_TEST_SUITES
from mdl.q1.train import Q1TrainConfig, train_offline, train_online
from mdl.evaluation.metrics import best_label_mapping

CANDIDATES = ("S1_TCR", "S2_JEPA", "S3_SIL")
VAL_SEEDS = (1001, 1002)
FORMAL_SEEDS = (1101, 1102, 1103, 1104, 1105)


def _pools_with_episode(base_pools: dict, episode_pool: ProbePool) -> dict:
    p = dict(base_pools)
    p[episode_pool.name] = episode_pool
    return p


def _episode_pool(bank: list[dict], name: str) -> ProbePool:
    frames, meta = flatten_bank(bank)
    return ProbePool(name=name, frames=frames, meta=meta)


def _eval_encoder(model, pools: dict, device: str, include_clustering: bool = True) -> dict:
    model.eval()
    embs = {k: encode_frames(model, p.frames, device=device, batch_size=128) for k, p in pools.items()}
    return evaluate_representation(embs, pools, include_clustering=include_clustering)


def _history_summary(hist: list[dict]) -> dict:
    if not hist:
        return {}
    keys = [k for k in hist[0] if isinstance(hist[0][k], (int, float))]
    out = {"n_steps": len(hist), "first": hist[0], "last": hist[-1]}
    for k in keys:
        vals = [float(h.get(k, float("nan"))) for h in hist[-20:]]
        out[f"last20_{k}"] = round(float(np.nanmean(vals)), 5) if np.isfinite(vals).any() else None
    out["curve_downsampled"] = [hist[i] for i in range(0, len(hist), max(1, len(hist) // 30))]
    return out


def _gpu_peak_reset(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak(device: str) -> dict:
    if not device.startswith("cuda"):
        return {"peak_vram_allocated_bytes": None, "peak_vram_reserved_bytes": None}
    return {"peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()), "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved())}


def _candidate_score(rep: dict) -> dict:
    s = rep["suites"]
    return {
        "shape_base": s["base"]["shape_ba"], "shape_background": s["background"]["shape_ba"], "shape_size": s["size"]["shape_ba"],
        "min_shape_base_bg_size": min(s["base"]["shape_ba"], s["background"]["shape_ba"], s["size"]["shape_ba"]),
        "shape_position": s["position"]["shape_ba"],
        "roll_unseen_env_mean": round(float(np.mean([s[x]["roll_ba"] for x in ("background_unseen", "size", "position")])), 4),
        "effective_rank": rep["embedding_stats"]["effective_rank_probe_fit"],
    }


def run_validation(args) -> int:
    out_root = ROOT / "runs/q1/validation"
    out_root.mkdir(parents=True, exist_ok=True)
    train_bank = generate_q1_bank("train")
    val_bank = generate_q1_bank("val")
    val_pools = build_q1_probe_pools(n_per_combo=10, seed_offset=1000)
    val_pools = _pools_with_episode(val_pools, _episode_pool(val_bank, "episode_val"))
    device = choose_device(args.device)
    print(f"[q1-val] device={device} candidates={args.candidates} seeds={args.val_seeds} steps={args.steps}", flush=True)
    results = {"format": "mdl-q1-r2.1-validation-v0.1", "date": "2026-12-20", "train_budget": budget_summary(train_bank), "val_budget": budget_summary(val_bank), "probe_seed_offset": 1000, "steps": args.steps, "candidates": {}}
    for cand in args.candidates:
        cres = {}
        for seed in args.val_seeds:
            cfg = Q1TrainConfig(candidate=cand, seed=int(seed), steps=int(args.steps), device=device)
            _gpu_peak_reset(device)
            t0 = time.perf_counter(); c0 = time.process_time()
            trainer, hist, summary = train_offline(cfg, train_bank, steps=int(args.steps))
            torch.cuda.synchronize() if device.startswith("cuda") else None
            summary.update(_gpu_peak(device)); summary["cpu_time_sec"] = round(time.process_time() - c0, 3); summary["wall_sec"] = round(time.perf_counter() - t0, 3)
            rep = _eval_encoder(trainer.model, val_pools, device, include_clustering=True)
            score = _candidate_score(rep)
            ckpt = out_root / cand / f"seed-{seed}.pt"
            trainer.save(ckpt, extra={"split": "validation", "seed": int(seed), "candidate": cand, "step": int(args.steps)})
            cres[str(seed)] = {"train": summary, "history": _history_summary(hist), "metrics": rep, "score": score}
            print(f"[q1-val] {cand} seed={seed} score={score} elapsed={summary['elapsed_sec']}s peak_vram={summary.get('peak_vram_allocated_bytes')}", flush=True)
            del trainer
            if device.startswith("cuda"): torch.cuda.empty_cache()
        # aggregate two validation seeds
        keys = ["min_shape_base_bg_size", "shape_base", "shape_background", "shape_size", "shape_position", "roll_unseen_env_mean", "effective_rank"]
        agg = {k: round(float(np.mean([cres[str(s)]["score"][k] for s in args.val_seeds])), 4) for k in keys}
        results["candidates"][cand] = {"seeds": cres, "validation_agg": agg}
        print(f"[q1-val] {cand} AGG {agg}", flush=True)
    # selection rule from protocol
    ranking = sorted(args.candidates, key=lambda c: (
        results["candidates"][c]["validation_agg"]["min_shape_base_bg_size"],
        results["candidates"][c]["validation_agg"]["roll_unseen_env_mean"],
        results["candidates"][c]["validation_agg"]["effective_rank"],
    ), reverse=True)
    selected = ranking[0]
    results["ranking"] = ranking
    results["selected_candidate"] = selected
    (ROOT / "runs/q1/q1_validation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (ROOT / "runs/q1/q1_selected_candidate.json").write_text(json.dumps({"selected_candidate": selected, "ranking": ranking, "selection_rule": "max validation min(shape_ba base,background,size); tie roll_unseen_env_mean; tie effective_rank"}, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[q1-val] selected", selected, "ranking", ranking, flush=True)
    return 0


def run_formal(args) -> int:
    candidate = args.candidate
    if candidate is None:
        candidate = json.loads((ROOT / "runs/q1/q1_selected_candidate.json").read_text(encoding="utf-8"))["selected_candidate"]
    assert candidate in CANDIDATES
    device = choose_device(args.device)
    train_bank = generate_q1_bank("train")
    val_bank = generate_q1_bank("val")
    test_bank = generate_q1_bank("test")
    test_pools = _pools_with_episode(build_q1_probe_pools(n_per_combo=10, seed_offset=0), _episode_pool(test_bank, "episode_test"))
    val_pools_full = _pools_with_episode(build_q1_probe_pools(n_per_combo=10, seed_offset=1000), _episode_pool(val_bank, "episode_val"))
    ckpt_pools = {k: val_pools_full[k] for k in ("probe_fit", "base", "background", "size", "position", "episode_val")}
    # fixed 200 validation frames for CKA: first two observations of every val episode
    vf, vm = flatten_bank(val_bank)
    keep = [i for i, m in enumerate(vm) if m["step"] in (0, 1)]
    cka_frames = np.stack([vf[i] for i in keep], axis=0)
    out_root = ROOT / "runs/q1/formal"
    out_root.mkdir(parents=True, exist_ok=True)
    meta = {"format": "mdl-q1-r2.1-formal-v0.1", "candidate": candidate, "device": device, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__, "steps": args.steps, "train_budget": budget_summary(train_bank), "val_budget": budget_summary(val_bank), "test_budget": budget_summary(test_bank), "train_summary": summarize_q1_bank(train_bank), "seeds": {}}
    for seed in args.formal_seeds:
        seed = int(seed)
        sdir = out_root / candidate / f"seed-{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        cfg = Q1TrainConfig(candidate=candidate, seed=seed, steps=int(args.steps), device=device)
        cfg_json = {**cfg.__dict__}
        (sdir / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")
        print(f"[q1-formal] seed {seed} candidate {candidate} C offline...", flush=True)
        _gpu_peak_reset(device)
        t0 = time.perf_counter(); c0 = time.process_time()
        trainer_c, hist_c, sum_c = train_offline(cfg, train_bank, steps=int(args.steps))
        torch.cuda.synchronize() if device.startswith("cuda") else None
        sum_c.update(_gpu_peak(device)); sum_c["cpu_time_sec"] = round(time.process_time() - c0, 3); sum_c["wall_sec"] = round(time.perf_counter() - t0, 3)
        trainer_c.save(sdir / "C_offline.pt", extra={"seed": seed, "candidate": candidate, "mode": "offline"})
        rep_c = _eval_encoder(trainer_c.model, test_pools, device, include_clustering=True)
        shuf_c = shuffle_ablation_score({k: encode_frames(trainer_c.model, p.frames, device=device) for k, p in test_pools.items()}, test_pools)
        (sdir / "metrics_C.json").write_text(json.dumps({"train": sum_c, "history": _history_summary(hist_c), "metrics": rep_c, "roll_feature_shuffle": shuf_c}, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[q1-formal] seed {seed} C base shape={rep_c['suites']['base']['shape_ba']} bg={rep_c['suites']['background']['shape_ba']} elapsed={sum_c['elapsed_sec']}", flush=True)
        del trainer_c
        if device.startswith("cuda"): torch.cuda.empty_cache()
        print(f"[q1-formal] seed {seed} D online...", flush=True)
        _gpu_peak_reset(device)
        t0 = time.perf_counter(); c0 = time.process_time()
        trainer_d, hist_d, sum_d, snapshots = train_online(cfg, train_bank, steps_per_episode=3, checkpoint_every=60)
        torch.cuda.synchronize() if device.startswith("cuda") else None
        sum_d.update(_gpu_peak(device)); sum_d["cpu_time_sec"] = round(time.process_time() - c0, 3); sum_d["wall_sec"] = round(time.perf_counter() - t0, 3)
        trainer_d.save(sdir / "D_online.pt", extra={"seed": seed, "candidate": candidate, "mode": "online"})
        rep_d = _eval_encoder(trainer_d.model, test_pools, device, include_clustering=True)
        shuf_d = shuffle_ablation_score({k: encode_frames(trainer_d.model, p.frames, device=device) for k, p in test_pools.items()}, test_pools)
        (sdir / "metrics_D.json").write_text(json.dumps({"train": sum_d, "history": _history_summary(hist_d), "metrics": rep_d, "roll_feature_shuffle": shuf_d}, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[q1-formal] seed {seed} D base shape={rep_d['suites']['base']['shape_ba']} bg={rep_d['suites']['background']['shape_ba']} elapsed={sum_d['elapsed_sec']}", flush=True)
        # online checkpoints (validation pools subset) + CKA on fixed 200 validation frames
        curve = {}; prev_emb = None; prev_step = 0; ckas = {}; first_emb = None
        for step, state in snapshots.items():
            m = ExperienceEncoder(trainer_d.model.cfg).to(device)
            m.load_state_dict(state); m.eval()
            # subset metrics
            embs_sub = {k: encode_frames(m, p.frames, device=device) for k, p in ckpt_pools.items()}
            rep_ck = evaluate_representation(embs_sub, ckpt_pools, include_clustering=False)
            e_cka = encode_frames(m, cka_frames, device=device)
            if first_emb is None:
                first_emb = e_cka
            if prev_emb is not None:
                ckas[f"{prev_step}->{step}"] = round(_linear_cka(prev_emb, e_cka), 4)
            prev_emb = e_cka; prev_step = step
            curve[str(step)] = {
                "shape_base": rep_ck["suites"]["base"]["shape_ba"], "shape_background": rep_ck["suites"]["background"]["shape_ba"],
                "shape_size": rep_ck["suites"]["size"]["shape_ba"], "shape_position": rep_ck["suites"]["position"]["shape_ba"],
                "color_base": rep_ck["suites"]["base"]["color_ba"], "episode_val_shape": rep_ck["suites"]["episode_val"]["shape_ba"],
                "roll_unseen_env_mean": round(float(np.mean([rep_ck["suites"][x]["roll_ba"] for x in ("background_unseen", "size", "position")])) if "background_unseen" in rep_ck["suites"] else np.mean([rep_ck["suites"][x]["roll_ba"] for x in ("size", "position")]), 4),
            }
            del m
            if device.startswith("cuda"): torch.cuda.empty_cache()
        curve["cka_consecutive"] = ckas
        curve["cka_first_last"] = round(_linear_cka(first_emb, prev_emb), 4) if first_emb is not None and prev_emb is not None else None
        (sdir / "D_online_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[q1-formal] seed {seed} D curve {[(k, v['shape_base'], v['shape_background']) for k, v in curve.items() if isinstance(v, dict) and k not in ('cka_consecutive',)]}", flush=True)
        del trainer_d
        if device.startswith("cuda"): torch.cuda.empty_cache()
    if args.selected_test:
        # aggregated summaries for each seed (no extra tuning)
        for seed in args.formal_seeds:
            sdir = out_root / candidate / f"seed-{int(seed)}"
            mc = json.loads((sdir / "metrics_C.json").read_text(encoding="utf-8")); md = json.loads((sdir / "metrics_D.json").read_text(encoding="utf-8"))
            meta["seeds"][str(int(seed))] = {"C_base_shape": mc["metrics"]["suites"]["base"]["shape_ba"], "D_base_shape": md["metrics"]["suites"]["base"]["shape_ba"], "D_background_shape": md["metrics"]["suites"]["background"]["shape_ba"], "D_roll_unseen": md["metrics"]["suites"]["background_unseen"]["roll_ba"], "D_roll_shuffle": md["roll_feature_shuffle"]["mean"]}
    (ROOT / "runs/q1/formal_run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return 0


def first_emb_for_cka(model, state, frames, device):
    model.load_state_dict(state); model.eval()
    return encode_frames(model, frames, device=device)


def _opal_metrics(train_bank, test_pools, device="cpu"):
    from mdl.phase0d.opal import OnlinePrototypeLearner, OpalConfig
    from mdl.phase0d.features import single_object_features
    from mdl.evaluation.metrics import best_label_mapping
    opal = OnlinePrototypeLearner(OpalConfig())
    n = 0
    for ep in train_bank:
        for f in ep["frames"]:
            x = single_object_features(f)
            if x is not None:
                opal.learn(x, f); n += 1
    out = {"trained_frames": n, "prototypes": {"color": int(len(opal.color_protos)), "shape": int(len(opal.shape_protos))}, "composition_cells": len(opal.composition), "suites": {}}
    def assign_pool(pool):
        cs, ss = [], []
        for f in pool.frames:
            x = single_object_features(f)
            if x is None:
                cs.append(-1); ss.append(-1)
            else:
                a = opal.assign(x); cs.append(a["color_idx"] if a["color_idx"] is not None else -1); ss.append(a["shape_idx"] if a["shape_idx"] is not None else -1)
        return np.asarray(cs), np.asarray(ss)
    fc, fs = assign_pool(test_pools["probe_fit"])
    mc = best_label_mapping(fc.tolist(), [m["color"] for m in test_pools["probe_fit"].meta])
    ms = best_label_mapping(fs.tolist(), [m["shape"] for m in test_pools["probe_fit"].meta])
    def bacc(y, p):
        y = np.asarray(y); p = np.asarray(p); return float(np.mean([(p[y == c] == c).mean() for c in sorted(set(y)) if (y == c).any()]))
    for suite in ("base", "background", "size", "position", "background_unseen"):
        pc, ps = assign_pool(test_pools[suite]); meta = test_pools[suite].meta
        yc = [m["color"] for m in meta]; ys = [m["shape"] for m in meta]
        rec = {"color_ba": round(bacc(yc, [mc.get(int(x)) for x in pc]), 4), "shape_ba": round(bacc(ys, [ms.get(int(x)) for x in ps]), 4)}
        out["suites"][suite] = rec
    return out


def run_baselines(args) -> int:
    device = choose_device(args.device)
    test_bank = generate_q1_bank("test")
    test_pools = _pools_with_episode(build_q1_probe_pools(n_per_combo=10, seed_offset=0), _episode_pool(test_bank, "episode_test"))
    train_bank = generate_q1_bank("train")
    res = {"format": "mdl-q1-r2.1-baselines-v0.1"}
    # A handcrafted features
    embA = {}; missing = 0
    for name, pool in test_pools.items():
        x, miss = hand_features_frames(pool.frames); embA[name] = x; missing += miss
    repA = evaluate_representation(embA, test_pools, include_clustering=True)
    opal = _opal_metrics(train_bank, test_pools, device="cpu")
    res["A_handcrafted_OPAL"] = {"representation": repA, "hand_feature_missing": missing, "opal": opal, "note": "handcrafted human features; reference only, not autonomous perception"}
    # B raw pixels
    embB = {name: raw_downsample_frames(pool.frames) for name, pool in test_pools.items()}
    res["B_raw_pixel_16x16"] = {"representation": evaluate_representation(embB, test_pools, include_clustering=True)}
    res["B_raw_pixel_16x16"]["roll_feature_shuffle"] = shuffle_ablation_score(embB, test_pools)
    # R1 old learned encoder reference (not retrained)
    r1_path = ROOT / "runs/r1/perception_encoder.pt"
    if r1_path.exists():
        m, _ = load_encoder_checkpoint(r1_path, device=device)
        embR = encode_for_method(m, test_pools, device=device)
        repR = evaluate_representation(embR, test_pools, include_clustering=True)
        res["R1_old_encoder_reference"] = {"representation": repR, "roll_feature_shuffle": shuffle_ablation_score(embR, test_pools), "note": "previous R1 colour-centric encoder; reference only"}
    out = ROOT / "runs/q1/baselines.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[q1-baselines] wrote", out)
    for k, v in res.items():
        if isinstance(v, dict) and "representation" in v:
            r = v["representation"]
            print(k, "base shape", r["suites"]["base"]["shape_ba"], "bg shape", r["suites"]["background"]["shape_ba"], "roll_bg_unseen", r["suites"]["background_unseen"]["roll_ba"], "eff_rank", r["embedding_stats"]["effective_rank_probe_fit"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validation", "formal", "baselines"])
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--val-seeds", nargs="+", type=int, default=list(VAL_SEEDS))
    ap.add_argument("--formal-seeds", nargs="+", type=int, default=list(FORMAL_SEEDS))
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--selected-test", action="store_true")
    args = ap.parse_args()
    if args.mode == "validation":
        return run_validation(args)
    if args.mode == "formal":
        return run_formal(args)
    return run_baselines(args)


if __name__ == "__main__":
    raise SystemExit(main())
