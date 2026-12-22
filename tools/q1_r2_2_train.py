"""Train/evaluate Q1-R2.2 conditions A/B/C (shared Q1 S3_SIL objective).

Development: validation probes (+1000) + validation episodes, seeds 1001..1005.
Formal:     Test probes (offset 0) + Test episodes, seeds 1101..1105.
Only C_ctf1 may be run at formal stage; B is an oracle diagnostic and is never
eligible for zero-supervision ranking.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1.eval import _linear_cka, evaluate_representation
from mdl.q1.experience import generate_q1_bank
from mdl.q1.probes import build_q1_probe_pools
from mdl.q1.train import Q1TrainConfig, train_online
from mdl.q1_r2_2.conditions import condition_bank, input_sha256
from mdl.q1_r2_2.evaluate import (
    build_condition_pools,
    encode_pools,
    evaluate_ctf_regions,
    evaluate_pools,
    mean_seed_metrics,
    save_json,
)
from mdl.q1_r2_2.gate_logic import gate_b_result, gate_c_result
from mdl.q1_r2_2.gating import c_development_allowed, formal_test_allowed
from mdl.q1_r2_2.protocol import DEV_PROBE_OFFSET, DEV_SEEDS, FORMAL_SEEDS, PROTOCOL_VERSION, STEPS, TEST_PROBE_OFFSET
from mdl.r1.perception import ExperienceEncoder, choose_device
from mdl.r1.probes import ProbePool


def _history_summary(hist: list[dict]) -> dict:
    if not hist:
        return {}
    keys = [k for k in hist[0] if isinstance(hist[0][k], (int, float))]
    out = {"n_steps": len(hist), "first": hist[0], "last": hist[-1]}
    for k in keys:
        vals = [float(h.get(k, float("nan"))) for h in hist[-20:]]
        out[f"last20_{k}"] = round(float(np.nanmean(vals)), 5) if len(vals) else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--conditions", nargs="+", default=["A_full_scene", "B_oracle_crop"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument(
        "--exploratory", action="store_true",
        help="Dev only: explicitly label a C_ctf1 run as post-gate exploratory when the frozen B gate failed. Never authorizes formal Test.",
    )
    args = ap.parse_args()
    if args.stage == "dev":
        seeds = tuple(args.seeds or DEV_SEEDS)
        offset = DEV_PROBE_OFFSET
        heldout_split, heldout_name = "val", "val"
        default_out = ROOT / "runs/q1_r2_2/dev"
    else:
        seeds = tuple(args.seeds or FORMAL_SEEDS)
        offset = TEST_PROBE_OFFSET
        heldout_split, heldout_name = "test", "test"
        default_out = ROOT / "runs/q1_r2_2/formal"
        if any(c != "C_ctf1" for c in args.conditions):
            raise SystemExit("formal stage only allows C_ctf1; B/A are development references")
    if int(args.steps) != STEPS:
        raise SystemExit(f"R2.2 protocol fixes steps={STEPS}; --steps cannot change the budget")
    if args.stage == "dev" and seeds != DEV_SEEDS:
        raise SystemExit(f"dev stage requires exactly DEV_SEEDS={list(DEV_SEEDS)}")
    if args.stage == "test" and seeds != FORMAL_SEEDS:
        raise SystemExit(f"formal Test requires exactly FORMAL_SEEDS={list(FORMAL_SEEDS)}")
    if args.stage == "test":
        allowed, reasons = formal_test_allowed(ROOT)
        if not allowed:
            raise SystemExit("formal Test is forbidden by the frozen stage gates: " + "; ".join(reasons))
    if args.stage == "dev" and "C_ctf1" in args.conditions:
        allowed, reasons = c_development_allowed(ROOT)
        if not allowed and not args.exploratory:
            raise SystemExit("C development is not authorized by the frozen B gate: " + "; ".join(reasons) + ". Use --exploratory only to reproduce post-gate exploratory diagnostics; this never authorizes formal Test.")
    out_dir = Path(args.out) if args.out else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    t0 = time.perf_counter()
    train_bank_raw = generate_q1_bank("train")
    if len(train_bank_raw) != 300:
        raise SystemExit(f"unexpected training bank size {len(train_bank_raw)} != 300")
    eval_bank = generate_q1_bank(heldout_split)
    orig_pools = build_q1_probe_pools(n_per_combo=10, seed_offset=offset)
    result = {
        "format": "mdl-q1-r2.2-condition-run-v1",
        "stage": args.stage,
        "protocol": PROTOCOL_VERSION,
        "device": device,
        "seeds": list(seeds),
        "probe_offset": offset,
        "eval_split": heldout_split,
        "steps": args.steps,
        "exploratory_postgate": bool(args.exploratory),
        "conditions": {},
    }
    import torch
    result["torch"] = torch.__version__
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    for condition in args.conditions:
        print(f"[{args.stage}] condition={condition}: preparing learner inputs...", flush=True)
        tc = time.perf_counter()
        train_bank = condition_bank(train_bank_raw, condition)
        cond_pools = build_condition_pools(condition, offset, eval_bank)
        c_out = out_dir / condition
        c_out.mkdir(parents=True, exist_ok=True)
        cond_res = {
            "condition": condition,
            "oracle_assisted": condition == "B_oracle_crop",
            "zero_oracle_candidate": condition == "C_ctf1",
            "input_prepare_sec": round(time.perf_counter() - tc, 3),
            "train_input_sha256": input_sha256(train_bank),
            "seeds": {},
        }
        if condition == "C_ctf1":
            print(f"[{args.stage}] scoring CTF-1 region discovery (oracle only for scoring)...", flush=True)
            regions = evaluate_ctf_regions(orig_pools, eval_bank)
            cond_res["region_discovery"] = regions
            save_json(out_dir / "C_ctf1_regions.json", regions)
            print("[regions] probe_primary=", regions["probe_primary"], "tracking=", {
                k: regions["episode_tracking"][k] for k in ("iou_mean", "recall_mean", "center_corr_flattened", "center_mae_px_mean", "consecutive_pred_iou_mean")
            }, flush=True)
        for seed in seeds:
            cfg = Q1TrainConfig(candidate="S3_SIL", seed=int(seed), steps=int(args.steps), device=device)
            cfg_path = c_out / f"seed-{seed}_config.json"
            cfg_path.write_text(json.dumps({**cfg.__dict__, "condition": condition, "oracle_assisted": condition == "B_oracle_crop", "protocol": "mdl-q1-r2.2-v1.0"}, indent=2), encoding="utf-8", newline="\n")
            print(f"[{args.stage}] {condition} seed={seed}: online S3_SIL, {args.steps} steps...", flush=True)
            ts = time.perf_counter()
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            trainer, hist, summary, snapshots = train_online(
                cfg, train_bank, steps_per_episode=3, checkpoint_every=60
            )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                summary["peak_vram_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                summary["peak_vram_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            else:
                summary["peak_vram_allocated_bytes"] = None
                summary["peak_vram_reserved_bytes"] = None
            summary["wall_sec_total_incl_eval"] = round(time.perf_counter() - ts, 3)
            trainer.save(c_out / f"seed-{seed}.pt", extra={
                "protocol": "mdl-q1-r2.2-v1.0", "condition": condition, "oracle_assisted": condition == "B_oracle_crop",
                "seed": int(seed), "mode": "online_3steps_per_episode",
            })
            print(f"[{args.stage}] {condition} seed={seed}: evaluating final model...", flush=True)
            ev = evaluate_pools(trainer.model, cond_pools, device)
            rec = {
                "seed": int(seed),
                "train": summary,
                "history": _history_summary(hist),
                "metrics": ev["metrics"],
                "roll_feature_shuffle": ev["roll_feature_shuffle"],
                "checkpoint": str(c_out / f"seed-{seed}.pt"),
            }
            # Online checkpoint curve for C (needed for formal G4 and to diagnose drift).
            if condition == "C_ctf1":
                curve = {}
                subset_names = ["probe_fit", "base", "background", "size", "position"]
                subset = {k: cond_pools[k] for k in subset_names}
                prev_emb = None; first_emb = None; last_step = None
                cka_adj = {}
                for n, state in snapshots.items():
                    m = ExperienceEncoder(trainer.model.cfg).to(device)
                    m.load_state_dict(state); m.eval()
                    embs = encode_pools(m, subset, device)
                    rep = evaluate_representation(embs, subset, include_clustering=False)
                    curve[str(n)] = {
                        "shape_base": rep["suites"]["base"]["shape_ba"],
                        "shape_background": rep["suites"]["background"]["shape_ba"],
                        "shape_size": rep["suites"]["size"]["shape_ba"],
                        "shape_position": rep["suites"]["position"]["shape_ba"],
                        "color_base": rep["suites"]["base"]["color_ba"],
                        "effective_rank": rep["embedding_stats"]["effective_rank_probe_fit"],
                    }
                    emb_base = embs["base"]
                    if first_emb is None:
                        first_emb = emb_base
                    if prev_emb is not None:
                        cka_adj[f"{last_step}->{n}"] = round(_linear_cka(prev_emb, emb_base), 4)
                    prev_emb = emb_base; last_step = n
                    del m
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                curve["cka_consecutive"] = cka_adj
                curve["cka_first_last"] = round(_linear_cka(first_emb, prev_emb), 4) if first_emb is not None and prev_emb is not None else None
                rec["online_curve"] = curve
                # G4-style retention check per seed using the pre-registered ratio.
                earlier = [float(curve[str(n)]["shape_base"]) for n in (60, 120, 180, 240)]
                final_base = float(curve["300"]["shape_base"])
                final_bg = float(curve["300"]["shape_background"])
                rec["retention"] = {
                    "final_base": final_base,
                    "best_earlier_base": max(earlier),
                    "final_over_best_earlier": round(final_base / max(max(earlier), 1e-9), 4),
                    "retention_ok": final_base >= 0.85 * max(earlier),
                    "final_base_minus_final_bg_pp": round((final_base - final_bg) * 100.0, 2),
                    "bg_gap_ok": final_bg >= final_base - 0.15,
                }
            cond_res["seeds"][str(seed)] = rec
            save_json(c_out / f"seed-{seed}_metrics.json", {
                "condition": condition, "oracle_assisted": condition == "B_oracle_crop", "protocol": "mdl-q1-r2.2-v1.0",
                **rec,
            })
            print(f"[{args.stage}] {condition} seed={seed}: base shape={ev['metrics']['suites']['base']['shape_ba']} "
                  f"bg={ev['metrics']['suites']['background']['shape_ba']} knn={ev['metrics']['suites']['base']['knn_shape_ba']} "
                  f"roll_unseen={np.mean([ev['metrics']['suites'][x]['roll_ba'] for x in ('background_unseen','size','position')]):.4f} "
                  f"wall={summary.get('elapsed_sec', summary.get('wall_sec', 0.0)):.1f}s", flush=True)
            del trainer
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        reps = [r["metrics"] for r in cond_res["seeds"].values()]
        agg = mean_seed_metrics(reps)
        cond_res["aggregate"] = agg
        if condition == "B_oracle_crop" and args.stage == "dev":
            passed, checks = gate_b_result(agg)
            cond_res["gate"] = {"passed": passed, "checks": checks}
            save_json(ROOT / "runs/q1_r2_2/dev/gate_b.json", {
                "gate": "B_dev", "protocol": PROTOCOL_VERSION, "seeds": list(seeds), "steps": int(args.steps),
                "n_seeds": len(seeds), "mode": "online_3steps_per_episode",
                "passed": passed, "checks": checks, "aggregate": agg,
                "exploratory": False, "authorized": True, "valid_for_stage_gate": True,
            })
            print(f"[gate] B dev passed={passed} checks={checks}", flush=True)
        if condition == "C_ctf1":
            region = cond_res["region_discovery"]
            if args.stage == "dev":
                passed, checks = gate_c_result(agg, region)
                gate_payload = {
                    "gate": "C_dev", "protocol": PROTOCOL_VERSION, "seeds": list(seeds), "steps": int(args.steps),
                    "n_seeds": len(seeds), "mode": "online_3steps_per_episode",
                    "passed": passed, "checks": checks, "aggregate": agg, "region": region,
                    "exploratory": bool(args.exploratory), "authorized": not args.exploratory,
                    "valid_for_stage_gate": not args.exploratory,
                }
                cond_res["gate"] = {
                    "passed": passed, "checks": checks, "exploratory": bool(args.exploratory),
                    "authorized": not args.exploratory, "valid_for_stage_gate": not args.exploratory,
                }
                if args.exploratory:
                    save_json(ROOT / "runs/q1_r2_2/dev/C_ctf1_unauthorized_gate.json", gate_payload)
                else:
                    save_json(ROOT / "runs/q1_r2_2/dev/gate_c.json", gate_payload)
                print(f"[gate] C dev passed={passed} checks={checks}", flush=True)
            else:
                cond_res["gate"] = {"passed": None, "note": "Formal gate evaluation helper exists and is unit-tested, but was not run on real Test because the frozen B gate prohibits formal Test."}
        result["conditions"][condition] = cond_res
        save_json(out_dir / f"{condition}_summary.json", {"stage": args.stage, "condition": condition, **{k: v for k, v in cond_res.items()}})
        print(f"[{args.stage}] {condition} aggregate base_shape={agg['suites']['base']['shape_ba']} knn={agg['suites']['base']['knn_shape_ba']} "
              f"auroc={agg['geometry']['shape_auroc_score_-cos']} ari={agg['geometry']['kmeans4_shape_ari']}", flush=True)
    result["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    save_json(out_dir / "run_summary.json", result)
    print("[done] wrote", out_dir / "run_summary.json", "elapsed", result["elapsed_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
