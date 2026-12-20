"""Aggregate Q1 formal C/D metrics, confidence intervals, and pre-registered gates."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL_SEEDS = (1101, 1102, 1103, 1104, 1105)
SHIFT4 = ("background", "size", "position", "rotation")
FUNC3 = ("background_unseen", "size", "position")
TCRIT_DF4 = 2.776


def ci95(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0}
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
        hw = TCRIT_DF4 * math.sqrt(var) / math.sqrt(len(vals))
    else:
        hw = 0.0
    return {"n": len(vals), "mean": round(m, 4), "std": round(math.sqrt(sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)), 4), "ci95_low": round(m - hw, 4), "ci95_high": round(m + hw, 4), "min": round(min(vals), 4), "max": round(max(vals), 4), "values": [round(float(x), 4) for x in vals]}


def _get(path, *keys, default=None):
    cur = path
    for k in keys:
        if not isinstance(cur, dict):
            return default
        if k not in cur:
            return default
        cur = cur[k]
    return cur


def main() -> int:
    sel = json.loads((ROOT / "runs/q1/q1_selected_candidate.json").read_text(encoding="utf-8"))
    candidate = sel["selected_candidate"]
    base = ROOT / "runs/q1/formal" / candidate
    metrics = {"C": {}, "D": {}}
    curves = {}
    for mode in ("C", "D"):
        loaded = []
        for seed in FORMAL_SEEDS:
            p = base / f"seed-{seed}" / f"metrics_{mode}.json"
            if not p.exists():
                raise FileNotFoundError(p)
            loaded.append((seed, json.loads(p.read_text(encoding="utf-8"))))
        # collect every numeric leaf under suites/geometry/etc for convenience
        def collect(prefix, getter):
            vals = [getter(m) for _, m in loaded]
            return ci95(vals)
        out = {"seeds_present": [s for s, _ in loaded], "suites": {}, "geometry": {}, "roll_shuffle": {}, "train": {}, "history_last": {}}
        for suite in ("base", "position", "size", "rotation", "background", "background_unseen", "noise", "occlusion", "episode_test", "episode_val"):
            if not any(suite in m["metrics"]["suites"] for _, m in loaded):
                continue
            out["suites"][suite] = {}
            for metric in ("shape_ba", "color_ba", "both_ba", "roll_ba", "knn_color_ba", "knn_shape_ba", "retrieval_combo_top1", "heldout_shape_ba", "heldout_color_ba", "heldout_both_ba"):
                out["suites"][suite][metric] = ci95([_get(m, "metrics", "suites", suite, metric) for _, m in loaded])
        geo_keys = sorted(set(k for _, m in loaded for k in m["metrics"].get("geometry", {})))
        for k in geo_keys:
            out["geometry"][k] = ci95([_get(m, "metrics", "geometry", k) for _, m in loaded])
        shuf = [m["roll_feature_shuffle"]["mean"] for _, m in loaded]
        out["roll_shuffle"] = ci95(shuf)
        out["eff_rank"] = ci95([_get(m, "metrics", "embedding_stats", "effective_rank_probe_fit") for _, m in loaded])
        out["train_elapsed_sec"] = ci95([_get(m, "train", "elapsed_sec") for _, m in loaded])
        out["train_wall_sec"] = ci95([_get(m, "train", "wall_sec") for _, m in loaded])
        out["train_peak_vram"] = ci95([_get(m, "train", "peak_vram_allocated_bytes") for _, m in loaded])
        out["train_cpu_sec"] = ci95([_get(m, "train", "cpu_time_sec") for _, m in loaded])
        out["params_encoder"] = _get(loaded[0][1], "train", "params_encoder")
        out["history_last"] = [-v.get("last", {}) if False else _get(m, "history", "last") for _, m in loaded]
        metrics[mode] = out
    for seed in FORMAL_SEEDS:
        p = base / f"seed-{seed}" / "D_online_curve.json"
        if p.exists():
            curves[str(seed)] = json.loads(p.read_text(encoding="utf-8"))
    # baselines
    bp = ROOT / "runs/q1/baselines.json"
    baselines = json.loads(bp.read_text(encoding="utf-8")) if bp.exists() else {}
    B = baselines.get("B_raw_pixel_16x16", {}).get("representation", {})
    A = baselines.get("A_handcrafted_OPAL", {}).get("representation", {})
    R = baselines.get("R1_old_encoder_reference", {}).get("representation", {})
    def avg_suite(rep, suite, metric):
        return _get(rep, "suites", suite, metric)
    B_ret = [avg_suite(B, s, "retrieval_combo_top1") for s in SHIFT4]
    D = metrics["D"]; C = metrics["C"]
    # gates (pre-registered; D is primary)
    d_base = D["suites"]["base"]["shape_ba"]; d_bg = D["suites"]["background"]["shape_ba"]; d_size = D["suites"]["size"]["shape_ba"]; d_pos = D["suites"]["position"]["shape_ba"]
    g1 = bool(d_base["mean"] >= 0.50 and d_bg["mean"] >= 0.45 and d_size["mean"] >= 0.45 and d_pos["mean"] >= 0.45 and sum(1 for v in d_base["values"] if v >= 0.50) >= 4 and d_base["ci95_low"] > 0.30)
    d_ret = [D["suites"][s]["retrieval_combo_top1"]["mean"] for s in SHIFT4]
    d_ret_mean = round(sum(d_ret) / 4.0, 4)
    b_ret_vals = [v for v in B_ret if v is not None]
    b_ret_mean = round(sum(b_ret_vals) / len(b_ret_vals), 4) if b_ret_vals else None
    g2 = bool(b_ret_mean is not None and d_ret_mean >= b_ret_mean + 0.10 and d_ret_mean >= 0.40)
    roll_unseen = D["suites"]["background_unseen"]["roll_ba"]["mean"]
    roll_size = D["suites"]["size"]["roll_ba"]["mean"]
    roll_pos = D["suites"]["position"]["roll_ba"]["mean"]
    roll_mean = round((roll_unseen + roll_size + roll_pos) / 3.0, 4)
    shuf_mean = D["roll_shuffle"]["mean"]
    g3 = bool(roll_mean >= 0.50 and roll_mean - 0.25 >= 0.20 and roll_mean - shuf_mean >= 0.20)
    # G4 per seed from validation curves
    g4_seed = {}
    for seed, curve in curves.items():
        vals = {k: v for k, v in curve.items() if isinstance(v, dict)}
        if "300" not in vals or "60" not in vals:
            g4_seed[seed] = {"pass": False, "reason": "missing checkpoints"}; continue
        final = vals["300"]; earlier = [vals[k]["shape_base"] for k in ("60", "120", "180", "240") if k in vals]
        retention_ok = final["shape_base"] >= 0.85 * max(earlier) if earlier else False
        bg_ok = final["shape_background"] >= final["shape_base"] - 0.15
        g4_seed[seed] = {"final_shape_base": final["shape_base"], "final_shape_background": final["shape_background"], "best_earlier_shape_base": max(earlier) if earlier else None, "retention_ok": bool(retention_ok), "background_gap_ok": bool(bg_ok), "pass": bool(retention_ok and bg_ok), "curve": {k: {"shape_base": vals[k]["shape_base"], "shape_background": vals[k]["shape_background"], "shape_size": vals[k]["shape_size"], "episode_val_shape": vals[k]["episode_val_shape"], "cka_consecutive": curve.get("cka_consecutive", {})} for k in ("60", "120", "180", "240", "300") if k in vals}}
    g4 = bool(len(g4_seed) == 5 and all(v["pass"] for v in g4_seed.values()))
    g5 = bool(sum(1 for v in d_base["values"] if v >= 0.50) >= 4 and d_base["ci95_low"] > 0.25 or False)
    # G5 is count condition; CI lower already in G1. Use seed-count only for G5 consistency.
    g5 = bool(sum(1 for v in d_base["values"] if v >= 0.50) >= 4)
    gates = {"G1_shape": g1, "G2_retrieval": g2, "G3_functional_roll": g3, "G4_online_retention_absorption": g4, "G5_seed_consistency": g5}
    summary = {
        "format": "mdl-q1-r2.1-aggregate-v0.1",
        "candidate": candidate,
        "formal_seeds": list(FORMAL_SEEDS),
        "selection": sel,
        "D": D, "C": C, "online_curves": curves,
        "baselines_key": {
            "A": {"base_shape": avg_suite(A, "base", "shape_ba"), "base_color": avg_suite(A, "base", "color_ba"), "base_roll": avg_suite(A, "base", "roll_ba"), "background_unseen_roll": avg_suite(A, "background_unseen", "roll_ba")},
            "B": {"base_shape": avg_suite(B, "base", "shape_ba"), "base_color": avg_suite(B, "base", "color_ba"), "base_roll": avg_suite(B, "base", "roll_ba"), "background_unseen_roll": avg_suite(B, "background_unseen", "roll_ba"), "retrieval_shift4_mean": b_ret_mean},
            "R1_old": {"base_shape": avg_suite(R, "base", "shape_ba"), "base_color": avg_suite(R, "base", "color_ba"), "background_unseen_roll": avg_suite(R, "background_unseen", "roll_ba")},
        },
        "gates": {
            "values": {
                "D_base_shape_mean": d_base["mean"], "D_background_shape_mean": d_bg["mean"], "D_size_shape_mean": d_size["mean"], "D_position_shape_mean": d_pos["mean"],
                "D_base_shape_ci_low": d_base["ci95_low"], "D_retrieval_shift4_mean": d_ret_mean, "B_retrieval_shift4_mean": b_ret_mean,
                "D_roll_unseen_env_mean": roll_mean, "D_roll_shuffle_mean": shuf_mean, "chance": 0.25,
                "G4": g4_seed,
            },
            "results": gates, "overall_pass": bool(all(gates.values())),
        },
    }
    out = ROOT / "runs/q1/q1_aggregate.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"candidate": candidate, "gates": gates, "overall_pass": summary["gates"]["overall_pass"], "D_base_shape": d_base, "D_bg_shape": d_bg, "D_size_shape": d_size, "D_roll_mean": roll_mean, "D_retrieval_mean": d_ret_mean, "B_retrieval_mean": b_ret_mean, "shuffle_mean": shuf_mean, "G4": {k: {"pass": v.get("pass"), "final_base": v.get("final_shape_base"), "final_bg": v.get("final_shape_background")} for k, v in g4_seed.items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
