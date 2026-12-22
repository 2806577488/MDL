"""Apply the frozen Q1-R2.4 decision rules to a Test summary (no tuning)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdl.q1_r2_4.protocol import STRATEGIES, PRACTICAL_DIFF_PP
from mdl.q1_r2_2.stats import summarize


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _pair_from_summary(summary, view, a, b):
    return summary.get("pairwise_base_shape", {}).get(f"{view}:{a}_minus_{b}")


def _decide_sig(diff):
    return bool(diff is not None and diff["mean_pp"] is not None and diff["mean_pp"] >= PRACTICAL_DIFF_PP and diff["ci95_low_pp"] > 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "runs/q1_r2_4/test/summary.json"))
    ap.add_argument("--frozen", default=str(ROOT / "runs/q1_r2_4/stage1/FROZEN.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    summary = _load(args.summary); frozen = _load(args.frozen)
    pol = summary["policies"]
    D = "D_combo"; A = "A_fixed"; B = "B_zoom_only"; C = "C_pan_only"; E = "E_matched_zoom"
    pairs = {f"{a}_minus_{b}": _pair_from_summary(summary, "canonical", a, b) for a, b in
             ((B, E), (B, A), (D, B), (D, C), (D, E), (C, A), (D, A))}
    full_pairs = {f"{a}_minus_{b}": _pair_from_summary(summary, "full", a, b) for a, b in
                  ((B, E), (B, A), (D, B), (D, C), (D, E), (C, A), (D, A))}
    # direct differences involving D and the strongest non-active baseline (B/C/E/A) on each view
    best_nonactive_full = max((A, B, C, E), key=lambda s: pol[s]["full"]["means"]["suites"]["base"]["shape_ba"])
    best_nonactive_canon = max((A, B, C, E), key=lambda s: pol[s]["canonical"]["means"]["suites"]["base"]["shape_ba"])
    def diff_ci(view, a, b):
        va = pol[a][view]["per_seed"]; vb = pol[b][view]["per_seed"]
        seeds = sorted(set(va) & set(vb))
        vals = [va[s]["shape_base"] - vb[s]["shape_base"] for s in seeds]
        return summarize(vals)
    d_full_best = diff_ci("full", D, best_nonactive_full)
    d_canon_best = diff_ci("canonical", D, best_nonactive_canon)
    d_full_best["mean_pp"] = round(d_full_best["mean"] * 100, 3); d_full_best["ci95_low_pp"] = round(d_full_best["ci95_low"] * 100, 3)
    d_canon_best["mean_pp"] = round(d_canon_best["mean"] * 100, 3); d_canon_best["ci95_low_pp"] = round(d_canon_best["ci95_low"] * 100, 3)
    d_canon = pol[D]["canonical"]["means"]; d_full = pol[D]["full"]["means"]
    geom = d_canon["geometry"]; suites = d_canon["suites"]
    geom_checks = {
        "shape_pair_auroc_min": geom["shape_auroc_score_-cos"] >= 0.65,
        "kmeans_shape_ari_min": geom["kmeans4_shape_ari"] >= 0.15,
        "four_suite_retrieval_min": pol[D]["canonical"]["retrieval_four_mean_ci"]["mean"] >= 0.25,
        "knn_shape_base_min": suites["base"]["knn_shape_ba"] >= 0.40,
    }
    func = pol[D]["functional"]["roll_class_balanced_accuracy_ci"]
    func_checks = {"mean_min": func["mean"] is not None and func["mean"] >= 0.35,
                   "ci95_low_gt_chance": func["ci95_low"] is not None and func["ci95_low"] > 0.25}
    end_to_end_checks = {
        "full_frame_shape_ba_mean_min": pol[D]["full"]["means"]["suites"]["base"]["shape_ba"] >= 0.50,
        "full_frame_D_minus_best_nonactive_pp_min": d_full_best["mean_pp"] >= 5.0 and d_full_best["ci95_low"] > 0,
    }
    q1_dynamic_zoom = _decide_sig(pairs[f"{B}_minus_{E}"]) and (pol[D]["canonical"]["means"]["suites"]["base"]["shape_ba"] - pol[B]["canonical"]["means"]["suites"]["base"]["shape_ba"]) * 100 <= 5.0
    q1_fixed_zoom_close = (pol[D]["canonical"]["means"]["suites"]["base"]["shape_ba"] - pol[E]["canonical"]["means"]["suites"]["base"]["shape_ba"]) * 100 <= 5.0
    q2_pan = _decide_sig(pairs[f"{C}_minus_{A}"])
    q3_combo = _decide_sig(pairs[f"{D}_minus_{B}"]) and _decide_sig(pairs[f"{D}_minus_{C}"])
    q4_dynamic_controller = _decide_sig(pairs[f"{D}_minus_{E}"])
    full_advantage = bool(pol[D]["full"]["means"]["suites"]["base"]["shape_ba"] >= 0.50 and d_full_best["mean_pp"] >= 5.0 and d_full_best["ci95_low"] > 0)
    stop_triggers = {
        "Q1_E_explains_most_D": q1_fixed_zoom_close,
        "Q2_pan_no_clear_contribution": not q2_pan,
        "advantage_only_in_canonical_view_not_full_frame": not full_advantage,
        "D_geometry_or_retrieval_unsupported": not all(geom_checks.values()),
        "functional_reuse_not_supported": not all(func_checks.values()),
    }
    result = {
        "format": "mdl-q1-r2.4-verdicts-v1", "protocol": frozen.get("protocol"),
        "frozen_matched_zoom": frozen.get("matched_zoom"),
        "primary_metric": "Canonical Object View base shape balanced accuracy",
        "policy_base_shape_ba": {s: {"canonical": pol[s]["canonical"]["means"]["suites"]["base"]["shape_ba"],
                                     "full": pol[s]["full"]["means"]["suites"]["base"]["shape_ba"]} for s in STRATEGIES},
        "canonical_pairs": pairs, "full_pairs": full_pairs,
        "D_vs_best_nonactive": {"canonical": {"best": best_nonactive_canon, "diff": d_canon_best},
                                "full": {"best": best_nonactive_full, "diff": d_full_best}},
        "answers": {
            "Q1_zoom_sufficiency": {
                "dynamic_zoom_only_suffices": bool(q1_dynamic_zoom),
                "fixed_matched_zoom_close_to_D": bool(q1_fixed_zoom_close),
                "B_minus_E_sig_ge_5pp": _decide_sig(pairs[f"{B}_minus_{E}"]),
                "interpretation": "见 CAMERA-ABLATION-REPORT；以冻结 5pp+CI 规则判定。",
            },
            "Q2_pan_independent_value": bool(q2_pan),
            "Q3_combination_value": bool(q3_combo),
            "Q4_dynamic_controller_value_beyond_fixed_zoom": bool(q4_dynamic_controller),
            "representation_geometry_supported": bool(all(geom_checks.values())),
            "functional_reuse_supported": bool(all(func_checks.values())),
            "end_to_end_full_frame_advantage": full_advantage,
        },
        "checks": {"geometry": geom_checks, "functional": func_checks, "end_to_end": end_to_end_checks},
        "stop_triggers": stop_triggers,
        "recommend_stop_active_observation_route": bool(any(stop_triggers.values())),
        "note": "Rules and thresholds pre-frozen in FROZEN.json; no Test values used to choose them.",
    }
    out = Path(args.out) if args.out else Path(args.summary).parent / "verdicts.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[interpret] wrote", out)
    print(json.dumps({k: result["answers"][k] for k in result["answers"] if k != "Q1_zoom_sufficiency"}, ensure_ascii=False))
    print("[interpret] stop_triggers", stop_triggers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
