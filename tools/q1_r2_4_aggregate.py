"""Aggregate Q1-R2.4 runs: means, t-CIs, pairwise differences, efficiency and budgets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_4.evaluate import mean_seed_metrics
from mdl.q1_r2_4.protocol import STRATEGIES, PRACTICAL_DIFF_PP, N_TRAIN
from mdl.q1_r2_2.stats import summarize


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _mean_ci(vals):
    return summarize([float(v) for v in vals])


def _pair_diff(a, b):
    """Paired mean difference (a-b) with t-CI via per-seed summarization."""
    vals = [float(x) - float(y) for x, y in zip(a, b)]
    s = summarize(vals)
    s["mean_pp"] = round(s["mean"] * 100.0, 3) if s["mean"] is not None else None
    s["ci95_low_pp"] = round(s["ci95_low"] * 100.0, 3) if s["ci95_low"] is not None else None
    s["ci95_high_pp"] = round(s["ci95_high"] * 100.0, 3) if s["ci95_high"] is not None else None
    return s


def _metric(rep, key):
    """key like base.shape_ba or geometry.shape_auroc_score_-cos."""
    if key == "geometry.effective_rank":
        return float(rep["embedding_stats"]["effective_rank_probe_fit"])
    if key.startswith("geometry."):
        return float(rep["geometry"][key.split(".", 1)[1]])
    suite, k = key.split(".", 1)
    return float(rep["suites"][suite][k])


METRICS = {
    "shape_base": "base.shape_ba",
    "shape_background": "background.shape_ba",
    "shape_size": "size.shape_ba",
    "shape_position": "position.shape_ba",
    "shape_rotation": "rotation.shape_ba",
    "color_base": "base.color_ba",
    "both_base": "base.both_ba",
    "knn_shape_base": "base.knn_shape_ba",
    "retrieval_base": "base.retrieval_combo_top1",
    "retrieval_background": "background.retrieval_combo_top1",
    "retrieval_size": "size.retrieval_combo_top1",
    "retrieval_position": "position.retrieval_combo_top1",
    "retrieval_rotation": "rotation.retrieval_combo_top1",
    "shape_pair_auroc": "geometry.shape_auroc_score_-cos",
    "color_pair_auroc": "geometry.color_auroc_score_-cos",
    "kmeans_shape_ari": "geometry.kmeans4_shape_ari",
    "kmeans_shape_nmi": "geometry.kmeans4_shape_nmi",
    "kmeans_color_ari": "geometry.kmeans4_color_ari",
    "effective_rank": "geometry.effective_rank",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", required=True)
    args = ap.parse_args()
    stage_dir = Path(args.stage_dir)
    meta = _load(stage_dir / "run_meta.json")
    summary = {
        "format": "mdl-q1-r2.4-summary-v1", "protocol": meta.get("protocol"), "stage": meta.get("stage"),
        "policies": {}, "pairwise_base_shape": {}, "budget_total": {}, "seeds": meta.get("seeds"),
    }
    records = {}
    for strategy in STRATEGIES:
        recs = []
        for seed in meta["seeds"]:
            run = meta["runs"].get(f"{strategy}:{seed}")
            if run:
                rec = _load(run["metrics_path"]); recs.append((int(seed), rec))
        if not recs:
            continue
        records[strategy] = recs
        entry = {"n_seeds": len(recs), "seeds": [s for s, _ in recs], "full": {}, "canonical": {}, "functional": {}, "efficiency": {}}
        for view, field in (("full", "probe_full"), ("canonical", "probe_canonical")):
            reps = [rec[field]["metrics"] for _, rec in recs]
            entry[view]["means"] = mean_seed_metrics(reps)
            entry[view]["per_seed"] = {
                str(seed): {name: _metric(rec[field]["metrics"], key) for name, key in METRICS.items()}
                for seed, rec in recs
            }
            entry[view]["ci95"] = {
                name: _mean_ci([_metric(rec[field]["metrics"], key) for _, rec in recs])
                for name, key in METRICS.items()
            }
            # roll shuffle mean and roll unseen mean
            entry[view]["roll_unseen_mean_ci"] = _mean_ci([
                float(np.mean([rec[field]["metrics"]["suites"][x]["roll_ba"] for x in ("background_unseen", "size", "position")]))
                for _, rec in recs
            ])
            entry[view]["retrieval_four_mean_ci"] = _mean_ci([
                float(np.mean([rec[field]["metrics"]["suites"][x]["retrieval_combo_top1"] for x in ("background", "size", "position", "rotation")]))
                for _, rec in recs
            ])
            entry[view]["roll_shuffle_mean"] = round(float(np.mean([rec[field]["roll_feature_shuffle"]["mean"] for _, rec in recs])), 4)
        entry["functional"] = {
            "roll_class_balanced_accuracy_ci": _mean_ci([rec["functional"]["roll_class_balanced_accuracy"] for _, rec in recs]),
            "roll_px_regression_rmse_ci": _mean_ci([rec["functional"]["roll_px_regression_rmse"] for _, rec in recs]),
            "per_seed": {str(seed): rec["functional"] for seed, rec in recs},
        }
        # efficiency across seeds (mean of each seed's episode/efficiency summary)
        for scope in ("train", "val", "test"):
            if scope == "train":
                vals = [rec["train_efficiency"] for _, rec in recs]
            else:
                vals = [rec["episode_evaluation"][scope]["efficiency"] for _, rec in recs if scope in rec.get("episode_evaluation", {})]
            if not vals:
                continue
            entry["efficiency"][scope] = {
                "n_seed_summaries": len(vals),
                "observation_visible_rate_ci": _mean_ci([v["object_visible_rate"] for v in vals]),
                "visible_pixels_mean_ci": _mean_ci([v["visible_object_pixels"]["mean"] for v in vals]),
                "visible_pixels_median_ci": _mean_ci([v["visible_object_pixels"]["median"] for v in vals]),
                "visible_fraction_mean_ci": _mean_ci([v["visible_fraction_of_full_object"]["mean"] for v in vals]),
                "clipping_fraction_mean_ci": _mean_ci([v["clipping_fraction_mean"] for v in vals]),
                "occlusion_fraction_mean_ci": _mean_ci([v["occlusion_fraction_mean"] for v in vals]),
                "bbox_max_side_mean_ci": _mean_ci([v["object_bbox_max_side_px"]["mean"] for v in vals]),
                "zoom_mean_ci": _mean_ci([v["zoom"]["mean"] for v in vals]),
                "zoom_nonzero_fraction_ci": _mean_ci([v["zoom"]["fraction_nonzero"] for v in vals]),
                "pan_x_mean_ci": _mean_ci([v["pan_x"]["mean"] for v in vals]),
                "pan_y_mean_ci": _mean_ci([v["pan_y"]["mean"] for v in vals]),
                "edge_touch_rate_ci": _mean_ci([v["edge_touch_rate"] for v in vals]),
            }
        summary["policies"][strategy] = entry
    # pairwise canonical base shape differences
    pairs = [("B_zoom_only", "E_matched_zoom"), ("B_zoom_only", "A_fixed"), ("D_combo", "B_zoom_only"),
             ("D_combo", "C_pan_only"), ("D_combo", "E_matched_zoom"), ("C_pan_only", "A_fixed"), ("D_combo", "A_fixed")]
    for a, b in pairs:
        if a in records and b in records:
            for view, field in (("canonical", "probe_canonical"), ("full", "probe_full")):
                va = [rec[field]["metrics"]["suites"]["base"]["shape_ba"] for _, rec in records[a]]
                vb = [rec[field]["metrics"]["suites"]["base"]["shape_ba"] for _, rec in records[b]]
                summary["pairwise_base_shape"][f"{view}:{a}_minus_{b}"] = _pair_diff(va, vb)
    # budget totals from recorded episode budgets
    tot_ep = Counter(); tot_actions = Counter(); tot_obs = Counter(); n_runs = 0
    for strategy, recs in records.items():
        for _, rec in recs:
            n_runs += 1
            for split in ("val", "test"):
                if split in rec.get("episode_evaluation", {}):
                    b = rec["episode_evaluation"][split]["budget"]
                    tot_ep[split] += b["episodes"]; tot_actions[split] += b["camera_action_slots"]; tot_obs[split] += b["total_observations"]
    tot_ep["train"] = n_runs * N_TRAIN
    tot_actions["train"] = n_runs * N_TRAIN * 8
    tot_obs["train"] = n_runs * N_TRAIN * 9
    summary["budget_total"] = {"n_model_runs": n_runs, "episodes": dict(tot_ep), "actions": dict(tot_actions), "observations": dict(tot_obs),
                               "note": "train/val/test evaluation budgets; train always 300 episodes/2400 action slots/2700 observations per run; totals excluding validation-only E selection."}
    summary["practical_diff_pp"] = PRACTICAL_DIFF_PP
    out = stage_dir / "summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[aggregate] wrote", out)
    for strategy, entry in summary["policies"].items():
        print(strategy, "n=", entry["n_seeds"], "full_base=", entry["full"]["means"]["suites"]["base"]["shape_ba"],
              "canon_base=", entry["canonical"]["means"]["suites"]["base"]["shape_ba"],
              "full_auroc=", entry["full"]["means"]["geometry"]["shape_auroc_score_-cos"],
              "canon_auroc=", entry["canonical"]["means"]["geometry"]["shape_auroc_score_-cos"],
              "func=", entry["functional"]["roll_class_balanced_accuracy_ci"]["mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
