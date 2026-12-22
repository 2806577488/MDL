"""Aggregate Q1-R2.6 dev results: summary, events, ambiguity and paired episode bootstrap."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mdl.q1_r2_6.metrics import (
    summarize_records, retrieval_metrics, recovery_metrics, clear_uncertainty_metrics, ambiguity_metrics,
    bootstrap_metrics, retrieval_metric_specs, ambiguous_metric_specs, clear_uncertainty_metric_specs,
)
from mdl.q1_r2_6.protocol import (
    PROTOCOL_VERSION, DEV_SEEDS, EVENT_PLANS, PRIMARY_K, BOOTSTRAP_N, BOOTSTRAP_SEED, MIN_GAIN_PP,
    TRACK_PURITY_MIN, MIXED_TRACK_MAX,
)


def method_id(rec):
    return "A" if rec["method"] == "A" else f"{rec['method']}_K{rec['K']}"


def load_seed_records():
    out = {}
    for seed in DEV_SEEDS:
        p = ROOT / f"runs/q1_r2_6/dev/seed-{seed}/query_eval.jsonl"
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        out[int(seed)] = recs
    return out


def by_method(records):
    d = defaultdict(list)
    for r in records:
        d[method_id(r)].append(r)
    return dict(d)


def write_csv(summary, path):
    rows = []
    for pop in ("pooled", "seed-2601", "seed-2602"):
        if pop == "pooled":
            methods = summary["pooled"]
        else:
            methods = summary["per_seed"].get(pop, {})
        for mid, entry in methods.items():
            for endpoint in ("primary_endpoint", "recovery_endpoint", "full_occlusion_recovery", "leave_return_recovery", "hard_primary"):
                e = entry[endpoint]
                rows.append({"population": pop, "method": mid, "K": entry["K"], "aggregate": entry["aggregate"],
                             "endpoint": endpoint, "n": e.get("n"), "rank1": e.get("rank1"), "rank2": e.get("rank2"),
                             "mrr": e.get("mrr"), "hard_n": e.get("hard_n"), "hard_rank1": e.get("hard_rank1"),
                             "true_identity_present_rate": e.get("true_identity_present_rate"),
                             "candidate_count_mean": e.get("candidate_count_mean"),
                             "usable_history_frames_mean": e.get("usable_history_frames_mean")})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def make_event_breakdown(summaries):
    out = {"format": "mdl-q1-r2.6-event-breakdown-v1", "events": list(EVENT_PLANS), "by_population": {}}
    for pop, methods in summaries.items():
        block = {}
        for plan in EVENT_PLANS:
            per = {}
            for mid, entry in methods.items():
                if plan == "ambiguous_swap":
                    per[mid] = {"retrieval": {"n": 0}, "note": "ambiguous_swap: use ambiguity_report; not counted as Rank-1 success",
                                "ambiguity_all_post_gap": entry["ambiguity_all_post_gap"],
                                "ambiguity_reappearance_t6": entry["ambiguity_reappearance_t6"],
                                "ambiguity_follow_up_t7_8": entry["ambiguity_follow_up_t7_8"]}
                else:
                    ev = entry["events"].get(plan, {})
                    per[mid] = {"retrieval": ev.get("retrieval", {}), "hard": ev.get("hard", {}),
                                "recovery": ev.get("recovery", {}), "uncertainty_clear": ev.get("uncertainty_clear", {})}
            block[plan] = per
        out["by_population"][pop] = block
    return out


def make_ambiguity_report(summaries):
    out = {"format": "mdl-q1-r2.6-ambiguity-report-v1", "rule": {
        "tau_cos": 0.02, "tau_fused": 0.10,
        "forced_unique_identity": "|I_out|==1 where I_out is the set of majority true identities of output candidate tracks",
        "multi_candidate_retention": "Allowed identities (both twins) subset of I_out",
        "wrong_confident": "unique identity not in Allowed identities",
        "clear_coverage": "stable identity coverage / clear wrong-confident / true-in-output on non-ambiguous retrieval_eligible queries",
        "note": "No new distinguishing evidence exists after ambiguous swap; true-identity recovery is not expected/validated; forced guessing is not success.",
    }, "by_population": {}}
    for pop, methods in summaries.items():
        block = {}
        for mid, entry in methods.items():
            block[mid] = {"K": entry["K"], "aggregate": entry["aggregate"],
                          "ambiguity_all_post_gap": entry["ambiguity_all_post_gap"],
                          "ambiguity_reappearance_t6": entry["ambiguity_reappearance_t6"],
                          "ambiguity_follow_up_t7_8": entry["ambiguity_follow_up_t7_8"],
                          "clear_uncertainty": entry["uncertainty_clear"],
                          "clear_identity": entry["primary_endpoint"]}
        out["by_population"][pop] = block
    return out


def main() -> int:
    base = ROOT / "runs/q1_r2_6"
    rec_by_seed = load_seed_records()
    summary = {"format": "mdl-q1-r2.6-summary-v1", "protocol": PROTOCOL_VERSION, "seeds": list(DEV_SEEDS),
               "populations": {}, "track_quality": {}}
    # per seed summaries
    per_seed = {}
    for seed in DEV_SEEDS:
        per_seed[f"seed-{seed}"] = summarize_records(rec_by_seed[seed])
        tq = json.loads((base / f"dev/seed-{seed}/track_quality.json").read_text(encoding="utf-8"))
        summary["track_quality"][f"seed-{seed}"] = {k: v for k, v in tq.items() if k != "per_episode"}
    pooled_records = [r for seed in DEV_SEEDS for r in rec_by_seed[seed]]
    pooled = summarize_records(pooled_records)
    summary["per_seed"] = per_seed; summary["pooled"] = pooled
    # pooled track quality
    tq_all = {}
    for key in ("n_tracks", "n_observations", "identity_breaks", "consecutive_identity_pairs", "tracker_reappearance_events",
                "tracker_recovery_correct", "tracker_recovery_wrong", "tracker_recovery_new_track"):
        tq_all[key] = int(sum(summary["track_quality"][f"seed-{s}"][key] for s in DEV_SEEDS))
    tq_all["track_global_purity"] = round(sum(summary["track_quality"][f"seed-{s}"]["track_global_purity"] * summary["track_quality"][f"seed-{s}"]["n_observations"] for s in DEV_SEEDS) / max(tq_all["n_observations"], 1), 4)
    tq_all["mixed_track_rate"] = round(sum(summary["track_quality"][f"seed-{s}"]["mixed_track_rate"] * summary["track_quality"][f"seed-{s}"]["n_tracks"] for s in DEV_SEEDS) / max(tq_all["n_tracks"], 1), 4)
    tq_all["identity_break_rate"] = round(tq_all["identity_breaks"] / max(tq_all["consecutive_identity_pairs"], 1), 4)
    tq_all["tracker_recovery_correct_rate"] = round(tq_all["tracker_recovery_correct"] / max(tq_all["tracker_reappearance_events"], 1), 4)
    tq_all["tracker_recovery_wrong_rate"] = round(tq_all["tracker_recovery_wrong"] / max(tq_all["tracker_reappearance_events"], 1), 4)
    tq_all["tracker_recovery_new_track_rate"] = round(tq_all["tracker_recovery_new_track"] / max(tq_all["tracker_reappearance_events"], 1), 4)
    summary["track_quality"]["pooled"] = tq_all
    # event/plan-level history-quality split (from per-episode evaluator rows)
    by_plan = {}
    for seed in DEV_SEEDS:
        tq = json.loads((base / f"dev/seed-{seed}/track_quality.json").read_text(encoding="utf-8"))
        for row in tq.get("per_episode", []):
            p = row["plan"]
            b = by_plan.setdefault(p, {"episodes": 0, "n_tracks": 0, "mixed_tracks": 0, "n_observations": 0,
                                       "pure_observations_weighted": 0.0, "identity_breaks": 0, "consecutive_pairs": 0,
                                       "tracker_reappearance_events": 0, "tracker_recovery_correct": 0,
                                       "tracker_recovery_wrong": 0, "tracker_recovery_new_track": 0})
            b["episodes"] += 1; b["n_tracks"] += int(row.get("n_tracks", 0)); b["mixed_tracks"] += int(row.get("mixed_tracks", 0))
            b["n_observations"] += int(row.get("n_observations", 0)); b["identity_breaks"] += int(row.get("identity_breaks", 0))
            b["consecutive_pairs"] += int(row.get("consecutive_pairs", 0)); b["tracker_reappearance_events"] += int(row.get("tracker_reappearance_events", 0))
            b["tracker_recovery_correct"] += int(row.get("tracker_recovery_correct", 0)); b["tracker_recovery_wrong"] += int(row.get("tracker_recovery_wrong", 0))
            b["tracker_recovery_new_track"] += int(row.get("tracker_recovery_new_track", 0))
            b["pure_observations_weighted"] += float(row.get("track_global_purity") or 0.0) * int(row.get("n_observations", 0))
    for p, b in by_plan.items():
        b["mixed_track_rate"] = round(b["mixed_tracks"] / max(b["n_tracks"], 1), 4)
        b["track_global_purity"] = round(b["pure_observations_weighted"] / max(b["n_observations"], 1), 4)
        b["identity_break_rate"] = round(b["identity_breaks"] / max(b["consecutive_pairs"], 1), 4)
        e = max(b["tracker_reappearance_events"], 1)
        b["tracker_recovery_correct_rate"] = round(b["tracker_recovery_correct"] / e, 4)
        b["tracker_recovery_wrong_rate"] = round(b["tracker_recovery_wrong"] / e, 4)
        b["tracker_recovery_new_track_rate"] = round(b["tracker_recovery_new_track"] / e, 4)
        b.pop("pure_observations_weighted", None)
    summary["track_quality"]["by_plan"] = by_plan
    summary["diagnostic_flags"] = {"track_global_purity_below_0.90": tq_all["track_global_purity"] < TRACK_PURITY_MIN,
                                   "mixed_track_rate_above_0.10": tq_all["mixed_track_rate"] > MIXED_TRACK_MAX,
                                   "frozen_thresholds": {"track_purity_min": TRACK_PURITY_MIN, "mixed_track_max": MIXED_TRACK_MAX, "min_gain_pp": MIN_GAIN_PP}}
    outdir = base / "summary"; outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    write_csv(summary, outdir / "summary.csv")
    event = make_event_breakdown({"pooled": pooled, "seed-2601": per_seed["seed-2601"], "seed-2602": per_seed["seed-2602"]})
    (outdir / "event_breakdown.json").write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    amb = make_ambiguity_report({"pooled": pooled, "seed-2601": per_seed["seed-2601"], "seed-2602": per_seed["seed-2602"]})
    (outdir / "ambiguity_report.json").write_text(json.dumps(amb, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    # ---------- episode-cluster paired bootstrap ----------
    boot = {"format": "mdl-q1-r2.6-paired-bootstrap-v1", "n_boot": BOOTSTRAP_N, "rng_seed": BOOTSTRAP_SEED,
            "populations": {}, "methods": ["A", "B_max_K6", "B_mean_K6", "C_K6"],
            "pairs": [["A", "B_max_K6"], ["A", "C_K6"], ["B_max_K6", "C_K6"]],
            "note": "Episode is resampling unit; paired draws shared across methods; seeds stratified for pooled; 95% percentile CI."}
    def blocks_for_pop(pop_records):
        bm = by_method(pop_records)
        return {m: bm.get(m, []) for m in boot["methods"]}
    pops = {"pooled": pooled_records, "seed-2601": rec_by_seed[DEV_SEEDS[0]], "seed-2602": rec_by_seed[DEV_SEEDS[1]]}
    pairs = [("A", "B_max_K6"), ("A", "C_K6"), ("B_max_K6", "C_K6")]
    scopes = {
        "primary_endpoint": (lambda r: bool(r.get("retrieval_eligible")), retrieval_metric_specs()),
        "recovery_endpoint": (lambda r: bool(r.get("recovery_eligible")), retrieval_metric_specs()),
        "clear_uncertainty_primary": (lambda r: bool(r.get("retrieval_eligible")), clear_uncertainty_metric_specs()),
        "ambiguity_all_post_gap": (lambda r: bool(r.get("ambiguous_eligible")), ambiguous_metric_specs()),
        "ambiguity_reappearance_t6": (lambda r: bool(r.get("ambiguous_eligible")) and r.get("t") == 6, ambiguous_metric_specs()),
        "ambiguity_follow_up_t7_8": (lambda r: bool(r.get("ambiguous_eligible")) and r.get("t", 0) >= 7, ambiguous_metric_specs()),
    }
    for pop, recs in pops.items():
        bm = blocks_for_pop(recs)
        popout = {}
        for scope, (flt, specs) in scopes.items():
            popout[scope] = bootstrap_metrics(bm, specs, base_filter=flt, pairs=pairs, n_boot=BOOTSTRAP_N, rng_seed=BOOTSTRAP_SEED)
        # event-specific bootstrap (non-ambiguous plans; ambiguous separate above)
        evout = {}
        for plan in EVENT_PLANS:
            if plan == "ambiguous_swap":
                evout[plan] = bootstrap_metrics(bm, ambiguous_metric_specs(),
                                                base_filter=lambda r, p=plan: bool(r.get("ambiguous_eligible")) and r.get("plan") == p,
                                                pairs=pairs, n_boot=BOOTSTRAP_N, rng_seed=BOOTSTRAP_SEED)
            else:
                evout[plan] = bootstrap_metrics(bm, retrieval_metric_specs(),
                                                base_filter=lambda r, p=plan: bool(r.get("retrieval_eligible")) and r.get("plan") == p,
                                                pairs=pairs, n_boot=BOOTSTRAP_N, rng_seed=BOOTSTRAP_SEED)
        popout["events"] = evout
        boot["populations"][pop] = popout
    (outdir / "paired_bootstrap.json").write_text(json.dumps(boot, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print("[evaluate] wrote", outdir)
    print("[evaluate] pooled A/BmaxK6/CK6 primary rank1:",
          pooled.get("A", {}).get("primary_endpoint", {}).get("rank1"),
          pooled.get("B_max_K6", {}).get("primary_endpoint", {}).get("rank1"),
          pooled.get("C_K6", {}).get("primary_endpoint", {}).get("rank1"))
    print("[evaluate] track quality pooled:", {k: tq_all[k] for k in ("track_global_purity", "mixed_track_rate", "identity_break_rate", "tracker_recovery_correct_rate", "tracker_recovery_wrong_rate", "tracker_recovery_new_track_rate")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
