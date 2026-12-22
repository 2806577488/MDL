"""Metrics, aggregation and episode-level paired bootstrap for Q1-R2.6."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np

from .protocol import EVENT_PLANS, GAP_BUCKETS, K_VALUES, MIN_GAIN_PP, BOOTSTRAP_N, BOOTSTRAP_SEED


def _mean(vals):
    vals = list(vals)
    return float(np.mean(vals)) if vals else None


def retrieval_metrics(records: list[dict], *, filter_fn: Callable[[dict], bool] | None = None) -> dict:
    f = filter_fn or (lambda r: bool(r.get("retrieval_eligible")))
    sel = [r for r in records if f(r)]
    hard = [r for r in sel if r.get("hard")]
    return {
        "n": len(sel),
        "rank1": round(_mean(r["correct1"] for r in sel), 4) if sel else None,
        "rank2": round(_mean(r["correct2"] for r in sel), 4) if sel else None,
        "mrr": round(_mean(r["rr"] for r in sel), 4) if sel else None,
        "hard_n": len(hard),
        "hard_rank1": round(_mean(r["correct1"] for r in hard), 4) if hard else None,
        "hard_rank2": round(_mean(r["correct2"] for r in hard), 4) if hard else None,
        "hard_mrr": round(_mean(r["rr"] for r in hard), 4) if hard else None,
        "true_identity_present_rate": round(_mean(r["true_identity_present"] for r in sel), 4) if sel else None,
        "candidate_count_mean": round(_mean(r["candidate_count"] for r in sel), 3) if sel else None,
        "usable_history_frames_mean": round(_mean(r["usable_history_frames_mean"] for r in sel), 3) if sel else None,
    }


def gap_breakdown(records: list[dict]) -> dict:
    out = {}
    for bucket in GAP_BUCKETS:
        sel = [r for r in records if r.get("recovery_eligible") and r.get("gap_bucket") == bucket]
        out[bucket] = retrieval_metrics(sel, filter_fn=lambda r: True) if sel else {"n": 0, "rank1": None, "rank2": None, "mrr": None, "hard_n": 0, "hard_rank1": None}
    return out


def recovery_metrics(records: list[dict], plan: str | None = None) -> dict:
    def f(r):
        return bool(r.get("recovery_eligible")) and (plan is None or r.get("plan") == plan)
    return retrieval_metrics(records, filter_fn=f)


def clear_uncertainty_metrics(records: list[dict]) -> dict:
    sel = [r for r in records if r.get("retrieval_eligible")]
    return {
        "n": len(sel),
        "stable_identity_coverage": round(_mean(r["forced_singleton"] for r in sel), 4) if sel else None,
        "true_in_output_coverage": round(_mean(r["candidate_retention"] for r in sel), 4) if sel else None,
        "wrong_confident_rate": round(_mean(r["wrong_confident"] for r in sel), 4) if sel else None,
        "wrong_identity_inclusion_rate": round(_mean(r["wrong_inclusion"] for r in sel), 4) if sel else None,
        "out_identity_count_mean": round(_mean(r["out_id_count"] for r in sel), 3) if sel else None,
    }


def ambiguity_metrics(records: list[dict], *, t_mode: str | None = None) -> dict:
    sel = [r for r in records if r.get("ambiguous_eligible")]
    if t_mode == "reappearance":
        sel = [r for r in sel if int(r.get("t", -1)) == 6]
    elif t_mode == "follow_up":
        sel = [r for r in sel if int(r.get("t", -1)) >= 7]
    return {
        "n": len(sel),
        "forced_unique_identity_rate": round(_mean(r["forced_singleton"] for r in sel), 4) if sel else None,
        "multi_candidate_retention_rate": round(_mean(r["candidate_retention"] for r in sel), 4) if sel else None,
        "uncertainty_coverage_mean": round(_mean(r["uncertainty_coverage"] for r in sel), 4) if sel else None,
        "wrong_confident_rate": round(_mean(r["wrong_confident"] for r in sel), 4) if sel else None,
        "out_identity_count_mean": round(_mean(r["out_id_count"] for r in sel), 3) if sel else None,
        "out_track_count_mean": round(_mean(r["out_track_count"] for r in sel), 3) if sel else None,
    }


def summarize_records(records: list[dict]) -> dict:
    """Group by method/K/aggregate and report primary/recovery/hard/event/uncertainty/ambiguity."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["method"], int(r["K"]), r["aggregate"])].append(r)
    out = {}
    for (method, k, agg), recs in sorted(groups.items()):
        method_id = "A" if method == "A" else f"{method}_K{k}"
        ev = {}
        for plan in EVENT_PLANS:
            if plan == "ambiguous_swap":
                ev[plan] = {"retrieval": {"n": 0}, "ambiguity": ambiguity_metrics([r for r in recs if r["plan"] == plan])}
            else:
                pr = [r for r in recs if r["plan"] == plan]
                ev[plan] = {"retrieval": retrieval_metrics(pr), "recovery": recovery_metrics(pr), "hard": retrieval_metrics(pr, filter_fn=lambda r: bool(r.get("retrieval_eligible") and r.get("hard"))),
                            "uncertainty_clear": clear_uncertainty_metrics(pr)}
        out[method_id] = {
            "method": method, "K": k, "aggregate": agg,
            "primary_endpoint": retrieval_metrics(recs),
            "recovery_endpoint": recovery_metrics(recs),
            "full_occlusion_recovery": recovery_metrics(recs, "full_occlusion"),
            "leave_return_recovery": recovery_metrics(recs, "leave_return"),
            "gap_breakdown": gap_breakdown(recs),
            "hard_primary": retrieval_metrics(recs, filter_fn=lambda r: bool(r.get("retrieval_eligible") and r.get("hard"))),
            "uncertainty_clear": clear_uncertainty_metrics(recs),
            "ambiguity_all_post_gap": ambiguity_metrics(recs),
            "ambiguity_reappearance_t6": ambiguity_metrics(recs, t_mode="reappearance"),
            "ambiguity_follow_up_t7_8": ambiguity_metrics(recs, t_mode="follow_up"),
            "events": ev,
            "history_missing_rate": round(_mean(1.0 if not r["true_identity_present"] else 0.0 for r in recs if r.get("retrieval_eligible")), 4)
            if any(r.get("retrieval_eligible") for r in recs) else None,
        }
    return out


def _episode_matrices(records_by_method: dict[str, list[dict]], metric_specs: dict[str, tuple[Callable, Callable]],
                      base_filter: Callable[[dict], bool] | None = None, strata: dict[str, list[str]] | None = None):
    """Return per-method per-episode numerator/denominator matrices and episode strata."""
    base_filter = base_filter or (lambda r: True)
    ep_keys = sorted({r["episode_key"] for recs in records_by_method.values() for r in recs if base_filter(r)})
    if not ep_keys:
        return {}, [], {}, list(metric_specs)
    if strata is None:
        strata = defaultdict(list)
        for ep in ep_keys:
            seed = ep.split(":")[0]
            strata[seed].append(ep)
        strata = dict(strata)
    else:
        strata = {s: [ep for ep in eps if ep in set(ep_keys)] for s, eps in strata.items()}
    ep_index = {ep: i for i, ep in enumerate(ep_keys)}
    metric_names = list(metric_specs)
    mats = {}
    for method, recs in records_by_method.items():
        nums = np.zeros((len(ep_keys), len(metric_names)), dtype=np.float64)
        dens = np.zeros((len(ep_keys), len(metric_names)), dtype=np.float64)
        for r in recs:
            if not base_filter(r) or r["episode_key"] not in ep_index:
                continue
            i = ep_index[r["episode_key"]]
            for mi, name in enumerate(metric_names):
                nf, df = metric_specs[name]
                nums[i, mi] += float(nf(r)); dens[i, mi] += float(df(r))
        mats[method] = (nums, dens)
    return mats, ep_keys, strata, metric_names


def bootstrap_metrics(records_by_method: dict[str, list[dict]],
                      metric_specs: dict[str, tuple[Callable, Callable]],
                      *, base_filter: Callable[[dict], bool] | None = None,
                      pairs: list[tuple[str, str]] | None = None,
                      n_boot: int = BOOTSTRAP_N, rng_seed: int = BOOTSTRAP_SEED,
                      seed_strata: bool = True) -> dict:
    """Episode-cluster paired bootstrap (resample episodes within each seed; same draws for all methods)."""
    mats, ep_keys, strata, metric_names = _episode_matrices(records_by_method, metric_specs, base_filter)
    if not ep_keys:
        return {"n_boot": n_boot, "rng_seed": rng_seed, "point": {}, "ci95": {}, "pairwise_differences": {}}
    if not seed_strata:
        strata = {"all": list(ep_keys)}
    # point estimates from original records
    point = {}
    for method, recs in records_by_method.items():
        sel = [r for r in recs if (base_filter or (lambda x: True))(r)]
        point[method] = {}
        for name in metric_names:
            nf, df = metric_specs[name]
            num = sum(float(nf(r)) for r in sel); den = sum(float(df(r)) for r in sel)
            point[method][name] = (num / den) if den > 0 else None
    rng = np.random.default_rng(int(rng_seed))
    ep_index = {ep: i for i, ep in enumerate(ep_keys)}
    # pre-generate shared episode draw index arrays [n_boot, n_episodes]
    draws = np.zeros((n_boot, len(ep_keys)), dtype=np.int64)
    for b in range(n_boot):
        idx = []
        for seed, eps in strata.items():
            if not eps:
                continue
            chosen = rng.choice(len(eps), size=len(eps), replace=True)
            idx.extend(ep_index[eps[int(c)]] for c in chosen)
        draws[b, :len(idx)] = idx
        if len(idx) < len(ep_keys):
            draws[b, len(idx):] = idx[0] if idx else 0
    samples = {method: {name: np.full(n_boot, np.nan) for name in metric_names} for method in records_by_method}
    for method, (nums, dens) in mats.items():
        for b in range(n_boot):
            inds = draws[b]
            nsum = nums[inds].sum(axis=0); dsum = dens[inds].sum(axis=0)
            for mi, name in enumerate(metric_names):
                samples[method][name][b] = (nsum[mi] / dsum[mi]) if dsum[mi] > 0 else np.nan
    ci = {m: {name: [float(np.nanpercentile(samples[m][name], 2.5)), float(np.nanpercentile(samples[m][name], 97.5))]
              for name in metric_names} for m in samples}
    pair_diff = {}
    for a, b in (pairs or []):
        if a not in samples or b not in samples:
            continue
        pair_diff[f"{a}_minus_{b}"] = {}
        for name in metric_names:
            d = samples[a][name] - samples[b][name]
            diff_pt = (point[a][name] - point[b][name]) if point[a][name] is not None and point[b][name] is not None else None
            pair_diff[f"{a}_minus_{b}"][name] = {
                "point_diff": round(float(diff_pt), 5) if diff_pt is not None else None,
                "point_diff_pp": round(float(diff_pt) * 100.0, 3) if diff_pt is not None else None,
                "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                "ci95_pp": [float(np.nanpercentile(d, 2.5) * 100.0), float(np.nanpercentile(d, 97.5) * 100.0)],
                "n_boot": n_boot,
            }
    return {"n_boot": n_boot, "rng_seed": rng_seed, "strata": {s: len(v) for s, v in strata.items()},
            "point": point, "ci95": ci, "pairwise_differences": pair_diff,
            "episode_keys": ep_keys, "metric_names": metric_names}


def retrieval_metric_specs():
    return {"rank1": (lambda r: 1.0 if r["correct1"] else 0.0, lambda r: 1.0),
            "rank2": (lambda r: 1.0 if r["correct2"] else 0.0, lambda r: 1.0),
            "mrr": (lambda r: float(r["rr"]), lambda r: 1.0),
            "hard_rank1": (lambda r: 1.0 if (r.get("hard") and r["correct1"]) else 0.0,
                           lambda r: 1.0 if r.get("hard") else 0.0)}


def ambiguous_metric_specs():
    return {"forced_unique": (lambda r: 1.0 if r["forced_singleton"] else 0.0, lambda r: 1.0),
            "multi_candidate_retention": (lambda r: 1.0 if r["candidate_retention"] else 0.0, lambda r: 1.0),
            "uncertainty_coverage": (lambda r: float(r["uncertainty_coverage"]), lambda r: 1.0),
            "wrong_confident": (lambda r: 1.0 if r["wrong_confident"] else 0.0, lambda r: 1.0)}


def clear_uncertainty_metric_specs():
    return {"stable_identity_coverage": (lambda r: 1.0 if r["forced_singleton"] else 0.0, lambda r: 1.0),
            "true_in_output_coverage": (lambda r: 1.0 if r["candidate_retention"] else 0.0, lambda r: 1.0),
            "wrong_confident": (lambda r: 1.0 if r["wrong_confident"] else 0.0, lambda r: 1.0),
            "wrong_identity_inclusion": (lambda r: 1.0 if r["wrong_inclusion"] else 0.0, lambda r: 1.0)}
