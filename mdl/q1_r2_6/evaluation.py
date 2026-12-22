"""Independent Oracle-side evaluation for Q1-R2.6.

This is the only module that maps opaque track keys/predictions to true
identities, plans, hard twins, visibility gaps and ambiguous allowed identities.
It is never called by Matcher/HistoryBuilder.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any

import numpy as np

from .oracle_observation import EpisodeObservationData
from .history_builder import HistoryBuildResult, QueryInput
from .protocol import K_VALUES, PRIMARY_K, RECOVERY_PLANS, GAP_BUCKETS, TAU_COSINE, TAU_FUSED


def _majority_id(ids: list[int]) -> int | None:
    if not ids:
        return None
    cnt = Counter(ids)
    best = max(cnt.values())
    tied = [i for i, c in cnt.items() if c == best]
    if len(tied) == 1:
        return int(tied[0])
    return int(ids[-1])  # tie -> most recent observation's true identity


def _rank_true(scores: dict[str, float], cand_majority: dict[str, int], true_id: int) -> tuple[int | None, str | None]:
    order = sorted(scores.keys(), key=lambda k: (-float(scores[k]), k))
    top = order[0] if order else None
    for idx, key in enumerate(order):
        if cand_majority.get(key) == int(true_id):
            return idx + 1, top
    return None, top


def _gap_bucket(gap: int) -> str:
    if gap <= 1:
        return "1"
    if gap == 2:
        return "2"
    if gap == 3:
        return "3"
    return "4+"


def _episode_meta_map(dataset: list[EpisodeObservationData]):
    meta = {}; ledger = {}
    for ep in dataset:
        meta[(ep.seed, ep.index)] = ep.episode_oracle
        ledger.update(ep.ledger)
    return meta, ledger


def evaluate_seed(dataset: list[EpisodeObservationData], hist: HistoryBuildResult,
                  predictions: list[dict], *, seed: int) -> dict:
    """Return per-prediction oracle-side records, track quality, and aggregate metrics."""
    meta, ledger = _episode_meta_map(dataset)
    obs_to_track = {}
    for key, obs_ids in hist.track_obs_ids.items():
        for oid in obs_ids:
            obs_to_track[oid] = key
    by_qid = {q.query_id: q for q in hist.queries}
    # -------- per-query/prediction evaluation records --------
    records: list[dict] = []
    for p in predictions:
        qid = p["query_id"]
        q = by_qid.get(qid)
        if q is None:
            continue
        obs_id = hist.query_obs_id[qid]
        led = ledger[obs_id]
        true_id = int(led["true_track_id"]); plan = str(led["plan"]); ep_meta = meta[(led["seed"], led["index"])]
        t = int(q.t)
        vis = ep_meta["visibility"].get(str(true_id), {})
        vis_times = sorted(int(tt) for tt, vv in vis.items() if int(vv) >= 12)
        primary = False; gap = 0
        if t in vis_times:
            idx = vis_times.index(t)
            if idx > 0:
                prev_t = vis_times[idx - 1]
                if t - prev_t > 1:
                    primary = True; gap = int(t - prev_t - 1)
        gap_bucket = _gap_bucket(gap) if primary else None
        ambiguous_post = bool(plan == "ambiguous_swap" and t >= 6)
        # hard twins from Oracle initial appearance (evaluator only)
        init = ep_meta["initial_objects"]
        cur_init = init.get(str(true_id), {})
        cur_app = (cur_init.get("shape"), cur_init.get("color"), round(float(cur_init.get("radius", -1)), 3))
        hard = any((k != str(true_id) and (o.get("shape"), o.get("color"), round(float(o.get("radius", -1)), 3)) == cur_app)
                   for k, o in init.items())
        # snapshot candidate track majority true identities (before query)
        snap = hist.query_candidate_obs_ids.get(qid, {})
        cand_majority = {}
        cand_counts = {}
        for ckey, obs_ids in snap.items():
            ids = [int(ledger[o]["true_track_id"]) for o in obs_ids if o in ledger]
            cand_majority[ckey] = _majority_id(ids)
            cand_counts[ckey] = len(ids)
        candidate_count = len(cand_majority)
        true_present = any(v == true_id for v in cand_majority.values())
        usable_mean = float(np.mean(list(cand_counts.values()))) if cand_counts else 0.0
        scores = {k: float(v) for k, v in p.get("scores", {}).items() if k in cand_majority}
        top_key = p.get("top_key")
        rank_true, top_by_scores = _rank_true(scores, cand_majority, true_id)
        if top_key not in cand_majority:
            top_key = top_by_scores if top_by_scores in cand_majority else None
        out_track_keys = [k for k in p.get("output_track_keys", []) if k in cand_majority]
        out_ids = sorted({int(cand_majority[k]) for k in out_track_keys if cand_majority[k] is not None})
        # allowed identity hypotheses, evaluator only
        if ambiguous_post:
            allowed_ids = sorted({int(o["track_id"]) for o in init.values()})
        else:
            allowed_ids = [true_id]
        allowed_set = set(allowed_ids)
        out_set = set(out_ids)
        forced_singleton = (len(out_set) == 1)
        candidate_retention = bool(allowed_set.issubset(out_set))
        unc_coverage = float(len(allowed_set & out_set) / max(len(allowed_set), 1))
        wrong_confident = bool(forced_singleton and len(out_set) == 1 and next(iter(out_set)) not in allowed_set)
        true_in_output = bool(true_id in out_set)
        wrong_inclusion = bool(any(x != true_id for x in out_set)) if not ambiguous_post else bool(any(x not in allowed_set for x in out_set))
        retrieval_eligible = bool((not ambiguous_post) and plan != "ambiguous_swap" and candidate_count >= 2)
        recovery_eligible = bool(retrieval_eligible and primary and plan in RECOVERY_PLANS)
        ambiguous_eligible = bool(ambiguous_post and candidate_count >= 2)
        rec = {
            "query_id": qid, "episode_id": led.get("episode_id", ""), "seed": int(seed), "index": int(led["index"]),
            "episode_key": f"{int(seed)}:{int(led['index'])}", "t": t, "plan": plan,
            "primary_reappearance": bool(primary), "gap_steps": int(gap), "gap_bucket": gap_bucket,
            "hard": bool(hard), "ambiguous_post": bool(ambiguous_post),
            "method": p["method"], "K": int(p["K"]), "aggregate": p["aggregate"],
            "candidate_count": int(candidate_count), "usable_history_frames_mean": round(usable_mean, 4),
            "true_track_id": int(true_id), "true_identity_present": bool(true_present),
            "retrieval_eligible": retrieval_eligible, "recovery_eligible": recovery_eligible,
            "ambiguous_eligible": ambiguous_eligible,
            "rank_true": (int(rank_true) if rank_true is not None else None),
            "correct1": bool(rank_true == 1), "correct2": bool(rank_true is not None and rank_true <= 2),
            "rr": (1.0 / float(rank_true)) if rank_true is not None else 0.0,
            "top_key": top_key, "out_track_keys": sorted(out_track_keys), "out_identity_ids": out_ids,
            "out_track_count": len(out_track_keys), "out_id_count": len(out_ids),
            "forced_singleton": bool(forced_singleton), "candidate_retention": bool(candidate_retention),
            "uncertainty_coverage": round(unc_coverage, 5), "wrong_confident": bool(wrong_confident),
            "true_in_output": bool(true_in_output), "wrong_inclusion": bool(wrong_inclusion),
            "scores": {k: round(float(v), 6) for k, v in sorted(scores.items())},
        }
        records.append(rec)

    # -------- history-track quality (independent Oracle scoring) --------
    track_quality_rows = []
    global_obs = 0; global_pure = 0
    track_purities = []; mixed_tracks = 0; n_tracks = 0
    break_count = 0; consecutive_pairs = 0
    tracker_correct = 0; tracker_wrong = 0; tracker_new = 0; tracker_events = 0
    for ep in dataset:
        ep_trk = {"tracker_reappearance_events": 0, "tracker_recovery_correct": 0,
                  "tracker_recovery_wrong": 0, "tracker_recovery_new_track": 0}
        # per-track true identity list
        trk_ids = {}
        ep_tracks = [tr for tr in hist.tracks if tr.observations and tr.observations[0].obs_id in ep.ledger]
        for tr in ep_tracks:
            ids = [int(ledger[o.obs_id]["true_track_id"]) for o in tr.observations if o.obs_id in ledger]
            if not ids:
                continue
            cnt = Counter(ids); best = max(cnt.values()); maj = max(cnt, key=lambda x: (cnt[x], x))
            purity = best / len(ids)
            trk_ids[tr.key] = {"ids": ids, "purity": float(purity), "majority": int(maj), "n": len(ids)}
            global_obs += len(ids); global_pure += best
            track_purities.append(float(purity)); n_tracks += 1
            if len(set(ids)) > 1:
                mixed_tracks += 1
        ep_breaks = 0; ep_pairs = 0
        # map each observation -> track
        ep_obs_trk = {}
        for tr in ep_tracks:
            for o in tr.observations:
                if o.obs_id in ep.ledger:
                    ep_obs_trk[o.obs_id] = tr.key
        # per true ID chronological observations and track breaks
        by_id = defaultdict(list)
        for oid, led in ep.ledger.items():
            if oid in ep_obs_trk and int(led.get("seed", -1)) == ep.seed and int(led.get("index", -1)) == ep.index:
                by_id[int(led["true_track_id"])].append((int(led["t"]), ep_obs_trk[oid], oid))
        for tid, lst in by_id.items():
            lst.sort()
            for a, b in zip(lst, lst[1:]):
                ep_pairs += 1
                if a[1] != b[1]:
                    ep_breaks += 1
        break_count += ep_breaks; consecutive_pairs += ep_pairs
        # tracker association after true complete-invisibility reappearance (evaluator)
        vis = ep.episode_oracle["visibility"]
        for tid_s, timeline in vis.items():
            tid = int(tid_s); sorted_vis = sorted(int(t) for t, v in timeline.items() if int(v) >= 12)
            for k in range(1, len(sorted_vis)):
                t_prev, t_cur = sorted_vis[k - 1], sorted_vis[k]
                if t_cur - t_prev <= 1:
                    continue
                tracker_events += 1; ep_trk["tracker_reappearance_events"] += 1
                # find detection observation for (true object, t_cur)
                cur_obs = [oid for oid, led in ep.ledger.items() if int(led.get("seed", -1)) == ep.seed
                           and int(led.get("index", -1)) == ep.index and int(led["true_track_id"]) == tid and int(led["t"]) == t_cur]
                if not cur_obs:
                    tracker_new += 1; ep_trk["tracker_recovery_new_track"] += 1; continue
                oid = cur_obs[0]; trk = ep_obs_trk.get(oid)
                if trk is None:
                    tracker_new += 1; ep_trk["tracker_recovery_new_track"] += 1; continue
                # majority identity of this track BEFORE query
                pre = []
                for t2, k2, o2 in by_id.get(tid, []):
                    pass
                tr_obs = []
                for tr in ep_tracks:
                    if tr.key == trk:
                        tr_obs = [o.obs_id for o in tr.observations if o.t < t_cur]
                        break
                pre_ids = [int(ep.ledger[o]["true_track_id"]) for o in tr_obs if o in ep.ledger]
                if not pre_ids:
                    tracker_new += 1; ep_trk["tracker_recovery_new_track"] += 1
                elif _majority_id(pre_ids) == tid:
                    tracker_correct += 1; ep_trk["tracker_recovery_correct"] += 1
                else:
                    tracker_wrong += 1; ep_trk["tracker_recovery_wrong"] += 1
        track_quality_rows.append({
            "episode_key": f"{ep.seed}:{ep.index}", "plan": ep.episode_oracle["plan"],
            "track_purity_mean": round(float(np.mean([v["purity"] for v in trk_ids.values()])), 4) if trk_ids else None,
            "track_global_purity": round(float(sum(Counter(v["ids"]).most_common(1)[0][1] for v in trk_ids.values()) / max(sum(v["n"] for v in trk_ids.values()), 1)), 4) if trk_ids else None,
            "mixed_tracks": sum(1 for v in trk_ids.values() if len(set(v["ids"])) > 1),
            "n_tracks": len(trk_ids), "n_observations": int(sum(v["n"] for v in trk_ids.values())),
            "identity_breaks": int(ep_breaks), "consecutive_pairs": int(ep_pairs), **ep_trk,
        })
    track_quality = {
        "format": "mdl-q1-r2.6-track-quality-v1", "seed": int(seed),
        "n_tracks": int(n_tracks), "n_observations": int(global_obs),
        "track_global_purity": round(float(global_pure / max(global_obs, 1)), 4),
        "track_purity_mean": round(float(np.mean(track_purities)), 4) if track_purities else None,
        "mixed_track_rate": round(float(mixed_tracks / max(n_tracks, 1)), 4),
        "identity_breaks": int(break_count), "consecutive_identity_pairs": int(consecutive_pairs),
        "identity_break_rate": round(float(break_count / max(consecutive_pairs, 1)), 4) if consecutive_pairs else None,
        "tracker_reappearance_events": int(tracker_events),
        "tracker_recovery_correct": int(tracker_correct), "tracker_recovery_wrong": int(tracker_wrong),
        "tracker_recovery_new_track": int(tracker_new),
        "tracker_recovery_correct_rate": round(float(tracker_correct / max(tracker_events, 1)), 4) if tracker_events else None,
        "tracker_recovery_wrong_rate": round(float(tracker_wrong / max(tracker_events, 1)), 4) if tracker_events else None,
        "tracker_recovery_new_track_rate": round(float(tracker_new / max(tracker_events, 1)), 4) if tracker_events else None,
        "per_episode": track_quality_rows,
    }
    return {"seed": int(seed), "records": records, "track_quality": track_quality}


def query_meta_rows(hist: HistoryBuildResult, dataset: list[EpisodeObservationData]) -> list[dict]:
    """Oracle-side query metadata rows (for audit/evaluation; not Matcher input)."""
    meta, ledger = _episode_meta_map(dataset)
    out = []
    for q in hist.queries:
        oid = hist.query_obs_id[q.query_id]; led = ledger[oid]
        tid = int(led["true_track_id"]); plan = str(led["plan"]); epm = meta[(led["seed"], led["index"])]
        vis = sorted(int(tt) for tt, v in epm["visibility"].get(str(tid), {}).items() if int(v) >= 12)
        primary = False; gap = 0
        if q.t in vis:
            idx = vis.index(q.t)
            if idx > 0 and q.t - vis[idx - 1] > 1:
                primary = True; gap = int(q.t - vis[idx - 1] - 1)
        init = epm["initial_objects"].get(str(tid), {})
        app = (init.get("shape"), init.get("color"), round(float(init.get("radius", -1)), 3))
        hard = any(k != str(tid) and (o.get("shape"), o.get("color"), round(float(o.get("radius", -1)), 3)) == app
                   for k, o in epm["initial_objects"].items())
        out.append({"query_id": q.query_id, "episode_key": f"{led['seed']}:{led['index']}", "seed": int(led["seed"]),
                    "index": int(led["index"]), "t": int(q.t), "plan": plan, "true_track_id": tid,
                    "primary_reappearance": bool(primary), "gap_steps": int(gap),
                    "gap_bucket": _gap_bucket(gap) if primary else None, "hard": bool(hard),
                    "ambiguous_post": bool(plan == "ambiguous_swap" and q.t >= 6),
                    "candidate_keys": [c.key for c in q.candidates],
                    "true_identity_in_candidates": any(
                        _majority_id([int(ledger[o]["true_track_id"]) for o in hist.query_candidate_obs_ids[q.query_id].get(c.key, [])]) == tid
                        for c in q.candidates)})
    return out
