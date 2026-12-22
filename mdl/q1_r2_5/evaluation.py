"""Q1-R2.5 evaluator: region discovery, identity retrieval, tracking/occlusion, uncertainty.

All oracle access is confined to this evaluation module and is used only after a
method's candidates/embeddings have been produced from learner-visible frames.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from ..q1_r2_2.regions import _components, _crop_square, _open_close
from ..evaluation.metrics import adjusted_rand_index, linear_sum_assignment
from ..r1.perception import frames_to_tensor
from .env import generate_episode, scene_seed_table
from .protocol import (
    N_OBS, OBS_SIZE, MEMORY_AGE, TRACK_MATCH_THRESHOLD, TRACK_MOTION_WEIGHT, TRACK_MARGIN_THRESHOLD,
    MATCH_IOU_THRESHOLD, REGION_RECALL_IOU, OBJECT_MIN_VISIBLE_PIXELS, MAX_SLOTS, SLOT_K_TOTAL,
    PRIMARY_GROUPS,
)


def _norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / max(float(np.linalg.norm(x)), 1e-8)


def _assign(cost: np.ndarray):
    """Rectangular min-cost assignment pairs (row, col), dependency-free."""
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return []
    n, m = cost.shape
    if n <= m:
        cols = linear_sum_assignment(cost)
        return [(i, int(c)) for i, c in enumerate(cols)]
    cols = linear_sum_assignment(cost.T)
    return [(int(r), j) for j, r in enumerate(cols)]


def _greedy_iou_match(gt_masks, cand_masks, thr: float):
    """Greedy one-to-one matching by IoU; returns dict gt_index->cand_index."""
    pairs = []
    for gi, gm in enumerate(gt_masks):
        for ci, cm in enumerate(cand_masks):
            inter = int((gm & cm).sum()); union = int((gm | cm).sum())
            iou = inter / union if union else 0.0
            pairs.append((iou, gi, ci))
    pairs.sort(reverse=True)
    used_g, used_c, out = set(), set(), {}
    for iou, gi, ci in pairs:
        if iou < thr: break
        if gi in used_g or ci in used_c: continue
        used_g.add(gi); used_c.add(ci); out[gi] = ci
    return out


def ctf_multi_propose(frame: np.ndarray, *, tau: float = 25.0, min_area: int = 12, max_candidates: int = 4):
    """B: CTF-1 engineering prior, multi-component extension (reads visible pixels only)."""
    f = frame.astype(np.float32)
    border = np.concatenate([f[:2].reshape(-1, 3), f[-2:].reshape(-1, 3), f[:, :2].reshape(-1, 3), f[:, -2:].reshape(-1, 3)], axis=0)
    bg = np.median(border, axis=0)
    fg = np.abs(f - bg[None, None, :]).max(axis=2) > float(tau)
    fg = _open_close(fg)
    comps = [(m, a) for m, a in _components(fg) if a >= int(min_area)]
    comps.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _a in comps[:max_candidates]]


def _frame_tensor(frame):
    return torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float().unsqueeze(0) / 255.0


@torch.no_grad()
def extract_candidates(method: str, frame: np.ndarray, model, decoder, device: str, *,
                       C_model=None, oracle_objects=None) -> tuple[list[dict], np.ndarray]:
    """Return candidates + pixel-level cluster labels (0 background; 1..k candidate clusters)."""
    H = W = OBS_SIZE; cands: list[dict] = []; labels = np.zeros((H, W), dtype=np.int32)
    def add(mask, embed, conf, extra_state=None):
        mask = np.asarray(mask, dtype=bool); ys, xs = np.where(mask)
        if len(xs) == 0: return
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        st = {"cx": float(xs.mean()), "cy": float(ys.mean()), "area": int(len(xs)),
              "w": int(bbox[2] - bbox[0]), "h": int(bbox[3] - bbox[1])}
        if extra_state: st.update(extra_state)
        cands.append({"mask": mask, "embed": _norm(embed), "bbox": bbox, "confidence": float(conf), "state": st})
    if method == "A_global":
        x = frames_to_tensor(frame[None], device)
        h = model.features(x)[0].detach().cpu().numpy()  # C,5,5
        # fixed 2x2 grid: feature rows/cols split at 3 (40 px boundary on 80 image)
        for gi, (r0, r1) in enumerate(((0, 3), (3, 5))):
            for gj, (c0, c1) in enumerate(((0, 3), (3, 5))):
                k = gi * 2 + gj
                mask = np.zeros((H, W), dtype=bool); mask[gi * 40:(gi + 1) * 40, gj * 40:(gj + 1) * 40] = True
                emb = h[:, r0:r1, c0:c1].mean(axis=(1, 2))
                add(mask, emb, 1.0); labels[mask] = k + 1
    elif method in ("B_ctf1",):
        # A's encoder is used for the proposal crops; model is A model.
        masks = ctf_multi_propose(frame)
        for k, mask in enumerate(masks):
            crop = _crop_square(frame, mask, out_size=80, pad_scale=1.16)
            emb = model.encode(frames_to_tensor(crop[None], device))[0].detach().cpu().numpy()
            add(mask, emb, 1.0); labels[mask] = k + 1
    elif method == "C_oracle":
        if oracle_objects is None:
            raise ValueError("C_oracle requires evaluator oracle masks")
        for o in oracle_objects:
            if int(o["visible_pixels"]) < OBJECT_MIN_VISIBLE_PIXELS: continue
            mask = o["visible_mask"]
            crop = _crop_square(frame, mask, out_size=80, pad_scale=1.16)
            emb = C_model.encode(frames_to_tensor(crop[None], device))[0].detach().cpu().numpy()
            add(mask, emb, 1.0); labels[mask] = len(cands)
    elif method == "D_slots":
        x = _frame_tensor(frame).to(device)
        out = model.infer(x)
        attn = out["attn_up"][0].detach().cpu().numpy()
        arg = out["masks_argmax"][0].detach().cpu().numpy()
        slots = out["slots"][0].detach().cpu().numpy()
        labels = (arg + 1).astype(np.int32)
        for k in range(slots.shape[0]):
            mask = arg == k; area = int(mask.sum())
            if area < 4 or area > int(0.45 * H * W):
                continue
            conf = float(attn[k][mask].mean()) if area else 0.0
            add(mask, slots[k], conf, {"slot_index": int(k)})
    elif method == "D_motion":
        # D1: learned temporal-change objectness proposal; identity embedding from shared A encoder crop.
        if C_model is None or model is None:
            raise ValueError("D_motion requires A encoder and learned proposal model")
        x = _frame_tensor(frame).to(device)
        with torch.no_grad():
            prob = torch.sigmoid(C_model(x))[0, 0].detach().cpu().numpy()
        fg = _open_close(prob > 0.5)
        comps = [(m, int(m.sum())) for m in [m for m, _a in []]]  # placeholder for type clarity
        comps = [(m, a) for m, a in _components(fg) if a >= 12]
        comps.sort(key=lambda x: x[1], reverse=True)
        for k, (mask, area) in enumerate(comps[:4]):
            crop = _crop_square(frame, mask, out_size=80, pad_scale=1.16)
            emb = model.encode(frames_to_tensor(crop[None], device))[0].detach().cpu().numpy()
            add(mask, emb, float(prob[mask].mean())); labels[mask] = k + 1
    else:
        raise ValueError(method)
    return cands, labels


@dataclass
class Track:
    track_id: int
    embed: np.ndarray
    center: np.ndarray
    last_seen: int
    velocity: np.ndarray
    hits: int = 1


class OnlineTracker:
    """Offline-evaluation online matcher. Uses only candidate embeddings/masks/boxes and memory."""

    def __init__(self, margin_threshold: float = TRACK_MARGIN_THRESHOLD):
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.margin_threshold = float(margin_threshold)

    def update(self, t: int, cands: list[dict]) -> list[dict]:
        active = [tid for tid, tr in self.tracks.items() if t - tr.last_seen <= MEMORY_AGE]
        infos: list[dict | None] = [None] * len(cands)
        matched_c: set[int] = set()
        if active and cands:
            nT, nC = len(active), len(cands)
            cost = np.zeros((nT, nC), dtype=float)
            for i, tid in enumerate(active):
                tr = self.tracks[tid]
                gap = max(1, t - tr.last_seen)
                pred_center = tr.center + tr.velocity * gap
                for j, c in enumerate(cands):
                    sim = float(np.dot(tr.embed, c["embed"]))
                    cc = np.asarray([c["state"]["cx"], c["state"]["cy"]])
                    dist = float(np.linalg.norm(cc - pred_center))
                    cost[i, j] = (1.0 - sim) + TRACK_MOTION_WEIGHT * min(dist / 20.0, 2.0)
            pairs = _assign(cost)
            # accept only below gate
            accepted = [(i, j) for i, j in pairs if cost[i, j] <= TRACK_MATCH_THRESHOLD]
            for i, j in accepted:
                tid = active[i]; tr = self.tracks[tid]; c = cands[j]
                sims = []
                for other in active:
                    if other == tid: continue
                    sims.append((float(np.dot(self.tracks[other].embed, c["embed"])), other))
                sims.sort(reverse=True)
                best_sim = float(np.dot(tr.embed, c["embed"]))
                second_sim, second_tid = (sims[0] if sims else (best_sim - 1.0, None))
                margin = best_sim - second_sim
                if margin < self.margin_threshold and second_tid is not None:
                    status = "uncertain"; cand_ids = [tid, second_tid]
                else:
                    status = "stable"; cand_ids = [tid]
                infos[j] = {"track_id": tid, "status": status, "candidate_track_ids": cand_ids, "margin": float(margin)}
                cc = np.asarray([c["state"]["cx"], c["state"]["cy"]], dtype=np.float32)
                gap = max(1, t - tr.last_seen)
                tr.velocity = (cc - tr.center) / float(gap)
                tr.center = cc; tr.embed = _norm(0.8 * tr.embed + 0.2 * c["embed"]); tr.last_seen = t; tr.hits += 1
                matched_c.add(j)
        for j, c in enumerate(cands):
            if infos[j] is None:
                tid = self.next_id; self.next_id += 1
                center = np.asarray([c["state"]["cx"], c["state"]["cy"]], dtype=np.float32)
                self.tracks[tid] = Track(tid, c["embed"].copy(), center, t, np.zeros(2, dtype=np.float32))
                infos[j] = {"track_id": tid, "status": "unknown", "candidate_track_ids": [tid], "margin": None}
        return infos  # type: ignore


def _rank_auc(pos_scores, neg_scores):
    """Mann-Whitney AUC; no dependency on scipy."""
    pos = np.asarray(pos_scores, dtype=np.float64); neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0: return None
    allv = np.concatenate([pos, neg]); order = np.argsort(allv, kind="mergesort")
    sorted_vals = allv[order]
    # vectorized average ranks for ties
    uniq, inv, counts = np.unique(sorted_vals, return_inverse=True, return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    avg = starts + (counts + 1) / 2.0
    sorted_ranks = avg[inv]
    ranks = np.empty(len(allv), dtype=np.float64); ranks[order] = sorted_ranks
    rpos = ranks[:len(pos)].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _sample_pairs(samples, *, key_positive, key_negative, max_pairs: int = 30000, seed: int = 0):
    n = len(samples)
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if samples[i]["frame"] == samples[j]["frame"] and samples[i]["episode_id"] == samples[j]["episode_id"]:
                continue
            same = (samples[i]["episode_id"] == samples[j]["episode_id"] and samples[i]["gt_idx"] == samples[j]["gt_idx"])
            if same:
                if len(pos) < max_pairs: pos.append((i, j))
            elif key_negative(samples[i], samples[j]):
                if len(neg) < max_pairs: neg.append((i, j))
    # deterministic downsample if necessary
    if len(pos) > max_pairs: pos = [pos[k] for k in rng.choice(len(pos), max_pairs, replace=False)]
    if len(neg) > max_pairs: neg = [neg[k] for k in rng.choice(len(neg), max_pairs, replace=False)]
    return pos, neg


def _identity_metrics(samples, n_total_visible_objects: int):
    """samples: list of {episode_id, gt_idx, frame, t, embed, appearance}."""
    if not samples:
        return {"n_samples": 0, "coverage": 0.0, "rank1": None, "auroc": None, "hard_rank1": None, "hard_auroc": None, "same_minus_diff_cos": None}
    emb = np.stack([s["embed"] for s in samples], axis=0)
    sim = emb @ emb.T
    N = len(samples)
    ep_ids = np.array([s["episode_id"] for s in samples], dtype=object)
    frames = np.array([s["frame"] for s in samples], dtype=object)
    gt_ids = np.array([s["gt_idx"] for s in samples], dtype=int)
    twin = np.array([bool(s.get("parallel_twin", False)) for s in samples])
    same_ep = ep_ids[:, None] == ep_ids[None, :]
    same_frame = frames[:, None] == frames[None, :]
    same_gt = same_ep & (gt_ids[:, None] == gt_ids[None, :])
    base_mask = ~(same_ep & same_frame)
    np.fill_diagonal(base_mask, False)
    valid_mask = base_mask.copy()
    # rank-1 vectorized (set invalid entries -inf)
    s_v = np.where(valid_mask, sim, -np.inf)
    nn = np.argmax(s_v, axis=1)
    valid_q = valid_mask.any(axis=1)
    correct = (same_gt[np.arange(N), nn] & valid_q).sum()
    # hard / parallel-twin queries: gallery only samples flagged as parallel twins
    hard_mask = valid_mask & twin[None, :]
    s_h = np.where(hard_mask, sim, -np.inf)
    nh = np.argmax(s_h, axis=1)
    hard_q = twin & hard_mask.any(axis=1)
    hard_correct = (same_gt[np.arange(N), nh] & hard_q).sum()
    # random deterministic pairs (vectorized) for AUROC; avoids O(N^2) Python loops
    rng = np.random.default_rng(7)
    def sample_scores(max_pairs=25000):
        n_pairs = min(max_pairs, N * (N - 1) // 2)
        if n_pairs <= 0: return [], []
        ii = rng.integers(0, N, size=n_pairs * 2); jj = rng.integers(0, N, size=n_pairs * 2)
        keep = (ii != jj) & (~(same_ep[ii, jj] & same_frame[ii, jj]))
        ii, jj = ii[keep][:n_pairs], jj[keep][:n_pairs]
        pos = same_gt[ii, jj]
        scores = sim[ii, jj]
        return scores[pos], scores[~pos]
    pos_scores_all, neg_scores_all = sample_scores(30000)
    auroc = _rank_auc(pos_scores_all, neg_scores_all)
    same_minus_diff = (float(np.mean(pos_scores_all)) - float(np.mean(neg_scores_all))) if len(pos_scores_all) and len(neg_scores_all) else None
    # hard AUROC: different instances with the same initial appearance tuple
    apps = np.empty(N, dtype=object)
    apps[:] = [s["appearance"] for s in samples]
    same_app = apps[:, None] == apps[None, :]
    hard_neg_mask = (~same_gt) & same_app & base_mask
    # sample hard negatives from available pairs (bounded)
    neg_idx = np.argwhere(hard_neg_mask)
    if len(neg_idx) > 30000:
        neg_idx = neg_idx[rng.choice(len(neg_idx), 30000, replace=False)]
    hard_neg_scores = sim[neg_idx[:, 0], neg_idx[:, 1]] if len(neg_idx) else np.array([])
    hard_pos_mask = same_gt & base_mask
    pos_idx = np.argwhere(hard_pos_mask)
    if len(pos_idx) > 30000:
        pos_idx = pos_idx[rng.choice(len(pos_idx), 30000, replace=False)]
    hard_pos_scores = sim[pos_idx[:, 0], pos_idx[:, 1]] if len(pos_idx) else np.array([])
    hard_auc = _rank_auc(hard_pos_scores, hard_neg_scores)
    return {
        "n_samples": N, "coverage": round(N / max(n_total_visible_objects, 1), 4),
        "rank1": round(float(correct) / max(int(valid_q.sum()), 1), 4), "auroc": round(auroc, 4) if auroc is not None else None,
        "hard_rank1": round(float(hard_correct) / max(int(hard_q.sum()), 1), 4) if int(hard_q.sum()) else None,
        "hard_auroc": round(hard_auc, 4) if hard_auc is not None else None,
        "same_minus_diff_cos": round(same_minus_diff, 5) if same_minus_diff is not None else None,
        "n_valid_rank1_queries": int(valid_q.sum()), "n_parallel_twin_queries": int(hard_q.sum()),
        "hard_pos_pairs": int(len(pos_idx)), "hard_neg_pairs": int(len(neg_idx)),
    }


def evaluate_method_on_seed(method: str, model, decoder, seed: int, split: str, device: str, *,
                            C_model=None, progress_print: bool = True) -> dict:
    """Run all candidate-based metrics on validation episodes (or test when explicitly authorized)."""
    seeds = scene_seed_table(seed)[split]
    region = Counter(); n_gt_total = 0; ari_vals = []
    group_region = defaultdict(Counter); group_samples = defaultdict(list)
    samples = []; raw_samples = []
    clear_object_frames = 0; stable_clear = 0; wrong_stable_clear = 0
    amb_object_frames = 0; amb_forced_stable = 0; amb_retained = 0
    id_switch_pairs = 0; id_switches = 0
    reappear_events = 0; history_correct = 0; appearance_correct = 0
    # raw pixels are collected independently of method candidates (evaluator-only baseline)
    for ep_i, ep_seed in enumerate(seeds):
        ep = generate_episode(int(ep_seed), split, ep_i)
        tracker = OnlineTracker()
        # per-episode records keyed by frame t and gt object index
        records_by_t = {}
        raw_by_t = {}
        gallery = []  # prior candidate records (for appearance-only retrieval)
        for t in range(N_OBS):
            frame = ep["frames"][t]; truth = ep["oracle"]["truth"][t]["objects"]
            visible_gt = [o for o in truth if int(o["visible_pixels"]) >= OBJECT_MIN_VISIBLE_PIXELS]
            n_gt_total += len(visible_gt)
            cands, labels = extract_candidates(method, frame, model, decoder, device, C_model=C_model, oracle_objects=truth if method == "C_oracle" else None)
            track_infos = tracker.update(t, cands)
            gt_masks = [o["visible_mask"] for o in visible_gt]
            cand_masks = [c["mask"] for c in cands]
            # region metrics (best IoU per GT, recall@0.5, precision/recall at best, FG/BG)
            if visible_gt:
                best_ious = []
                for gi, gm in enumerate(gt_masks):
                    inter_i = [(int((gm & cm).sum()) / max(int((gm | cm).sum()), 1), ci) for ci, cm in enumerate(cand_masks)]
                    bi, bci = max(inter_i) if inter_i else (0.0, None)
                    best_ious.append(bi)
                    if bci is not None:
                        inter = int((gm & cand_masks[bci]).sum()); union = int((gm | cand_masks[bci]).sum())
                        region["best_precision_sum"] += inter / max(int(cand_masks[bci].sum()), 1)
                        region["best_recall_sum"] += inter / max(int(gm.sum()), 1)
                    else:
                        region["best_precision_sum"] += 0.0; region["best_recall_sum"] += 0.0
                region["n_gt"] += len(visible_gt)
                region["recall_sum"] += sum(1.0 for v in best_ious if v >= REGION_RECALL_IOU)
                region["best_iou_sum"] += sum(best_ious)
                pred_fg = np.zeros((OBS_SIZE, OBS_SIZE), dtype=bool)
                for cm in cand_masks: pred_fg |= cm
                gt_fg = np.zeros_like(pred_fg)
                for gm in gt_masks: gt_fg |= gm
                region["fg_bg_correct"] += int((pred_fg == gt_fg).sum())
                region["fg_bg_total"] += int(pred_fg.size)
                grp = ep["oracle"]["plan"]
                group_region[grp]["n_gt"] += len(visible_gt)
                group_region[grp]["recall_sum"] += sum(1.0 for v in best_ious if v >= REGION_RECALL_IOU)
                group_region[grp]["best_iou_sum"] += sum(best_ious)
            # ARI on a deterministic subset of frames (every 3rd frame starting at t=1)
            if t % 3 == 1:
                gt_labels = np.zeros((OBS_SIZE, OBS_SIZE), dtype=np.int32)
                for gi, gm in enumerate(gt_masks): gt_labels[gm] = gi + 1
                ari_vals.append(float(adjusted_rand_index(labels.reshape(-1).tolist(), gt_labels.reshape(-1).tolist())))
            # candidate matches to GT (IoU >= 0.30)
            # A_global has no object proposal: for identity/representation comparison only,
            # map each visible GT object to the overlapping fixed grid cell (no min IoU).
            # Region discovery of A is still scored as recall@0.5 / mean best IoU (0 here).
            match_threshold = 0.0 if method == "A_global" else MATCH_IOU_THRESHOLD
            matches = _greedy_iou_match(gt_masks, cand_masks, match_threshold)
            recs = {}
            for gi, o in enumerate(visible_gt):
                ci = matches.get(gi, None)
                matched = ci is not None
                tid = track_infos[ci]["track_id"] if matched else None
                status = track_infos[ci]["status"] if matched else None
                cand_tracks = track_infos[ci]["candidate_track_ids"] if matched else []
                emb = cands[ci]["embed"] if matched else None
                state = cands[ci]["state"] if matched else None
                # appearance key for hard pairs (from oracle initial appearance: original shape/color/radius)
                init = next((x for x in ep["oracle"]["objects_initial"] if int(x["track_id"]) == int(o["track_id"])), None)
                ap = (str(init["shape"]), str(init["color"]), round(float(init["radius"]), 2)) if init is not None else (o["shape"], o["color"], round(float(o["radius"]), 2))
                rec = {"t": t, "frame": t, "episode_id": ep["episode_id"], "gt_idx": gi, "track_id_oracle": int(o["track_id"]),
                       "appearance": ap, "matched": bool(matched), "track_id": tid, "status": status,
                       "candidate_track_ids": cand_tracks, "embed": emb, "state": state,
                       "bbox": o.get("bbox"), "visible_pixels": int(o["visible_pixels"]), "full_pixels": int(o["full_pixels"])}
                recs[gi] = rec
                if matched:
                    smp = {"episode_id": ep["episode_id"], "gt_idx": gi, "frame": f"{ep['episode_id']}:{t}", "t": t,
                           "embed": emb, "appearance": ap, "parallel_twin": self_twin(ep, o), "plan": ep["oracle"]["plan"]}
                    samples.append(smp); group_samples[ep["oracle"]["plan"]].append(smp)
                # raw pixel baseline sample (oracle crop, evaluation-only)
                crop16 = _crop_square(frame, o["visible_mask"], out_size=16, pad_scale=1.16)
                raw_samples.append({"episode_id": ep["episode_id"], "gt_idx": gi, "frame": f"{ep['episode_id']}:{t}", "t": t,
                                    "embed": _norm(crop16.astype(np.float32).reshape(-1) / 255.0), "appearance": ap,
                                    "parallel_twin": self_twin(ep, o)})
            records_by_t[t] = recs
            raw_by_t[t] = visible_gt
        # ---- episode-level metrics: ID switches, clear/ambiguous status, reappearance recovery
        plan = ep["oracle"]["plan"]
        # clear-case majority identity per track (only non-ambiguous frames)
        track_majority = {}
        if plan != "ambiguous_swap":
            counts = defaultdict(Counter)
            for t, recs in records_by_t.items():
                for gi, rec in recs.items():
                    if rec["matched"] and rec["status"] == "stable":
                        counts[rec["track_id"]][(rec["episode_id"], gi)] += 1
            track_majority = {tid: c.most_common(1)[0][0] for tid, c in counts.items() if c}
        for t in range(N_OBS):
            recs = records_by_t[t]
            for gi, rec in recs.items():
                matched = rec["matched"]
                if plan == "ambiguous_swap":
                    if t >= 2:
                        amb_object_frames += 1
                        if matched and rec["status"] == "stable": amb_forced_stable += 1
                        if matched and rec["status"] == "uncertain" and len(rec["candidate_track_ids"]) >= 2: amb_retained += 1
                else:
                    clear_object_frames += 1
                    if matched and rec["status"] == "stable":
                        stable_clear += 1
                        maj = track_majority.get(rec["track_id"], None)
                        if maj is not None and maj != (rec["episode_id"], gi):
                            wrong_stable_clear += 1
                # consecutive visible matched pair -> ID switch
                if t > 0 and plan != "ambiguous_swap" and t - 1 in records_by_t and gi in records_by_t[t - 1]:
                    prev = records_by_t[t - 1][gi]
                    if prev["matched"] and matched and prev["t"] == t - 1:
                        id_switch_pairs += 1
                        if prev["track_id"] != rec["track_id"]: id_switches += 1
        # reappearance after ≥1 fully/partially invisible frame: gap in visible_pixels>=12
        by_obj = defaultdict(dict)
        for t, recs in records_by_t.items():
            for gi, rec in recs.items(): by_obj[gi][t] = rec
        # raw visibility also includes objects with <12 visible pixels -> use truth
        truth_by_gi = {}
        for t in range(N_OBS):
            for gi in range(len(ep["oracle"]["truth"][t]["objects"])): truth_by_gi.setdefault(gi, {})[t] = int(ep["oracle"]["truth"][t]["objects"][gi]["visible_pixels"])
        for gi, frames_truth in truth_by_gi.items():
            vis_ts = sorted(t for t, v in frames_truth.items() if v >= OBJECT_MIN_VISIBLE_PIXELS)
            if not vis_ts: continue
            for k in range(len(vis_ts) - 1):
                t_prev, t_post = vis_ts[k], vis_ts[k + 1]
                if t_post - t_prev <= 1: continue
                # there is a genuine invisible gap between these two visible frames
                reappear_events += 1
                rec_prev = records_by_t.get(t_prev, {}).get(gi); rec_post = records_by_t.get(t_post, {}).get(gi)
                if rec_prev is not None and rec_post is not None and rec_prev["matched"] and rec_post["matched"] and rec_prev["track_id"] == rec_post["track_id"]:
                    history_correct += 1
                # appearance-only retrieval: post embed vs all prior matched samples of other frames before t_post, within this episode
                if rec_post is not None and rec_post["matched"]:
                    prior = []
                    for tt in range(t_post):
                        for gg, rr in records_by_t.get(tt, {}).items():
                            if rr["matched"]: prior.append((rr["embed"], gg, tt))
                    if prior:
                        post_e = rec_post["embed"]
                        sims = [float(np.dot(post_e, e)) for e, _, _ in prior]
                        bi = int(np.argmax(sims))
                        if prior[bi][1] == gi: appearance_correct += 1
        if progress_print and (ep_i + 1) % 20 == 0:
            print(f"    {method} seed={seed} val episode {ep_i+1}/{len(seeds)}", flush=True)
    n_region_gt = max(int(region["n_gt"]), 1)
    n_clear = max(int(clear_object_frames), 1); n_amb = max(int(amb_object_frames), 1)
    result = {
        "method": method, "seed": int(seed), "split": split, "n_val_episodes": len(seeds),
        "region": {
            "n_visible_object_frames": int(region["n_gt"]),
            "object_recall_iou050": round(float(region["recall_sum"] / n_region_gt), 4),
            "mean_best_iou": round(float(region["best_iou_sum"] / n_region_gt), 4),
            "mean_best_precision": round(float(region["best_precision_sum"] / n_region_gt), 4),
            "mean_best_recall": round(float(region["best_recall_sum"] / n_region_gt), 4),
            "fg_bg_pixel_accuracy": round(float(region["fg_bg_correct"] / max(int(region["fg_bg_total"]), 1)), 4),
            "pixel_cluster_ari_mean": round(float(np.mean(ari_vals)), 4) if ari_vals else None,
            "pixel_cluster_ari_n_frames": len(ari_vals),
        },
        "identity_d_or_global": _identity_metrics(samples, n_gt_total),
        "identity_raw_pixel_oracle_crop": _identity_metrics(raw_samples, n_gt_total),
        "tracking": {
            "clear_object_frames": int(clear_object_frames), "stable_clear_coverage": round(stable_clear / n_clear, 4),
            "wrong_confident_stable_clear_rate": round(wrong_stable_clear / max(stable_clear, 1), 4),
            "id_switch_pairs": int(id_switch_pairs), "id_switches": int(id_switches),
            "id_switch_rate": round(id_switches / max(id_switch_pairs, 1), 4) if id_switch_pairs else None,
            "ambiguous_object_frames_t_ge_2": int(amb_object_frames),
            "ambiguous_forced_stable_singleton_rate": round(amb_forced_stable / n_amb, 4),
            "ambiguous_candidate_retention_rate": round(amb_retained / n_amb, 4),
            "reappearance_events": int(reappear_events),
            "history_recovery_rate": round(history_correct / max(reappear_events, 1), 4) if reappear_events else None,
            "appearance_only_recovery_rate": round(appearance_correct / max(reappear_events, 1), 4) if reappear_events else None,
            "history_minus_appearance_only": round((history_correct - appearance_correct) / reappear_events, 4) if reappear_events else None,
        },
        "note": "all oracle matching is evaluation-only; raw-pixel baseline uses oracle object crops, is not a learner proposal.",
    }
    # Scenario-group breakdown (G6) for primary non-ambiguous groups and all plans with data.
    group_metrics = {}
    for grp in sorted(set(list(group_region.keys()) + list(group_samples.keys()))):
        rg = group_region.get(grp, Counter()); gs = group_samples.get(grp, [])
        ng = int(rg.get("n_gt", 0))
        gm = {
            "n_visible_object_frames": ng,
            "recall_iou050": round(float(rg.get("recall_sum", 0.0) / max(ng, 1)), 4),
            "mean_best_iou": round(float(rg.get("best_iou_sum", 0.0) / max(ng, 1)), 4),
            "n_identity_samples": len(gs),
        }
        if gs:
            im = _identity_metrics(gs, ng)
            gm["rank1"] = im["rank1"]; gm["auroc"] = im["auroc"]; gm["hard_rank1"] = im["hard_rank1"]; gm["hard_auroc"] = im["hard_auroc"]
            gm["identity_coverage"] = im["coverage"]; gm["same_minus_diff_cos"] = im["same_minus_diff_cos"]
        else:
            gm.update({"rank1": None, "auroc": None, "hard_rank1": None, "hard_auroc": None, "identity_coverage": 0.0, "same_minus_diff_cos": None})
        group_metrics[grp] = gm
    result["group_metrics"] = group_metrics
    result["primary_groups"] = list(PRIMARY_GROUPS)
    return result


def self_twin(ep: dict, o: dict) -> bool:
    """Whether the same-appearance object is duplicated in this episode (evaluation-only)."""
    init_list = ep["oracle"]["objects_initial"]
    cur = next((x for x in init_list if int(x["track_id"]) == int(o["track_id"])), None)
    if cur is None:
        ap = (o["shape"], o["color"], round(float(o["radius"]), 2))
    else:
        ap = (str(cur["shape"]), str(cur["color"]), round(float(cur["radius"]), 2))
    same = sum(1 for x in init_list if (str(x["shape"]), str(x["color"]), round(float(x["radius"]), 2)) == ap)
    return bool(same >= 2)
