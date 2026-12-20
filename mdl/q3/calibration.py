"""Q3 oracle-side metrics: unknown detection, confidence calibration, EIG probing.

Nothing in this module is used by the learner to update prototypes on the
scheduling/detection experiments (the active-probe experiment is inference-only:
prototypes are frozen during a trial and learning_updates = 0).

All metrics operate on OPAL hand-engineered features from Phase 0D; none of
this is evaluated on the R2 learnable representation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# basic statistics
# ---------------------------------------------------------------------------
def mean_std(values) -> dict:
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "std": None, "n": 0}
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return {"mean": float(a.mean()), "std": std, "n": int(a.size)}


def entropy(p) -> float:
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[p > 0.0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def _average_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    n = x.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(scores, labels) -> float | None:
    """Mann-Whitney AUROC (ties get average ranks). labels True = positive/unknown."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    if s.size != y.size:
        raise ValueError("scores/labels length mismatch")
    n_pos = int(y.sum())
    n_neg = int(s.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / denom
    return {"lo": float(max(0.0, centre - half)), "hi": float(min(1.0, centre + half))}


def bootstrap_ci(stat_fn, n: int, n_boot: int = 1000, alpha: float = 0.05, seed: int = 12345) -> dict | None:
    """Percentile bootstrap CI for a statistic computed from resampled indices."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = stat_fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return None
    a = np.asarray(vals)
    return {
        "lo": float(np.percentile(a, 100.0 * alpha / 2.0)),
        "hi": float(np.percentile(a, 100.0 * (1.0 - alpha / 2.0))),
        "n_boot": int(len(vals)),
    }


# ---------------------------------------------------------------------------
# thresholded detection
# ---------------------------------------------------------------------------
def threshold_at_fpr(neg_scores, target_fpr: float) -> float:
    """Smallest threshold t from the negative scores with P(neg > t) <= target_fpr.

    The decision rule is ``score > threshold`` -> "unknown".  Using a negative
    score order statistic makes the achieved validation FPR deterministic
    (floor(target_fpr * n_neg) or fewer false alarms when ties exist).
    """
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64).ravel())
    n = neg.size
    if n == 0:
        raise ValueError("no negative scores")
    allowed = int(math.floor(float(target_fpr) * n + 1e-12))
    if allowed >= n:
        return float(neg[0] - 1e-9)
    return float(neg[n - 1 - allowed])


def classification_metrics(scores, is_unknown, threshold: float) -> dict:
    s = np.asarray(scores, dtype=np.float64).ravel()
    u = np.asarray(is_unknown, dtype=bool).ravel()
    pred = s > float(threshold)
    tp = int((pred & u).sum())
    fn = int((~pred & u).sum())
    fp = int((pred & ~u).sum())
    tn = int((~pred & ~u).sum())
    n_pos = tp + fn
    n_neg = fp + tn
    return {
        "threshold": float(threshold),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tpr": (tp / n_pos) if n_pos else None,
        "fnr": (fn / n_pos) if n_pos else None,
        "fpr": (fp / n_neg) if n_neg else None,
        "tnr": (tn / n_neg) if n_neg else None,
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "accuracy": (tp + tn) / (n_pos + n_neg) if (n_pos + n_neg) else None,
        "fpr_ci95": wilson_ci(fp, n_neg),
        "fnr_ci95": wilson_ci(fn, n_pos),
    }


# ---------------------------------------------------------------------------
# confidence calibration
# ---------------------------------------------------------------------------
def softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def ece_mce(confidences, correct, n_bins: int = 10, adaptive: bool = False) -> dict:
    """Expected / maximum calibration error with equal-width or equal-mass bins.

    ECE = sum_b (n_b / N) * |acc_b - conf_b|; MCE = max over non-empty bins.
    Empty bins contribute zero to ECE and are excluded from MCE.
    """
    conf = np.clip(np.asarray(confidences, dtype=np.float64).ravel(), 0.0, 1.0)
    corr = np.asarray(correct, dtype=bool).ravel()
    if conf.size != corr.size:
        raise ValueError("confidences/correct length mismatch")
    n = conf.size
    if n == 0:
        return {"ece": None, "mce": None, "n": 0, "n_bins": int(n_bins), "adaptive": bool(adaptive), "bins": []}
    bins: list[dict] = []
    if adaptive:
        order = np.argsort(conf, kind="mergesort")
        for idx in np.array_split(order, int(n_bins)):
            if idx.size == 0:
                continue
            bins.append(
                {
                    "n": int(idx.size),
                    "lo": float(conf[idx].min()),
                    "hi": float(conf[idx].max()),
                    "mean_confidence": float(conf[idx].mean()),
                    "accuracy": float(corr[idx].mean()),
                }
            )
    else:
        edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
        for b in range(int(n_bins)):
            if b == int(n_bins) - 1:
                mask = (conf >= edges[b]) & (conf <= edges[b + 1])
            else:
                mask = (conf >= edges[b]) & (conf < edges[b + 1])
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            bins.append(
                {
                    "n": cnt,
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "mean_confidence": float(conf[mask].mean()),
                    "accuracy": float(corr[mask].mean()),
                }
            )
    ece = 0.0
    mce = 0.0
    for b in bins:
        gap = abs(b["accuracy"] - b["mean_confidence"])
        ece += (b["n"] / n) * gap
        mce = max(mce, gap)
        b["gap"] = float(gap)
    return {
        "ece": float(ece),
        "mce": float(mce),
        "n": int(n),
        "n_bins": int(n_bins),
        "adaptive": bool(adaptive),
        "empty_bins": int(n_bins) - len(bins),
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# active EIG probing (abstract colour / shape sensors; inference only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProbeConfig:
    max_steps: int = 4
    confidence_stop: float = 0.99
    eig_stop: float = 1e-3
    entropy_stop: float = 1e-3
    eig_zero_tol: float = 1e-4


EIG_PROBE_POLICIES = ("eig_greedy", "marginal_entropy", "random", "fixed")


def _make_trial(family: str, env: "EIGProbeEnv", rng: np.random.Generator) -> dict:
    colors, shapes = env.valid_colors, env.valid_shapes
    ci = int(rng.choice(colors))
    si = int(rng.choice(shapes))
    if family == "color_only":
        cand_c, cand_s = list(colors), [si]
    elif family == "shape_only":
        cand_c, cand_s = [ci], list(shapes)
    elif family == "both":
        cand_c, cand_s = list(colors), list(shapes)
    else:
        raise ValueError(family)
    P = np.zeros((env.kc, env.ks), dtype=np.float64)
    for c in cand_c:
        for s in cand_s:
            P[c, s] = 1.0
    P /= P.sum()
    return {"family": family, "truth": (ci, si), "P": P}


class EIGProbeEnv:
    """Discrete observation-alphabet generative model for colour / shape probes.

    Prototypes are the frozen OPAL learner centres.  An independent rendered
    observation pool (grouped by prototype id) gives, for each attribute
    prototype h, a finite observation alphabet V.  The likelihood is a
    normalised Gaussian kernel over V::

        P(x | h) = k(x, mu_h) / sum_{x' in V} k(x', mu_h)
        k(x, mu)  = exp(-||x - mu||^2 / (2 bw^2))

    ``bw = 0.5 * tolerance`` is a fixed design constant (the same relative
    bandwidth as the earlier Phase 0D active-probe prototype).
    """

    def __init__(self, color_protos, shape_protos, color_values, shape_values, color_bandwidth, shape_bandwidth):
        self.color_protos = np.asarray(color_protos, dtype=np.float64)
        self.shape_protos = np.asarray(shape_protos, dtype=np.float64)
        self.color_values = [list(v) for v in color_values]
        self.shape_values = [list(v) for v in shape_values]
        self.kc = int(self.color_protos.shape[0])
        self.ks = int(self.shape_protos.shape[0])
        self.color_bandwidth = float(color_bandwidth)
        self.shape_bandwidth = float(shape_bandwidth)
        self.valid_colors = [i for i, v in enumerate(self.color_values) if len(v) > 0]
        self.valid_shapes = [i for i, v in enumerate(self.shape_values) if len(v) > 0]
        all_c = np.stack([np.asarray(x, dtype=np.float64) for v in self.color_values for x in v])
        all_s = np.stack([np.asarray(x, dtype=np.float64) for v in self.shape_values for x in v])
        self.color_alphabet = np.unique(all_c, axis=0)
        self.shape_alphabet = np.unique(all_s, axis=0)
        self.Kc = self._kernel(self.color_protos, self.color_alphabet, self.color_bandwidth)
        self.Ks = self._kernel(self.shape_protos, self.shape_alphabet, self.shape_bandwidth)
        self._c_index = {row.tobytes(): i for i, row in enumerate(self.color_alphabet)}
        self._s_index = {row.tobytes(): i for i, row in enumerate(self.shape_alphabet)}

    @staticmethod
    def _kernel(protos: np.ndarray, alphabet: np.ndarray, bw: float) -> np.ndarray:
        d2 = ((alphabet[None, :, :] - protos[:, None, :]) ** 2).sum(axis=2)
        K = np.exp(-0.5 * d2 / (bw * bw))
        K = K / np.maximum(K.sum(axis=1, keepdims=True), 1e-300)
        return K

    def sample(self, action: str, proto_idx: int, rng: np.random.Generator) -> np.ndarray:
        values = self.color_values[proto_idx] if action == "color" else self.shape_values[proto_idx]
        return values[int(rng.integers(len(values)))]

    def alphabet_index(self, action: str, x) -> int:
        key = np.asarray(x, dtype=np.float64).tobytes()
        return (self._c_index if action == "color" else self._s_index)[key]

    def posterior_likelihood(self, action: str, x) -> np.ndarray:
        idx = self.alphabet_index(action, x)
        return (self.Kc if action == "color" else self.Ks)[:, idx]

    def eig(self, P, action: str) -> float:
        """Expected posterior-entropy reduction of probing ``action``.

        With joint hypotheses h = (colour, shape) and an attribute-only
        likelihood, the conditional entropy of the *other* attribute cancels
        exactly, giving ``EIG(a) = H(p_a) - E_x H(p_a(.|x))`` where p_a is the
        marginal over the probed attribute.  The formula is evaluated directly.
        """
        P = np.asarray(P, dtype=np.float64)
        if action == "color":
            p = P.sum(axis=1)
            K = self.Kc
        elif action == "shape":
            p = P.sum(axis=0)
            K = self.Ks
        else:
            raise ValueError(action)
        if p.sum() <= 0.0:
            return 0.0
        px = p @ K  # predictive P(x)
        q = (p[:, None] * K) / np.maximum(px[None, :], 1e-300)  # posterior over probed attribute
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(q > 1e-300, q * np.log(np.maximum(q, 1e-300)), 0.0)
        H_x = -terms.sum(axis=0)
        val = entropy(p) - float(np.sum(px * H_x))
        if val < 0.0 and val > -1e-9:
            val = 0.0
        return float(max(0.0, val))


def update_posterior(env: EIGProbeEnv, P, action: str, x) -> tuple[np.ndarray, bool]:
    lik = env.posterior_likelihood(action, x)
    P = np.asarray(P, dtype=np.float64)
    P2 = P * lik[:, None] if action == "color" else P * lik[None, :]
    z = float(P2.sum())
    if z <= 0.0 or not np.isfinite(z):
        return P, False
    return P2 / z, True


def run_probe_trial(env: EIGProbeEnv, policy: str, family: str, rng: np.random.Generator, cfg: ProbeConfig) -> dict:
    if policy not in EIG_PROBE_POLICIES:
        raise ValueError(policy)
    tr = _make_trial(family, env, rng)
    P = tr["P"]
    ci, si = tr["truth"]
    action_rng = np.random.default_rng(int(rng.integers(2**31 - 1)))
    fixed_i = 0
    actions = 0
    action_log: list[dict] = []
    stop_reason = "max_steps"
    while actions < cfg.max_steps:
        if float(P.max()) >= cfg.confidence_stop:
            stop_reason = "confidence"
            break
        H_before = entropy(P)
        Ec = env.eig(P, "color")
        Es = env.eig(P, "shape")
        if policy == "eig_greedy":
            if max(Ec, Es) <= cfg.eig_stop:
                stop_reason = "eig_stop"
                break
            action = "color" if Ec >= Es else "shape"
        elif policy == "marginal_entropy":
            Hc = entropy(P.sum(axis=1))
            Hs = entropy(P.sum(axis=0))
            if max(Hc, Hs) <= cfg.entropy_stop:
                stop_reason = "entropy_stop"
                break
            action = "color" if Hc >= Hs else "shape"
        elif policy == "random":
            action = "color" if action_rng.random() < 0.5 else "shape"
        else:  # fixed
            action = ("color", "shape")[fixed_i % 2]
            fixed_i += 1
        eig_action = Ec if action == "color" else Es
        true_idx = ci if action == "color" else si
        x = env.sample(action, true_idx, action_rng)
        P, ok = update_posterior(env, P, action, x)
        H_after = entropy(P)
        action_log.append(
            {
                "action": action,
                "eig": float(eig_action),
                "entropy_before": float(H_before),
                "entropy_after": float(H_after),
                "realized_drop": float(H_before - H_after),
                "eig_positive": bool(eig_action > cfg.eig_zero_tol),
                "likelihood_valid": bool(ok),
            }
        )
        actions += 1
    else:
        stop_reason = "max_steps"
    pred = np.unravel_index(int(np.argmax(P)), P.shape)
    confidence = float(P.max())
    correct = bool(pred == (ci, si))
    return {
        "family": family,
        "policy": policy,
        "actions": int(actions),
        "action_log": action_log,
        "correct": correct,
        "confidence": confidence,
        "success": bool(correct and confidence >= cfg.confidence_stop),
        "resolved_confidence": bool(confidence >= cfg.confidence_stop),
        "entropy_final": float(entropy(P)),
        "stop_reason": stop_reason,
    }


def summarize_probe_rows(rows: list[dict], cfg: ProbeConfig) -> dict:
    n = len(rows)
    if n == 0:
        return {"trials": 0}
    logs = [a for r in rows for a in r["action_log"]]
    n_act = len(logs)
    actions = np.asarray([r["actions"] for r in rows], dtype=np.float64)
    invalid = sum(1 for a in logs if a["eig"] <= cfg.eig_zero_tol)
    low_value = sum(1 for a in logs if a["eig"] <= cfg.eig_stop)
    pos_logs = [a for a in logs if a["eig"] > cfg.eig_zero_tol]
    nonpos_logs = [a for a in logs if a["eig"] <= cfg.eig_zero_tol]

    def _drop_stats(ls):
        if not ls:
            return {"n": 0, "mean_realized_entropy_drop": None, "fraction_realized_drop_gt_1e-9": None}
        d = np.asarray([a["realized_drop"] for a in ls], dtype=np.float64)
        return {
            "n": int(len(ls)),
            "mean_realized_entropy_drop": float(d.mean()),
            "fraction_realized_drop_gt_1e-9": float((d > 1e-9).mean()),
        }

    families = sorted(set(r["family"] for r in rows))
    stop_reasons: dict[str, int] = {}
    for r in rows:
        stop_reasons[r["stop_reason"]] = stop_reasons.get(r["stop_reason"], 0) + 1
    return {
        "trials": int(n),
        "mean_actions": float(actions.mean()),
        "std_actions": float(actions.std(ddof=1)) if n > 1 else 0.0,
        "mean_actions_by_family": {
            f: float(np.mean([r["actions"] for r in rows if r["family"] == f])) for f in families
        },
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "accuracy": float(np.mean([r["correct"] for r in rows])),
        "mean_final_confidence": float(np.mean([r["confidence"] for r in rows])),
        "mean_final_entropy": float(np.mean([r["entropy_final"] for r in rows])),
        "unresolved_rate": float(np.mean([not r["success"] for r in rows])),
        "exhausted_unresolved_rate": float(
            np.mean([(not r["success"]) and r["stop_reason"] == "max_steps" for r in rows])
        ),
        "unresolved_no_progress_rate": float(
            np.mean(
                [
                    (not r["success"]) and sum(a["realized_drop"] for a in r["action_log"]) <= 0.01
                    for r in rows
                ]
            )
        ),
        "actions_total": int(n_act),
        "mean_eig_of_executed_actions": float(np.mean([a["eig"] for a in logs])) if n_act else None,
        "info_positive_action_rate": (1.0 - invalid / n_act) if n_act else None,
        "invalid_exploration_rate": (invalid / n_act) if n_act else None,
        "low_value_action_rate": (low_value / n_act) if n_act else None,
        "eig_zero_tol": float(cfg.eig_zero_tol),
        "eig_stop": float(cfg.eig_stop),
        "stop_reasons": stop_reasons,
        "eig_positive_vs_nonpositive": {
            "positive": _drop_stats(pos_logs),
            "nonpositive": _drop_stats(nonpos_logs),
        },
    }


def eig_contrast(rows: list[dict]) -> dict:
    """Action-level contrast: ex-ante EIG > tol vs <= tol -> realised entropy drop."""
    logs = [a for r in rows for a in r["action_log"]]
    pos = [a for a in logs if a["eig_positive"]]
    non = [a for a in logs if not a["eig_positive"]]

    def _stats(ls):
        if not ls:
            return {"n": 0, "mean_realized_entropy_drop": None, "std_realized_entropy_drop": None, "fraction_realized_drop_gt_1e-9": None, "mean_eig": None}
        d = np.asarray([a["realized_drop"] for a in ls], dtype=np.float64)
        e = np.asarray([a["eig"] for a in ls], dtype=np.float64)
        return {
            "n": int(len(ls)),
            "mean_realized_entropy_drop": float(d.mean()),
            "std_realized_entropy_drop": float(d.std(ddof=1)) if d.size > 1 else 0.0,
            "fraction_realized_drop_gt_1e-9": float((d > 1e-9).mean()),
            "mean_eig": float(e.mean()),
        }

    return {"positive_eig_actions": _stats(pos), "nonpositive_eig_actions": _stats(non)}
