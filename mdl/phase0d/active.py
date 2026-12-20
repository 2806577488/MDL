"""0D-5 active exploration prototype: entropy-driven attribute probing.

After OPAL learns 3x3 colour/shape prototypes, each trial presents an unknown
object defined by a set of candidate prototype pairs (only colour unknown,
only shape unknown, or both unknown).  Two sensing actions return an actual
feature sample from a rendered object pool: probe colour, or probe shape.
The learner maintains a posterior over candidate object prototypes.

Policies: random action, fixed colour->shape cycle, or active greedy entropy
reduction (choose the attribute with larger marginal posterior entropy).
Only exploration actions are counted; no prototype learning updates happen
inside a trial, so exploration cost and learning cost are kept separate.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from .eval import FeaturePool, build_eval_pools, make_balanced_pool
from .features import single_object_features
from .opal import OnlinePrototypeLearner, OpalConfig
from .streams import (
    STAGE2_ALL_COMBOS,
    ConceptStream,
    ObjectStreamSpec,
    Segment,
    eval_pool_spec,
)

ACTIVE_SEEDS = (801, 802, 803)
ACTIVE_POLICIES = ("random", "fixed", "active_entropy")
ACTIVE_TRIALS_PER_SEED = 300
ACTIVE_TRAIN_SEED = 160
ACTIVE_TRAIN_STEPS = 900
ACTIVE_OBS_SEED = 7201
ACTIVE_OBS_PER_COMBO = 40


@dataclass(frozen=True)
class ActiveConfig:
    max_steps: int = 6
    confidence_stop: float = 0.99
    color_bandwidth_frac: float = 0.5  # Gaussian kernel width as fraction of tolerance
    shape_bandwidth_frac: float = 0.5
    active_entropy_stop: float = 0.01


def train_active_learner(cfg: OpalConfig | None = None) -> OnlinePrototypeLearner:
    cfg = cfg or OpalConfig()
    stream = ConceptStream(
        seed=ACTIVE_TRAIN_SEED,
        segments=[Segment("all9", ObjectStreamSpec(combos=STAGE2_ALL_COMBOS), ACTIVE_TRAIN_STEPS)],
        name="active-training",
    )
    learner = OnlinePrototypeLearner(cfg)
    for i in range(stream.length):
        frame, _ = stream.experience(i)
        f = single_object_features(frame)
        if f is not None:
            learner.learn(f, frame)
    return learner


def _entropy(p: np.ndarray) -> float:
    p = p[p > 1e-12]
    return float(-(p * np.log(p)).sum())


def _marginals(P: np.ndarray):
    return P.sum(axis=1), P.sum(axis=0)


class ActiveTrialEnv:
    """Rendered-feature observation pools grouped by learned prototypes."""

    def __init__(self, learner: OnlinePrototypeLearner):
        pool = make_balanced_pool(
            eval_pool_spec(("red", "blue", "green"), ("circle", "square", "triangle")),
            ACTIVE_OBS_SEED,
            ACTIVE_OBS_PER_COMBO,
            "active_obs",
        )
        kc = len(learner.color_protos)
        ks = len(learner.shape_protos)
        self.color_vals: list[list[np.ndarray]] = [[] for _ in range(kc)]
        self.shape_vals: list[list[np.ndarray]] = [[] for _ in range(ks)]
        for f in pool.features:
            a = learner.assign(f)
            if a["color_idx"] is not None and a["shape_idx"] is not None:
                self.color_vals[int(a["color_idx"])].append(f.color.copy())
                self.shape_vals[int(a["shape_idx"])].append(f.shape.copy())
        self.kc, self.ks = kc, ks
        self.learner = learner
        self.cfg = learner.cfg
        # log-likelihood weight for each prototype from one feature observation
        self.bw_c = self.cfg.color_tol * 0.5
        self.bw_s = self.cfg.shape_tol * 0.5
        # ensure every prototype has observation examples
        self.valid_colors = [i for i in range(kc) if self.color_vals[i]]
        self.valid_shapes = [i for i in range(ks) if self.shape_vals[i]]

    def sample_color(self, latent_color: int, rng: np.random.Generator) -> np.ndarray:
        vals = self.color_vals[latent_color]
        return vals[int(rng.integers(len(vals)))]

    def sample_shape(self, latent_shape: int, rng: np.random.Generator) -> np.ndarray:
        vals = self.shape_vals[latent_shape]
        return vals[int(rng.integers(len(vals)))]

    def color_likelihood(self, x: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(self.learner.color_protos - x[None, :], axis=1) / self.bw_c
        logw = -0.5 * d * d
        logw -= logw.max()
        w = np.exp(logw)
        return w / w.sum()

    def shape_likelihood(self, x: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(self.learner.shape_protos - x[None, :], axis=1) / self.bw_s
        logw = -0.5 * d * d
        logw -= logw.max()
        w = np.exp(logw)
        return w / w.sum()


def _make_trial(family: str, env: ActiveTrialEnv, rng: np.random.Generator):
    colors, shapes = env.valid_colors, env.valid_shapes
    if family == "color_only":
        si = int(rng.choice(shapes))
        ci = int(rng.choice(colors))
        candidates = [(c, si) for c in colors]
        truth = (ci, si)
        mask = np.zeros((env.kc, env.ks), dtype=bool)
        mask[:, si] = True
    elif family == "shape_only":
        ci = int(rng.choice(colors))
        si = int(rng.choice(shapes))
        candidates = [(ci, s) for s in shapes]
        truth = (ci, si)
        mask = np.zeros((env.kc, env.ks), dtype=bool)
        mask[ci, :] = True
    elif family == "both":
        ci = int(rng.choice(colors))
        si = int(rng.choice(shapes))
        candidates = [(c, s) for c in colors for s in shapes]
        truth = (ci, si)
        mask = np.zeros((env.kc, env.ks), dtype=bool)
        mask[colors][:, shapes] = True
        # simpler explicit mask:
        mask = np.zeros((env.kc, env.ks), dtype=bool)
        for c, s in candidates:
            mask[c, s] = True
    else:
        raise ValueError(family)
    P = mask.astype(np.float64)
    P /= P.sum()
    return {"family": family, "truth": truth, "P": P, "candidates": candidates}


def _run_trial(env: ActiveTrialEnv, policy: str, family: str, rng: np.random.Generator, cfg: ActiveConfig) -> dict:
    tr = _make_trial(family, env, rng)
    P = tr["P"]
    ci, si = tr["truth"]
    action_rng = np.random.default_rng(rng.integers(2**31 - 1))
    actions = 0
    action_names = []
    update_ns = []
    fixed_cycle = ("color", "shape")
    fixed_i = 0
    while actions < cfg.max_steps:
        conf = float(P.max())
        if conf >= cfg.confidence_stop:
            break
        Hc, Hs = _entropy(_marginals(P)[0]), _entropy(_marginals(P)[1])
        if policy == "random":
            action = "color" if action_rng.random() < 0.5 else "shape"
        elif policy == "fixed":
            action = fixed_cycle[fixed_i % 2]
            fixed_i += 1
        elif policy == "active_entropy":
            if max(Hc, Hs) < cfg.active_entropy_stop:
                break
            action = "color" if Hc >= Hs else "shape"
        else:
            raise ValueError(policy)
        t0 = time.perf_counter_ns()
        if action == "color":
            x = env.sample_color(ci, action_rng)
            w = env.color_likelihood(x)
            P = P * w[:, None]
        else:
            x = env.sample_shape(si, action_rng)
            w = env.shape_likelihood(x)
            P = P * w[None, :]
        P = P / max(P.sum(), 1e-300)
        update_ns.append(time.perf_counter_ns() - t0)
        actions += 1
        action_names.append(action)
    pred = np.unravel_index(int(np.argmax(P)), P.shape)
    return {
        "family": family,
        "actions": actions,
        "action_names": action_names,
        "correct": bool(pred == (ci, si)),
        "confidence": float(P.max()),
        "success": bool(pred == (ci, si) and P.max() >= cfg.confidence_stop),
        "entropy_final": float(_entropy(P.ravel())),
        "update_total_ms": sum(update_ns) / 1e6,
    }


def run_active_seed(
    seed: int,
    learner: OnlinePrototypeLearner,
    env: ActiveTrialEnv,
    trials: int = ACTIVE_TRIALS_PER_SEED,
    cfg: ActiveConfig | None = None,
) -> dict:
    cfg = cfg or ActiveConfig()
    # Pre-generate identical family/truth/trial seeds per policy.
    trial_defs = []
    for i in range(trials):
        rng = np.random.default_rng([seed, i, 12345])
        family = ("color_only", "shape_only", "both")[i % 3]
        trial_defs.append((i, family, rng))
    results = {}
    for policy in ACTIVE_POLICIES:
        rows = []
        for i, family, _ in trial_defs:
            rng = np.random.default_rng([seed, i, 777])
            rows.append(_run_trial(env, policy, family, rng, cfg))
        actions = [r["actions"] for r in rows]
        summary = {
            "trials": len(rows),
            "mean_actions": round(float(np.mean(actions)), 4),
            "mean_actions_by_family": {
                fam: round(float(np.mean([r["actions"] for r in rows if r["family"] == fam])), 4)
                for fam in ("color_only", "shape_only", "both")
            },
            "success_rate": round(float(np.mean([r["success"] for r in rows])), 4),
            "accuracy": round(float(np.mean([r["correct"] for r in rows])), 4),
            "mean_final_confidence": round(float(np.mean([r["confidence"] for r in rows])), 4),
            "mean_final_entropy": round(float(np.mean([r["entropy_final"] for r in rows])), 4),
            "probe_update_ms_total": round(float(sum(r["update_total_ms"] for r in rows)), 3),
            "learning_updates": 0,
        }
        results[policy] = summary
    return {
        "seed": seed,
        "trials_per_seed": trials,
        "config": asdict(cfg),
        "policies": results,
    }


def run_active_all(seeds=ACTIVE_SEEDS) -> dict:
    learner = train_active_learner()
    env = ActiveTrialEnv(learner)
    per_seed = [run_active_seed(s, learner, env) for s in seeds]
    pol_summary = {}
    for policy in ACTIVE_POLICIES:
        pol_summary[policy] = {
            "mean_actions": round(float(np.mean([s["policies"][policy]["mean_actions"] for s in per_seed])), 4),
            "mean_actions_by_family": {
                fam: round(float(np.mean([s["policies"][policy]["mean_actions_by_family"][fam] for s in per_seed])), 4)
                for fam in ("color_only", "shape_only", "both")
            },
            "success_rate": round(float(np.mean([s["policies"][policy]["success_rate"] for s in per_seed])), 4),
            "accuracy": round(float(np.mean([s["policies"][policy]["accuracy"] for s in per_seed])), 4),
            "mean_final_confidence": round(float(np.mean([s["policies"][policy]["mean_final_confidence"] for s in per_seed])), 4),
            "probe_update_ms_total": round(float(np.mean([s["policies"][policy]["probe_update_ms_total"] for s in per_seed])), 3),
            "learning_updates": 0,
        }
    return {
        "format": "mdl-phase0d-v0.1",
        "kind": "active_exploration_probe",
        "learner": {
            "train_seed": ACTIVE_TRAIN_SEED,
            "train_steps": ACTIVE_TRAIN_STEPS,
            "color_prototypes": int(len(learner.color_protos)),
            "shape_prototypes": int(len(learner.shape_protos)),
            "prototypes_unchanged_during_trials": True,
            "config": asdict(learner.cfg),
        },
        "seeds": list(seeds),
        "trials_per_seed": ACTIVE_TRIALS_PER_SEED,
        "policies": pol_summary,
        "per_seed": per_seed,
        "note": "Abstract attribute-probing actions over features from rendered object observations; no prototype learning updates occur within a trial, so learning cost is zero and exploration cost is actions + posterior update time.",
    }
