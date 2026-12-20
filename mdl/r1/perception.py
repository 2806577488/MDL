"""R2: experience-driven learnable perception on raw RGB frames.

The encoder never sees colour/shape names or object coordinates.  It is trained
only with temporal-consistency InfoNCE over pairs of frames from short
interaction episodes (same object/scene continuity) plus a variance regularizer.
The projector is used only for the contrastive objective; downstream probes read
the encoder embedding.

Torch is optional: importing this module works without torch (for registry and
lightweight tests); GPU/training functions require the torch-enabled venv.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .probes import PROBE_SUITES, ProbePool, build_probe_pools

try:  # torch is optional for non-learned helpers / bundled Python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - depends on interpreter
    torch = None
    nn = None
    F = None


def torch_available() -> bool:
    return torch is not None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for R2 learnable perception (use .venv Python)")


def choose_device(device: str = "auto") -> str:
    _require_torch()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return device


@dataclass(frozen=True)
class EncoderConfig:
    channels: tuple = (32, 64, 96, 128)
    embed_dim: int = 64
    proj_dim: int = 64
    hidden_dim: int = 256
    temperature: float = 0.15
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    batch_size: int = 64
    steps: int = 800
    max_gap: int = 3
    var_weight: float = 0.05
    cov_weight: float = 0.0
    rec_weight: float = 0.0
    focal_gamma: float = 0.0
    edge_weight: float = 0.0
    action_weight: float = 0.0
    num_actions: int = 10
    seed: int = 1234

    def __post_init__(self):
        if isinstance(self.channels, list):
            object.__setattr__(self, "channels", tuple(self.channels))


if torch is not None:
    class _ConvBlock(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int = 2, kernel: int = 4, pad: int = 1):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=pad, bias=False)
            self.norm = nn.GroupNorm(8, cout)
            self.act = nn.SiLU()

        def forward(self, x):
            return self.act(self.norm(self.conv(x)))


    class ExperienceEncoder(nn.Module):
        """Small CNN: 80x80 RGB -> global embedding (no semantic channels)."""

        def __init__(self, cfg: EncoderConfig):
            super().__init__()
            self.cfg = cfg
            c = tuple(cfg.channels)
            self.stem = _ConvBlock(3, c[0], stride=2)     # 40
            self.block1 = _ConvBlock(c[0], c[1], stride=2)  # 20
            self.block2 = _ConvBlock(c[1], c[2], stride=2)  # 10
            self.block3 = _ConvBlock(c[2], c[3], stride=2)  # 5
            # 2x2 spatial pooling keeps coarse layout (important for shape) while
            # still allowing contrastive invariance to absolute position.
            self.pool = nn.AdaptiveAvgPool2d(2)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(c[3] * 4, cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(cfg.hidden_dim, cfg.embed_dim),
                nn.LayerNorm(cfg.embed_dim),
            )
            self.projector = nn.Sequential(
                nn.Linear(cfg.embed_dim, 128),
                nn.SiLU(),
                nn.Linear(128, cfg.proj_dim),
            )
            self.action_head = None
            if cfg.action_weight > 0:
                self.action_head = nn.Sequential(
                    nn.Linear(cfg.embed_dim * 2, 128),
                    nn.SiLU(),
                    nn.Linear(128, int(cfg.num_actions)),
                )
            self.reconstruction = None
            if cfg.rec_weight > 0:
                self.reconstruction = "spatial5x5"
                self.recon_deconv = nn.Sequential(
                    nn.ConvTranspose2d(c[3], 64, 4, stride=2, padding=1),  # 5 -> 10
                    nn.SiLU(),
                    nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 10 -> 20
                    nn.SiLU(),
                    nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 20 -> 40
                    nn.SiLU(),
                    nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),   # 40 -> 80
                    nn.SiLU(),
                    nn.Conv2d(8, 3, 3, padding=1),
                    nn.Sigmoid(),
                )

        def features(self, x):
            h = self.block3(self.block2(self.block1(self.stem(x))))
            return h

        def encode(self, x):
            h = self.features(x)
            return self.head(self.pool(h))

        def project(self, emb):
            return self.projector(emb)

        def forward(self, x):
            h = self.features(x)
            e = self.head(self.pool(h))
            return e, self.project(e), h

        def reconstruct(self, h):
            return self.recon_deconv(h)

        def predict_action(self, e0, e1):
            return self.action_head(torch.cat([e0, e1], dim=1))

        def n_params(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))


def frames_to_tensor(frames: np.ndarray, device: str = "cpu"):
    """uint8 (B,H,W,3) or float frames -> torch NCHW float in [0,1]."""
    _require_torch()
    if frames.dtype == np.uint8:
        arr = frames.astype(np.float32) / 255.0
    else:
        arr = frames.astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).contiguous()
    return x.to(device)


def _episode_frames(bank: list[dict]) -> list[np.ndarray]:
    out = []
    for ep in bank:
        fr = ep["frames"]
        out.append(np.asarray(fr, dtype=np.uint8))
    return out


def build_temporal_pair_index(
    frames_by_episode: list[np.ndarray], max_gap: int = 3, min_change: float = 0.15
) -> list[tuple[int, int, int]]:
    """Pairs (episode_idx, t, t+gap) from same-episode continuity only (no labels)."""
    pairs = []
    for ei, seq in enumerate(frames_by_episode):
        T = len(seq)
        for t in range(T - 1):
            for gap in range(1, max_gap + 1):
                u = t + gap
                if u >= T:
                    break
                diff = float(np.mean(np.abs(seq[t].astype(np.int16) - seq[u].astype(np.int16))))
                if diff >= min_change:
                    pairs.append((ei, t, u))
    return pairs


def train_temporal_encoder(
    bank: list[dict],
    cfg: Optional[EncoderConfig] = None,
    *,
    device: str = "auto",
    steps: Optional[int] = None,
    lr: Optional[float] = None,
    init_state: Optional[dict] = None,
    seed: Optional[int] = None,
    log_every: int = 100,
    verbose: bool = True,
) -> tuple[object, dict]:
    """Train (or continue training) the encoder with temporal InfoNCE on experience bank."""
    _require_torch()
    cfg = cfg or EncoderConfig()
    device = choose_device(device)
    steps = int(steps if steps is not None else cfg.steps)
    lr = float(lr if lr is not None else cfg.lr)
    seed = int(seed if seed is not None else cfg.seed)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    frames_by_ep = _episode_frames(bank)
    pairs = build_temporal_pair_index(frames_by_ep, max_gap=cfg.max_gap)
    if not pairs:
        raise ValueError("no temporal pairs with visible change were found")
    action_pairs = []
    if cfg.action_weight > 0:
        for ei, seq in enumerate(frames_by_ep):
            actions = bank[ei].get("actions", [])
            for t in range(len(seq) - 1):
                if t >= len(actions):
                    break
                diff = float(np.mean(np.abs(seq[t].astype(np.int16) - seq[t + 1].astype(np.int16))))
                if diff >= 0.15:
                    action_pairs.append((ei, t, t + 1, int(actions[t])))
        if not action_pairs:
            action_pairs = []
    model = ExperienceEncoder(cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    B = int(cfg.batch_size)
    labels = torch.arange(B, device=device)
    losses, accs, stds, sec_steps, action_accs = [], [], [], [], []
    model.train()
    t_start = time.perf_counter()
    for step in range(steps):
        ts = time.perf_counter()
        idx = [rng.randrange(len(pairs)) for _ in range(B)]
        batch = [pairs[i] for i in idx]
        xa = np.stack([frames_by_ep[e][t] for e, t, u in batch], axis=0)
        xp = np.stack([frames_by_ep[e][u] for e, t, u in batch], axis=0)
        xa_t = frames_to_tensor(xa, device)
        xp_t = frames_to_tensor(xp, device)
        ea, pa, ha = model(xa_t)
        ep, pp, hp = model(xp_t)
        za = F.normalize(pa, dim=1)
        zp = F.normalize(pp, dim=1)
        logits = za @ zp.T / cfg.temperature
        if cfg.focal_gamma > 0:
            def _focal_ce(lg):
                logp = F.log_softmax(lg, dim=1)
                pt = logp.gather(1, labels[:, None]).squeeze(1).exp()
                w = (1.0 - pt).clamp(min=0.0).pow(cfg.focal_gamma)
                return (w * (-logp.gather(1, labels[:, None]).squeeze(1))).sum() / w.sum().clamp_min(1e-6)
            loss_nce = 0.5 * (_focal_ce(logits) + _focal_ce(logits.T))
        else:
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        std = torch.sqrt(ea.var(dim=0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        loss = loss_nce + cfg.var_weight * var_loss
        rec_loss_val = 0.0
        cov_loss_val = 0.0
        if cfg.rec_weight > 0 and model.reconstruction is not None:
            rec = model.reconstruct(ha)
            if cfg.edge_weight > 0:
                gray = xa_t.mean(dim=1, keepdim=True)
                gx = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
                gy = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
                gx = F.pad(gx, (0, 1))
                gy = F.pad(gy, (0, 0, 0, 1))
                edge = torch.maximum(gx, gy)
                rec_loss = (((rec - xa_t) ** 2) * (1.0 + cfg.edge_weight * edge)).mean()
            else:
                rec_loss = F.mse_loss(rec, xa_t)
            loss = loss + cfg.rec_weight * rec_loss
            rec_loss_val = float(rec_loss.detach().cpu())
        if cfg.cov_weight > 0:
            ec = ea - ea.mean(dim=0, keepdim=True)
            cov = (ec.T @ ec) / max(1, B - 1)
            off = cov - torch.diag(torch.diag(cov))
            cov_loss = (off.pow(2).sum()) / ea.shape[1]
            loss = loss + cfg.cov_weight * cov_loss
            cov_loss_val = float(cov_loss.detach().cpu())
        action_acc_val = None
        if cfg.action_weight > 0 and model.action_head is not None and action_pairs:
            Ba = min(B, len(action_pairs))
            idxa = [rng.randrange(len(action_pairs)) for _ in range(Ba)]
            abatch = [action_pairs[i] for i in idxa]
            xa2 = np.stack([frames_by_ep[e][t] for e, t, u, a in abatch], axis=0)
            xb2 = np.stack([frames_by_ep[e][u] for e, t, u, a in abatch], axis=0)
            act_target = torch.tensor([a for e, t, u, a in abatch], dtype=torch.long, device=device)
            ea2 = model.encode(frames_to_tensor(xa2, device))
            eb2 = model.encode(frames_to_tensor(xb2, device))
            action_logits = model.predict_action(ea2, eb2)
            action_loss = F.cross_entropy(action_logits, act_target)
            loss = loss + cfg.action_weight * action_loss
            action_acc_val = float((action_logits.argmax(1) == act_target).float().mean().detach().cpu())
            action_accs.append(action_acc_val)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        acc = 0.5 * ((logits.argmax(1) == labels).float().mean() + (logits.T.argmax(1) == labels).float().mean())
        losses.append(float(loss.detach().cpu()))
        accs.append(float(acc.detach().cpu()))
        stds.append(float(std.mean().detach().cpu()))
        sec_steps.append(time.perf_counter() - ts)
        if verbose and ((step + 1) % log_every == 0 or step == 0 or step == steps - 1):
            print(
                f"[r2] step {step + 1}/{steps} loss={losses[-1]:.4f} nce_acc={accs[-1]:.3f} "
                f"emb_std={stds[-1]:.3f} rec={rec_loss_val:.4f} cov={cov_loss_val:.4f} act_acc={action_acc_val} elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )
    try:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    except Exception:
        pass
    elapsed = time.perf_counter() - t_start
    mem = {}
    try:
        from .bench_optional import process_memory_summary  # type: ignore
    except Exception:
        mem = {}
    peak_vram = None
    if device.startswith("cuda"):
        peak_vram = int(torch.cuda.max_memory_allocated())
    summary = {
        "device": device,
        "steps": steps,
        "elapsed_sec": round(elapsed, 4),
        "sec_per_step_mean": round(float(np.mean(sec_steps)), 5),
        "pairs_available": len(pairs),
        "episodes": len(frames_by_ep),
        "frames_seen_bank": int(sum(len(x) for x in frames_by_ep)),
        "batch_size": B,
        "lr": lr,
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
        "loss_mean_last20": round(float(np.mean(losses[-20:])), 5),
        "nce_acc_first": round(accs[0], 4),
        "nce_acc_last20": round(float(np.mean(accs[-20:])), 4),
        "embedding_std_last20": round(float(np.mean(stds[-20:])), 4),
        "params": model.n_params(),
        "action_pairs_available": len(action_pairs),
        "action_acc_last20": round(float(np.mean(action_accs[-20:])), 4) if action_accs else None,
        "peak_vram_allocated_bytes": peak_vram,
        "torch": torch.__version__,
        "seed": seed,
    }
    return model, summary


def encode_frames(
    model, frames: np.ndarray, device: str = "auto", batch_size: int = 64
) -> np.ndarray:
    """Return encoder embeddings (N, embed_dim) float32; no labels involved."""
    _require_torch()
    device = choose_device(device) if device == "auto" else device
    model = model.to(device)
    was_training = model.training
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(frames), batch_size):
            x = frames_to_tensor(frames[s : s + batch_size], device)
            e = model.encode(x)
            out.append(e.detach().cpu().numpy().astype(np.float32))
    if was_training:
        model.train()
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.cfg.embed_dim), dtype=np.float32)


def save_encoder_checkpoint(path: str | Path, model, summary: dict, extra: Optional[dict] = None) -> None:
    _require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "mdl-phase0d-r1-perception-v0.1",
            "config": asdict(model.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "summary": summary,
            "extra": extra or {},
        },
        path,
    )


def load_encoder_checkpoint(path: str | Path, device: str = "cpu"):
    _require_torch()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = EncoderConfig(**ckpt["config"])
    model = ExperienceEncoder(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Baselines on the same probe pools / same readout
# ---------------------------------------------------------------------------

def encode_raw_pixel_downsample(frames: np.ndarray, grid: int = 16) -> np.ndarray:
    """Label-free fixed baseline: 80x80 RGB block-averaged to grid x grid."""
    n, h, w, c = frames.shape
    assert h == w and h % grid == 0
    step = h // grid
    x = frames.astype(np.float32) / 255.0
    x = x.reshape(n, grid, step, grid, step, c).mean(axis=(2, 4))
    return x.reshape(n, -1).astype(np.float32)


class Phase0CFeatureEncoder:
    """Global-pooled h+z features of the preserved Phase 0C action model (no oracle object centres)."""

    def __init__(self, checkpoint: str | Path, device: str = "cuda"):
        _require_torch()
        from ..phase0c.model import load_checkpoint

        self.device = device
        self.model, self.meta = load_checkpoint(checkpoint, map_location="cpu")
        self.model.to(device)
        self.model.eval()

    def encode_frames(self, frames: np.ndarray, batch_size: int = 32) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(frames), batch_size):
                x = torch.from_numpy(frames[s : s + batch_size].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(self.device)
                h, z = self.model.encode(x)
                hf = h.mean(dim=(2, 3)).cpu().numpy().astype(np.float32)
                zf = z.mean(dim=(2, 3)).cpu().numpy().astype(np.float32)
                out.append(np.concatenate([hf, zf], axis=1))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 192), dtype=np.float32)


# ---------------------------------------------------------------------------
# Linear readout / representation report (oracle labels used ONLY here)
# ---------------------------------------------------------------------------

def ridge_probe_fit(X: np.ndarray, y: np.ndarray, classes: list[str], lam: float = 1.0) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1)
    idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(y), len(classes)), dtype=np.float64)
    for i, lab in enumerate(y):
        Y[i, idx[lab]] = 1.0
    reg = lam * np.eye(Xb.shape[1])
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
    return {"mu": mu, "sd": sd, "W": W, "classes": list(classes)}


def ridge_probe_predict(probe: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Xs = (X - probe["mu"]) / probe["sd"]
    Xb = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1)
    return np.asarray(probe["classes"])[np.argmax(Xb @ probe["W"], axis=1)]


def _auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float | None:
    """Rank-based AUROC (higher score = more likely positive). Handles ties by average rank."""
    s = np.concatenate([scores_pos, scores_neg])
    npos, nneg = len(scores_pos), len(scores_neg)
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    # average ranks for ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    rpos = ranks[:npos].sum()
    return float((rpos - npos * (npos + 1) / 2.0) / (npos * nneg))


def _combo_centroids(X: np.ndarray, combos: list[str]) -> tuple[np.ndarray, list[str]]:
    names = sorted(set(combos))
    cs = []
    for n in names:
        cs.append(X[[i for i, c in enumerate(combos) if c == n]].mean(axis=0))
    C = np.stack(cs)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    return C, names


def representation_report(
    embeddings: dict[str, np.ndarray],
    pools: dict[str, ProbePool],
    fit_pool: str = "probe_fit",
    lam: float = 1.0,
) -> dict:
    """Fit linear readouts on probe_fit (oracle labels; evaluation only) and score every suite."""
    fit = pools[fit_pool]
    Xf = embeddings[fit_pool]
    ycolor = np.asarray([m["color"] for m in fit.meta])
    yshape = np.asarray([m["shape"] for m in fit.meta])
    cclasses = sorted(set(ycolor))
    sclasses = sorted(set(yshape))
    cprobe = ridge_probe_fit(Xf, ycolor, cclasses, lam=lam)
    sprobe = ridge_probe_fit(Xf, yshape, sclasses, lam=lam)
    # combo centroids from probe_fit (cosine NN); only used for geometry/OOD diagnostics
    combo_c, combo_names = _combo_centroids(Xf, [m["combo"] for m in fit.meta])

    out = {"fit_pool": fit_pool, "lam": lam, "suites": {}}
    Xf_n = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-9)
    sv = np.linalg.svd(Xf_n - Xf_n.mean(axis=0, keepdims=True), compute_uv=False)
    p = (sv**2) / max((sv**2).sum(), 1e-12)
    eff_rank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    out["embedding_stats"] = {
        "dim": int(Xf.shape[1]),
        "mean_dim_std": round(float(Xf.std(axis=0).mean()), 4),
        "effective_rank_probe_fit": round(eff_rank, 3),
    }
    novel_to_eval = ("novel_color", "novel_shape")
    known_combo_scores = {}
    for name, pool in pools.items():
        X = embeddings[name]
        if name in ("novel_color", "novel_shape"):
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            sims = Xn @ combo_c.T
            maxcos = sims.max(axis=1)
            known_combo_scores[name] = maxcos
            continue
        if name == fit_pool or name not in PROBE_SUITES:
            # still evaluate base/probe_fit; only skip unknown (novel attrs)
            pass
        tc = np.asarray([m["color"] for m in pool.meta])
        ts = np.asarray([m["shape"] for m in pool.meta])
        cc = ridge_probe_predict(cprobe, X)
        ss = ridge_probe_predict(sprobe, X)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        nn = np.argmax(Xn @ combo_c.T, axis=1)
        combo_acc = float((np.asarray(combo_names)[nn] == np.asarray([m["combo"] for m in pool.meta])).mean())
        out["suites"][name] = {
            "n": int(len(pool)),
            "color_acc": round(float((cc == tc).mean()), 4),
            "shape_acc": round(float((ss == ts).mean()), 4),
            "both_acc": round(float(((cc == tc) & (ss == ts)).mean()), 4),
            "combo_centroid_acc": round(combo_acc, 4),
        }
        if name == "base":
            Xn_base = Xn
            maxcos_base = (Xn_base @ combo_c.T).max(axis=1)
            known_combo_scores["base"] = maxcos_base
    # OOD diagnostics: known base vs novel attributes, using max cosine to known combo centroids
    if "base" in known_combo_scores:
        known = known_combo_scores["base"]
        novel_scores = {k: v for k, v in known_combo_scores.items() if k in novel_to_eval}
        out["ood_vs_known_base"] = {
            "mean_maxcos_known": round(float(known.mean()), 4),
            "mean_maxcos_novel": round(float(np.concatenate(list(novel_scores.values())).mean()), 4) if novel_scores else None,
            "auroc_known_vs_novel": round(_auroc(known, np.concatenate(list(novel_scores.values()))), 4)
            if novel_scores and len(novel_scores) == 2
            else None,
        }
    return out
