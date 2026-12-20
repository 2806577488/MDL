"""Q1 candidates S1/S2/S3: offline C and true sequential online D training."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..r1.perception import EncoderConfig, ExperienceEncoder, choose_device, frames_to_tensor


@dataclass(frozen=True)
class Q1TrainConfig:
    candidate: str = "S1_TCR"
    steps: int = 900
    batch_size: int = 64
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    seed: int = 1000
    device: str = "auto"
    # S1 TCR
    s1_rec_weight: float = 0.5
    s1_action_weight: float = 0.5
    s1_var_weight: float = 0.05
    s1_max_gap: int = 3
    # S2 JEPA-roll
    s2_ema: float = 0.99
    s2_var_weight: float = 0.05
    s2_cov_weight: float = 0.02
    s2_recon_weight: float = 0.25
    s2_roll_rotate_weight: float = 3.0
    # S3 SilhouetteRecon
    s3_rgb_weight: float = 0.5
    s3_mask_weight: float = 2.0
    s3_var_weight: float = 0.05
    s3_cov_weight: float = 0.02


def make_encoder(cfg: Q1TrainConfig, *, rec_weight: float = 0.0, action_weight: float = 0.0) -> ExperienceEncoder:
    ecfg = EncoderConfig(
        channels=(32, 64, 96, 128), embed_dim=64, hidden_dim=256,
        rec_weight=rec_weight, action_weight=action_weight, num_actions=11,
        seed=cfg.seed, steps=cfg.steps, batch_size=cfg.batch_size, lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    return ExperienceEncoder(ecfg)


class _Episodes:
    def __init__(self, bank: list[dict]):
        self.frames = [np.asarray(ep["frames"], dtype=np.uint8) for ep in bank]
        self.actions = [list(ep["actions"]) for ep in bank]
        self.pairs = []
        self.trans = []  # (t, action, weight)
        self.frames_per_ep = []
        for ep in bank:
            fr = np.asarray(ep["frames"], dtype=np.uint8)
            T = len(fr)
            ps = []
            for t in range(T - 1):
                for gap in (1, 2, 3):
                    u = t + gap
                    if u >= T:
                        break
                    diff = float(np.mean(np.abs(fr[t].astype(np.int16) - fr[u].astype(np.int16))))
                    if diff >= 0.15:
                        ps.append((t, u))
            self.pairs.append(ps)
            ts = []
            for t in range(T - 1):
                diff = float(np.mean(np.abs(fr[t].astype(np.int16) - fr[t + 1].astype(np.int16))))
                if diff >= 0.15:
                    w = 3.0 if int(ep["actions"][t]) in (9, 10) else 1.0
                    ts.append((t, int(ep["actions"][t]), w))
            self.trans.append(ts)
            self.frames_per_ep.append(T)


def _sample_items(rng: random.Random, lists, seen: int, B: int, weighted: bool = False):
    out = []
    guard = 0
    while len(out) < B and guard < B * 50:
        guard += 1
        ei = rng.randrange(seen)
        L = lists[ei]
        if not L:
            continue
        if weighted:
            ws = [x[2] for x in L]
            out.append((ei, rng.choices(L, weights=ws, k=1)[0]))
        else:
            out.append((ei, L[rng.randrange(len(L))]))
    if len(out) < B:
        raise RuntimeError("not enough eligible samples; check experience stream")
    return out


class Q1Objective:
    """Common train-step interface for S1/S2/S3 with optional trainer-only heads."""

    def __init__(self, cfg: Q1TrainConfig):
        self.cfg = cfg
        torch.manual_seed(int(cfg.seed))
        self.device = choose_device(cfg.device)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.seed))
        self.name = cfg.candidate
        if self.name == "S1_TCR":
            self.model = make_encoder(cfg, rec_weight=1.0, action_weight=1.0).to(self.device)
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        elif self.name == "S2_JEPA":
            self.model = make_encoder(cfg).to(self.device)
            self.target = copy.deepcopy(self.model).eval()
            self.predictor = nn.Sequential(nn.Linear(64 + 11, 256), nn.SiLU(), nn.Linear(256, 64)).to(self.device)
            self.dec2 = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 3 * 20 * 20)).to(self.device)
            params = list(self.model.parameters()) + list(self.predictor.parameters()) + list(self.dec2.parameters())
            self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        elif self.name == "S3_SIL":
            self.model = make_encoder(cfg).to(self.device)
            self.decoder = _ReconDecoder(64).to(self.device)
            self.opt = torch.optim.AdamW(list(self.model.parameters()) + list(self.decoder.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            raise ValueError(self.name)

    def _action_onehot(self, actions: torch.Tensor) -> torch.Tensor:
        return F.one_hot(actions.long(), num_classes=11).float()

    def _cov_var(self, e: torch.Tensor, var_w: float, cov_w: float):
        loss = torch.tensor(0.0, device=e.device)
        if var_w > 0:
            std = torch.sqrt(e.var(dim=0) + 1e-4)
            loss = loss + var_w * F.relu(1.0 - std).mean()
        if cov_w > 0:
            c = e - e.mean(dim=0, keepdim=True)
            cov = (c.T @ c) / max(1, e.shape[0] - 1)
            off = cov - torch.diag(torch.diag(cov))
            loss = loss + cov_w * (off.pow(2).sum() / e.shape[1])
        return loss

    def step(self, data: _Episodes, seen: int, rng: random.Random) -> dict:
        cfg = self.cfg
        B = int(cfg.batch_size)
        device = self.device
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        stats = {}
        if self.name == "S1_TCR":
            pairs = _sample_items(rng, data.pairs, seen, B)
            xa = np.stack([data.frames[ei][t] for ei, (t, u) in pairs]).astype(np.uint8)
            xp = np.stack([data.frames[ei][u] for ei, (t, u) in pairs]).astype(np.uint8)
            ea, pa, ha = self.model(frames_to_tensor(xa, device))
            ep, pp, hp = self.model(frames_to_tensor(xp, device))
            za = F.normalize(pa, dim=1)
            zp = F.normalize(pp, dim=1)
            logits = za @ zp.T / 0.15
            labels = torch.arange(B, device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            rec = self.model.reconstruct(ha)
            loss_rec = F.mse_loss(rec, frames_to_tensor(xa, device))
            std = torch.sqrt(ea.var(dim=0) + 1e-4)
            loss = loss_nce + cfg.s1_var_weight * F.relu(1.0 - std).mean() + cfg.s1_rec_weight * loss_rec
            acts = _sample_items(rng, data.trans, seen, B)
            xa2 = np.stack([data.frames[ei][t] for ei, (t, a, w) in acts]).astype(np.uint8)
            xb2 = np.stack([data.frames[ei][t + 1] for ei, (t, a, w) in acts]).astype(np.uint8)
            at = torch.tensor([a for ei, (t, a, w) in acts], dtype=torch.long, device=device)
            ea2 = self.model.encode(frames_to_tensor(xa2, device))
            eb2 = self.model.encode(frames_to_tensor(xb2, device))
            al = self.model.predict_action(ea2, eb2)
            loss_act = F.cross_entropy(al, at)
            loss = loss + cfg.s1_action_weight * loss_act
            stats = {"loss": float(loss.detach()), "nce": float(loss_nce.detach()), "rec": float(loss_rec.detach()), "action": float(loss_act.detach())}
        elif self.name == "S2_JEPA":
            items = _sample_items(rng, data.trans, seen, B, weighted=True)
            xa = np.stack([data.frames[ei][t] for ei, (t, a, w) in items]).astype(np.uint8)
            xb = np.stack([data.frames[ei][t + 1] for ei, (t, a, w) in items]).astype(np.uint8)
            actions = torch.tensor([a for ei, (t, a, w) in items], dtype=torch.long, device=device)
            xa_t = frames_to_tensor(xa, device)
            xb_t = frames_to_tensor(xb, device)
            e = self.model.encode(xa_t)
            with torch.no_grad():
                tgt = self.target.encode(xb_t)
            pred = self.predictor(torch.cat([e, self._action_onehot(actions)], dim=1))
            loss_pred = 1.0 - F.cosine_similarity(pred, tgt, dim=1).mean()
            rec = self.dec2(e).view(-1, 3, 20, 20)
            tgt20 = F.interpolate(xa_t, size=(20, 20), mode="area")
            loss_rec = F.mse_loss(torch.sigmoid(rec), tgt20)
            reg = self._cov_var(e, cfg.s2_var_weight, cfg.s2_cov_weight)
            loss = loss_pred + cfg.s2_recon_weight * loss_rec + reg
            stats = {"loss": float(loss.detach()), "pred": float(loss_pred.detach()), "rec": float(loss_rec.detach())}
        else:
            xs = []
            for _ in range(B):
                ei = rng.randrange(seen)
                t = rng.randrange(data.frames_per_ep[ei])
                xs.append(data.frames[ei][t])
            x = np.stack(xs).astype(np.uint8)
            xt = frames_to_tensor(x, device)
            e = self.model.encode(xt)
            rgb, mask_logits = self.decoder(e)
            loss_rgb = F.mse_loss(torch.sigmoid(rgb), xt)
            gray = xt.mean(dim=1, keepdim=True)
            border = torch.cat([
                gray[:, :, :2, :].reshape(B, -1), gray[:, :, -2:, :].reshape(B, -1),
                gray[:, :, :, :2].reshape(B, -1), gray[:, :, :, -2:].reshape(B, -1),
            ], dim=1)
            bg = border.median(dim=1).values.view(B, 1, 1, 1)
            diff = (gray - bg).abs()
            mask_t = (diff > 0.15).float()
            loss_mask = F.binary_cross_entropy_with_logits(mask_logits, mask_t)
            reg = self._cov_var(e, cfg.s3_var_weight, cfg.s3_cov_weight)
            loss = cfg.s3_rgb_weight * loss_rgb + cfg.s3_mask_weight * loss_mask + reg
            stats = {"loss": float(loss.detach()), "rgb": float(loss_rgb.detach()), "mask": float(loss_mask.detach())}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.opt.step()
        if self.name == "S2_JEPA":
            with torch.no_grad():
                for pt, po in zip(self.target.parameters(), self.model.parameters()):
                    pt.data.mul_(cfg.s2_ema).add_(po.data, alpha=1.0 - cfg.s2_ema)
        stats["loss"] = round(float(stats["loss"]), 5)
        return stats

    def save(self, path: str | Path, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pack = {
            "format": "mdl-q1-r2.1-encoder-v0.1",
            "candidate": self.name,
            "encoder_config": asdict(self.model.cfg),
            "encoder_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "extra": extra or {},
        }
        if self.name == "S2_JEPA":
            pack["predictor_state"] = {k: v.detach().cpu() for k, v in self.predictor.state_dict().items()}
            pack["dec2_state"] = {k: v.detach().cpu() for k, v in self.dec2.state_dict().items()}
        if self.name == "S3_SIL":
            pack["recon_decoder_state"] = {k: v.detach().cpu() for k, v in self.decoder.state_dict().items()}
        torch.save(pack, path)


class _ReconDecoder(nn.Module):
    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(embed_dim, 256), nn.SiLU(), nn.Linear(256, 32 * 5 * 5), nn.SiLU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.SiLU(),   # 10
            nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1), nn.SiLU(),   # 20
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1), nn.SiLU(),   # 40
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.SiLU(),    # 80
        )
        self.rgb_head = nn.Conv2d(8, 3, 3, padding=1)
        self.mask_head = nn.Conv2d(8, 1, 3, padding=1)

    def forward(self, e: torch.Tensor):
        z = self.fc(e).view(-1, 32, 5, 5)
        h = self.deconv(z)
        return self.rgb_head(h), self.mask_head(h)


def _train_loop(trainer: Q1Objective, data: _Episodes, plan: list[int], rng: random.Random, mode: str) -> list[dict]:
    """plan: list of number of steps to perform; mode offline uses all episodes; online adds episodes."""
    history = []
    if mode == "offline":
        seen = len(data.frames)
        for i, nsteps in enumerate(plan):
            for _ in range(nsteps):
                history.append(trainer.step(data, seen, rng))
    else:
        for ep_idx, nsteps in enumerate(plan):
            seen = ep_idx + 1
            for _ in range(nsteps):
                history.append(trainer.step(data, seen, rng))
    return history


def train_offline(cfg: Q1TrainConfig, bank: list[dict], *, steps: Optional[int] = None, log_every: int = 200) -> tuple[Q1Objective, list[dict], dict]:
    t0 = time.perf_counter()
    trainer = Q1Objective(cfg)
    data = _Episodes(bank)
    rng = random.Random(int(cfg.seed) + 17)
    steps = int(steps if steps is not None else cfg.steps)
    plan = [steps]
    hist = _train_loop(trainer, data, plan, rng, "offline")
    elapsed = time.perf_counter() - t0
    summary = {"mode": "offline", "steps": steps, "elapsed_sec": round(elapsed, 3), "candidate": cfg.candidate, "params_encoder": int(sum(p.numel() for p in trainer.model.parameters())), "final": hist[-1] if hist else None}
    return trainer, hist, summary


def train_online(cfg: Q1TrainConfig, bank: list[dict], *, steps_per_episode: int = 3, checkpoint_every: int = 60) -> tuple[Q1Objective, list[dict], dict, dict]:
    t0 = time.perf_counter()
    trainer = Q1Objective(cfg)
    data = _Episodes(bank)
    rng = random.Random(int(cfg.seed) + 23)
    hist = []
    snapshots = {}
    for ep_idx in range(len(bank)):
        for _ in range(steps_per_episode):
            hist.append(trainer.step(data, ep_idx + 1, rng))
        n = ep_idx + 1
        if n % checkpoint_every == 0 or n == len(bank):
            snapshots[n] = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
    elapsed = time.perf_counter() - t0
    summary = {"mode": "online", "steps": steps_per_episode * len(bank), "steps_per_episode": steps_per_episode, "episodes_seen": len(bank), "replay_samples": steps_per_episode * len(bank) * int(cfg.batch_size), "simulated_experiences": 0, "elapsed_sec": round(elapsed, 3), "candidate": cfg.candidate, "params_encoder": int(sum(p.numel() for p in trainer.model.parameters()))}
    return trainer, hist, summary, snapshots
