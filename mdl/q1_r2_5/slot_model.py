"""Object-centric D candidate: 3 object slots + 1 background slot, learned without oracle."""

from __future__ import annotations

import itertools
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import generate_episode, scene_seed_table
from .protocol import (
    SLOT_K_TOTAL, SLOT_DIM, SLOT_FEATURE_GRID,
    AE_TRAIN_STEPS, AE_UPDATES_PER_EPISODE, SLOT_BATCH_PAIRS,
    SLOT_RECON_WEIGHT, SLOT_TRANSITION_WEIGHT, SLOT_ALPHA_ENTROPY_WEIGHT,
    PROTOCOL_VERSION, N_STEPS, OBS_SIZE,
)


class SlotEncoder(nn.Module):
    def __init__(self, dim: int = SLOT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, dim, 3, stride=1, padding=1, bias=False), nn.GroupNorm(8, dim), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)  # B, D, 20, 20


class SlotObjectModel(nn.Module):
    def __init__(self, k_total: int = SLOT_K_TOTAL, dim: int = SLOT_DIM, iters: int = 3):
        super().__init__()
        self.k_total = int(k_total); self.dim = int(dim); self.iters = int(iters)
        self.encoder = SlotEncoder(dim)
        self.pos = nn.Parameter(torch.randn(1, dim, SLOT_FEATURE_GRID, SLOT_FEATURE_GRID) * 0.02)
        self.slots_mu = nn.Parameter(torch.randn(1, k_total, dim) * 0.1)
        self.slots_logsigma = nn.Parameter(torch.zeros(1, k_total, dim) * 0.0)
        self.to_q = nn.Linear(dim, dim); self.to_k = nn.Linear(dim, dim); self.to_v = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.norm_slots = nn.LayerNorm(dim); self.norm_tokens = nn.LayerNorm(dim)
        self.slot_rgb = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 3), nn.Sigmoid())
        self.dec_fc = nn.Linear(dim, 32 * 5 * 5)
        self.dec_net = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),   # 5 -> 10
            nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 24), nn.SiLU(),   # 10 -> 20
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 16), nn.SiLU(),   # 20 -> 40
            nn.ConvTranspose2d(16, 12, 4, stride=2, padding=1, bias=False), nn.GroupNorm(4, 12), nn.SiLU(),   # 40 -> 80
            nn.Conv2d(12, 3, 3, stride=1, padding=1), nn.Sigmoid(),
        )
        self.transition = nn.Sequential(nn.Linear(dim + 3, dim), nn.ReLU(), nn.Linear(dim, dim))

    def _init_slots(self, B: int, noise: bool):
        mu = self.slots_mu.expand(B, -1, -1)
        if noise and self.training:
            return mu + torch.randn_like(mu) * self.slots_logsigma.exp()
        return mu

    def forward(self, x):
        """x: (B,3,80,80) in [0,1]. Returns slots, attention (upsampled, K per pixel), composite RGB, recon."""
        B = x.shape[0]
        h = self.encoder(x)
        tokens = h.flatten(2).transpose(1, 2) + self.pos.flatten(2).transpose(1, 2)
        tokens = self.norm_tokens(tokens)
        k = self.to_k(tokens); v = self.to_v(tokens)
        slots = self._init_slots(B, noise=True)
        attn = None
        for _ in range(self.iters):
            slots_prev = slots
            slots_n = self.norm_slots(slots)
            q = self.to_q(slots_n)
            logits = torch.einsum("bnd,bkd->bkn", k, q) / (self.dim ** 0.5)
            attn = F.softmax(logits, dim=1)  # B,K,N, sum over slots = 1 per token
            weights = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
            updates = torch.einsum("bkn,bnd->bkd", weights, v)
            flat = slots.reshape(B * self.k_total, self.dim)
            upd = updates.reshape(B * self.k_total, self.dim)
            slots = self.gru(flat, upd).reshape(B, self.k_total, self.dim)
            slots = slots + self.mlp(self.norm_slots(slots))
        attn_map = attn.reshape(B, self.k_total, SLOT_FEATURE_GRID, SLOT_FEATURE_GRID)
        attn_up = F.interpolate(attn_map, size=(OBS_SIZE, OBS_SIZE), mode="bilinear", align_corners=False)
        attn_up = attn_up.clamp_min(1e-6)
        attn_up = attn_up / attn_up.sum(dim=1, keepdim=True)
        rgb = self.slot_rgb(slots)  # B,K,3 (diagnostic palette)
        dec_in = self.dec_fc(slots).reshape(B * self.k_total, 32, 5, 5)
        dec = self.dec_net(dec_in).reshape(B, self.k_total, 3, OBS_SIZE, OBS_SIZE)
        recon = (attn_up[:, :, None, :, :] * dec).sum(dim=1)  # B,3,80,80
        return {"slots": slots, "attn_up": attn_up, "attn_map": attn_map, "slot_rgb": rgb,
                "slot_decoded": dec, "recon": recon}

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> dict:
        self.eval(); out = self.forward(x)
        attn = out["attn_up"]
        masks = attn.argmax(dim=1)
        out["masks_argmax"] = masks
        return out

    def predict_next_slots(self, slots, action_control):
        # action_control: (B,3) normalized: dx,dy in pixels, dtheta/15 deg
        a = torch.as_tensor(action_control, dtype=slots.dtype, device=slots.device)
        if a.dim() == 1: a = a.unsqueeze(0)
        a = a.unsqueeze(1).expand(-1, slots.shape[1], -1)
        inp = torch.cat([slots, a], dim=-1)
        return slots + self.transition(inp)


def _match_slots_by_masks(attn_a, attn_b):
    """attn: B,K,H,W normalized over K; return index tensor B,K minimizing mask cosine cost."""
    B, K, H, W = attn_a.shape
    A = attn_a.reshape(B, K, -1); Bm = attn_b.reshape(B, K, -1)
    A = A / (A.norm(dim=-1, keepdim=True) + 1e-8); Bm = Bm / (Bm.norm(dim=-1, keepdim=True) + 1e-8)
    cost = -torch.einsum("bkn,bln->bkl", A, Bm)  # B,K,K
    perms = list(itertools.permutations(range(K)))
    cost_perms = torch.stack([sum(cost[:, k, perm[k]] for k in range(K)) for perm in perms], dim=0)  # P,B
    best = cost_perms.argmin(dim=0)  # B
    perm_tensor = torch.tensor(perms, dtype=torch.long, device=attn_a.device)
    return perm_tensor[best]  # B,K


def slot_pair_loss(model: SlotObjectModel, frames_t: torch.Tensor, frames_next: torch.Tensor,
                   actions) -> dict:
    """Reconstruction on both frames + unsupervised temporal slot transition consistency.

    Matching uses only model attention masks, never oracle identities/boxes.
    """
    N = frames_t.shape[0]
    allf = torch.cat([frames_t, frames_next], dim=0)
    out = model(allf)
    out_t = {k: (v[:N] if isinstance(v, torch.Tensor) and v.shape[0] == N else v) for k, v in out.items()}
    out_n = {k: (v[N:] if isinstance(v, torch.Tensor) and v.shape[0] == 2 * N else v) for k, v in out.items()}
    recon_t = out["recon"][:N]; recon_n = out["recon"][N:]
    loss_rec = 0.5 * (F.mse_loss(recon_t, frames_t) + F.mse_loss(recon_n, frames_next))
    perm = _match_slots_by_masks(out["attn_up"][:N].detach(), out["attn_up"][N:].detach())
    pred = model.predict_next_slots(out["slots"][:N], actions)
    target = torch.gather(out["slots"][N:], 1, perm.unsqueeze(-1).expand(-1, -1, out["slots"].shape[-1]))
    loss_trans = F.mse_loss(pred, target)
    attn = out["attn_up"]
    ent = -(attn * (attn + 1e-8).log()).sum(dim=1).mean()
    marginal = attn.mean(dim=(2, 3))  # B,K
    usage_kl = (marginal * (marginal * model.k_total + 1e-8).log()).sum(dim=1).mean()
    loss = (SLOT_RECON_WEIGHT * loss_rec + SLOT_TRANSITION_WEIGHT * loss_trans
            + 0.002 * ent + 0.02 * usage_kl)
    return {"loss": loss, "recon": loss_rec, "transition": loss_trans, "entropy": ent,
            "usage_kl": usage_kl, "out": out}


class SlotReplayTrainer:
    strategy_name = "D_slots"

    def __init__(self, run_seed: int, *, device: str = "cuda"):
        self.run_seed = int(run_seed); self.device = str(device) if str(device) != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SlotObjectModel().to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.rng = random.Random(int(run_seed) + 29)
        self.buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.history: list[dict] = []
        self._step_count = 0

    def _sample_pairs(self, B: int = SLOT_BATCH_PAIRS):
        idxs = [self.rng.randrange(len(self.buffer)) for _ in range(B)]
        f0 = np.stack([self.buffer[i][0] for i in idxs], axis=0)
        f1 = np.stack([self.buffer[i][1] for i in idxs], axis=0)
        ac = np.stack([self.buffer[i][2] for i in idxs], axis=0).astype(np.float32)
        t0 = torch.from_numpy(f0).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        t1 = torch.from_numpy(f1).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        return t0, t1, torch.from_numpy(ac).to(self.device)

    def train(self) -> dict:
        seeds = scene_seed_table(self.run_seed)["train"]
        t0 = time.perf_counter(); c0 = time.process_time()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for ep_i, scene_seed in enumerate(seeds):
            ep = generate_episode(int(scene_seed), "train", ep_i)
            for t in range(N_STEPS):
                a = ep["actions"][t]["control"]
                an = np.asarray([float(a[0]), float(a[1]), float(a[2]) / 15.0], dtype=np.float32)
                self.buffer.append((ep["frames"][t].copy(), ep["frames"][t + 1].copy(), an))
            for _ in range(AE_UPDATES_PER_EPISODE):
                f0, f1, ac = self._sample_pairs()
                self.model.train(); self.opt.zero_grad(set_to_none=True)
                res = slot_pair_loss(self.model, f0, f1, ac)
                res["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.opt.step(); self._step_count += 1
                self.history.append({"loss": float(res["loss"].detach()), "recon": float(res["recon"].detach()),
                                     "transition": float(res["transition"].detach()), "entropy": float(res["entropy"].detach())})
        self.model.eval()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return {
            "mode": "online_slot_reconstruction_transition", "strategy": self.strategy_name, "run_seed": self.run_seed,
            "episodes_seen": len(seeds), "updates": self._step_count, "batch_pairs": SLOT_BATCH_PAIRS,
            "batch_frames": 2 * SLOT_BATCH_PAIRS, "replay_frames": self._step_count * 2 * SLOT_BATCH_PAIRS,
            "replay_samples": self._step_count * 2 * SLOT_BATCH_PAIRS,
            "params_encoder": int(sum(p.numel() for p in self.model.encoder.parameters())),
            "params_model": int(sum(p.numel() for p in self.model.parameters())),
            "elapsed_sec": round(time.perf_counter() - t0, 3), "cpu_sec": round(time.process_time() - c0, 3),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if self.device.startswith("cuda") else None,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if self.device.startswith("cuda") else None,
            "first_loss": round(self.history[0]["loss"], 5), "last_loss": round(self.history[-1]["loss"], 5),
        }

    def save(self, path: str | Path, extra: dict | None = None):
        ex = dict(extra or {}); ex.update({"protocol": PROTOCOL_VERSION, "strategy": self.strategy_name, "run_seed": self.run_seed,
                                           "k_total": SLOT_K_TOTAL, "dim": SLOT_DIM, "feature_grid": SLOT_FEATURE_GRID})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": self.model.state_dict(), "meta": ex}, path)

    @staticmethod
    def load(path: str | Path, device: str = "cuda"):
        ck = torch.load(path, map_location=device, weights_only=False)
        model = SlotObjectModel(k_total=int(ck["meta"].get("k_total", SLOT_K_TOTAL)), dim=int(ck["meta"].get("dim", SLOT_DIM))).to(device)
        model.load_state_dict(ck["model_state"]); model.eval()
        return model, ck["meta"]
