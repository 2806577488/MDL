"""D1 formal candidate: learned temporal-change objectness regions + object features.

This replaced the collapsed slot-attention attempt D0 during Stage B development
(documented in the report). It is a learned objectness/segmentation module
supervised only by self-supervised temporal pixel change of learner-visible frames;
it never reads oracle regions/identities/labels. Object identity embedding uses
the shared full-frame S3 encoder; continuity is handled by the common tracker.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..q1_r2_2.regions import _dilate, _open_close
from .env import generate_episode, scene_seed_table
from .protocol import (
    AE_TRAIN_STEPS, AE_UPDATES_PER_EPISODE, AE_BATCH_FRAMES, N_STEPS, OBS_SIZE,
    PROTOCOL_VERSION,
)


class MotionObjectnessNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),   # 40
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),  # 20
            nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),  # 20
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),  # 40
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1, bias=False), nn.GroupNorm(8, 16), nn.SiLU(),  # 80
            nn.Conv2d(16, 1, 3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def _target_motion(frame_prev: np.ndarray, frame_next: np.ndarray) -> np.ndarray | None:
    diff = np.abs(frame_next.astype(np.int16) - frame_prev.astype(np.int16)).max(axis=2)
    m = diff > 12
    if int(m.sum()) == 0 or int(m.sum()) > int(0.30 * OBS_SIZE * OBS_SIZE):
        return None
    m = _open_close(m)
    m = _dilate(_dilate(m))
    return m


class MotionObjectnessTrainer:
    strategy_name = "D_motion"

    def __init__(self, run_seed: int, *, device: str = "cuda"):
        self.run_seed = int(run_seed); self.device = str(device) if str(device) != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MotionObjectnessNet().to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.rng = random.Random(int(run_seed) + 31)
        self.buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.history: list[dict] = []
        self._step = 0

    def _sample(self, B: int = AE_BATCH_FRAMES):
        idxs = [self.rng.randrange(len(self.buffer)) for _ in range(B)]
        fr = np.stack([self.buffer[i][0] for i in idxs], axis=0)
        tg = np.stack([self.buffer[i][1] for i in idxs], axis=0).astype(np.float32)
        x = torch.from_numpy(fr).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        y = torch.from_numpy(tg).unsqueeze(1).to(self.device)
        return x, y

    def train(self) -> dict:
        seeds = scene_seed_table(self.run_seed)["train"]
        t0 = time.perf_counter(); c0 = time.process_time()
        if self.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
        for ep_i, scene_seed in enumerate(seeds):
            ep = generate_episode(int(scene_seed), "train", ep_i)
            for t in range(N_STEPS):
                tg = _target_motion(ep["frames"][t], ep["frames"][t + 1])
                if tg is None: continue
                self.buffer.append((ep["frames"][t].copy(), tg.copy()))
                self.buffer.append((ep["frames"][t + 1].copy(), tg.copy()))
            for _ in range(AE_UPDATES_PER_EPISODE):
                x, y = self._sample()
                self.model.train(); self.opt.zero_grad(set_to_none=True)
                logits = self.model(x)
                bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(4.0, device=self.device))
                prob = torch.sigmoid(logits)
                inter = (prob * y).sum(); dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + y.sum() + 1.0)
                loss = bce + 0.5 * dice
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.opt.step(); self._step += 1
                self.history.append({"loss": float(loss.detach()), "bce": float(bce.detach()), "dice": float(dice.detach())})
        self.model.eval()
        if self.device.startswith("cuda"): torch.cuda.synchronize()
        return {
            "mode": "self_supervised_temporal_change_objectness", "strategy": self.strategy_name, "run_seed": self.run_seed,
            "episodes_seen": len(seeds), "updates": self._step, "batch_frames": AE_BATCH_FRAMES,
            "replay_samples": self._step * AE_BATCH_FRAMES, "buffer_items": len(self.buffer),
            "params_model": int(sum(p.numel() for p in self.model.parameters())),
            "elapsed_sec": round(time.perf_counter() - t0, 3), "cpu_sec": round(time.process_time() - c0, 3),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if self.device.startswith("cuda") else None,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if self.device.startswith("cuda") else None,
            "first_loss": round(self.history[0]["loss"], 5), "last_loss": round(self.history[-1]["loss"], 5),
            "note": "target is temporal pixel change of learner-visible frames; no oracle masks/identities/labels; not CTF foreground target.",
        }

    def save(self, path: str | Path, extra: dict | None = None):
        ex = dict(extra or {}); ex.update({"protocol": PROTOCOL_VERSION, "strategy": self.strategy_name, "run_seed": self.run_seed})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"proposal_state": self.model.state_dict(), "meta": ex}, path)

    @staticmethod
    def load(path: str | Path, device: str = "cuda"):
        ck = torch.load(path, map_location=device, weights_only=False)
        m = MotionObjectnessNet().to(device); m.load_state_dict(ck["proposal_state"]); m.eval()
        return m, ck["meta"]
