"""A (global full-frame S3_SIL) and C (oracle-crop diagnostic) training under the same budget."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

from ..q1.train import Q1Objective, _ReconDecoder
from ..r1.perception import ExperienceEncoder, choose_device, frames_to_tensor
from ..q1_r2_3.model import make_s3_trainer
from ..q1_r2_2.regions import _crop_square
from .env import generate_episode, learner_view, scene_seed_table
from .protocol import AE_TRAIN_STEPS, AE_UPDATES_PER_EPISODE, AE_BATCH_FRAMES, N_STEPS, PROTOCOL_VERSION


def _sample_rgb_observation(ep: dict) -> list[np.ndarray]:
    return [np.asarray(f, dtype=np.uint8) for f in ep["frames"]]


def _oracle_crops(ep: dict) -> list[np.ndarray]:
    """Oracle-only crop extraction; never used by A/B/D."""
    out = []
    for t, tr in enumerate(ep["oracle"]["truth"]):
        frame = ep["frames"][t]
        for o in tr["objects"]:
            if o["visible_pixels"] >= 12:
                crop = _crop_square(frame, o["visible_mask"], out_size=80, pad_scale=1.16)
                out.append(np.asarray(crop, dtype=np.uint8))
    return out


class _BaseS3Trainer:
    strategy_name = "base"

    def __init__(self, run_seed: int, *, device: str = "cuda", oracle_crops: bool = False):
        self.run_seed = int(run_seed); self.device = choose_device(device); self.oracle_crops = bool(oracle_crops)
        self.obj: Q1Objective = make_s3_trainer(self.run_seed, self.device)
        self.rng = random.Random(self.run_seed + 23)
        self.buffer: list[np.ndarray] = []
        self.history: list[dict] = []
        self._step_count = 0
        self.crops_seen = 0; self.episodes_seen = 0

    def _sample(self, B: int = AE_BATCH_FRAMES) -> np.ndarray:
        if not self.buffer:
            raise RuntimeError("empty replay buffer")
        return np.stack([self.buffer[self.rng.randrange(len(self.buffer))] for _ in range(B)], axis=0)

    def _s3_step(self) -> dict[str, float]:
        import torch
        import torch.nn.functional as F
        cfg = self.obj.cfg; B = AE_BATCH_FRAMES
        self.obj.model.train(); self.obj.decoder.train(); self.obj.opt.zero_grad(set_to_none=True)
        x = self._sample(B); xt = frames_to_tensor(x, self.device)
        e = self.obj.model.encode(xt); rgb, mask_logits = self.obj.decoder(e)
        loss_rgb = F.mse_loss(torch.sigmoid(rgb), xt)
        gray = xt.mean(dim=1, keepdim=True)
        border = torch.cat([
            gray[:, :, :2, :].reshape(B, -1), gray[:, :, -2:, :].reshape(B, -1),
            gray[:, :, :, :2].reshape(B, -1), gray[:, :, :, -2:].reshape(B, -1),
        ], dim=1)
        bg = border.median(dim=1).values.view(B, 1, 1, 1)
        mask_t = ((gray - bg).abs() > 0.15).float()
        loss_mask = F.binary_cross_entropy_with_logits(mask_logits, mask_t)
        reg = self.obj._cov_var(e, cfg.s3_var_weight, cfg.s3_cov_weight)
        loss = cfg.s3_rgb_weight * loss_rgb + cfg.s3_mask_weight * loss_mask + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.obj.model.parameters(), 5.0)
        self.obj.opt.step(); self._step_count += 1
        return {"loss": float(loss.detach()), "rgb": float(loss_rgb.detach()), "mask": float(loss_mask.detach())}

    def train(self) -> dict:
        import torch
        seeds = scene_seed_table(self.run_seed)["train"]
        t0 = time.perf_counter(); c0 = time.process_time()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for ep_i, scene_seed in enumerate(seeds):
            ep = generate_episode(int(scene_seed), "train", ep_i)
            obs = _oracle_crops(ep) if self.oracle_crops else _sample_rgb_observation(ep)
            self.buffer.extend(obs)
            if self.oracle_crops:
                self.crops_seen += len(obs)
            self.episodes_seen += 1
            for _ in range(AE_UPDATES_PER_EPISODE):
                self.history.append(self._s3_step())
        self.obj.model.eval(); self.obj.decoder.eval()
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return {
            "mode": "online_s3_sil", "strategy": self.strategy_name, "run_seed": self.run_seed,
            "episodes_seen": self.episodes_seen, "updates": self._step_count, "batch_frames": AE_BATCH_FRAMES,
            "replay_samples": self._step_count * AE_BATCH_FRAMES, "crops_seen": self.crops_seen,
            "params_encoder": int(sum(p.numel() for p in self.obj.model.parameters())),
            "params_decoder": int(sum(p.numel() for p in self.obj.decoder.parameters())),
            "elapsed_sec": round(time.perf_counter() - t0, 3), "cpu_sec": round(time.process_time() - c0, 3),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if self.device.startswith("cuda") else None,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if self.device.startswith("cuda") else None,
            "first_loss": round(self.history[0]["loss"], 5), "last_loss": round(self.history[-1]["loss"], 5),
        }

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        ex = dict(extra or {}); ex.update({"protocol": PROTOCOL_VERSION, "strategy": self.strategy_name, "run_seed": self.run_seed})
        self.obj.save(path, extra=ex)


class GlobalS3Trainer(_BaseS3Trainer):
    strategy_name = "A_global"

    def __init__(self, run_seed: int, *, device: str = "cuda"):
        super().__init__(run_seed, device=device, oracle_crops=False)


class OracleCropS3Trainer(_BaseS3Trainer):
    strategy_name = "C_oracle"

    def __init__(self, run_seed: int, *, device: str = "cuda"):
        super().__init__(run_seed, device=device, oracle_crops=True)
