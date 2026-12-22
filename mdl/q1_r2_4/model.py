"""Online R2.4 camera experience trainer using the unchanged Q1-R2.3 S3_SIL learner."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..q1.train import Q1Objective, Q1TrainConfig, _ReconDecoder
from ..r1.perception import ExperienceEncoder, choose_device, frames_to_tensor
from ..q1_r2_3.model import make_s3_trainer
from .experience import generate_episode_r24, scene_seed_table
from .protocol import (
    BATCH_SIZE, CHECKPOINT_EVERY, LR, STEPS_PER_EPISODE, TOTAL_STEPS, WEIGHT_DECAY,
    STRATEGIES, N_TRAIN,
)


def _snapshot(obj: Q1Objective) -> dict[str, Any]:
    return {
        "encoder_state": {k: v.detach().cpu().clone() for k, v in obj.model.state_dict().items()},
        "decoder_state": {k: v.detach().cpu().clone() for k, v in obj.decoder.state_dict().items()},
    }


class OnlineCameraS3R24:
    """Online 3-step-per-episode S3_SIL loop; every camera slot/observation is counted."""

    def __init__(self, run_seed: int, strategy: str, *, matched_zoom: float | None = None,
                 device: str = "cuda"):
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        self.run_seed = int(run_seed)
        self.strategy = strategy
        self.matched_zoom = matched_zoom
        self.device = choose_device(device)
        self.obj: Q1Objective = make_s3_trainer(self.run_seed, self.device)
        self.rng = random.Random(self.run_seed + 23)
        self.frames: list[np.ndarray] = []
        self.episodes: list[dict] = []
        self.history: list[dict] = []
        self.snapshots: dict[str, dict] = {}
        self._step_count = 0

    def _sample_frames(self, B: int = BATCH_SIZE) -> np.ndarray:
        if not self.frames:
            raise RuntimeError("no observations seen")
        return np.stack([self.frames[self.rng.randrange(len(self.frames))] for _ in range(B)], axis=0).astype(np.uint8)

    def _s3_step(self) -> dict[str, float]:
        import torch
        import torch.nn.functional as F
        cfg = self.obj.cfg; B = int(cfg.batch_size)
        self.obj.model.train(); self.obj.decoder.train(); self.obj.opt.zero_grad(set_to_none=True)
        x = self._sample_frames(B); xt = frames_to_tensor(x, self.device)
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

    def train(self, *, checkpoint_every: int = CHECKPOINT_EVERY) -> dict[str, Any]:
        import torch
        seeds = scene_seed_table(self.run_seed)["train"]
        if len(seeds) != N_TRAIN:
            raise RuntimeError("unexpected train seed count")
        t0 = time.perf_counter(); c0 = time.process_time()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for ep_i, scene_seed in enumerate(seeds):
            if self.strategy in ("B_zoom_only", "C_pan_only", "D_combo"):
                self.obj.model.eval(); self.obj.decoder.eval()
            ep = generate_episode_r24(
                int(scene_seed), "train", ep_i, self.strategy,
                model=self.obj.model if self.strategy in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                decoder=self.obj.decoder if self.strategy in ("B_zoom_only", "C_pan_only", "D_combo") else None,
                device=self.device, matched_zoom=self.matched_zoom,
            )
            self.episodes.append(ep); self.frames.extend(list(ep["frames"]))
            for _ in range(STEPS_PER_EPISODE):
                self.history.append(self._s3_step())
            n = ep_i + 1
            if n % checkpoint_every == 0 or n == len(seeds):
                self.snapshots[str(n)] = _snapshot(self.obj)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.obj.model.eval(); self.obj.decoder.eval()
        summary = {
            "mode": "online_3steps_per_episode", "strategy": self.strategy, "run_seed": self.run_seed,
            "episodes_seen": len(seeds), "steps": self._step_count, "batch_size": BATCH_SIZE,
            "updates_per_episode": STEPS_PER_EPISODE, "replay_samples": self._step_count * BATCH_SIZE,
            "simulated_experiences": 0, "augmented_observations": 0,
            "params_encoder": int(sum(p.numel() for p in self.obj.model.parameters())),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "cpu_time_sec": round(time.process_time() - c0, 3),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if self.device.startswith("cuda") else None,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if self.device.startswith("cuda") else None,
            "first_loss": round(float(self.history[0]["loss"]), 5) if self.history else None,
            "last_loss": round(float(self.history[-1]["loss"]), 5) if self.history else None,
        }
        return summary

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        ex = dict(extra or {})
        ex.setdefault("protocol", "mdl-q1-r2.4-v1.0")
        ex["strategy"] = self.strategy; ex["run_seed"] = self.run_seed; ex["matched_zoom"] = self.matched_zoom
        self.obj.save(path, extra=ex)

    def load_snapshot_encoder(self, step: str) -> ExperienceEncoder:
        m = ExperienceEncoder(self.obj.model.cfg).to(self.device)
        m.load_state_dict(self.snapshots[str(step)]["encoder_state"]); m.eval()
        return m

    def load_snapshot_decoder(self, step: str) -> _ReconDecoder:
        d = _ReconDecoder(int(self.obj.model.cfg.embed_dim)).to(self.device)
        d.load_state_dict(self.snapshots[str(step)]["decoder_state"]); d.eval()
        return d
