"""Online S3_SIL training on Q1-R2.3 camera episodes."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..q1.train import Q1Objective, Q1TrainConfig, _ReconDecoder
from ..r1.perception import EncoderConfig, ExperienceEncoder, choose_device, frames_to_tensor
from .experience import generate_episode
from .protocol import (
    BATCH_SIZE, CHECKPOINT_EVERY, EPISODE_STEPS, LR, STEPS_PER_EPISODE, TOTAL_STEPS,
    WEIGHT_DECAY,
)


def make_s3_trainer(seed: int, device: str = "cuda") -> Q1Objective:
    cfg = Q1TrainConfig(
        candidate="S3_SIL", steps=TOTAL_STEPS, batch_size=BATCH_SIZE, lr=LR,
        weight_decay=WEIGHT_DECAY, seed=int(seed), device=device,
    )
    return Q1Objective(cfg)


def _snapshot(trainer: Q1Objective) -> dict[str, Any]:
    return {
        "encoder_state": {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()},
        "decoder_state": {k: v.detach().cpu().clone() for k, v in trainer.decoder.state_dict().items()},
    }


class OnlineCameraS3:
    """Exact online 3-step-per-episode S3_SIL loop plus a camera-policy hook.

    Frames are sampled from the seen replay only.  For D_uncertainty the camera
    action for episode k is generated from the model trained through episode
    k-1, before any update on episode k.
    """

    def __init__(self, seed: int, policy: str, *, device: str = "cuda", collect: str = "train"):
        if policy not in ("A_fixed", "B_preset", "C_random", "D_uncertainty"):
            raise ValueError(policy)
        self.seed = int(seed)
        self.policy = policy
        self.device = choose_device(device)
        self.collect = collect
        self.obj = make_s3_trainer(self.seed, self.device)
        self.rng = random.Random(self.seed + 23)
        self.frames: list[np.ndarray] = []
        self.episodes: list[dict] = []
        self.history: list[dict] = []
        self.snapshots: dict[str, dict] = {}
        self._step_count = 0

    def _sample_frames(self, B: int = BATCH_SIZE) -> np.ndarray:
        if not self.frames:
            raise RuntimeError("no observations have been seen")
        xs = [self.frames[self.rng.randrange(len(self.frames))] for _ in range(B)]
        return np.stack(xs, axis=0).astype(np.uint8)

    def _s3_step(self) -> dict[str, float]:
        import torch
        import torch.nn.functional as F

        cfg = self.obj.cfg
        B = int(cfg.batch_size)
        self.obj.model.train()
        self.obj.decoder.train()
        self.obj.opt.zero_grad(set_to_none=True)
        x_np = self._sample_frames(B)
        xt = frames_to_tensor(x_np, self.device)
        e = self.obj.model.encode(xt)
        rgb, mask_logits = self.obj.decoder(e)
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
        reg = self.obj._cov_var(e, cfg.s3_var_weight, cfg.s3_cov_weight)
        loss = cfg.s3_rgb_weight * loss_rgb + cfg.s3_mask_weight * loss_mask + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.obj.model.parameters(), 5.0)
        self.obj.opt.step()
        self._step_count += 1
        return {"loss": float(loss.detach()), "rgb": float(loss_rgb.detach()), "mask": float(loss_mask.detach())}

    def train(
        self,
        scene_seeds: tuple[int, ...],
        *,
        split: str = "train",
        unseen_random: bool = False,
        checkpoint_every: int = CHECKPOINT_EVERY,
    ) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter(); c0 = time.process_time()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for ep_i, scene_seed in enumerate(scene_seeds):
            if self.policy == "D_uncertainty":
                self.obj.model.eval(); self.obj.decoder.eval()
            ep = generate_episode(
                int(scene_seed), split, self.policy,
                model=self.obj.model if self.policy == "D_uncertainty" else None,
                decoder=self.obj.decoder if self.policy == "D_uncertainty" else None,
                device=self.device, unseen_random=unseen_random,
            )
            self.episodes.append(ep)
            self.frames.extend(list(ep["frames"]))
            for _ in range(STEPS_PER_EPISODE):
                self.history.append(self._s3_step())
            n = ep_i + 1
            if n % checkpoint_every == 0 or n == len(scene_seeds):
                self.snapshots[str(n)] = _snapshot(self.obj)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.obj.model.eval(); self.obj.decoder.eval()
        summary = {
            "mode": "online_3steps_per_episode",
            "policy": self.policy,
            "seed": self.seed,
            "episodes_seen": len(scene_seeds),
            "steps": self._step_count,
            "batch_size": BATCH_SIZE,
            "updates_per_episode": STEPS_PER_EPISODE,
            "replay_samples": self._step_count * BATCH_SIZE,
            "simulated_experiences": 0,
            "augmented_observations": 0,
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
        extra = dict(extra or {})
        extra.setdefault("protocol", "mdl-q1-r2.3-v1.0")
        extra.setdefault("policy", self.policy)
        extra.setdefault("seed", self.seed)
        self.obj.save(path, extra=extra)

    def load_snapshot_encoder(self, step: str) -> ExperienceEncoder:
        import torch
        m = ExperienceEncoder(self.obj.model.cfg).to(self.device)
        m.load_state_dict(self.snapshots[str(step)]["encoder_state"])
        m.eval()
        return m

    def load_snapshot_decoder(self, step: str) -> _ReconDecoder:
        d = _ReconDecoder(64).to(self.device)
        d.load_state_dict(self.snapshots[str(step)]["decoder_state"])
        d.eval()
        return d


def load_camera_checkpoint(path: str | Path, device: str = "cuda"):
    """Load encoder + S3 decoder from a Q1Objective S3 checkpoint."""
    import torch
    from ..r1.perception import EncoderConfig, ExperienceEncoder
    device = choose_device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = EncoderConfig(**ck["encoder_config"])
    model = ExperienceEncoder(cfg).to(device)
    model.load_state_dict(ck["encoder_state"]); model.eval()
    decoder = None
    if "recon_decoder_state" in ck:
        decoder = _ReconDecoder(int(cfg.embed_dim)).to(device)
        decoder.load_state_dict(ck["recon_decoder_state"]); decoder.eval()
    return model, decoder, ck
