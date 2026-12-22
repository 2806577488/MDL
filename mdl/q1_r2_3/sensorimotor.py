"""Task 3: small action-conditioned next-observation / camera-state predictor.

Learns only from the C_random training camera episodes (visible frames,
actions, camera state sensor).  Oracle truth and semantic labels are never
inputs.  Validation uses unseen camera-action amplitudes and unseen scene seeds
(34000-34099; pilot-exposed scene seeds 31000-31099 are excluded).
"""

from __future__ import annotations

import importlib.util
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import GATE_TASK3_DEV


def load_camera_dataset(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: np.asarray(z[k]) for k in z.files}


def transitions_from_dataset(ds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    frames = ds["frames"]; actions = ds["actions"]; states = ds["states"]
    # frames (N,9,80,80,3), actions (N,8,3), states (N,9,3)
    return {
        "frame": frames[:, :-1].reshape(-1, 80, 80, 3).astype(np.uint8),
        "next_frame": frames[:, 1:].reshape(-1, 80, 80, 3).astype(np.uint8),
        "action": actions.reshape(-1, 3).astype(np.float32),
        "state": states[:, :-1].reshape(-1, 3).astype(np.float32),
        "next_state": states[:, 1:].reshape(-1, 3).astype(np.float32),
    }


if importlib.util.find_spec("torch") is not None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SensorimotorNet(nn.Module):
        """Small CNN for 20x20 next-frame + camera-state prediction."""

        def __init__(self, hidden: int = 256):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.SiLU(),   # 40
                nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.SiLU(),  # 20
                nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.SiLU(),  # 10
                nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.SiLU(),  # 5
            )
            self.fc = nn.Sequential(nn.Linear(32 * 5 * 5 + 6, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            self.frame_head = nn.Linear(hidden, 20 * 20 * 3)
            self.state_head = nn.Linear(hidden, 3)

        def forward(self, frame, action, state):
            # frame (B,80,80,3) float [0,1] -> area downsample to 20x20
            x = frame.permute(0, 3, 1, 2)
            x20 = F.interpolate(x, size=(20, 20), mode="area")
            h = self.conv(x).flatten(1)
            h = self.fc(torch.cat([h, action, state], dim=1))
            next_frame = torch.sigmoid(self.frame_head(h)).view(-1, 20, 20, 3)
            next_state = self.state_head(h)
            return next_frame, next_state

    def _down20_torch(frames):
        x = frames.permute(0, 3, 1, 2)
        return F.interpolate(x, size=(20, 20), mode="area")

    def _tensors(tr: dict[str, np.ndarray], idx: np.ndarray, device: str):
        device_t = torch.device(device)
        fr = torch.from_numpy(tr["frame"][idx].astype(np.float32) / 255.0).to(device_t)
        nf = torch.from_numpy(tr["next_frame"][idx].astype(np.float32) / 255.0).to(device_t)
        ac = torch.from_numpy(tr["action"][idx].astype(np.float32)).to(device_t)
        st = torch.from_numpy(tr["state"][idx].astype(np.float32)).to(device_t)
        ns = torch.from_numpy(tr["next_state"][idx].astype(np.float32)).to(device_t)
        return fr, nf, ac, st, ns

    def train_sensorimotor(tr: dict[str, np.ndarray], *, seed: int, steps: int = 1200,
                           batch_size: int = 64, lr: float = 1.0e-3, device: str = "cuda") -> tuple[Any, dict]:
        torch.manual_seed(int(seed)); np.random.seed(int(seed)); random.seed(int(seed))
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(int(seed)); torch.cuda.reset_peak_memory_stats()
        model = SensorimotorNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
        rng = np.random.default_rng(int(seed) + 101)
        n = len(tr["frame"])
        hist = []
        t0 = time.perf_counter()
        for step in range(int(steps)):
            idx = rng.integers(0, n, size=batch_size)
            fr, nf, ac, st, ns = _tensors(tr, idx, device)
            model.train(); opt.zero_grad(set_to_none=True)
            pred_frame, pred_state = model(fr, ac, st)
            target_frame = F.interpolate(nf.permute(0, 3, 1, 2), size=(20, 20), mode="area").permute(0, 2, 3, 1)
            loss_frame = F.mse_loss(pred_frame, target_frame)
            loss_state = F.mse_loss(pred_state, ns)
            loss = loss_frame + loss_state
            loss.backward(); opt.step()
            if step % 100 == 0 or step == int(steps) - 1:
                hist.append({"step": step + 1, "loss": float(loss.detach()), "frame_mse": float(loss_frame.detach()), "state_mse": float(loss_state.detach())})
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        summary = {
            "seed": int(seed), "steps": int(steps), "batch_size": int(batch_size), "lr": float(lr),
            "params": int(sum(p.numel() for p in model.parameters())),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if str(device).startswith("cuda") else None,
            "history": hist,
        }
        model.eval()
        return model, summary

    def save_sensorimotor(model, path: str | Path, extra: dict | None = None) -> None:
        torch.save({"format": "mdl-q1-r2.3-sensorimotor-v1", "state_dict": model.state_dict(), "extra": extra or {}}, path)

    def evaluate_sensorimotor(model, tr: dict[str, np.ndarray], device: str = "cuda") -> dict:
        """Evaluate next-frame MSE, copy baseline, change-magnitude correlation and camera state MAE."""
        model.eval()
        n = len(tr["frame"])
        idx = np.arange(n, dtype=np.int64)
        fr, nf, ac, st, ns = _tensors(tr, idx, device)
        with torch.no_grad():
            pred_frame, pred_state = model(fr, ac, st)
            target_frame = F.interpolate(nf.permute(0, 3, 1, 2), size=(20, 20), mode="area").permute(0, 2, 3, 1)
            cur20 = F.interpolate(fr.permute(0, 3, 1, 2), size=(20, 20), mode="area").permute(0, 2, 3, 1)
            mse_pred = float(F.mse_loss(pred_frame, target_frame))
            mse_copy = float(F.mse_loss(cur20, target_frame))
            state_mae = float((pred_state - ns).abs().mean())
            state_rmse = float(torch.sqrt(F.mse_loss(pred_state, ns)))
            per_dim_mae = (pred_state - ns).abs().mean(dim=0).detach().cpu().numpy().tolist()
            # change magnitude: frame difference norm per sample
            act_change = (target_frame - cur20).abs().mean(dim=(1, 2, 3)).detach().cpu().numpy()
            pred_change = (pred_frame - cur20).abs().mean(dim=(1, 2, 3)).detach().cpu().numpy()
            corr = float(np.corrcoef(act_change, pred_change)[0, 1]) if np.std(act_change) > 1e-9 and np.std(pred_change) > 1e-9 else 0.0
            # delta sign accuracy for camera state changes (ignoring tiny changes)
            delta_true = (ns - st).detach().cpu().numpy(); delta_pred = (pred_state - st).detach().cpu().numpy()
            active = np.abs(delta_true) > 1e-4
            sign_acc = float(np.mean(np.sign(delta_true[active]) == np.sign(delta_pred[active]))) if active.any() else None
            # calibration correlation per camera dim
            corr_dims = []
            for d in range(3):
                a = (ns[:, d] - st[:, d]).detach().cpu().numpy(); p = (pred_state[:, d] - st[:, d]).detach().cpu().numpy()
                corr_dims.append(float(np.corrcoef(a, p)[0, 1]) if np.std(a) > 1e-9 and np.std(p) > 1e-9 else 0.0)
        return {
            "n_transitions": int(n),
            "next_frame_mse": round(mse_pred, 6),
            "copy_current_frame_mse": round(mse_copy, 6),
            "mse_improvement_over_copy": round(1.0 - mse_pred / max(mse_copy, 1e-12), 4),
            "camera_state_mae": round(state_mae, 5),
            "camera_state_rmse": round(state_rmse, 5),
            "camera_state_per_dim_mae": [round(float(v), 5) for v in per_dim_mae],
            "change_magnitude_corr": round(corr, 4),
            "delta_sign_accuracy": round(sign_acc, 4) if sign_acc is not None else None,
            "delta_corr_per_dim": [round(v, 4) for v in corr_dims],
        }

    def task3_gate(metrics: dict) -> dict:
        checks = {
            "next_frame_mse_improvement_over_copy": metrics["mse_improvement_over_copy"] >= GATE_TASK3_DEV["next_frame_mse_improvement_over_copy_min"],
            "camera_state_mae": metrics["camera_state_mae"] <= GATE_TASK3_DEV["camera_state_mae_max"],
            "change_magnitude_corr": metrics["change_magnitude_corr"] >= GATE_TASK3_DEV["change_magnitude_corr_min"],
        }
        return {"passed": all(checks.values()), "checks": checks}
