"""Phase 0C training loop: action-conditioned vs action-agnostic pixel predictor."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .data_arrays import LoadedSplit, concat_loaded
from .model import ModelConfig, PixelWorldModel, load_checkpoint, save_checkpoint, world_loss

# torch is imported lazily by callers; this module needs it.
import torch


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 16
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 4
    use_action: bool = True
    device: str = "auto"
    limit_train: int = 0  # debug only: subsample transitions per epoch (0 = all)
    num_workers: int = 0


def resolve_device(pref: str = "auto") -> "torch.device":
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def batch_tensors(split: LoadedSplit, idx: np.ndarray, device):
    cur = split.cur[idx]
    nxt = split.nxt[idx]
    x = torch.from_numpy(split.frames[cur].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(split.frames[nxt].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    sensors = torch.from_numpy(split.sensors[cur])
    next_sensors = torch.from_numpy(split.sensors[nxt])
    action = torch.from_numpy(split.actions[idx])
    return {
        "frame": x.to(device),
        "next_frame": y.to(device),
        "sensors": sensors.to(device),
        "next_sensors": next_sensors.to(device),
        "action": action.to(device),
    }


@torch.no_grad()
def evaluate_loss(model: PixelWorldModel, split: LoadedSplit, cfg: TrainConfig, device, batch_size: int = 128) -> dict:
    model.eval()
    totals: dict[str, float] = {}
    n = len(split)
    rng_idx = np.arange(n)
    for start in range(0, n, batch_size):
        idx = rng_idx[start : start + batch_size]
        batch = batch_tensors(split, idx, device)
        out = model(batch["frame"], batch["sensors"], batch["action"])
        losses = world_loss(out, batch, model.cfg)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item()) * len(idx)
    return {k: v / n for k, v in totals.items()}


def train_model(
    train_splits: list[LoadedSplit],
    val_splits: list[LoadedSplit],
    out_dir: str | Path,
    cfg: Optional[TrainConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    cfg = cfg or TrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    t_start = time.time()
    if progress:
        progress(
            f"[train] device={device}; torch={torch.__version__}; "
            f"cuda={torch.cuda.is_available()}"
            + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
        )
        progress(
            "[train] train transitions="
            + str(sum(len(s) for s in train_splits))
            + ", val transitions="
            + str(sum(len(s) for s in val_splits))
            + f", use_action={cfg.use_action}"
        )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    model_cfg = ModelConfig(use_action=cfg.use_action)
    model = PixelWorldModel(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = sum(
        (min(len(s), cfg.limit_train) if cfg.limit_train else len(s)) for s in train_splits
    ) // cfg.batch_size + 1
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs * steps_per_epoch))
    val_all = concat_loaded(val_splits, "val_all")
    rng = np.random.default_rng(cfg.seed)
    history: list[dict] = []
    best_val = math.inf
    best_epoch = 0
    no_improve = 0
    if progress:
        progress(f"[train] params={model.n_params():,}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t_epoch = time.time()
        running: dict[str, float] = {}
        n_seen = 0
        for split in train_splits:
            n_use = min(len(split), cfg.limit_train) if cfg.limit_train else len(split)
            order = rng.permutation(len(split))[:n_use]
            for start in range(0, n_use, cfg.batch_size):
                idx = order[start : start + cfg.batch_size]
                batch = batch_tensors(split, idx, device)
                out_dict = model(batch["frame"], batch["sensors"], batch["action"])
                losses = world_loss(out_dict, batch, model_cfg)
                opt.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                bs = len(idx)
                n_seen += bs
                for k, v in losses.items():
                    running[k] = running.get(k, 0.0) + float(v.item()) * bs
        train_metrics = {k: v / max(1, n_seen) for k, v in running.items()}
        val_metrics = evaluate_loss(model, val_all, cfg, device)
        rec = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": opt.param_groups[0]["lr"],
            "elapsed_sec": round(time.time() - t_epoch, 2),
        }
        history.append(rec)
        improved = val_metrics["weighted_mse"] < best_val - 1e-9
        if improved:
            best_val = val_metrics["weighted_mse"]
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(
                out / "model.pt",
                model,
                meta={
                    "epoch": epoch,
                    "val": val_metrics,
                    "train_config": asdict(cfg),
                    "model_config": asdict(model_cfg),
                },
            )
        else:
            no_improve += 1
        if progress:
            progress(
                f"[train] epoch {epoch}/{cfg.epochs} train_wmse={train_metrics['weighted_mse']:.5f} "
                f"val_wmse={val_metrics['weighted_mse']:.5f} val_mse={val_metrics['pred_mse']:.5f} "
                f"val_eff={val_metrics['eff_mse']:.5f} val_hold={val_metrics['hold_bce']:.4f} "
                f"({rec['elapsed_sec']}s){' *best' if improved else ''}"
            )
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8", newline="\n")
        if no_improve >= cfg.patience:
            if progress:
                progress(f"[train] early stop at epoch {epoch}; best epoch {best_epoch}")
            break

    model, meta = load_checkpoint(out / "model.pt", map_location=str(device))
    model.to(device)
    final = {
        "train_config": asdict(cfg),
        "model_config": asdict(model_cfg),
        "best_epoch": best_epoch,
        "best_val": meta.get("val"),
        "history": history,
        "elapsed_sec": round(time.time() - t_start, 2),
        "device": str(device),
        "params": model.n_params(),
        "torch": torch.__version__,
    }
    (out / "train_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8", newline="\n")
    if progress:
        progress(f"[train] done; best epoch {best_epoch}; saved {out / 'model.pt'}")
    return final
