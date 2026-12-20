"""Phase 0C pixel world-model baseline.

Architecture (small, deliberately simple; no hand-designed colour/shape features):

    RGB observation -> conv encoder -> h (20x20x64), z (10x10x128)
    condition = MLP(effector x,y, holding, action one-hot)
    FiLM + residual conv transition: z_t + action/proprioception -> z_hat_{t+1}
    decoder: z_hat -> predicted next RGB frame; z -> reconstructed current frame
    heads: predicted next effector x,y and holding probability

Training is action-conditioned next-frame prediction with an auxiliary
current-frame reconstruction loss.  No oracle labels and no hand-crafted
colour/shape/position features enter the loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    enc_channels: tuple = (32, 64, 96, 128)
    cond_dim: int = 64
    action_dim: int = 8
    sensor_dim: int = 3  # effector x, y, holding
    use_action: bool = True
    recon_weight: float = 0.5
    pred_weight: float = 1.0
    eff_weight: float = 1.0
    hold_weight: float = 0.2
    change_weight: float = 4.0
    change_threshold: float = 0.03

    def __post_init__(self):
        if isinstance(self.enc_channels, list):
            object.__setattr__(self, "enc_channels", tuple(self.enc_channels))


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 2, kernel: int = 4, pad: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=pad, bias=False)
        self.norm = nn.GroupNorm(8, cout)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class Encoder(nn.Module):
    def __init__(self, c: tuple):
        super().__init__()
        self.c = tuple(c)
        self.stem = ConvBlock(3, c[0], stride=2)  # 80 -> 40
        self.block1 = ConvBlock(c[0], c[1], stride=2)  # 40 -> 20
        self.block2 = ConvBlock(c[1], c[2], stride=2)  # 20 -> 10
        self.head = ConvBlock(c[2], c[3], stride=1, kernel=3, pad=1)

    def forward(self, x):
        x = self.stem(x)
        h = self.block1(x)  # (B, c1, 20, 20): primary spatial feature map for probes
        z = self.head(self.block2(h))  # (B, c3, 10, 10): bottleneck for dynamics
        return h, z


class UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = ConvBlock(cin, cout, stride=1, kernel=3, pad=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Decoder(nn.Module):
    def __init__(self, c: tuple):
        super().__init__()
        self.up1 = UpBlock(c[3], c[2])  # 10 -> 20
        self.up2 = UpBlock(c[2], c[1])  # 20 -> 40
        self.up3 = UpBlock(c[1], c[0])  # 40 -> 80
        self.out = nn.Conv2d(c[0], 3, 3, padding=1)

    def forward(self, z):
        x = self.up3(self.up2(self.up1(z)))
        return torch.sigmoid(self.out(x))


class Conditioner(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.use_action = bool(cfg.use_action)
        self.net = nn.Sequential(
            nn.Linear(cfg.sensor_dim + cfg.action_dim, cfg.cond_dim),
            nn.SiLU(),
            nn.Linear(cfg.cond_dim, cfg.cond_dim),
            nn.SiLU(),
        )
        self.film = nn.Linear(cfg.cond_dim, 2 * cfg.enc_channels[-1])

    def forward(self, sensors, action):
        if not self.use_action:
            action = torch.zeros_like(action)
        c = self.net(torch.cat([sensors, action], dim=-1))
        gamma, beta = self.film(c).chunk(2, dim=-1)
        return gamma, beta, c


class Transition(nn.Module):
    def __init__(self, latent_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(latent_ch, latent_ch, 3, padding=1),
            nn.GroupNorm(8, latent_ch),
            nn.SiLU(),
            nn.Conv2d(latent_ch, latent_ch, 3, padding=1),
            nn.GroupNorm(8, latent_ch),
            nn.SiLU(),
            nn.Conv2d(latent_ch, latent_ch, 3, padding=1),
        )
        # Start near identity (copy / persistence prior) and learn the change.
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, z, gamma, beta):
        z_mod = z * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return z + self.conv(z_mod)


class PixelWorldModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg.enc_channels)
        self.decoder = Decoder(cfg.enc_channels)
        self.conditioner = Conditioner(cfg)
        self.transition = Transition(cfg.enc_channels[-1])
        self.sensor_head = nn.Sequential(
            nn.Linear(cfg.enc_channels[-1] + cfg.cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x, sensors, action):
        h, z = self.encoder(x)
        gamma, beta, c = self.conditioner(sensors, action)
        z_hat = self.transition(z, gamma, beta)
        next_frame = self.decoder(z_hat)
        recon_frame = self.decoder(z)
        pooled = z_hat.mean(dim=(2, 3))
        sensor_pred = self.sensor_head(torch.cat([pooled, c], dim=-1))
        return {
            "next_frame": next_frame,
            "recon_frame": recon_frame,
            "sensors": sensor_pred,
            "h": h,
            "z": z,
            "z_hat": z_hat,
        }

    def predict_next(self, x, sensors, action):
        out = self.forward(x, sensors, action)
        return out["next_frame"], out["sensors"]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def world_loss(out: dict, batch: dict, cfg: ModelConfig) -> dict:
    """Training loss computed only from visible frames + visible sensors/actions."""
    cur = batch["frame"]
    target = batch["next_frame"]
    diff = (target - cur).abs().max(dim=1).values  # B,H,W
    change_mask = (diff > cfg.change_threshold).float()
    weight = 1.0 + cfg.change_weight * change_mask
    sq = (out["next_frame"] - target) ** 2
    mse = sq.mean()
    weighted_mse = (sq.mean(dim=1) * weight).mean()
    rec_sq = (out["recon_frame"] - cur) ** 2
    rec_weighted = (rec_sq.mean(dim=1) * weight).mean()
    eff_pred = torch.sigmoid(out["sensors"][:, :2])
    hold_logit = out["sensors"][:, 2]
    eff_target = batch["next_sensors"][:, :2]
    hold_target = batch["next_sensors"][:, 2]
    eff_loss = F.mse_loss(eff_pred, eff_target)
    hold_loss = F.binary_cross_entropy_with_logits(hold_logit, hold_target)
    total = (
        cfg.pred_weight * weighted_mse
        + cfg.recon_weight * rec_weighted
        + cfg.eff_weight * eff_loss
        + cfg.hold_weight * hold_loss
    )
    return {
        "loss": total,
        "pred_mse": mse.detach(),
        "weighted_mse": weighted_mse.detach(),
        "recon_mse": rec_sq.mean().detach(),
        "eff_mse": eff_loss.detach(),
        "hold_bce": hold_loss.detach(),
    }


def save_checkpoint(path: str | Path, model: PixelWorldModel, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[PixelWorldModel, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = PixelWorldModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})
