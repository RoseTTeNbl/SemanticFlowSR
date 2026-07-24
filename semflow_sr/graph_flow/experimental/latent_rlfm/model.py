"""Task-conditioned Euclidean latent velocity field."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from ...model import GraphTaskContext


@dataclass(frozen=True)
class LatentVelocityConfig:
    latent_dim: int = 32
    hidden: int = 96
    probe_count: int = 16
    depth: int = 3


class LatentTaskEncoder(nn.Module):
    """Permutation-invariant `(X,y)` set encoder local to this baseline."""

    def __init__(self, hidden: int):
        super().__init__()
        hidden = int(hidden)
        self.pair = nn.Sequential(
            nn.Linear(5, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.variable = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )
        self.task = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )

    def forward(self, context: GraphTaskContext) -> torch.Tensor:
        x = context.set_x
        y = context.set_y
        point = context.point_mask.to(x.dtype)
        variable_mask = context.variable_mask
        variable = variable_mask.to(x.dtype)
        point_count = point.sum(dim=1, keepdim=True).clamp_min(1.0)
        x_mean = (x * point[:, :, None]).sum(dim=1) / point_count
        x_centered = x - x_mean[:, None, :]
        x_var = (x_centered.square() * point[:, :, None]).sum(dim=1) / point_count
        x_norm = x_centered / x_var.clamp_min(1.0e-6).sqrt()[:, None, :]
        y_mean = (y * point).sum(dim=1, keepdim=True) / point_count
        y_centered = y - y_mean
        y_var = (y_centered.square() * point).sum(dim=1, keepdim=True) / point_count
        y_norm = y_centered / y_var.clamp_min(1.0e-6).sqrt()
        mask = point[:, :, None] * variable[:, None, :]
        y_expand = y_norm[:, :, None].expand_as(x_norm)
        pair_feature = torch.stack([
            x_norm,
            y_expand,
            x_norm * y_expand,
            (x_norm - y_expand).abs(),
            mask,
        ], dim=3)
        pair = self.pair(pair_feature.reshape(-1, 5)).reshape(
            *pair_feature.shape[:3], -1,
        ) * mask[:, :, :, None]
        mean = pair.sum(dim=1) / point_count[:, :, None]
        masked = pair.masked_fill(~context.point_mask[:, :, None, None], -torch.inf)
        maximum = masked.max(dim=1).values
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        variable_token = self.variable(torch.cat([mean, maximum], dim=2))
        variable_token = variable_token * variable[:, :, None]
        count = variable.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_mean = variable_token.sum(dim=1) / count
        masked_variable = variable_token.masked_fill(~variable_mask[:, :, None], -torch.inf)
        global_max = masked_variable.max(dim=1).values
        global_max = torch.where(
            torch.isfinite(global_max), global_max, torch.zeros_like(global_max),
        )
        return self.task(torch.cat([global_mean, global_max], dim=1))


class LatentVelocityField(nn.Module):
    """Public field `v(z_t, task_token, t)` for empirical-bank CFM."""

    algorithm = "latent_rlfm_euclidean_cfm_v1"

    def __init__(self, cfg: LatentVelocityConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.latent_dim <= 0 or cfg.hidden <= 0 or cfg.depth <= 0:
            raise ValueError("latent velocity dimensions must be positive")
        self.task_encoder = LatentTaskEncoder(cfg.hidden)
        self.state_encoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.condition_encoder = nn.Sequential(
            nn.Linear(6, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, cfg.hidden),
        )
        layers: list[nn.Module] = []
        input_dim = 3 * cfg.hidden
        for _ in range(int(cfg.depth) - 1):
            layers.extend((nn.Linear(input_dim, cfg.hidden), nn.SiLU()))
            input_dim = cfg.hidden
        layers.append(nn.Linear(input_dim, cfg.latent_dim))
        self.velocity = nn.Sequential(*layers)
        nn.init.zeros_(self.velocity[-1].bias)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def encode_task(self, context: GraphTaskContext) -> torch.Tensor:
        if int(context.probe_x.shape[1]) != int(self.cfg.probe_count):
            raise ValueError("latent task context probe count mismatch")
        return self.task_encoder(context)

    def forward_with_token(
        self,
        latent: torch.Tensor,
        task_token: torch.Tensor,
        time: float | torch.Tensor,
        *,
        transport_key: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        latent = torch.as_tensor(latent).float()
        token = torch.as_tensor(task_token, dtype=latent.dtype, device=latent.device)
        if latent.ndim != 2 or int(latent.shape[1]) != int(self.cfg.latent_dim):
            raise ValueError("latent field state must be [sample, latent_dim]")
        if token.ndim == 1:
            token = token.unsqueeze(0)
        if int(token.shape[0]) == 1 and int(latent.shape[0]) != 1:
            token = token.expand(int(latent.shape[0]), -1)
        if tuple(token.shape) != (int(latent.shape[0]), int(self.cfg.hidden)):
            raise ValueError("task token must align with latent samples")
        value = torch.as_tensor(time, dtype=latent.dtype, device=latent.device).flatten()
        if int(value.numel()) == 1:
            value = value.expand(int(latent.shape[0]))
        if int(value.numel()) != int(latent.shape[0]):
            raise ValueError("latent field time must be scalar or one value per sample")
        if transport_key is None:
            key = torch.full_like(value, 0.5)
        else:
            key = torch.as_tensor(
                transport_key, dtype=latent.dtype, device=latent.device,
            ).flatten()
            if int(key.numel()) == 1:
                key = key.expand(int(latent.shape[0]))
            if int(key.numel()) != int(latent.shape[0]):
                raise ValueError("transport key must be scalar or one value per sample")
        if bool(((key < 0) | (key >= 1)).any()):
            raise ValueError("transport keys must lie in [0, 1)")
        condition_feature = torch.stack([
            value,
            torch.sin(math.pi * value),
            torch.cos(math.pi * value),
            key,
            torch.sin(2.0 * math.pi * key),
            torch.cos(2.0 * math.pi * key),
        ], dim=1)
        return self.velocity(torch.cat([
            self.state_encoder(latent), token, self.condition_encoder(condition_feature),
        ], dim=1))

    def forward(
        self,
        latent: torch.Tensor,
        context: GraphTaskContext,
        time: float | torch.Tensor,
        *,
        transport_key: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_token(
            latent,
            self.encode_task(context),
            time,
            transport_key=transport_key,
        )


__all__ = ["LatentTaskEncoder", "LatentVelocityConfig", "LatentVelocityField"]
