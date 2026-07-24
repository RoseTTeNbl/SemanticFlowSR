"""Affine-invariant semantic metric encoder for deterministic expressions."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SemanticMetricConfig:
    max_variables: int = 5
    hidden: int = 192
    embedding_dim: int = 64
    transformer_layers: int = 3
    attention_heads: int = 4
    dropout: float = 0.05
    constant_epsilon: float = 1.0e-6


@dataclass(frozen=True)
class ProjectiveSemanticConfig:
    probe_count: int = 100
    embedding_dim: int = 128
    seed: int = 20260721
    constant_epsilon: float = 1.0e-6


@dataclass(frozen=True)
class ObservedSetSemanticConfig:
    max_variables: int = 9
    embedding_dim: int = 256
    seed: int = 20260722
    input_scale: float = 5.0
    bandwidth: float = 1.0
    constant_epsilon: float = 1.0e-6


@dataclass(frozen=True)
class SortedProjectiveSemanticConfig:
    max_variables: int = 9
    probe_count: int = 100
    embedding_dim: int = 128
    seed: int = 20260723
    constant_epsilon: float = 1.0e-6


def sorted_observation_order(
    x: torch.Tensor,
    *,
    max_variables: int = 9,
    seed: int = 20260723,
) -> torch.Tensor:
    """Deterministic order shared by task targets and graph probe curves."""
    inputs = torch.as_tensor(x).float()
    squeeze = inputs.ndim == 2
    if squeeze:
        inputs = inputs.unsqueeze(0)
    batch, points, variables = inputs.shape
    if variables > int(max_variables):
        raise ValueError("observation order received too many variables")
    padded = torch.zeros(
        batch, points, int(max_variables), dtype=inputs.dtype, device=inputs.device,
    )
    padded[:, :, :variables] = inputs
    centered = padded - padded.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    generator = torch.Generator().manual_seed(int(seed) + 17)
    direction = torch.randn(int(max_variables), generator=generator).to(inputs)
    order = (centered / scale * direction).sum(dim=-1).argsort(dim=1)
    return order[0] if squeeze else order


@dataclass(frozen=True)
class SemanticMetricLoss:
    loss: torch.Tensor
    target_distance: torch.Tensor
    embedding_distance: torch.Tensor
    valid_pair: torch.Tensor


def canonicalize_function_curve(
    curve: torch.Tensor,
    *,
    point_mask: torch.Tensor | None = None,
    epsilon: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove affine shift/scale while retaining a constant-curve mask."""
    value = torch.nan_to_num(
        torch.as_tensor(curve).float(), nan=0.0, posinf=1.0e20, neginf=-1.0e20,
    )
    mask = (
        torch.ones_like(value)
        if point_mask is None else torch.as_tensor(
            point_mask, dtype=value.dtype, device=value.device,
        )
    )
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (value * mask).sum(dim=-1, keepdim=True) / count
    centered = (value - mean) * mask
    raw_rms = (centered.square().sum(dim=-1, keepdim=True) / count).sqrt()
    magnitude = (
        (value.abs() * mask).sum(dim=-1, keepdim=True) / count
    ).clamp_min(1.0)
    valid = (raw_rms > float(epsilon) * magnitude).squeeze(-1)
    # Normalize the dynamic range before the RMS.  A fixed global clamp breaks
    # affine invariance for protected exp/div/log curves when `a*f+b` crosses
    # the clamp while `f` does not.
    dynamic = centered.abs().amax(dim=-1, keepdim=True).clamp_min(float(epsilon))
    centered = centered / dynamic
    rms = (centered.square().sum(dim=-1, keepdim=True) / count).sqrt()
    normalized = centered / rms.clamp_min(float(epsilon))
    normalized = torch.where(valid.unsqueeze(-1), normalized, torch.zeros_like(normalized))
    return normalized, valid


def correlation_semantic_distance(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    epsilon: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sqrt(1-rho^2), invariant to affine scale, shift, and sign."""
    first, first_valid = canonicalize_function_curve(left, epsilon=epsilon)
    second, second_valid = canonicalize_function_curve(right, epsilon=epsilon)
    rho = (first * second).mean(dim=-1).clamp(-1.0, 1.0)
    distance = (1.0 - rho.square()).clamp_min(0.0).sqrt()
    valid = first_valid & second_valid
    return torch.where(valid, distance, torch.zeros_like(distance)), valid


class SemanticMetricEncoder(nn.Module):
    """Nonlinear y-blind set encoder of a clean expression's function values."""

    def __init__(self, cfg: SemanticMetricConfig | None = None):
        super().__init__()
        self.cfg = cfg or SemanticMetricConfig()
        h = int(self.cfg.hidden)
        self.point = nn.Sequential(
            nn.Linear(int(self.cfg.max_variables) + 2, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=int(self.cfg.attention_heads),
            dim_feedforward=4 * h,
            dropout=float(self.cfg.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=int(self.cfg.transformer_layers),
            enable_nested_tensor=False,
        )
        self.pool_score = nn.Linear(h, 1)
        self.readout = nn.Sequential(
            nn.Linear(2 * h + 1, h), nn.SiLU(), nn.Dropout(float(self.cfg.dropout)),
            nn.Linear(h, int(self.cfg.embedding_dim)),
        )
        self.constant_embedding = nn.Parameter(torch.zeros(self.cfg.embedding_dim))

    def _one_sign(
        self,
        x: torch.Tensor,
        normalized_curve: torch.Tensor,
        point_mask: torch.Tensor,
    ) -> torch.Tensor:
        value = torch.as_tensor(x).float()
        batch, points, variables = value.shape
        if variables > int(self.cfg.max_variables):
            raise ValueError("semantic encoder received too many variables")
        padded = torch.zeros(
            batch, points, int(self.cfg.max_variables),
            dtype=value.dtype, device=value.device,
        )
        padded[:, :, :variables] = value
        point_count = point_mask.to(value.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
        x_mean = (padded * point_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / point_count.unsqueeze(-1)
        x_centered = (padded - x_mean) * point_mask.unsqueeze(-1)
        x_scale = (
            x_centered.square().sum(dim=1, keepdim=True) / point_count.unsqueeze(-1)
        ).sqrt().clamp_min(1.0e-6)
        padded = x_centered / x_scale
        mask = point_mask.to(value.dtype)
        feature = torch.cat([
            padded,
            normalized_curve.unsqueeze(-1),
            mask.unsqueeze(-1),
        ], dim=-1)
        token = self.point(feature)
        token = self.transformer(token, src_key_padding_mask=~point_mask)
        token = token * mask.unsqueeze(-1)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = token.sum(dim=1) / count
        score = self.pool_score(token).squeeze(-1).masked_fill(~point_mask, -torch.inf)
        attention = torch.softmax(score, dim=1)
        attention = torch.where(point_mask, attention, torch.zeros_like(attention))
        pooled = (token * attention.unsqueeze(-1)).sum(dim=1)
        return self.readout(torch.cat([mean, pooled, count.log1p()], dim=-1))

    def forward(
        self,
        x: torch.Tensor,
        curve: torch.Tensor,
        point_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = torch.as_tensor(curve).float()
        if value.ndim != 2 or torch.as_tensor(x).ndim != 3:
            raise ValueError("semantic encoder expects X [B,P,V] and curves [B,P]")
        if tuple(torch.as_tensor(x).shape[:2]) != tuple(value.shape):
            raise ValueError("semantic X/curve point shapes do not match")
        mask = (
            torch.ones_like(value, dtype=torch.bool)
            if point_mask is None else torch.as_tensor(point_mask, dtype=torch.bool, device=value.device)
        )
        normalized, valid = canonicalize_function_curve(
            value, point_mask=mask, epsilon=float(self.cfg.constant_epsilon),
        )
        # Explicit even symmetrization makes f(e)=f(-e), matching fitted-R2.
        encoded = 0.5 * (
            self._one_sign(x, normalized, mask)
            + self._one_sign(x, -normalized, mask)
        )
        constant = self.constant_embedding.to(encoded).unsqueeze(0).expand_as(encoded)
        return torch.where(valid.unsqueeze(-1), encoded, constant)


class ProjectiveJLSemanticEncoder(nn.Module):
    """Fixed affine/sign-invariant projective embedding with JL compression.

    For a unit canonical curve ``u``, the exact feature is ``u u^T``.  Its
    Frobenius distance divided by sqrt(2) equals ``sqrt(1-rho^2)`` exactly.
    A fixed Gaussian projection supplies a shared finite coordinate system and
    removes the rank-collapse failure mode of the learned metric.
    """

    def __init__(self, cfg: ProjectiveSemanticConfig | None = None):
        super().__init__()
        self.cfg = cfg or ProjectiveSemanticConfig()
        generator = torch.Generator().manual_seed(int(self.cfg.seed))
        input_dim = int(self.cfg.probe_count) ** 2
        projection = torch.randn(
            int(self.cfg.embedding_dim), input_dim, generator=generator,
        ) / float(self.cfg.embedding_dim) ** 0.5 / 2.0 ** 0.5
        self.register_buffer("projection", projection)

    def forward(
        self,
        x: torch.Tensor,
        curve: torch.Tensor,
        point_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = torch.as_tensor(curve).float()
        if value.ndim != 2:
            raise ValueError("projective semantic encoder expects [batch, points]")
        if int(value.shape[1]) != int(self.cfg.probe_count):
            value = F.interpolate(
                value[:, None, :], size=int(self.cfg.probe_count),
                mode="linear", align_corners=True,
            )[:, 0]
            point_mask = None
        normalized, valid = canonicalize_function_curve(
            value, point_mask=point_mask,
            epsilon=float(self.cfg.constant_epsilon),
        )
        unit = normalized / normalized.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
        projective = torch.einsum("bi,bj->bij", unit, unit).flatten(1)
        embedding = projective @ self.projection.to(projective).transpose(0, 1)
        return torch.where(valid[:, None], embedding, torch.zeros_like(embedding))


class ObservedSetSemanticEncoder(nn.Module):
    """Fixed KME of the observed function graph `(X, normalized f(X))`.

    The same map embeds task targets and deterministic expressions.  It is
    permutation invariant over observations and does not require predicting a
    function on an unrelated canonical grid.
    """

    def __init__(self, cfg: ObservedSetSemanticConfig | None = None):
        super().__init__(); self.cfg = cfg or ObservedSetSemanticConfig()
        generator = torch.Generator().manual_seed(int(self.cfg.seed))
        input_dim = int(self.cfg.max_variables) + 1
        omega = torch.randn(
            int(self.cfg.embedding_dim), input_dim, generator=generator,
        ) / float(self.cfg.bandwidth)
        phase = 2.0 * torch.pi * torch.rand(
            int(self.cfg.embedding_dim), generator=generator,
        )
        self.register_buffer("omega", omega)
        self.register_buffer("phase", phase)

    def _one_sign(self, x, normalized, mask):
        batch, points, variables = x.shape
        if variables > int(self.cfg.max_variables):
            raise ValueError("observed semantic encoder received too many variables")
        padded = torch.zeros(
            batch, points, int(self.cfg.max_variables),
            dtype=x.dtype, device=x.device,
        )
        padded[:, :, :variables] = torch.tanh(x / float(self.cfg.input_scale))
        joint = torch.cat([padded, normalized.unsqueeze(-1)], dim=-1)
        omega = self.omega.to(joint)
        phase = self.phase.to(joint)
        feature = (2.0 / float(self.cfg.embedding_dim)) ** 0.5 * torch.cos(
            torch.einsum("bpv,rv->bpr", joint, omega) + phase,
        )
        weight = mask.to(feature.dtype).unsqueeze(-1)
        return (feature * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

    def forward(self, x, curve, point_mask=None):
        value = torch.as_tensor(curve).float()
        inputs = torch.as_tensor(x, dtype=value.dtype, device=value.device)
        if value.ndim != 2 or inputs.ndim != 3 or inputs.shape[:2] != value.shape:
            raise ValueError("observed semantic encoder expects X [B,P,V], curve [B,P]")
        mask = (
            torch.ones_like(value, dtype=torch.bool)
            if point_mask is None else torch.as_tensor(point_mask, dtype=torch.bool, device=value.device)
        )
        normalized, valid = canonicalize_function_curve(
            value, point_mask=mask, epsilon=float(self.cfg.constant_epsilon),
        )
        embedding = 0.5 * (
            self._one_sign(inputs, normalized, mask)
            + self._one_sign(inputs, -normalized, mask)
        )
        return torch.where(valid[:, None], embedding, torch.zeros_like(embedding))


class SortedProjectiveSemanticEncoder(ProjectiveJLSemanticEncoder):
    """Projective curve embedding after a deterministic X-based row order."""

    def __init__(self, cfg: SortedProjectiveSemanticConfig | None = None):
        self.sorted_cfg = cfg or SortedProjectiveSemanticConfig()
        super().__init__(ProjectiveSemanticConfig(
            probe_count=int(self.sorted_cfg.probe_count),
            embedding_dim=int(self.sorted_cfg.embedding_dim),
            seed=int(self.sorted_cfg.seed),
            constant_epsilon=float(self.sorted_cfg.constant_epsilon),
        ))
        self.cfg = self.sorted_cfg
        generator = torch.Generator().manual_seed(int(self.cfg.seed) + 17)
        self.register_buffer(
            "order_direction",
            torch.randn(int(self.cfg.max_variables), generator=generator),
        )

    def forward(self, x, curve, point_mask=None):
        inputs = torch.as_tensor(x).float()
        value = torch.as_tensor(curve).float()
        order = sorted_observation_order(
            inputs, max_variables=int(self.cfg.max_variables), seed=int(self.cfg.seed),
        )
        sorted_curve = torch.gather(value, 1, order)
        return super().forward(inputs, sorted_curve, point_mask=None)


def canonical_semantic_probe(
    num_vars: int,
    probe_count: int,
    *,
    low: float = -5.0,
    high: float = 5.0,
    seed: int = 20260721,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the shared input grid used to define latent coordinates.

    A projective curve embedding is only a cross-task coordinate system when
    every expression is evaluated at the same ordered inputs.  Task datasets
    remain inputs to the conditional encoder, but they must not choose the
    coordinate axes of the semantic latent itself.
    """
    variables = int(num_vars)
    points = int(probe_count)
    if variables <= 0 or points <= 0 or not float(high) > float(low):
        raise ValueError("canonical semantic probe requires positive dimensions and low < high")
    engine = torch.quasirandom.SobolEngine(
        dimension=variables, scramble=True, seed=int(seed) + 1009 * variables,
    )
    unit = engine.draw(points)
    return (float(low) + (float(high) - float(low)) * unit).to(device=device)


def semantic_metric_stress_loss(
    left_embedding: torch.Tensor,
    right_embedding: torch.Tensor,
    left_curve: torch.Tensor,
    right_curve: torch.Tensor,
    *,
    scale: float | torch.Tensor = 1.0,
    epsilon: float = 1.0e-4,
) -> SemanticMetricLoss:
    target, valid = correlation_semantic_distance(left_curve, right_curve)
    embedding = (
        (left_embedding - right_embedding).square().sum(dim=-1) + 1.0e-12
    ).sqrt()
    factor = torch.as_tensor(scale, dtype=embedding.dtype, device=embedding.device)
    residual = (embedding - factor * target).square()
    loss = residual[valid].mean() if bool(valid.any()) else residual.sum() * 0.0
    return SemanticMetricLoss(loss, target, embedding, valid)


__all__ = [
    "SemanticMetricConfig",
    "SemanticMetricEncoder",
    "SemanticMetricLoss",
    "ProjectiveSemanticConfig",
    "ProjectiveJLSemanticEncoder",
    "ObservedSetSemanticConfig",
    "ObservedSetSemanticEncoder",
    "SortedProjectiveSemanticConfig",
    "SortedProjectiveSemanticEncoder",
    "sorted_observation_order",
    "canonical_semantic_probe",
    "canonicalize_function_curve",
    "correlation_semantic_distance",
    "semantic_metric_stress_loss",
]
