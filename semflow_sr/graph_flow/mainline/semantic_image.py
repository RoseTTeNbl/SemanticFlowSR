"""Local charts for the realizable semantic image inside an ambient KME space."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class SemanticImageChartConfig:
    ambient_dim: int = 32
    latent_dim: int = 8
    hidden: int = 64
    context_dim: int = 0
    rank_rtol: float = 1.0e-5


@dataclass(frozen=True)
class SemanticImageLoss:
    total: torch.Tensor
    reconstruction: torch.Tensor
    local_distance: torch.Tensor


@dataclass(frozen=True)
class SemanticTangentProjection:
    projected: torch.Tensor
    residual: torch.Tensor
    effective_rank: torch.Tensor


class SemanticImageChart(nn.Module):
    """An X-conditioned local chart, not a global semantics-to-syntax decoder.

    The decoder reconstructs an ambient kernel-mean feature, never a graph
    state.  Syntax ambiguity remains a semantic fiber and is resolved only by a
    state-dependent horizontal lift/reference connection.
    """

    def __init__(self, cfg: SemanticImageChartConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.latent_dim <= 0 or cfg.ambient_dim <= 0:
            raise ValueError("ambient and latent dimensions must be positive")
        if cfg.latent_dim > cfg.ambient_dim:
            raise ValueError("local chart dimension cannot exceed ambient dimension")
        encoder_in = int(cfg.ambient_dim + cfg.context_dim)
        decoder_in = int(cfg.latent_dim + cfg.context_dim)
        self.encoder = nn.Sequential(
            nn.Linear(encoder_in, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.ambient_dim),
        )

    def _context(self, points: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        if self.cfg.context_dim == 0:
            if context is not None and int(context.shape[-1]) != 0:
                raise ValueError("this semantic chart was configured without X context")
            return points.new_zeros((int(points.shape[0]), 0))
        if context is None:
            raise ValueError("an X-only context token is required by this semantic chart")
        context = torch.as_tensor(context, dtype=points.dtype, device=points.device)
        if tuple(context.shape) != (int(points.shape[0]), int(self.cfg.context_dim)):
            raise ValueError("chart context must be [sample, context_dim]")
        return context

    def encode(self, ambient: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        ambient = torch.as_tensor(ambient)
        if ambient.ndim != 2 or int(ambient.shape[1]) != int(self.cfg.ambient_dim):
            raise ValueError("ambient semantics must be [sample, ambient_dim]")
        condition = self._context(ambient, context)
        return self.encoder(torch.cat([ambient, condition], dim=1))

    def decode(self, latent: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        latent = torch.as_tensor(latent)
        if latent.ndim != 2 or int(latent.shape[1]) != int(self.cfg.latent_dim):
            raise ValueError("latent semantics must be [sample, latent_dim]")
        condition = self._context(latent, context)
        return self.decoder(torch.cat([latent, condition], dim=1))

    def reconstruct(self, ambient: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        return self.decode(self.encode(ambient, context), context)

    def chart_loss(
        self,
        ambient: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        group: torch.Tensor | None = None,
        distance_weight: float = 1.0,
    ) -> SemanticImageLoss:
        """Reconstruction plus local metric preservation within each X/task group."""
        ambient = torch.as_tensor(ambient)
        latent = self.encode(ambient, context)
        reconstructed = self.decode(latent, context)
        reconstruction = (reconstructed - ambient).square().mean()
        if int(ambient.shape[0]) < 2:
            distance = reconstruction.new_zeros(())
        else:
            ambient_distance = torch.cdist(ambient, ambient)
            latent_distance = torch.cdist(latent, latent)
            mask = ~torch.eye(int(ambient.shape[0]), dtype=torch.bool, device=ambient.device)
            if group is not None:
                group = torch.as_tensor(group, device=ambient.device).flatten()
                if int(group.numel()) != int(ambient.shape[0]):
                    raise ValueError("chart group must contain one id per semantic point")
                mask = mask & (group[:, None] == group[None, :])
            if bool(mask.any()):
                left = ambient_distance[mask]
                right = latent_distance[mask]
                left = left / left.mean().clamp_min(1.0e-8)
                right = right / right.mean().clamp_min(1.0e-8)
                distance = (left - right).square().mean()
            else:
                distance = reconstruction.new_zeros(())
        total = reconstruction + float(distance_weight) * distance
        return SemanticImageLoss(total=total, reconstruction=reconstruction, local_distance=distance)

    def decoder_jacobian(
        self,
        ambient: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """Return local image tangent generators ``D decoder`` as [B,H,r]."""
        ambient = torch.as_tensor(ambient)
        latent = self.encode(ambient, context)
        condition = self._context(ambient, context)
        jacobians = []
        for index in range(int(latent.shape[0])):
            fixed_context = condition[index:index + 1]

            def decode_one(value):
                return self.decoder(torch.cat([value.unsqueeze(0), fixed_context], dim=1)).squeeze(0)

            jacobians.append(torch.autograd.functional.jacobian(
                decode_one, latent[index], create_graph=create_graph, vectorize=True,
            ))
        return torch.stack(jacobians, dim=0)

    def project_ambient_velocity(
        self,
        ambient: torch.Tensor,
        velocity: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> SemanticTangentProjection:
        """Project an ambient Hilbert/RFF velocity onto the learned image tangent."""
        ambient = torch.as_tensor(ambient)
        velocity = torch.as_tensor(velocity, dtype=ambient.dtype, device=ambient.device)
        if tuple(velocity.shape) != tuple(ambient.shape):
            raise ValueError("ambient velocity must match ambient semantic points")
        tangent = self.decoder_jacobian(ambient, context, create_graph=False)
        projected = torch.zeros_like(velocity)
        ranks = torch.zeros(int(ambient.shape[0]), dtype=torch.long, device=ambient.device)
        for index in range(int(ambient.shape[0])):
            frame = tangent[index].double()
            gram = frame.transpose(0, 1) @ frame
            eigenvalue, eigenvector = torch.linalg.eigh(gram)
            largest = eigenvalue.max().clamp_min(0.0)
            threshold = max(float(self.cfg.rank_rtol) * float(largest.item()), 1.0e-12)
            keep = eigenvalue > threshold
            ranks[index] = int(keep.sum().item())
            if bool(keep.any()):
                basis = frame @ (
                    eigenvector[:, keep] / eigenvalue[keep].sqrt().unsqueeze(0)
                )
                projected[index] = (
                    basis @ (basis.transpose(0, 1) @ velocity[index].double())
                ).to(velocity.dtype)
        return SemanticTangentProjection(
            projected=projected,
            residual=velocity - projected,
            effective_rank=ranks,
        )
