"""Fisher realization diagnostics for a semantic-image velocity.

The deployed semantic coordinate is now the endpoint-anchored posterior map in
``semantic_posterior.py``.  The Monte-Carlo KME field retained here is an exact
geometry diagnostic and a quotient-loss oracle, not the public training path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .distributional_semantics import (
    DistributionalSemanticEncoder,
    DistributionalSemanticEstimate,
    minimum_fisher_horizontal_lift,
    semantic_pushforward,
    vertical_projection,
)
from .semantic_image import SemanticImageChart


@dataclass(frozen=True)
class SemanticImageFlowOutput:
    velocity: torch.Tensor
    semantic_state: torch.Tensor
    semantic_target: torch.Tensor
    reachable_semantic_target: torch.Tensor
    reachability_ratio: torch.Tensor
    commutation_error: torch.Tensor
    reference_leakage_before: torch.Tensor | None
    reference_leakage_after: torch.Tensor | None
    estimate: DistributionalSemanticEstimate


@dataclass(frozen=True)
class QuotientSemanticLoss:
    loss: torch.Tensor
    euclidean_loss: torch.Tensor
    reachable_error_fraction: torch.Tensor
    effective_rank: torch.Tensor
    condition_number: torch.Tensor


class SemanticVelocityField(nn.Module):
    """A small upper-level field in semantic coordinates."""

    def __init__(
        self, semantic_dim: int, task_dim: int, hidden: int = 128,
        *, zero_init: bool = True,
    ):
        super().__init__()
        self.semantic_dim = int(semantic_dim)
        self.task_dim = int(task_dim)
        self.network = nn.Sequential(
            nn.Linear(self.semantic_dim + self.task_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.semantic_dim),
        )
        if zero_init:
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        semantic_state: torch.Tensor,
        task_token: torch.Tensor,
        t: float | torch.Tensor,
    ) -> torch.Tensor:
        if tuple(semantic_state.shape[:-1]) != tuple(task_token.shape[:-1]):
            raise ValueError("semantic states and task tokens must share the batch shape")
        time = torch.as_tensor(t, dtype=semantic_state.dtype, device=semantic_state.device)
        if time.ndim == 0:
            time = time.expand(int(semantic_state.shape[0]))
        time = time.reshape(int(semantic_state.shape[0]), 1)
        return self.network(torch.cat([semantic_state, task_token, time], dim=-1))


class ExactSemanticImageFisherField(nn.Module):
    """Reference implementation of the semantic exchange relation.

    This class uses the Monte-Carlo Jacobian and pseudoinverse directly.  It is
    intended for mechanism gates and as a teacher for a later amortized field,
    not for a large deployed ODE inner loop.
    """

    def __init__(
        self,
        semantic_encoder: DistributionalSemanticEncoder,
        semantic_field: SemanticVelocityField,
        *,
        chart: SemanticImageChart | None = None,
    ):
        super().__init__()
        self.semantic_encoder = semantic_encoder
        self.semantic_field = semantic_field
        self.chart = chart

    def forward(
        self,
        batch,
        sphere,
        context,
        task_token,
        t,
        *,
        reference_velocity: torch.Tensor | None = None,
        sample_count: int | None = None,
        seed: int | None = None,
    ) -> SemanticImageFlowOutput:
        estimate = self.semantic_encoder(
            batch, sphere, context, sample_count=sample_count, seed=seed,
        )
        ambient_state = estimate.embedding
        if self.chart is None:
            semantic_state = ambient_state
            semantic_target = self.semantic_field(semantic_state, task_token, t)
            ambient_target = semantic_target
        else:
            semantic_state = self.chart.encode(ambient_state)
            semantic_target = self.semantic_field(semantic_state, task_token, t)
            tangent = self.chart.decoder_jacobian(ambient_state)
            ambient_target = torch.einsum("ghr,gr->gh", tangent, semantic_target)
            ambient_target = self.chart.project_ambient_velocity(
                ambient_state, ambient_target,
            ).projected
        lift = minimum_fisher_horizontal_lift(
            batch,
            sphere,
            estimate.jacobian_transpose,
            ambient_target,
            damping=self.semantic_encoder.cfg.lift_damping,
            rank_rtol=self.semantic_encoder.cfg.rank_rtol,
        )
        if reference_velocity is None:
            vertical = torch.zeros_like(sphere)
            leakage_before = leakage_after = None
        else:
            projected_reference = vertical_projection(
                batch, sphere, estimate.jacobian_transpose, reference_velocity,
                damping=0.0,
                rank_rtol=self.semantic_encoder.cfg.rank_rtol,
            )
            vertical = projected_reference.velocity
            leakage_before = projected_reference.semantic_leakage_before
            leakage_after = projected_reference.semantic_leakage_after
        total = vertical + lift.velocity
        pushed = semantic_pushforward(batch, estimate.jacobian_transpose, total)
        target_norm = ambient_target.square().sum(dim=1).clamp_min(1.0e-12)
        reachable_ratio = lift.reachable_target.square().sum(dim=1) / target_norm
        commutation = (
            pushed - lift.reachable_target
        ).square().sum(dim=1).sqrt() / lift.reachable_target.square().sum(dim=1).sqrt().clamp_min(1.0e-8)
        return SemanticImageFlowOutput(
            velocity=total,
            semantic_state=semantic_state,
            semantic_target=semantic_target,
            reachable_semantic_target=lift.reachable_target,
            reachability_ratio=reachable_ratio,
            commutation_error=commutation,
            reference_leakage_before=leakage_before,
            reference_leakage_after=leakage_after,
            estimate=estimate,
        )


def semantic_flow_matching_loss(
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
) -> torch.Tensor:
    """The single upper-level semantic FM regression objective."""
    return (prediction - target_velocity).square().sum(dim=-1).mean()


def quotient_semantic_flow_matching_loss(
    batch,
    jacobian_transpose: torch.Tensor,
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    *,
    damping: float = 1.0e-5,
    rank_rtol: float = 1.0e-5,
) -> QuotientSemanticLoss:
    """Semantic FM measured in the quotient metric induced by Fisher geometry.

    In square-root simplex coordinates the Fisher metric is ``4 I``.  If
    ``J`` is the differential of the distributional semantic map, then the
    minimum-Fisher lift of a reachable semantic error ``du`` has squared norm

    ``4 du^T (J J^T)^dagger du``.

    This is the loss that is exactly equivalent to horizontal Fisher velocity
    matching.  The plain Euclidean semantic MSE above is retained only as an
    explicit diagnostic/whitened-chart approximation.
    """
    prediction = torch.as_tensor(prediction)
    target = torch.as_tensor(
        target_velocity, dtype=prediction.dtype, device=prediction.device,
    )
    if prediction.ndim != 2 or tuple(target.shape) != tuple(prediction.shape):
        raise ValueError("semantic prediction and target must share [graph, feature] shape")
    if tuple(jacobian_transpose.shape) != (batch.num_edges, int(prediction.shape[1])):
        raise ValueError("semantic Jacobian transpose must be [packed_edge, feature]")
    graph_losses = []
    reachable_fractions = []
    ranks = []
    conditions = []
    error = prediction - target
    for graph in range(batch.num_graphs):
        eb = int(batch.graph_edge_ptr[graph])
        ee = int(batch.graph_edge_ptr[graph + 1])
        jt = jacobian_transpose[eb:ee].double()
        gram = jt.transpose(0, 1) @ jt
        eigenvalue, eigenvector = torch.linalg.eigh(gram)
        largest = eigenvalue.max().clamp_min(0.0)
        threshold = max(float(rank_rtol) * float(largest.item()), 1.0e-12)
        keep = eigenvalue > threshold
        rank = int(keep.sum().item())
        ranks.append(rank)
        if rank == 0:
            graph_losses.append(error[graph].sum() * 0.0)
            reachable_fractions.append(error.new_zeros(()))
            conditions.append(float("inf"))
            continue
        positive = eigenvalue[keep]
        basis = eigenvector[:, keep]
        coefficient = basis.transpose(0, 1) @ error[graph].double()
        # The factor four is the Fisher metric in sqrt-probability coordinates.
        graph_losses.append((4.0 * coefficient.square() / (
            positive + float(damping)
        )).mean().to(error.dtype))
        projected = basis @ coefficient
        reachable_fractions.append((
            projected.square().sum()
            / error[graph].double().square().sum().clamp_min(1.0e-12)
        ).to(error.dtype))
        conditions.append(float((positive.max() / positive.min()).item()))
    loss = torch.stack(graph_losses).mean()
    return QuotientSemanticLoss(
        loss=loss,
        euclidean_loss=error.square().sum(dim=1).mean(),
        reachable_error_fraction=torch.stack(reachable_fractions),
        effective_rank=torch.tensor(ranks, dtype=torch.long, device=prediction.device),
        condition_number=torch.tensor(
            conditions, dtype=prediction.dtype, device=prediction.device,
        ),
    )
