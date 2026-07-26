"""Direct semantic-conditioned Fisher field on packed graph simplexes.

The model in this module does not invert a semantic Jacobian and does not
assign an endpoint route.  It directly parameterizes a legal product-sphere
tangent.  Training supervises that tangent only through the semantic motion it
induces after a finite retracted step.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..geometry import project_sphere_tangent
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..geometry import replicator_sphere_velocity
from ..spec import GraphBatch, segment_sum
from .semantic_refinement import FiniteSemanticSupport, finite_support_semantic_state


@dataclass(frozen=True)
class DirectSemanticFieldConfig:
    latent_dim: int = 64
    hidden: int = 128
    probe_count: int = 8
    message_layers: int = 4
    max_layers: int = 8
    reachability_feature: bool = True
    dynamics: str = "sphere"
    consequence_features: bool = False
    normalize_consequence: bool = True
    residual_fraction: float = 0.25
    residual_score_floor: float = 0.05
    residual_scale_cap: float = 5.0
    task_adapter_scale: float = 1.0


@dataclass(frozen=True)
class DirectSemanticFieldLoss:
    loss: torch.Tensor
    semantic_error: torch.Tensor
    induced_velocity: torch.Tensor
    target_velocity: torch.Tensor
    kinetic: torch.Tensor
    inactive: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor


class TaskLocalEdgeAdapter(nn.Module):
    """Zero-initialized task-local correction to the final edge score only."""

    def __init__(self, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(int(hidden)))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, edge_hidden: torch.Tensor) -> torch.Tensor:
        return edge_hidden @ self.weight + self.bias


def hierarchical_mirror_score(
    batch: GraphBatch,
    probability: torch.Tensor,
    score: torch.Tensor,
    t: float | torch.Tensor,
    *,
    early_gain: float = 1.0,
    lower_layer_gain: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a smooth early bottom-up gain without changing score calibration.

    The categorical row constant is removed because it has no effect under
    replicator dynamics.  Crucially, the row magnitude is *not* normalized:
    normalizing a semantically negligible row to unit RMS turns numerical noise
    into a strong decision.  The remaining positive gain preserves ordering,
    sign and relative semantic confidence.  This is a shared velocity
    parameterization used identically by training and inference.
    """
    value = torch.as_tensor(probability).flatten()
    raw = torch.as_tensor(score, dtype=value.dtype, device=value.device).flatten()
    row_mean = segment_sum(value * raw, batch.edge_row, batch.num_rows)
    centered = raw - row_mean[batch.edge_row]
    time = torch.as_tensor(t, dtype=value.dtype, device=value.device).flatten()
    if int(time.numel()) == 1:
        row_time = time.expand(batch.num_rows)
    elif int(time.numel()) == batch.num_graphs:
        row_time = time[batch.row_graph]
    else:
        raise ValueError("mirror score time must be scalar or one value per graph")
    maximum_layer = max(
        max((int(spec.num_layers) - 1 for spec in batch.specs), default=0), 1,
    )
    depth_priority = 1.0 - batch.row_layer.to(value.dtype).clamp_min(0.0) / float(maximum_layer)
    depth_priority = torch.where(
        batch.row_is_root, torch.zeros_like(depth_priority), depth_priority,
    ).clamp(0.0, 1.0)
    early = (1.0 - row_time).clamp(0.0, 1.0)
    gain = (
        1.0
        + float(early_gain) * early
        + float(lower_layer_gain) * early * depth_priority
    )
    return centered * gain[batch.edge_row], gain


class DirectSemanticSimplexField(nn.Module):
    """A y-blind graph field conditioned only on an explicit semantic velocity.

    Reward/task-target information reaches the field through
    ``semantic_velocity``.  The graph trunk sees the current probability state,
    graph structure, probe inputs ``X``, and time.  It never sees ``y``, a
    reward value, an endpoint identity, a route id, or a source id.
    """

    def __init__(self, cfg: DirectSemanticFieldConfig | None = None):
        super().__init__()
        self.cfg = cfg or DirectSemanticFieldConfig()
        self.backbone = GraphVelocity(GraphVelocityConfig(
            hidden=int(self.cfg.hidden),
            probe_count=int(self.cfg.probe_count),
            message_layers=int(self.cfg.message_layers),
            max_layers=int(self.cfg.max_layers),
            reachability_gate=False,
            reachability_feature=bool(self.cfg.reachability_feature),
        ))
        h = int(self.cfg.hidden)
        r = int(self.cfg.latent_dim)
        self.semantic_token = nn.Sequential(
            nn.Linear(2 * r + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
        )
        consequence_dim = 5 if bool(self.cfg.consequence_features) else 0
        self.edge_head = nn.Sequential(
            nn.Linear(3 * h + self.backbone.edge_meta_dim + h + consequence_dim, h),
            nn.SiLU(), nn.Linear(h, 1),
        )
        nn.init.zeros_(self.edge_head[-1].weight)
        nn.init.zeros_(self.edge_head[-1].bias)

    @torch.no_grad()
    def initialize_edge_head_from_reference(self, reference: GraphVelocity) -> None:
        """Function-preserving expansion of the reference's base edge head."""
        source_first = reference.edge_head[0]
        source_last = reference.edge_head[-1]
        target_first = self.edge_head[0]
        target_last = self.edge_head[-1]
        if (
            source_first.out_features != target_first.out_features
            or source_last.in_features != target_last.in_features
        ):
            raise ValueError("reference edge head hidden width is incompatible")
        target_first.weight.zero_()
        target_first.weight[:, :source_first.in_features].copy_(source_first.weight)
        target_first.bias.copy_(source_first.bias)
        target_last.weight.copy_(source_last.weight)
        target_last.bias.copy_(source_last.bias)

    @staticmethod
    def y_blind_context(context: GraphTaskContext) -> GraphTaskContext:
        return GraphTaskContext(
            probe_x=context.probe_x,
            probe_y=torch.zeros_like(context.probe_y),
            variable_mask=context.variable_mask,
            set_x=context.set_x,
            set_y=torch.zeros_like(context.set_y),
            point_mask=context.point_mask,
        )

    def forward_scores(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        semantic_velocity: torch.Tensor,
        t: float | torch.Tensor,
        current_semantic: torch.Tensor | None = None,
        edge_consequence: torch.Tensor | None = None,
        task_adapter: TaskLocalEdgeAdapter | None = None,
        analytic_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(sphere.numel()) != batch.num_edges:
            raise ValueError("sphere state shape does not match graph batch")
        direction = torch.as_tensor(
            semantic_velocity, dtype=sphere.dtype, device=sphere.device,
        )
        if tuple(direction.shape) != (batch.num_graphs, int(self.cfg.latent_dim)):
            raise ValueError("semantic velocity must have shape [graph, latent_dim]")
        blind = self.backbone.encode_task_context(self.y_blind_context(context))
        _probability, _soft, edge_features, _nodes, _global = self.backbone._encode_edges(
            batch, sphere, blind, t,
        )
        norm = direction.norm(dim=1, keepdim=True)
        unit = direction / norm.clamp_min(1.0e-8)
        current = (
            torch.zeros_like(direction)
            if current_semantic is None else torch.as_tensor(
                current_semantic, dtype=sphere.dtype, device=sphere.device,
            )
        )
        if tuple(current.shape) != tuple(direction.shape):
            raise ValueError("current semantic state must match semantic velocity")
        time = torch.as_tensor(t, dtype=sphere.dtype, device=sphere.device).flatten()
        if int(time.numel()) == 1:
            time = time.expand(batch.num_graphs)
        elif int(time.numel()) != batch.num_graphs:
            raise ValueError("time must be scalar or contain one value per graph")
        semantic_input = torch.cat([current, unit, norm.log1p(), time[:, None]], dim=1)
        semantic_token = self.semantic_token(semantic_input)[batch.edge_graph]
        head_input = [edge_features, semantic_token]
        if bool(self.cfg.consequence_features):
            consequence = (
                torch.zeros(batch.num_edges, 3, dtype=sphere.dtype, device=sphere.device)
                if edge_consequence is None else torch.as_tensor(
                    edge_consequence, dtype=sphere.dtype, device=sphere.device,
                )
            )
            if tuple(consequence.shape) != (batch.num_edges, 3):
                raise ValueError("edge consequence must have shape [edge, 3]")
            if bool(self.cfg.normalize_consequence):
                # Alignment/norm magnitudes vary by orders of magnitude across
                # tasks and time.  Their graph-local pattern is the geometric
                # input; target speed magnitude is already carried separately
                # by the semantic token.
                scale = segment_sum(
                    consequence[:, :2].square(), batch.edge_graph,
                    batch.num_graphs,
                ).div(
                    segment_sum(
                        torch.ones_like(sphere), batch.edge_graph,
                        batch.num_graphs,
                    ).clamp_min(1.0).unsqueeze(1)
                ).sqrt().clamp_min(1.0e-8)
                normalized = consequence.clone()
                normalized[:, :2] = (
                    consequence[:, :2] / scale[batch.edge_graph]
                ).clamp(-10.0, 10.0)
                log_scale = scale.log().clamp(-12.0, 4.0) / 4.0
                consequence = torch.cat([
                    normalized,
                    log_scale[batch.edge_graph],
                ], dim=1)
            else:
                consequence = torch.cat([
                    consequence,
                    torch.zeros(
                        batch.num_edges, 2,
                        dtype=consequence.dtype, device=consequence.device,
                    ),
                ], dim=1)
            head_input.append(consequence)
        elif edge_consequence is not None:
            raise ValueError("edge consequence features are disabled")
        edge_hidden = self.edge_head[1](self.edge_head[0](torch.cat(head_input, dim=1)))
        residual = self.edge_head[2](edge_hidden).squeeze(1)
        task_residual = (
            None if task_adapter is None else task_adapter(edge_hidden)
        )
        if analytic_score is None:
            return residual if task_residual is None else residual + task_residual
        analytic = torch.as_tensor(
            analytic_score, dtype=sphere.dtype, device=sphere.device,
        ).flatten()
        if int(analytic.numel()) != batch.num_edges:
            raise ValueError("analytic semantic score must contain one value per edge")
        probability = sphere.square()
        row_rms = segment_sum(
            probability * analytic.square(), batch.edge_row, batch.num_rows,
        ).sqrt()
        residual_scale = (
            float(self.cfg.residual_fraction) * row_rms
            + float(self.cfg.residual_score_floor)
        ).clamp_max(float(self.cfg.residual_scale_cap))
        score = analytic + torch.tanh(residual) * residual_scale[batch.edge_row]
        if task_residual is not None:
            # A weak analytic direction must not also cap the task-specific
            # correction to a negligible norm. Keep it bounded, but give it
            # an independent scale in both adaptation and deployment.
            score = score + (
                float(self.cfg.task_adapter_scale)
                * torch.tanh(task_residual)
                * residual_scale[batch.edge_row]
            )
        return score

    def forward_sphere(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        semantic_velocity: torch.Tensor,
        t: float | torch.Tensor,
        current_semantic: torch.Tensor | None = None,
        edge_consequence: torch.Tensor | None = None,
        task_adapter: TaskLocalEdgeAdapter | None = None,
        analytic_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        score = self.forward_scores(
            batch, sphere, context, semantic_velocity, t,
            current_semantic=current_semantic,
            edge_consequence=edge_consequence,
            task_adapter=task_adapter,
            analytic_score=analytic_score,
        )
        if str(self.cfg.dynamics) == "replicator":
            return replicator_sphere_velocity(batch, sphere, score)
        if str(self.cfg.dynamics) != "sphere":
            raise ValueError(f"unknown simplex dynamics: {self.cfg.dynamics!r}")
        return project_sphere_tangent(batch, sphere, score)


def _retract(batch: GraphBatch, sphere: torch.Tensor) -> torch.Tensor:
    positive = sphere.clamp_min(1.0e-8)
    norm = segment_sum(
        positive.square(), batch.edge_row, batch.num_rows,
    ).sqrt().clamp_min(1.0e-12)
    return positive / norm[batch.edge_row]


def direct_semantic_field_loss(
    batch: GraphBatch,
    sphere: torch.Tensor,
    velocity: torch.Tensor,
    semantic_velocity: torch.Tensor,
    supports: tuple[FiniteSemanticSupport, ...],
    *,
    step_size: float = 0.05,
    kinetic_weight: float = 1.0e-3,
    inactive_weight: float = 0.05,
    semantic_speed_floor: float = 0.01,
) -> DirectSemanticFieldLoss:
    """Match the semantic velocity induced by a finite simplex step.

    This is the main training equation:

    ``(Phi(q_plus) - Phi(q)) / dt = u_sem``.

    No semantic-to-simplex inverse appears in either the model or the loss.
    """
    if len(supports) != batch.num_graphs:
        raise ValueError("one finite semantic support is required per graph")
    dt = float(step_size)
    if dt <= 0:
        raise ValueError("step_size must be positive")
    next_sphere = _retract(batch, sphere + dt * velocity)
    before_rows = []
    after_rows = []
    inactive_rows = torch.zeros(batch.num_rows, dtype=torch.bool, device=sphere.device)
    for graph, (spec, support) in enumerate(zip(batch.specs, supports)):
        eb, ee = int(batch.graph_edge_ptr[graph]), int(batch.graph_edge_ptr[graph + 1])
        rb, re = int(batch.graph_row_ptr[graph]), int(batch.graph_row_ptr[graph + 1])
        before, _ = finite_support_semantic_state(spec, sphere[eb:ee].square(), support)
        after, _ = finite_support_semantic_state(spec, next_sphere[eb:ee].square(), support)
        before_rows.append(before)
        after_rows.append(after)
        active_any = support.active_rows.to(sphere.device).any(dim=0)
        inactive_rows[rb:re] = ~active_any
    before_state = torch.stack(before_rows)
    after_state = torch.stack(after_rows)
    induced = (after_state - before_state) / dt
    target = torch.as_tensor(
        semantic_velocity, dtype=induced.dtype, device=induced.device,
    )
    error = (induced - target).square().sum(dim=1) / target.square().sum(
        dim=1,
    ).clamp_min(float(semantic_speed_floor) ** 2)
    kinetic = segment_sum(velocity.square(), batch.edge_graph, batch.num_graphs)
    row_energy = segment_sum(velocity.square(), batch.edge_row, batch.num_rows)
    inactive = segment_sum(
        row_energy * inactive_rows.to(row_energy.dtype), batch.row_graph, batch.num_graphs,
    ) / segment_sum(
        row_energy + 1.0e-8, batch.row_graph, batch.num_graphs,
    ).clamp_min(1.0e-8)
    loss = (
        error
        + float(kinetic_weight) * kinetic
        + float(inactive_weight) * inactive
    ).mean()
    return DirectSemanticFieldLoss(
        loss=loss,
        semantic_error=error,
        induced_velocity=induced,
        target_velocity=target,
        kinetic=kinetic,
        inactive=inactive,
        before=before_state,
        after=after_state,
    )


def amortized_semantic_field_loss(
    encoder,
    batch: GraphBatch,
    sphere: torch.Tensor,
    context: GraphTaskContext,
    velocity: torch.Tensor,
    semantic_velocity: torch.Tensor,
    *,
    t: float | torch.Tensor,
    step_size: float = 0.05,
    kinetic_weight: float = 1.0e-3,
    semantic_speed_floor: float = 0.01,
) -> DirectSemanticFieldLoss:
    """Train the only simplex velocity through a frozen amortized Phi(q)."""
    dt = float(step_size)
    before = encoder(batch, sphere, context, t)
    next_sphere = _retract(batch, sphere + dt * velocity)
    after = encoder(batch, next_sphere, context, t)
    induced = (after - before) / dt
    target = torch.as_tensor(semantic_velocity, dtype=induced.dtype, device=induced.device)
    error = (induced - target).square().sum(dim=1) / target.square().sum(
        dim=1,
    ).clamp_min(float(semantic_speed_floor) ** 2)
    kinetic = segment_sum(velocity.square(), batch.edge_graph, batch.num_graphs)
    inactive = torch.zeros_like(kinetic)
    loss = (error + float(kinetic_weight) * kinetic).mean()
    return DirectSemanticFieldLoss(
        loss=loss, semantic_error=error, induced_velocity=induced,
        target_velocity=target, kinetic=kinetic, inactive=inactive,
        before=before, after=after,
    )


__all__ = [
    "DirectSemanticFieldConfig",
    "DirectSemanticFieldLoss",
    "DirectSemanticSimplexField",
    "TaskLocalEdgeAdapter",
    "amortized_semantic_field_loss",
    "direct_semantic_field_loss",
]
