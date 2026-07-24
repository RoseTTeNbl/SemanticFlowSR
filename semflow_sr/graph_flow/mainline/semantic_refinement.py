"""Latent CFM and implicit trust-region projection onto graph simplexes."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..geometry import project_sphere_tangent
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch, GraphSpec, segment_sum
from .finite_bank_lift import restrict_tangent_to_edge_support


@dataclass(frozen=True)
class FiniteSemanticSupport:
    choices: torch.Tensor  # [route,row]
    active_rows: torch.Tensor  # [route,row]
    embeddings: torch.Tensor  # [route,latent]
    base_weights: torch.Tensor | None = None
    length_normalize: bool = False


@dataclass(frozen=True)
class SemanticEndpointFlow:
    mean: torch.Tensor
    velocity: torch.Tensor
    weights: torch.Tensor
    expected_reward: torch.Tensor


@dataclass(frozen=True)
class AnalyticSemanticMirror:
    """Exact finite-support semantic natural-gradient statistics."""

    state: torch.Tensor
    weights: torch.Tensor
    edge_covariance: torch.Tensor
    edge_mass: torch.Tensor
    score: torch.Tensor
    probability_velocity: torch.Tensor
    induced_velocity: torch.Tensor


@dataclass(frozen=True)
class CoherentSemanticDeparture:
    score: torch.Tensor
    route_index: int
    alignment: torch.Tensor
    route_weight: torch.Tensor
    available: bool


def semantic_reward_endpoint_flow(
    embeddings: torch.Tensor,
    base_weights: torch.Tensor,
    rewards: torch.Tensor,
    *,
    beta: float | torch.Tensor,
    beta_rate: float | torch.Tensor = 1.0,
    minimum: float = 1.0e-30,
) -> SemanticEndpointFlow:
    """Exact semantic mean velocity of a finite Gibbs endpoint law.

    ``base_weights`` are the fixed endpoint probabilities supplied by the
    reference/support proposal.  Reward changes only the endpoint law; the
    semantic velocity is the exact derivative with respect to generation time
    for the schedule ``beta(t)``.
    """
    feature = torch.as_tensor(embeddings)
    base = torch.as_tensor(
        base_weights, dtype=feature.dtype, device=feature.device,
    ).flatten()
    reward = torch.as_tensor(
        rewards, dtype=feature.dtype, device=feature.device,
    ).flatten()
    if feature.ndim != 2 or len(base) != len(feature) or len(reward) != len(feature):
        raise ValueError("endpoint flow requires one weight and reward per embedding")
    value = torch.as_tensor(beta, dtype=feature.dtype, device=feature.device)
    rate = torch.as_tensor(beta_rate, dtype=feature.dtype, device=feature.device)
    logits = base.clamp_min(float(minimum)).log() + value * reward
    weight = torch.softmax(logits, dim=0)
    mean = (weight[:, None] * feature).sum(dim=0)
    expected_reward = (weight * reward).sum()
    velocity = rate * (
        weight[:, None]
        * (reward - expected_reward)[:, None]
        * (feature - mean.unsqueeze(0))
    ).sum(dim=0)
    return SemanticEndpointFlow(
        mean=mean,
        velocity=velocity,
        weights=weight,
        expected_reward=expected_reward,
    )


def finite_support_semantic_state(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
    *,
    minimum: float = 1.0e-30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact conditional mean embedding of complete active-route events."""
    value = torch.as_tensor(probability).flatten()
    choices = torch.as_tensor(support.choices, dtype=torch.long, device=value.device)
    active = torch.as_tensor(support.active_rows, dtype=torch.bool, device=value.device)
    embedding = torch.as_tensor(
        support.embeddings, dtype=value.dtype, device=value.device,
    )
    if int(value.numel()) != spec.num_edges or choices.ndim != 2:
        raise ValueError("finite support state shape mismatch")
    row_begin = spec.row_ptr[:-1].to(device=value.device, dtype=torch.long)
    selected_edge = row_begin.unsqueeze(0) + choices
    selected_probability = value[selected_edge].clamp_min(float(minimum))
    log_mass = torch.where(
        active, selected_probability.log(), torch.zeros_like(selected_probability),
    ).sum(dim=1)
    active_count = active.sum(dim=1).to(value.dtype).clamp_min(1.0)
    if bool(support.length_normalize):
        # Historical ablation only. The promoted law uses the true product
        # likelihood of every active route decision.
        log_mass = log_mass / active_count
    base = (
        torch.ones_like(log_mass)
        if support.base_weights is None else torch.as_tensor(
            support.base_weights, dtype=value.dtype, device=value.device,
        ).flatten()
    )
    logits = log_mass + base.clamp_min(float(minimum)).log()
    weight = torch.softmax(logits, dim=0)
    return (weight[:, None] * embedding).sum(dim=0), weight


def support_edge_consequence_features(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
    semantic_velocity: torch.Tensor,
) -> torch.Tensor:
    """Exact logit-consequence statistics for every graph edge."""
    mean, weight, consequence, mass = support_edge_semantic_covariance(
        spec, probability, support,
    )
    value = torch.as_tensor(probability, dtype=consequence.dtype, device=consequence.device)
    edge_row = torch.repeat_interleave(
        torch.arange(spec.num_rows, device=value.device),
        spec.row_ptr[1:].to(value.device) - spec.row_ptr[:-1].to(value.device),
    )
    row_covariance = torch.zeros(
        spec.num_rows, int(consequence.shape[1]),
        dtype=consequence.dtype, device=consequence.device,
    )
    row_covariance.index_add_(0, edge_row, consequence)
    logit_consequence = consequence - value[:, None] * row_covariance[edge_row]
    direction = semantic_velocity.to(logit_consequence)
    alignment = (logit_consequence * direction.unsqueeze(0)).sum(dim=1)
    norm = logit_consequence.square().sum(dim=1).sqrt()
    return torch.stack([alignment, norm, mass], dim=1)


def support_edge_semantic_covariance(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``M[r,e]`` for the exact finite decoder-fiber law.

    ``M_e = sum_i alpha_i I[e in C_i] (z_i - Phi(q))``.  All expression
    embeddings are fixed in the support, so evaluating this object requires
    only active-route likelihoods and indexed reductions.
    """
    mean, weight = finite_support_semantic_state(spec, probability, support)
    choices = support.choices.to(weight.device)
    active = support.active_rows.to(weight.device)
    embedding = support.embeddings.to(weight.device, weight.dtype)
    centered = embedding - mean.unsqueeze(0)
    consequence = torch.zeros(
        spec.num_edges, int(embedding.shape[1]), dtype=weight.dtype, device=weight.device,
    )
    mass = torch.zeros(spec.num_edges, dtype=weight.dtype, device=weight.device)
    row_begin = spec.row_ptr[:-1].to(device=weight.device, dtype=torch.long)
    selected_edge = row_begin.unsqueeze(0) + choices
    flat_active = active.flatten()
    flat_edge = selected_edge.flatten()[flat_active]
    route_index = torch.arange(
        len(choices), device=weight.device,
    ).unsqueeze(1).expand_as(choices).flatten()[flat_active]
    contribution = weight[route_index, None] * centered[route_index]
    consequence.index_add_(0, flat_edge, contribution)
    mass.index_add_(0, flat_edge, weight[route_index])
    # Keep occurrence mass in the exact covariance. Dividing here would make
    # a rare route edge as strong as a frequently occurring route edge.
    return mean, weight, consequence, mass


def support_pushforward_velocity(
    spec: GraphSpec,
    probability: torch.Tensor,
    probability_velocity: torch.Tensor,
    support: FiniteSemanticSupport,
    *,
    minimum: float = 1.0e-12,
) -> torch.Tensor:
    """Apply the exact finite-support Jacobian ``J_Phi(q) dot(q)``."""
    value = torch.as_tensor(probability).flatten()
    velocity = torch.as_tensor(
        probability_velocity, dtype=value.dtype, device=value.device,
    ).flatten()
    if int(value.numel()) != spec.num_edges or int(velocity.numel()) != spec.num_edges:
        raise ValueError("support pushforward state/velocity shape mismatch")
    mean, weight = finite_support_semantic_state(spec, value, support)
    choices = support.choices.to(value.device)
    active = support.active_rows.to(value.device)
    row_begin = spec.row_ptr[:-1].to(device=value.device, dtype=torch.long)
    selected = row_begin.unsqueeze(0) + choices
    log_rate = torch.where(
        active,
        velocity[selected] / value[selected].clamp_min(float(minimum)),
        torch.zeros_like(value[selected]),
    ).sum(dim=1)
    centered = support.embeddings.to(value.device, value.dtype) - mean.unsqueeze(0)
    return (weight[:, None] * centered * log_rate[:, None]).sum(dim=0)


def analytic_semantic_mirror_score(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
    semantic_velocity: torch.Tensor,
    *,
    minimum_probability: float = 1.0e-8,
) -> AnalyticSemanticMirror:
    """Return the exact finite-bank semantic mirror score.

    The score ``<M_e,u>/q_e`` passed through categorical replicator dynamics
    induces ``dot(q)_e=<M_e-q_e sum_j M_j,u>``, the finite-support natural
    gradient of motion along ``u``.  No expression execution occurs here.
    """
    value = torch.as_tensor(probability).flatten()
    direction = torch.as_tensor(
        semantic_velocity, dtype=value.dtype, device=value.device,
    ).flatten()
    state, weight, covariance, mass = support_edge_semantic_covariance(
        spec, value, support,
    )
    alignment = (covariance * direction.unsqueeze(0)).sum(dim=1)
    score = alignment / value.clamp_min(float(minimum_probability))
    row_index = torch.repeat_interleave(
        torch.arange(spec.num_rows, device=value.device),
        spec.row_ptr[1:].to(value.device) - spec.row_ptr[:-1].to(value.device),
    )
    row_mean = torch.zeros(spec.num_rows, dtype=value.dtype, device=value.device)
    row_mean.index_add_(0, row_index, value * score)
    probability_velocity = value * (score - row_mean[row_index])
    induced = support_pushforward_velocity(
        spec, value, probability_velocity, support,
        minimum=minimum_probability,
    )
    return AnalyticSemanticMirror(
        state=state,
        weights=weight,
        edge_covariance=covariance,
        edge_mass=mass,
        score=score,
        probability_velocity=probability_velocity,
        induced_velocity=induced,
    )


def coherent_semantic_departure_score(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
    semantic_velocity: torch.Tensor,
    *,
    minimum_route_weight: float = 0.0,
) -> CoherentSemanticDeparture:
    """Select one complete support fiber by positive latent alignment.

    This is a short high-entropy departure aid, not an endpoint assignment: the
    selected fiber is recomputed at every state and the caller decides whether
    its finite mirror bias is enabled.
    """
    value = torch.as_tensor(probability).flatten()
    direction = torch.as_tensor(
        semantic_velocity, dtype=value.dtype, device=value.device,
    ).flatten()
    state, weight = finite_support_semantic_state(spec, value, support)
    embedding = support.embeddings.to(value.device, value.dtype)
    delta = embedding - state.unsqueeze(0)
    alignment = (delta * direction.unsqueeze(0)).sum(dim=1) / (
        delta.norm(dim=1) * direction.norm().clamp_min(1.0e-8)
    ).clamp_min(1.0e-8)
    eligible = weight >= float(minimum_route_weight)
    eligible_alignment = torch.where(
        eligible, alignment, torch.full_like(alignment, -torch.inf),
    )
    available = bool(eligible.any())
    route = int(eligible_alignment.argmax()) if available else -1
    score = torch.zeros_like(value)
    if available and float(alignment[route]) > 0.0:
        choices = support.choices[route].to(value.device)
        active = support.active_rows[route].to(value.device)
        row_begin = spec.row_ptr[:-1].to(value.device)
        selected = row_begin + choices
        score[selected[active]] = 1.0
    return CoherentSemanticDeparture(
        score=score,
        route_index=route,
        alignment=(alignment[route] if available else torch.zeros_like(alignment[0])),
        route_weight=(weight[route] if available else torch.zeros_like(weight[0])),
        available=available,
    )


@dataclass(frozen=True)
class LatentVelocityConfig:
    latent_dim: int = 32
    hidden: int = 96


class TaskLatentVelocity(nn.Module):
    """Small task-local field trained from an explicit reward-tilted endpoint law."""

    def __init__(self, cfg: LatentVelocityConfig | None = None):
        super().__init__()
        self.cfg = cfg or LatentVelocityConfig()
        r, h = int(self.cfg.latent_dim), int(self.cfg.hidden)
        self.network = nn.Sequential(
            nn.Linear(r + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, r),
        )

    def forward(self, state: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        value = torch.as_tensor(state)
        time = torch.as_tensor(t, dtype=value.dtype, device=value.device)
        if time.ndim == 0:
            time = time.expand(int(value.shape[0]))
        return self.network(torch.cat([value, time.reshape(-1, 1)], dim=-1))


def latent_cfm_loss(
    field: TaskLatentVelocity,
    source: torch.Tensor,
    target: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    time = torch.as_tensor(t, dtype=source.dtype, device=source.device).reshape(-1, 1)
    state = (1.0 - time) * source + time * target
    return (field(state, t) - (target - source)).square().sum(dim=-1).mean()


@dataclass(frozen=True)
class SemanticProjectorConfig:
    latent_dim: int = 32
    hidden: int = 128
    probe_count: int = 8
    message_layers: int = 4
    max_layers: int = 8
    residual_fraction: float = 0.25


@dataclass(frozen=True)
class SemanticProjectionLoss:
    loss: torch.Tensor
    semantic_error: torch.Tensor
    kinetic: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor


class SemanticSimplexProjector(nn.Module):
    """Full-edge y-blind field conditioned on an explicit latent velocity."""

    def __init__(self, cfg: SemanticProjectorConfig | None = None):
        super().__init__()
        self.cfg = cfg or SemanticProjectorConfig()
        self.backbone = GraphVelocity(GraphVelocityConfig(
            hidden=int(self.cfg.hidden), probe_count=int(self.cfg.probe_count),
            message_layers=int(self.cfg.message_layers), max_layers=int(self.cfg.max_layers),
            reachability_gate=False, reachability_feature=True,
        ))
        h = int(self.cfg.hidden)
        self.semantic_token = nn.Sequential(
            nn.Linear(int(self.cfg.latent_dim), h), nn.SiLU(), nn.Linear(h, h),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(3 * h + self.backbone.edge_meta_dim + h + 3, h),
            nn.SiLU(), nn.Linear(h, 1),
        )
        nn.init.zeros_(self.edge_head[-1].weight)
        nn.init.zeros_(self.edge_head[-1].bias)

    @staticmethod
    def _y_blind(context: GraphTaskContext) -> GraphTaskContext:
        return GraphTaskContext(
            probe_x=context.probe_x,
            probe_y=torch.zeros_like(context.probe_y),
            variable_mask=context.variable_mask,
            set_x=context.set_x,
            set_y=torch.zeros_like(context.set_y),
            point_mask=context.point_mask,
        )

    def forward_sphere(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        semantic_velocity: torch.Tensor,
        t: float | torch.Tensor,
        *,
        edge_support: tuple[torch.Tensor, ...] | None = None,
        semantic_supports: tuple[FiniteSemanticSupport, ...] | None = None,
    ) -> torch.Tensor:
        blind = self.backbone.encode_task_context(self._y_blind(context))
        _probability, _soft, edge_feature, _node, _global = self.backbone._encode_edges(
            batch, sphere, blind, t,
        )
        semantic = self.semantic_token(semantic_velocity)[batch.edge_graph]
        consequence = torch.zeros(
            batch.num_edges, 3, dtype=sphere.dtype, device=sphere.device,
        )
        if semantic_supports is not None:
            if len(semantic_supports) != batch.num_graphs:
                raise ValueError("one semantic support is required per graph")
            probability = sphere.square().detach()
            for graph, (spec, support) in enumerate(zip(batch.specs, semantic_supports)):
                eb, ee = int(batch.graph_edge_ptr[graph]), int(batch.graph_edge_ptr[graph + 1])
                consequence[eb:ee] = support_edge_consequence_features(
                    spec, probability[eb:ee], support, semantic_velocity[graph],
                )
        residual_score = self.edge_head(torch.cat([
            edge_feature, semantic, consequence,
        ], dim=-1)).squeeze(-1)
        # The route-consequence covariance is the first-order semantic
        # pullback.  The learned head only corrects finite-step and shared-row
        # effects; it must not relearn the known geometric term from scratch.
        analytic_tangent = project_sphere_tangent(batch, sphere, consequence[:, 0])
        residual_tangent = project_sphere_tangent(batch, sphere, residual_score)
        analytic_norm = (
            segment_sum(
                analytic_tangent.square(), batch.edge_graph, batch.num_graphs,
            ) + 1.0e-24
        ).sqrt()
        residual_norm = (
            segment_sum(
                residual_tangent.square(), batch.edge_graph, batch.num_graphs,
            ) + 1.0e-24
        ).sqrt()
        residual_scale = (
            float(self.cfg.residual_fraction) * analytic_norm / residual_norm
        ).clamp_max(1.0)
        tangent = analytic_tangent + residual_tangent * residual_scale[batch.edge_graph]
        tangent = project_sphere_tangent(batch, sphere, tangent)
        if edge_support is None:
            return tangent
        result = torch.zeros_like(tangent)
        for graph, spec in enumerate(batch.specs):
            eb, ee = int(batch.graph_edge_ptr[graph]), int(batch.graph_edge_ptr[graph + 1])
            result[eb:ee] = restrict_tangent_to_edge_support(
                spec, sphere[eb:ee], tangent[eb:ee], edge_support[graph].to(tangent.device),
            )
        return result


def trust_region_velocity(
    batch: GraphBatch,
    sphere: torch.Tensor,
    velocity: torch.Tensor,
    *,
    radius: float,
    coordinate_fraction: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard per-graph Fisher/positivity trust region; no learned penalty needed."""
    graph_norm = (
        segment_sum(velocity.square(), batch.edge_graph, batch.num_graphs) + 1.0e-24
    ).sqrt()
    scale = (float(radius) / graph_norm).clamp_max(1.0)
    nonzero = velocity.abs() > 1.0e-12
    coordinate = torch.full(
        (batch.num_graphs,), float("inf"), dtype=sphere.dtype, device=sphere.device,
    )
    for graph in range(batch.num_graphs):
        mask = (batch.edge_graph == graph) & nonzero
        if bool(mask.any()):
            coordinate[graph] = (
                float(coordinate_fraction) * sphere[mask] / velocity[mask].abs()
            ).min()
    scale = torch.minimum(scale, coordinate).clamp(min=0.0, max=1.0)
    return velocity * scale[batch.edge_graph], scale


def semantic_projection_loss(
    batch: GraphBatch,
    sphere: torch.Tensor,
    velocity: torch.Tensor,
    semantic_velocity: torch.Tensor,
    supports: tuple[FiniteSemanticSupport, ...],
    *,
    step_size: float = 0.05,
    kinetic_weight: float = 1.0e-3,
) -> SemanticProjectionLoss:
    """Finite-step exchange loss, avoiding an explicit Jacobian or pullback."""
    if len(supports) != batch.num_graphs:
        raise ValueError("one finite semantic support is required per graph")
    candidate = (sphere + float(step_size) * velocity).clamp_min(1.0e-8)
    row_norm = segment_sum(candidate.square(), batch.edge_row, batch.num_rows).sqrt()
    next_sphere = candidate / row_norm[batch.edge_row].clamp_min(1.0e-12)
    before_rows = []
    after_rows = []
    for graph, (spec, support) in enumerate(zip(batch.specs, supports)):
        eb, ee = int(batch.graph_edge_ptr[graph]), int(batch.graph_edge_ptr[graph + 1])
        before, _ = finite_support_semantic_state(
            spec, sphere[eb:ee].square(), support,
        )
        after, _ = finite_support_semantic_state(
            spec, next_sphere[eb:ee].square(), support,
        )
        before_rows.append(before)
        after_rows.append(after)
    before_state = torch.stack(before_rows)
    after_state = torch.stack(after_rows)
    target = before_state + float(step_size) * semantic_velocity
    raw_error = (after_state - target).square().sum(dim=-1)
    target_energy = (
        float(step_size) ** 2 * semantic_velocity.square().sum(dim=-1)
    ).clamp_min(1.0e-12)
    per_graph_error = raw_error / target_energy
    per_graph_kinetic = segment_sum(
        velocity.square(), batch.edge_graph, batch.num_graphs,
    )
    loss = (per_graph_error + float(kinetic_weight) * per_graph_kinetic).mean()
    return SemanticProjectionLoss(
        loss=loss,
        semantic_error=per_graph_error,
        kinetic=per_graph_kinetic,
        before=before_state,
        after=after_state,
    )


__all__ = [
    "AnalyticSemanticMirror",
    "CoherentSemanticDeparture",
    "analytic_semantic_mirror_score",
    "coherent_semantic_departure_score",
    "FiniteSemanticSupport",
    "LatentVelocityConfig",
    "SemanticProjectorConfig",
    "SemanticProjectionLoss",
    "SemanticEndpointFlow",
    "SemanticSimplexProjector",
    "TaskLatentVelocity",
    "finite_support_semantic_state",
    "latent_cfm_loss",
    "semantic_projection_loss",
    "semantic_reward_endpoint_flow",
    "support_edge_consequence_features",
    "support_edge_semantic_covariance",
    "support_pushforward_velocity",
    "trust_region_velocity",
]
