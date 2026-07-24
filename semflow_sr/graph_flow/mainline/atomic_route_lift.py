"""Particle-level atomic realization of a finite semantic endpoint coupling.

This module does not introduce a new objective.  It turns the same finite
support/Gibbs semantic coupling into one complete route per particle, so a
factorized simplex never averages incompatible routes inside one state.
"""
from __future__ import annotations

import torch

from ..geometry import sphere_bridge, sphere_log_map
from ..spec import GraphBatch


def semantic_route_weights(
    embeddings: torch.Tensor,
    current: torch.Tensor,
    semantic_velocity: torch.Tensor,
    base_weights: torch.Tensor,
    *,
    temperature: float = 4.0,
) -> torch.Tensor:
    """Reweight the existing endpoint law by semantic directional agreement."""
    delta = embeddings - current.unsqueeze(0)
    delta_norm = delta.norm(dim=-1).clamp_min(1.0e-12)
    velocity_norm = semantic_velocity.norm().clamp_min(1.0e-12)
    alignment = (delta / delta_norm.unsqueeze(-1)) @ (
        semantic_velocity / velocity_norm
    )
    logits = base_weights.clamp_min(1.0e-30).log() + float(temperature) * alignment
    return torch.softmax(logits, dim=0)


def largest_remainder_route_quota(
    weights: torch.Tensor,
    particle_count: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Deterministically allocate particles to complete route modes."""
    value = torch.as_tensor(weights, dtype=torch.float64).detach().cpu().flatten()
    value = value / value.sum().clamp_min(1.0e-30)
    count = int(particle_count)
    expected = value * count
    quota = torch.zeros_like(expected, dtype=torch.long)
    # A mode with at least half an expected particle is material enough to
    # deserve one representative when the population budget allows it.  This
    # keeps diversity across particles without forcing tiny-tail modes alive.
    material = (expected >= 0.5).nonzero().flatten()
    if len(material) > count:
        material = material[value[material].argsort(descending=True)[:count]]
    quota[material] = 1
    remainder = count - int(quota.sum())
    if remainder > 0:
        residual_expected = value * remainder
        extra = residual_expected.floor().to(torch.long)
        quota += extra
        remainder -= int(extra.sum())
        if remainder > 0:
            order = (residual_expected - extra.to(residual_expected)).argsort(
                descending=True
            )
            quota[order[:remainder]] += 1
    assignments = torch.repeat_interleave(torch.arange(len(value)), quota)
    generator = torch.Generator().manual_seed(int(seed))
    if len(assignments) > 1:
        assignments = assignments[torch.randperm(len(assignments), generator=generator)]
    return assignments


def atomic_route_target(
    batch: GraphBatch,
    sphere: torch.Tensor,
    route_choices: torch.Tensor,
    route_active_rows: torch.Tensor,
    assignments: torch.Tensor,
    *,
    epsilon: float = 0.10,
) -> torch.Tensor:
    """Construct one source-shaped complete route atom per graph.

    Inactive rows equal the current state exactly.  The route assignment is
    external and can be held fixed for a local refinement window.
    """
    choices = torch.as_tensor(route_choices, dtype=torch.long, device=sphere.device)
    active = torch.as_tensor(route_active_rows, dtype=torch.bool, device=sphere.device)
    assignment = torch.as_tensor(assignments, dtype=torch.long, device=sphere.device)
    if assignment.numel() != batch.num_graphs:
        raise ValueError("one atomic route assignment is required per graph")
    target = sphere.clone()
    probability = sphere.square()
    for graph, route_index in enumerate(assignment.tolist()):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        local = probability[begin:end].clone()
        for row in active[route_index].nonzero().flatten().tolist():
            row_begin = int(batch.specs[graph].row_ptr[row])
            row_end = int(batch.specs[graph].row_ptr[row + 1])
            local[row_begin:row_end] *= float(epsilon)
            local[row_begin + int(choices[route_index, row])] += 1.0 - float(epsilon)
        target[begin:end] = local.clamp_min(1.0e-12).sqrt()
    return target


def atomic_route_lift(
    batch: GraphBatch,
    sphere: torch.Tensor,
    route_choices: torch.Tensor,
    route_active_rows: torch.Tensor,
    assignments: torch.Tensor,
    *,
    epsilon: float = 0.10,
) -> torch.Tensor:
    """Return the Fisher log direction to one complete route per graph."""
    target = atomic_route_target(
        batch, sphere, route_choices, route_active_rows, assignments,
        epsilon=epsilon,
    )
    return sphere_log_map(batch, sphere, target)


def atomic_route_geodesic_step(
    batch: GraphBatch,
    sphere: torch.Tensor,
    route_choices: torch.Tensor,
    route_active_rows: torch.Tensor,
    assignments: torch.Tensor,
    *,
    fraction: float,
    epsilon: float = 0.10,
) -> torch.Tensor:
    """Advance an exact positive Fisher-geodesic fraction toward each route."""
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError("atomic geodesic fraction must be in [0, 1]")
    target = atomic_route_target(
        batch, sphere, route_choices, route_active_rows, assignments,
        epsilon=epsilon,
    )
    next_sphere, _velocity = sphere_bridge(
        batch, sphere.square(), target.square(), float(fraction),
    )
    return next_sphere


__all__ = [
    "atomic_route_lift",
    "atomic_route_geodesic_step",
    "atomic_route_target",
    "largest_remainder_route_quota",
    "semantic_route_weights",
]
