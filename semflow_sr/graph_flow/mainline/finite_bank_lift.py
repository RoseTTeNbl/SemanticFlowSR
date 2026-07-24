"""Exact finite-bank semantic geometry on the product Fisher sphere.

This module deliberately works with a fixed bank of *complete* choice atoms.
Atoms that decode to the same expression/family are grouped before semantic
weights and scores are formed.  Summing all completions in a decoder fiber
therefore marginalizes inactive rows instead of assigning them arbitrary
likelihood through a compiler default choice.

The implementation is an exact small-bank teacher/diagnostic.  It is not an
amortized public velocity field and does not sample or execute a fuzzy graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..spec import GraphSpec


@dataclass(frozen=True)
class FiniteBankGeometry:
    """Semantic mean and its exact score Jacobian for one graph bank."""

    family_weights: torch.Tensor  # [family]
    family_likelihood: torch.Tensor  # [family], unnormalized decoder-fiber mass
    semantic_mean: torch.Tensor  # [feature]
    jacobian_transpose: torch.Tensor  # [edge, feature], sphere coordinates
    family_score: torch.Tensor  # [family, edge], grad log family likelihood
    normalized_family_score: torch.Tensor  # [family, edge], grad log normalized weight


@dataclass(frozen=True)
class AdaptiveEdgeSupport:
    """Piecewise-constant local support for one product-simplex particle."""

    edge_mask: torch.Tensor  # [edge], bool
    entered: torch.Tensor  # [edge], bool
    retained: torch.Tensor  # [edge], bool
    velocity_promoted: torch.Tensor  # [edge], bool


def update_adaptive_edge_support(
    spec: GraphSpec,
    probability: torch.Tensor,
    *,
    previous: torch.Tensor | None = None,
    enter_probability: float = 0.02,
    exit_probability: float = 0.005,
    velocity: torch.Tensor | None = None,
    velocity_threshold: float = float("inf"),
    velocity_min_probability: float = 0.002,
    max_edges_per_row: int | None = None,
) -> AdaptiveEdgeSupport:
    """Refresh a local edge support with hysteresis and optional velocity promotion.

    The support is held fixed between macro refreshes.  Every categorical row
    keeps its current argmax, while a previously selected edge is only removed
    below ``exit_probability``.  Velocity alone may not revive a near-zero edge:
    promoted edges must also exceed ``velocity_min_probability``.
    """
    value = torch.as_tensor(probability).flatten()
    if int(value.numel()) != spec.num_edges:
        raise ValueError("probability must contain one value per graph edge")
    if not 0 <= float(exit_probability) <= float(enter_probability) <= 1:
        raise ValueError("support thresholds must satisfy 0 <= exit <= enter <= 1")
    old = (
        torch.zeros_like(value, dtype=torch.bool)
        if previous is None
        else torch.as_tensor(previous, dtype=torch.bool, device=value.device).flatten()
    )
    if tuple(old.shape) != tuple(value.shape):
        raise ValueError("previous support must contain one flag per graph edge")
    entered = value >= float(enter_probability)
    retained = old & (value >= float(exit_probability))
    promoted = torch.zeros_like(entered)
    if velocity is not None:
        tangent = torch.as_tensor(velocity, dtype=value.dtype, device=value.device).flatten()
        if tuple(tangent.shape) != tuple(value.shape):
            raise ValueError("velocity must contain one value per graph edge")
        promoted = (
            (value >= float(velocity_min_probability))
            & (tangent.abs() >= float(velocity_threshold))
        )
    mask = entered | retained | promoted
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local_value = value[begin:end]
        mask[begin + int(local_value.argmax().item())] = True
        if max_edges_per_row is not None:
            keep = max(1, min(int(max_edges_per_row), end - begin))
            selected = mask[begin:end].nonzero().flatten()
            if int(selected.numel()) > keep:
                priority = local_value[selected]
                chosen = selected[priority.topk(keep).indices]
                mask[begin:end] = False
                mask[begin + chosen] = True
    return AdaptiveEdgeSupport(
        edge_mask=mask,
        entered=entered,
        retained=retained,
        velocity_promoted=promoted,
    )


def route_support_compatibility(
    spec: GraphSpec,
    route_choices: torch.Tensor,
    route_active_rows: torch.Tensor,
    edge_support: torch.Tensor,
) -> torch.Tensor:
    """Return whether every active decision of each complete route is supported."""
    choices = torch.as_tensor(route_choices, dtype=torch.long)
    active = torch.as_tensor(route_active_rows, dtype=torch.bool, device=choices.device)
    support = torch.as_tensor(edge_support, dtype=torch.bool, device=choices.device).flatten()
    if choices.ndim != 2 or tuple(active.shape) != tuple(choices.shape):
        raise ValueError("route choices and active mask must have shape [route, row]")
    if int(choices.shape[1]) != spec.num_rows or int(support.numel()) != spec.num_edges:
        raise ValueError("route/support shape does not match graph specification")
    compatible = torch.ones(int(choices.shape[0]), dtype=torch.bool, device=choices.device)
    for row in range(spec.num_rows):
        begin = int(spec.row_ptr[row])
        selected = support[begin + choices[:, row]]
        compatible &= ~active[:, row] | selected
    return compatible


def restrict_tangent_to_edge_support(
    spec: GraphSpec,
    sphere: torch.Tensor,
    velocity: torch.Tensor,
    edge_support: torch.Tensor,
) -> torch.Tensor:
    """Project a velocity onto the Fisher tangent restricted to selected edges.

    Unsupported coordinates remain exactly zero.  A row with only one selected
    edge has no local degree of freedom and therefore receives zero correction.
    """
    state = torch.as_tensor(sphere)
    raw = torch.as_tensor(velocity, dtype=state.dtype, device=state.device)
    support = torch.as_tensor(edge_support, dtype=torch.bool, device=state.device)
    if any(int(item.numel()) != spec.num_edges for item in (state, raw, support)):
        raise ValueError("sphere, velocity, and support must contain one value per edge")
    result = torch.zeros_like(raw)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local_mask = support[begin:end]
        if int(local_mask.sum().item()) < 2:
            continue
        local_sphere = state[begin:end][local_mask]
        local_raw = raw[begin:end][local_mask]
        radial = (local_sphere * local_raw).sum()
        denom = local_sphere.square().sum().clamp_min(1.0e-12)
        local_result = result[begin:end]
        local_result[local_mask] = local_raw - local_sphere * radial / denom
        result[begin:end] = local_result
    return result


def finite_bank_geometry(
    spec: GraphSpec,
    sphere: torch.Tensor,
    complete_choices: torch.Tensor,
    family_index: torch.Tensor,
    family_features: torch.Tensor,
    *,
    base_weights: torch.Tensor | None = None,
    min_probability: float = 1.0e-30,
) -> FiniteBankGeometry:
    """Return the exact fixed-bank KME Jacobian in sqrt-probability coordinates.

    Args:
        spec: One graph specification.
        sphere: Positive row-normalized sqrt probabilities, shape ``[edge]``.
        complete_choices: Complete row assignments, shape ``[atom, row]``.
        family_index: Decoder-family id for every complete atom.  Family ids
            must be contiguous in ``[0, family_count)``.
        family_features: One deterministic semantic feature per family.
        base_weights: Optional fixed family base/proposal correction.  These
            weights define a designed bank law; they are not differentiated.

    The returned Jacobian is

    ``sum_k w_k grad(log w_k) (zeta_k - mean)^T``.

    It remains correct for a truncated bank.  The common simplification
    ``2*s*(conditional_mean - mean)`` is only valid when the bank is complete
    enough that its row marginals equal the underlying categorical rows.
    """
    value = torch.as_tensor(sphere)
    choices = torch.as_tensor(complete_choices, dtype=torch.long, device=value.device)
    groups = torch.as_tensor(family_index, dtype=torch.long, device=value.device).flatten()
    features = torch.as_tensor(
        family_features, dtype=value.dtype, device=value.device,
    )
    if value.ndim != 1 or int(value.numel()) != spec.num_edges:
        raise ValueError("sphere must contain one value per graph edge")
    if choices.ndim != 2 or tuple(choices.shape[1:]) != (spec.num_rows,):
        raise ValueError("complete choices must have shape [atom, spec.num_rows]")
    if int(groups.numel()) != int(choices.shape[0]) or int(groups.numel()) == 0:
        raise ValueError("one family id is required per non-empty complete atom")
    family_count = int(groups.max().item()) + 1
    if int(groups.min().item()) != 0 or set(groups.tolist()) != set(range(family_count)):
        raise ValueError("family ids must be contiguous and every family must be non-empty")
    if features.ndim != 2 or int(features.shape[0]) != family_count:
        raise ValueError("one semantic feature vector is required per family")

    # A complete atom is a product event over all categorical rows.  Grouping
    # every completion in a decoder fiber cancels arbitrary inactive choices.
    atom_log_probability = torch.zeros(
        int(choices.shape[0]), dtype=value.dtype, device=value.device,
    )
    atom_score = torch.zeros(
        int(choices.shape[0]), spec.num_edges,
        dtype=value.dtype, device=value.device,
    )
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end].clamp_min(float(min_probability))
        selected = begin + choices[:, row]
        atom_log_probability += 2.0 * local[choices[:, row]].log()
        atom_score[torch.arange(len(choices), device=value.device), selected] += (
            2.0 / local[choices[:, row]]
        )
        # Tangent projection of the per-row ambient log-score.  Its radial
        # inner product is exactly two for every complete atom.
        atom_score[:, begin:end] -= 2.0 * value[begin:end].unsqueeze(0)

    atom_probability = atom_log_probability.exp()
    family_likelihood = torch.zeros(
        family_count, dtype=value.dtype, device=value.device,
    )
    family_likelihood.index_add_(0, groups, atom_probability)
    if bool((family_likelihood <= 0).any()):
        raise ValueError("every family must have positive likelihood")

    # grad log(sum_{atom in family} p_atom) is the posterior average of the
    # complete-atom scores within that decoder fiber.
    family_score = torch.zeros(
        family_count, spec.num_edges, dtype=value.dtype, device=value.device,
    )
    family_score.index_add_(0, groups, atom_probability[:, None] * atom_score)
    family_score = family_score / family_likelihood[:, None]

    base = (
        torch.ones_like(family_likelihood)
        if base_weights is None
        else torch.as_tensor(base_weights, dtype=value.dtype, device=value.device).flatten()
    )
    if tuple(base.shape) != tuple(family_likelihood.shape) or bool((base < 0).any()):
        raise ValueError("base weights must be non-negative with one value per family")
    unnormalized = base * family_likelihood
    family_weights = unnormalized / unnormalized.sum().clamp_min(float(min_probability))
    semantic_mean = (family_weights[:, None] * features).sum(dim=0)

    average_score = (family_weights[:, None] * family_score).sum(dim=0)
    normalized_score = family_score - average_score.unsqueeze(0)
    centered_feature = features - semantic_mean.unsqueeze(0)
    jacobian_transpose = torch.einsum(
        "k,ke,kf->ef", family_weights, normalized_score, centered_feature,
    )
    return FiniteBankGeometry(
        family_weights=family_weights,
        family_likelihood=family_likelihood,
        semantic_mean=semantic_mean,
        jacobian_transpose=jacobian_transpose,
        family_score=family_score,
        normalized_family_score=normalized_score,
    )


def finite_bank_reward_velocity(
    geometry: FiniteBankGeometry,
    family_features: torch.Tensor,
    rewards: torch.Tensor,
) -> torch.Tensor:
    """Exact infinitesimal semantic velocity of a finite Gibbs reward tilt."""
    feature = torch.as_tensor(
        family_features,
        dtype=geometry.semantic_mean.dtype,
        device=geometry.semantic_mean.device,
    )
    reward = torch.as_tensor(
        rewards, dtype=feature.dtype, device=feature.device,
    ).flatten()
    if tuple(feature.shape) != (
        int(geometry.family_weights.numel()), int(geometry.semantic_mean.numel()),
    ):
        raise ValueError("family features do not match finite-bank geometry")
    if tuple(reward.shape) != tuple(geometry.family_weights.shape):
        raise ValueError("one reward is required per family")
    centered_reward = reward - (geometry.family_weights * reward).sum()
    centered_feature = feature - geometry.semantic_mean.unsqueeze(0)
    return (
        geometry.family_weights[:, None]
        * centered_reward[:, None]
        * centered_feature
    ).sum(dim=0)


def active_route_bank_geometry(
    spec: GraphSpec,
    sphere: torch.Tensor,
    route_choices: torch.Tensor,
    route_active_rows: torch.Tensor,
    route_family_index: torch.Tensor,
    family_features: torch.Tensor,
    *,
    route_base_weights: torch.Tensor | None = None,
    base_weights: torch.Tensor | None = None,
    min_probability: float = 1.0e-30,
) -> FiniteBankGeometry:
    """Exact decoder-route form when active-row events are known explicitly.

    This is the scalable counterpart of :func:`finite_bank_geometry`.  Each
    route specifies the complete recursive decoder decisions that determine a
    DAG; inactive rows are analytically marginalized and therefore receive
    exactly zero score.  Multiple choice-distinct routes may be assigned to one
    semantic family and are combined by a likelihood sum before normalization.
    """
    value = torch.as_tensor(sphere)
    choices = torch.as_tensor(route_choices, dtype=torch.long, device=value.device)
    active = torch.as_tensor(route_active_rows, dtype=torch.bool, device=value.device)
    groups = torch.as_tensor(
        route_family_index, dtype=torch.long, device=value.device,
    ).flatten()
    features = torch.as_tensor(
        family_features, dtype=value.dtype, device=value.device,
    )
    if value.ndim != 1 or int(value.numel()) != spec.num_edges:
        raise ValueError("sphere must contain one value per graph edge")
    expected = (int(choices.shape[0]), spec.num_rows)
    if choices.ndim != 2 or tuple(choices.shape) != expected:
        raise ValueError("route choices must have shape [route, spec.num_rows]")
    if tuple(active.shape) != expected:
        raise ValueError("route active mask must match route choices")
    if int(groups.numel()) != expected[0] or int(groups.numel()) == 0:
        raise ValueError("one semantic family id is required per route")
    family_count = int(groups.max().item()) + 1
    if int(groups.min().item()) != 0 or set(groups.tolist()) != set(range(family_count)):
        raise ValueError("family ids must be contiguous and non-empty")
    if features.ndim != 2 or int(features.shape[0]) != family_count:
        raise ValueError("one semantic feature vector is required per family")

    route_log_probability = torch.zeros(
        expected[0], dtype=value.dtype, device=value.device,
    )
    route_score = torch.zeros(
        expected[0], spec.num_edges, dtype=value.dtype, device=value.device,
    )
    row_index = torch.arange(expected[0], device=value.device)
    for row in range(spec.num_rows):
        used = active[:, row]
        if not bool(used.any()):
            continue
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end].clamp_min(float(min_probability))
        local_choice = choices[:, row]
        route_log_probability[used] += 2.0 * local[local_choice[used]].log()
        selected = begin + local_choice[used]
        route_score[row_index[used], selected] += 2.0 / local[local_choice[used]]
        route_score[used, begin:end] -= 2.0 * value[begin:end].unsqueeze(0)

    route_probability = route_log_probability.exp()
    route_base = (
        torch.ones_like(route_probability)
        if route_base_weights is None
        else torch.as_tensor(
            route_base_weights, dtype=value.dtype, device=value.device,
        ).flatten()
    )
    if tuple(route_base.shape) != tuple(route_probability.shape) or bool((route_base < 0).any()):
        raise ValueError("route base weights must be non-negative with one value per route")
    route_mass = route_base * route_probability
    family_likelihood = torch.zeros(
        family_count, dtype=value.dtype, device=value.device,
    )
    family_likelihood.index_add_(0, groups, route_mass)
    if bool((family_likelihood <= 0).any()):
        raise ValueError("every semantic family must have positive route likelihood")
    family_score = torch.zeros(
        family_count, spec.num_edges, dtype=value.dtype, device=value.device,
    )
    family_score.index_add_(0, groups, route_mass[:, None] * route_score)
    family_score = family_score / family_likelihood[:, None]

    base = (
        torch.ones_like(family_likelihood)
        if base_weights is None
        else torch.as_tensor(base_weights, dtype=value.dtype, device=value.device).flatten()
    )
    if tuple(base.shape) != tuple(family_likelihood.shape) or bool((base < 0).any()):
        raise ValueError("base weights must be non-negative with one value per family")
    weighted = base * family_likelihood
    family_weights = weighted / weighted.sum().clamp_min(float(min_probability))
    semantic_mean = (family_weights[:, None] * features).sum(dim=0)
    average_score = (family_weights[:, None] * family_score).sum(dim=0)
    normalized_score = family_score - average_score.unsqueeze(0)
    centered_feature = features - semantic_mean.unsqueeze(0)
    jacobian_transpose = torch.einsum(
        "k,ke,kf->ef", family_weights, normalized_score, centered_feature,
    )
    return FiniteBankGeometry(
        family_weights=family_weights,
        family_likelihood=family_likelihood,
        semantic_mean=semantic_mean,
        jacobian_transpose=jacobian_transpose,
        family_score=family_score,
        normalized_family_score=normalized_score,
    )


__all__ = [
    "AdaptiveEdgeSupport",
    "FiniteBankGeometry",
    "active_route_bank_geometry",
    "finite_bank_geometry",
    "finite_bank_reward_velocity",
    "restrict_tangent_to_edge_support",
    "route_support_compatibility",
    "update_adaptive_edge_support",
]
