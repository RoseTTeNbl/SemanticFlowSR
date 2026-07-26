"""Fixed importance banks for simplex semantic expectations.

The bank contains only complete decoded DAG events.  Expression semantics are
evaluated once with the fixed expression metric; changing simplex states only
changes the exact active-route likelihood.  This is the non-amortized fallback
for states where learning ``q -> E[f(C)]`` is unreliable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..executor import decode_choices, execute_hard_choice_batch
from ..spec import GraphSpec
from .semantic_coordinate import TaskSemanticCoordinate
from .semantic_refinement import FiniteSemanticSupport, finite_support_semantic_state


@dataclass(frozen=True)
class ImportanceRouteBank:
    choices: torch.Tensor
    active_rows: torch.Tensor
    base_weights: torch.Tensor


@torch.no_grad()
def build_importance_route_bank(
    spec: GraphSpec,
    proposals: torch.Tensor,
    *,
    samples_per_proposal: int,
    generator: torch.Generator,
    required_choices: torch.Tensor | None = None,
) -> ImportanceRouteBank:
    """Sample complete fibers with proposal-density correction."""
    proposal = torch.as_tensor(proposals).detach().cpu()
    if proposal.ndim != 2 or int(proposal.shape[1]) != spec.num_edges:
        raise ValueError("semantic support proposals must have shape [K, edges]")
    sampled = torch.cat([
        _sample_complete_choices(
            spec, value, int(samples_per_proposal), generator,
        )
        for value in proposal
    ], dim=0)
    if required_choices is None:
        choices = sampled
    else:
        required = torch.as_tensor(required_choices, dtype=torch.long).detach().cpu()
        if required.ndim == 1:
            required = required.unsqueeze(0)
        if required.ndim != 2 or int(required.shape[1]) != spec.num_rows:
            raise ValueError("required support choices must have shape [K, rows]")
        choices = torch.cat([sampled, required], dim=0)
    active = _active_masks(spec, choices)
    choices, active, multiplicity = _unique_fibers(spec, choices, active)
    fiber_log = _fiber_log_likelihood(spec, proposal, choices, active)
    proposal_log = torch.logsumexp(
        fiber_log - torch.log(torch.tensor(float(len(proposal)))), dim=1,
    )
    inverse_log = multiplicity.log() - proposal_log
    base_weights = (inverse_log - inverse_log.max()).exp()
    return ImportanceRouteBank(
        choices=choices,
        active_rows=active,
        base_weights=base_weights,
    )


def _sample_complete_choices(
    spec: GraphSpec,
    probability: torch.Tensor,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    value = torch.as_tensor(probability).detach().cpu()
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            value[begin:end].expand(int(count), -1),
            1,
            replacement=True,
            generator=generator,
        ).squeeze(1)
    return choices


def _active_masks(spec: GraphSpec, choices: torch.Tensor) -> torch.Tensor:
    active = torch.zeros(len(choices), spec.num_rows, dtype=torch.bool)
    for index, raw in enumerate(choices.tolist()):
        decoded = decode_choices(spec, raw)
        active[index, list(decoded.active_rows)] = True
    return active


def _unique_fibers(
    spec: GraphSpec,
    choices: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge raw full-row samples that decode to the same active event."""
    retained = {}
    multiplicity = {}
    for index, raw in enumerate(choices.tolist()):
        key = tuple(
            (int(row), int(raw[row]))
            for row in active[index].nonzero().flatten().tolist()
        )
        retained.setdefault(key, index)
        multiplicity[key] = multiplicity.get(key, 0) + 1
    index = torch.tensor(list(retained.values()), dtype=torch.long)
    count = torch.tensor(
        [multiplicity[key] for key in retained], dtype=torch.float32,
    )
    return choices[index], active[index], count


def _fiber_log_likelihood(
    spec: GraphSpec,
    probabilities: torch.Tensor,
    choices: torch.Tensor,
    active: torch.Tensor,
    *,
    minimum: float = 1.0e-30,
) -> torch.Tensor:
    """Return active decoder-event log likelihood under each proposal.

    Inactive graph rows are analytically marginalized.  The returned tensor is
    ``[sample, proposal]`` and therefore supports exact mixture likelihoods.
    """
    proposals = torch.as_tensor(probabilities).detach().cpu()
    if proposals.ndim == 1:
        proposals = proposals.unsqueeze(0)
    result = torch.zeros(len(choices), len(proposals), dtype=proposals.dtype)
    for row in range(spec.num_rows):
        used = active[:, row]
        if not bool(used.any()):
            continue
        begin = int(spec.row_ptr[row])
        selected = begin + choices[used, row]
        result[used] += proposals[:, selected].transpose(0, 1).clamp_min(
            float(minimum),
        ).log()
    return result


@torch.no_grad()
def build_importance_semantic_support(
    spec: GraphSpec,
    proposals: torch.Tensor,
    coordinate: TaskSemanticCoordinate,
    *,
    samples_per_proposal: int,
    generator: torch.Generator,
    device: torch.device | str,
    required_choices: torch.Tensor | None = None,
) -> FiniteSemanticSupport:
    """Sample a reusable complete-DAG bank from an equal proposal mixture."""
    bank = build_importance_route_bank(
        spec, proposals, samples_per_proposal=samples_per_proposal,
        generator=generator, required_choices=required_choices,
    )
    # Resolve the requested device the same way a freshly created tensor does
    # (``"cuda"`` becomes ``cuda:0``) so the guard compares the effective
    # placement, not the un-indexed alias the caller passed in.
    resolved_device = torch.empty(0, device=device).device
    if coordinate.x.device != resolved_device:
        raise ValueError("support device must match its task semantic coordinate")
    curves = execute_hard_choice_batch(spec, bank.choices.to(device), coordinate.x)
    embeddings = coordinate.embed(curves)
    return FiniteSemanticSupport(
        choices=bank.choices.to(device),
        active_rows=bank.active_rows.to(device),
        embeddings=embeddings,
        base_weights=bank.base_weights.to(device=device, dtype=embeddings.dtype),
        length_normalize=False,
    )


def importance_support_state(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return semantic state, normalized weights, and normalized ESS ratio."""
    state, weight = finite_support_semantic_state(spec, probability, support)
    ess_ratio = 1.0 / (
        float(len(weight)) * weight.square().sum().clamp_min(1.0e-12)
    )
    return state, weight, ess_ratio


__all__ = [
    "ImportanceRouteBank",
    "build_importance_route_bank",
    "build_importance_semantic_support",
    "importance_support_state",
]
