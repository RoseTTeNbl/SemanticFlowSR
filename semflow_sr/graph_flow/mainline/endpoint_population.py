"""Complete-DAG endpoint populations and risk-seeking support filtering."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import torch

from ..data import GraphCandidate


def load_endpoint_cache(cache_dir: str | Path) -> dict[str, dict]:
    """Load the graph-independent solver endpoint schema by exact task ID."""
    records = {}
    for path in sorted(Path(cache_dir).glob("*.json")):
        if path.name.startswith("index"):
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "task_id" not in payload or "top_solutions" not in payload:
            continue
        records[str(payload["task_id"])] = payload
    return records


def compile_endpoint_family(
    spec,
    payload: dict,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    minimum_r2: float = 0.80,
    max_modes: int = 8,
) -> tuple[GraphCandidate, ...]:
    """Compile and re-score solver expressions in the active graph grammar."""
    from ..compiler import compile_expression_family
    from ..data import evaluate_candidate
    from ..executor import decode_choices
    from ...sr.parser import parse_formula

    variables = [f"x{index}" for index in range(int(x.shape[1]))]
    candidates = []
    seen = set()
    solutions = list(payload.get("top_solutions", ()))
    seen_expressions = set()
    for solution in solutions:
        if float(solution.get("r2", -1.0)) < float(minimum_r2):
            continue
        expression = str(solution.get("expression", "")).strip()
        if not expression or expression in seen_expressions:
            continue
        seen_expressions.add(expression)
        try:
            parsed = parse_formula(expression, variables)
            family = compile_expression_family(
                spec, parsed, max_variants=max(int(max_modes) - len(candidates), 1),
            )
        except Exception:
            continue
        for compiled in family:
            if compiled.choices in seen:
                continue
            candidate = evaluate_candidate(
                decode_choices(spec, compiled.choices), spec, x, y,
                coefficient_steps=48,
                coefficient_initializers=compiled.coefficient_initializers,
            )
            if candidate.valid and float(candidate.fitted_r2) >= float(minimum_r2):
                seen.add(candidate.choices)
                candidates.append(candidate)
            if len(candidates) >= int(max_modes):
                break
    candidates.sort(key=lambda item: float(item.fitted_r2), reverse=True)
    return tuple(candidates[: max(int(max_modes), 1)])


@dataclass(frozen=True)
class SupportSelection:
    supported: bool
    selected_indices: tuple[int, ...]
    best_r2: float
    reason: str


@dataclass(frozen=True)
class GibbsEndpointLaw:
    probability: torch.Tensor
    beta: float
    ess_ratio: float
    base_ess_ratio: float
    base_tempering_power: float


def effective_sample_size_ratio(probability: torch.Tensor) -> float:
    probability = torch.as_tensor(probability, dtype=torch.float64).flatten()
    if probability.numel() == 0 or float(probability.sum()) <= 0.0:
        return 0.0
    probability = probability / probability.sum()
    return float(1.0 / (probability.numel() * probability.square().sum()))


def ess_controlled_gibbs_law(
    reward: torch.Tensor,
    *,
    base_probability: torch.Tensor | None = None,
    target_ess_ratio: float = 0.60,
    minimum_base_ess_ratio: float | None = None,
    beta_max: float = 64.0,
    bisection_steps: int = 48,
) -> GibbsEndpointLaw:
    """Middle-temperature complete-DAG law with an explicit ESS budget."""
    reward = torch.as_tensor(reward, dtype=torch.float64).flatten().clamp(-1.0, 1.0)
    if reward.numel() == 0:
        raise ValueError("Gibbs endpoint law requires at least one complete DAG")
    if base_probability is None:
        base = torch.ones_like(reward) / reward.numel()
    else:
        base = torch.as_tensor(base_probability, dtype=torch.float64).flatten()
        if base.shape != reward.shape or bool((base < 0).any()) or float(base.sum()) <= 0.0:
            raise ValueError("base probability must be non-negative and aligned with reward")
        base = base / base.sum()
    target = float(target_ess_ratio)
    if not 0.0 < target <= 1.0:
        raise ValueError("target ESS ratio must lie in (0, 1]")

    def law(beta: float) -> torch.Tensor:
        logits = base.clamp_min(1.0e-300).log() + float(beta) * reward
        return torch.softmax(logits - logits.max(), dim=0)

    base_power = 1.0
    base_ess = effective_sample_size_ratio(base)
    if minimum_base_ess_ratio is not None:
        floor = float(minimum_base_ess_ratio)
        if not target <= floor <= 1.0:
            raise ValueError("minimum base ESS ratio must lie in [target ESS, 1]")
        if base_ess < floor:
            low, high = 0.0, 1.0
            for _ in range(int(bisection_steps)):
                middle = 0.5 * (low + high)
                tempered = base.clamp_min(1.0e-300).pow(middle)
                tempered = tempered / tempered.sum()
                if effective_sample_size_ratio(tempered) > floor:
                    low = middle
                else:
                    high = middle
            base_power = high
            base = base.clamp_min(1.0e-300).pow(base_power)
            base = base / base.sum()
            base_ess = effective_sample_size_ratio(base)
    if reward.var(unbiased=False) <= 1.0e-14 or base_ess <= target:
        return GibbsEndpointLaw(base.float(), 0.0, base_ess, base_ess, base_power)
    high = float(beta_max)
    high_probability = law(high)
    if effective_sample_size_ratio(high_probability) > target:
        return GibbsEndpointLaw(
            high_probability.float(), high,
            effective_sample_size_ratio(high_probability),
            base_ess, base_power,
        )
    low = 0.0
    for _ in range(int(bisection_steps)):
        middle = 0.5 * (low + high)
        if effective_sample_size_ratio(law(middle)) > target:
            low = middle
        else:
            high = middle
    probability = law(high)
    return GibbsEndpointLaw(
        probability.float(), high, effective_sample_size_ratio(probability),
        base_ess, base_power,
    )


def inverse_cdf_source_targets(
    probability: torch.Tensor,
    source: torch.Tensor,
    spec,
) -> torch.Tensor:
    """Reparameterize a categorical endpoint law from source randomness only.

    Source states are ordered by one fixed prior coordinate and mapped through
    the target CDF. No endpoint distance, reward-dependent matching, or route
    identity enters the coupling.
    """
    probability = torch.as_tensor(probability, dtype=torch.float64).flatten()
    source = torch.as_tensor(source, dtype=torch.float32)
    if source.ndim != 2 or probability.numel() == 0 or float(probability.sum()) <= 0.0:
        raise ValueError("inverse-CDF targets require [K,E] sources and positive mass")
    probability = probability / probability.sum()
    begin, end = int(spec.row_ptr[0]), int(spec.row_ptr[1])
    coordinate = torch.linspace(0.0, 1.0, end - begin, dtype=source.dtype)
    fingerprint = (source[:, begin:end] * coordinate).sum(dim=1)
    order = torch.argsort(fingerprint, stable=True)
    quantile = (torch.arange(len(source), dtype=torch.float64) + 0.5) / len(source)
    selected = torch.searchsorted(
        torch.cumsum(probability, dim=0), quantile,
    ).clamp_max(probability.numel() - 1)
    assignment = torch.empty(len(source), dtype=torch.long)
    assignment[order] = selected.long()
    return assignment


def source_preserving_endpoint(
    spec,
    source: torch.Tensor,
    template: torch.Tensor,
    active_rows: Sequence[int],
) -> torch.Tensor:
    endpoint = torch.as_tensor(source).float().clone()
    template = torch.as_tensor(template, dtype=endpoint.dtype, device=endpoint.device)
    for row in active_rows:
        begin, end = int(spec.row_ptr[int(row)]), int(spec.row_ptr[int(row) + 1])
        endpoint[begin:end] = template[begin:end]
    return endpoint


def select_risk_seeking_support(
    candidates: Sequence[GraphCandidate],
    *,
    minimum_r2: float = 0.95,
    top_fraction: float = 0.25,
    max_modes: int = 4,
) -> SupportSelection:
    """Keep only complete, diverse high-reward DAGs; bad-only tasks do not update."""
    if not candidates:
        return SupportSelection(False, (), -1.0, "empty_population")
    best = max(float(candidate.fitted_r2) for candidate in candidates)
    eligible = [
        index for index, candidate in enumerate(candidates)
        if candidate.valid and float(candidate.fitted_r2) > float(minimum_r2)
    ]
    if not eligible:
        return SupportSelection(False, (), best, "support_failure")
    count = max(1, int(math.ceil(float(top_fraction) * len(eligible))))
    ranked = sorted(eligible, key=lambda index: float(candidates[index].fitted_r2), reverse=True)
    selected = []
    seen = set()
    for index in ranked:
        key = candidates[index].expression
        if key in seen:
            continue
        seen.add(key); selected.append(index)
        if len(selected) >= min(int(max_modes), count):
            break
    return SupportSelection(True, tuple(selected), best, "supported")


def risk_seeking_weights(count: int, selected_indices: Sequence[int]) -> torch.Tensor:
    weight = torch.zeros(int(count), dtype=torch.float32)
    if not selected_indices:
        return weight
    weight[list(selected_indices)] = 1.0 / len(selected_indices)
    return weight


def systematic_source_targets(weight: torch.Tensor, source: torch.Tensor, spec) -> torch.Tensor:
    """Deterministic source-local quota realization without matching or capacity OT."""
    probability = torch.as_tensor(weight, dtype=torch.float32).flatten()
    source = torch.as_tensor(source, dtype=torch.float32)
    if source.ndim != 2 or probability.numel() == 0 or float(probability.sum()) <= 0.0:
        raise ValueError("systematic target selection requires sources and positive weights")
    probability = probability / probability.sum()
    begin, end = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
    coordinate = torch.linspace(0.0, 1.0, end - begin, dtype=source.dtype)
    order = torch.argsort((source[:, begin:end] * coordinate).sum(dim=1), stable=True)
    positions = (torch.arange(len(source), dtype=probability.dtype) + 0.5) / len(source)
    assigned_sorted = torch.searchsorted(torch.cumsum(probability, 0), positions).clamp_max(len(probability) - 1)
    assigned = torch.empty_like(assigned_sorted); assigned[order] = assigned_sorted
    return assigned


def source_key_tilt_indices(
    weight: torch.Tensor, source: torch.Tensor, spec,
) -> torch.Tensor:
    """Deterministically reparameterize a weighted endpoint population.

    Endpoint ``i`` is generated by source ``i``. Both sides are ordered by the
    same source fingerprint before systematic resampling, so uniform weights
    recover the identity coupling exactly. Endpoints whose tilted mass exceeds
    the uniform mass keep their originating source; only the remaining sources
    are reallocated. This prevents reward tilt from deleting the elite mode it
    is intended to reinforce. Complete categorical rows are never averaged.
    """
    probability = torch.as_tensor(weight, dtype=torch.float32).flatten()
    source = torch.as_tensor(source, dtype=torch.float32)
    if source.ndim != 2 or len(source) != probability.numel():
        raise ValueError("source-key tilt requires one weight per source endpoint")
    if float(probability.sum()) <= 0.0:
        raise ValueError("source-key tilt weights must have positive mass")
    probability = probability / probability.sum()
    begin, end = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
    coordinate = torch.linspace(0.0, 1.0, end - begin, dtype=source.dtype)
    fingerprint = (source[:, begin:end] * coordinate).sum(dim=1)
    order = torch.argsort(fingerprint, stable=True)
    ordered_weight = probability[order]
    positions = (torch.arange(len(source), dtype=probability.dtype) + 0.5) / len(source)
    selected_rank = torch.searchsorted(
        torch.cumsum(ordered_weight, dim=0), positions,
    ).clamp_max(len(source) - 1)
    assigned = torch.empty_like(selected_rank)
    assigned[order] = order[selected_rank]
    elite = probability > (1.0 / len(source) + 1.0e-8)
    identity = torch.arange(len(source), dtype=assigned.dtype)
    assigned[elite] = identity[elite]
    return assigned
