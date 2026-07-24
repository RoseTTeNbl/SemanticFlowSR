"""Batched GT-free reward search inside reference-supported graph choices."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..executor import decode_choices, execute_hard_choice_batch
from ..spec import GraphSpec
from ...sr.ops import get_op


@dataclass(frozen=True)
class RewardSupportBank:
    choices: torch.Tensor
    active_rows: torch.Tensor
    curves: torch.Tensor
    rewards: torch.Tensor
    initial_best_r2: float
    evaluated_count: int
    unique_fibers: int


def expression_structure_metrics(expression) -> dict[str, float]:
    """Measure the pathologies seen in decoded multi-layer expressions."""
    protected = {
        "protected_div", "protected_log", "protected_sqrt",
        "protected_asin", "protected_acos",
    }

    def visit(node, parent_protected: bool = False):
        if node.kind != "op":
            return 0.0, 0, 0, 0
        op = get_op(int(node.op_id))
        weighted = float(op.cost)
        protected_count = int(op.name in protected)
        protected_chain = int(parent_protected and op.name in protected)
        cancellation = int(
            op.name in {"sub", "protected_div"}
            and len(node.children) == 2
            and node.children[0] == node.children[1]
        )
        for child in node.children:
            child_values = visit(child, op.name in protected)
            weighted += child_values[0]
            protected_count += child_values[1]
            protected_chain += child_values[2]
            cancellation += child_values[3]
        return weighted, protected_count, protected_chain, cancellation

    weighted, protected_count, protected_chain, cancellation = visit(expression)
    return {
        "depth": float(expression.depth),
        "complexity": float(expression.complexity),
        "weighted_complexity": float(weighted),
        "protected_operator_count": float(protected_count),
        "protected_chain_count": float(protected_chain),
        "cancellation_count": float(cancellation),
    }


def _structure_penalty(
    spec: GraphSpec,
    choices: torch.Tensor,
    *,
    complexity_weight: float,
    protected_chain_weight: float,
    cancellation_weight: float,
) -> torch.Tensor:
    values = []
    for raw in torch.as_tensor(choices).cpu().tolist():
        metric = expression_structure_metrics(decode_choices(spec, raw).expression)
        values.append(
            float(complexity_weight) * metric["weighted_complexity"]
            + float(protected_chain_weight) * metric["protected_chain_count"]
            + float(cancellation_weight) * metric["cancellation_count"]
        )
    return torch.tensor(values, dtype=torch.float32)


def commit_probability_to_choices(
    spec: GraphSpec,
    probability: torch.Tensor,
    choices: torch.Tensor | list[int] | tuple[int, ...],
    *,
    strength: float = 1.0,
    epsilon: float = 0.01,
) -> torch.Tensor:
    """Sharpen every active row coherently toward one complete decoder fiber.

    The update follows the Fisher-sphere geodesic independently per active
    categorical row, but the selected choices always come from one complete
    expression.  It is therefore a terminal commitment, not block-marginal
    reward assignment.
    """
    value = torch.as_tensor(probability).float().clone()
    raw = torch.as_tensor(choices, dtype=torch.long).flatten()
    if int(value.numel()) != spec.num_edges or int(raw.numel()) != spec.num_rows:
        raise ValueError("terminal commitment shape does not match graph spec")
    amount = min(max(float(strength), 0.0), 1.0)
    endpoint_epsilon = min(max(float(epsilon), 0.0), 1.0)
    decoded = decode_choices(spec, raw.tolist())
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        source = value[begin:end] / value[begin:end].sum().clamp_min(1.0e-12)
        target = endpoint_epsilon * source
        target[int(raw[row])] += 1.0 - endpoint_epsilon
        left = source.clamp_min(1.0e-30).sqrt()
        right = target.clamp_min(1.0e-30).sqrt()
        omega = torch.acos((left * right).sum().clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7))
        if float(omega.abs()) < 1.0e-6:
            sphere = right
        else:
            denom = torch.sin(omega).clamp_min(1.0e-7)
            sphere = (
                torch.sin((1.0 - amount) * omega) / denom * left
                + torch.sin(amount * omega) / denom * right
            )
        local = sphere.square()
        value[begin:end] = local / local.sum().clamp_min(1.0e-12)
    return value


def _decoder_fiber_key(
    spec: GraphSpec,
    choices: list[int] | tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    """Canonical decoder event, with every inactive row marginalized."""
    decoded = decode_choices(spec, choices)
    return tuple(
        (int(row), int(choices[row]))
        for row in sorted(decoded.active_rows)
    )


def batch_affine_fitted_r2(spec, choices, x, y, device):
    if spec.num_coefficients:
        raise ValueError("batched support search requires a coefficient-free graph")
    curve = execute_hard_choice_batch(
        spec, torch.as_tensor(choices, dtype=torch.long, device=device),
        x[:, :spec.num_vars].to(device),
    ).double()
    target = y.flatten().double().to(device)
    cut = min(max(int(round(len(target) * 0.8)), 2), len(target) - 1)
    support = curve[:, :cut]
    centered = support - support.mean(dim=1, keepdim=True)
    centered_y = target[:cut] - target[:cut].mean()
    scale = (centered * centered_y).sum(dim=1) / centered.square().sum(dim=1).clamp_min(1.0e-12)
    bias = target[:cut].mean() - scale * support.mean(dim=1)
    prediction = scale[:, None] * curve[:, cut:] + bias[:, None]
    query = target[cut:]
    denominator = (query - query.mean()).square().sum().clamp_min(1.0e-12)
    reward = 1.0 - (prediction - query).square().sum(dim=1) / denominator
    finite = torch.isfinite(curve).all(dim=1) & (curve.abs().amax(dim=1) < 1.0e6)
    dependent = torch.tensor([
        decode_choices(spec, raw).variable_dependent
        for raw in torch.as_tensor(choices).cpu().tolist()
    ], dtype=torch.bool, device=device)
    reward = torch.where(finite & dependent, reward.clamp(-1.0, 1.0), -torch.ones_like(reward))
    return curve.float(), reward.float()


def _proposal(spec, probability, threshold, power):
    out = torch.zeros_like(probability)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end]
        mask = local >= float(threshold)
        mask[int(local.argmax())] = True
        value = torch.where(mask, local.clamp_min(1.0e-12).pow(float(power)), 0.0)
        out[begin:end] = value / value.sum().clamp_min(1.0e-12)
    return out


def _sample(spec, proposal, count, generator):
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            proposal[begin:end].expand(int(count), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return torch.unique(choices, dim=0)


def _coordinate_complete_routes(
    spec: GraphSpec,
    seed: torch.Tensor,
    proposal: torch.Tensor,
    alternatives_per_row: int,
) -> torch.Tensor:
    """Enumerate deterministic one-row neighbours of one complete route.

    This is a small complete-DAG coordinate search, not an edge marginal
    update.  Every proposal retains the full decoder choice vector and changes
    exactly one currently active row to one of the strongest alternatives in
    the reference/CEM proposal.
    """
    count = int(alternatives_per_row)
    if count <= 0:
        return torch.empty((0, spec.num_rows), dtype=torch.long)
    raw_seed = torch.as_tensor(seed, dtype=torch.long).flatten().cpu()
    value = torch.as_tensor(proposal, dtype=torch.float32).flatten().cpu()
    decoded = decode_choices(spec, raw_seed.tolist())
    generated = []
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end].clone()
        current = int(raw_seed[row])
        local[current] = -1.0
        keep = min(count, max(end - begin - 1, 0))
        if keep <= 0:
            continue
        for choice in local.argsort(descending=True)[:keep].tolist():
            if float(local[int(choice)]) < 0.0:
                continue
            neighbour = raw_seed.clone()
            neighbour[int(row)] = int(choice)
            generated.append(neighbour)
    if not generated:
        return torch.empty((0, spec.num_rows), dtype=torch.long)
    return torch.unique(torch.stack(generated), dim=0)


def _update(spec, proposal, elite, smoothing, floor):
    active = [[] for _ in range(spec.num_rows)]
    for raw in elite.tolist():
        decoded = decode_choices(spec, raw)
        for row in decoded.active_rows:
            active[int(row)].append(int(raw[row]))
    updated = proposal.clone()
    for row, choices in enumerate(active):
        if not choices:
            continue
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        allowed = proposal[begin:end] > 0
        frequency = torch.bincount(torch.tensor(choices), minlength=end - begin).to(proposal)
        frequency = torch.where(allowed, frequency + float(floor), 0.0)
        frequency /= frequency.sum().clamp_min(1.0e-12)
        local = (1.0 - float(smoothing)) * proposal[begin:end] + float(smoothing) * frequency
        updated[begin:end] = local / local.sum().clamp_min(1.0e-12)
    return updated


def search_reference_support(
    spec: GraphSpec,
    endpoints: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    device,
    *,
    seed: int,
    threshold: float = 0.01,
    proposal_power: float = 0.5,
    rounds: int = 3,
    samples: int = 64,
    elites: int = 8,
    smoothing: float = 0.6,
    floor: float = 0.05,
    bank_size: int = 32,
    complexity_weight: float = 0.0,
    protected_chain_weight: float = 0.0,
    cancellation_weight: float = 0.0,
    semantic_x: torch.Tensor | None = None,
    route_coordinate_alternatives: int = 0,
    route_coordinate_sweeps: int = 1,
) -> RewardSupportBank:
    archive: dict[
        tuple[tuple[int, int], ...], tuple[tuple[int, ...], float]
    ] = {}
    initial = []
    evaluated = 0
    for particle, probability in enumerate(endpoints):
        generator = torch.Generator().manual_seed(int(seed) + 7919 * particle)
        proposal = _proposal(spec, probability, threshold, proposal_power)
        hard = torch.tensor([[
            int(probability[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].argmax())
            for row in range(spec.num_rows)
        ]], dtype=torch.long)
        _curve, hard_reward = batch_affine_fitted_r2(spec, hard, x, y, device)
        initial.append(float(hard_reward[0]))
        hard_key = _decoder_fiber_key(spec, hard[0].tolist())
        archive[hard_key] = (tuple(hard[0].tolist()), float(hard_reward[0]))
        particle_best = hard[0].clone()
        particle_best_reward = float(hard_reward[0])
        for _round in range(int(rounds)):
            choices = _sample(spec, proposal, samples, generator)
            _curve, reward = batch_affine_fitted_r2(spec, choices, x, y, device)
            penalty = _structure_penalty(
                spec, choices,
                complexity_weight=float(complexity_weight),
                protected_chain_weight=float(protected_chain_weight),
                cancellation_weight=float(cancellation_weight),
            ).to(reward.device)
            search_score = reward - penalty
            evaluated += len(choices)
            for raw, score in zip(choices.tolist(), reward.tolist()):
                key = _decoder_fiber_key(spec, raw)
                previous = archive.get(key)
                if previous is None or float(score) > previous[1]:
                    archive[key] = (tuple(raw), float(score))
                if float(score) > particle_best_reward:
                    particle_best = torch.tensor(raw, dtype=torch.long)
                    particle_best_reward = float(score)
            order = search_score.argsort(descending=True).cpu()
            elite = choices[order[: max(1, min(int(elites), len(order)))]]

            proposal = _update(spec, proposal, elite, smoothing, floor)
        for _sweep in range(max(int(route_coordinate_sweeps), 0)):
            coordinate = _coordinate_complete_routes(
                spec, particle_best, proposal, int(route_coordinate_alternatives),
            )
            if not len(coordinate):
                break
            _coordinate_curve, coordinate_reward = batch_affine_fitted_r2(
                spec, coordinate, x, y, device,
            )
            evaluated += len(coordinate)
            for raw, score in zip(coordinate.tolist(), coordinate_reward.tolist()):
                key = _decoder_fiber_key(spec, raw)
                previous = archive.get(key)
                if previous is None or float(score) > previous[1]:
                    archive[key] = (tuple(raw), float(score))
            best_coordinate = int(coordinate_reward.argmax())
            best_coordinate_reward = float(coordinate_reward[best_coordinate])
            if best_coordinate_reward <= particle_best_reward + 1.0e-7:
                break
            particle_best = coordinate[best_coordinate].clone()
            particle_best_reward = best_coordinate_reward
    # Re-score the complete archive in one final pass before truncating it.
    # Rewards computed in different batch shapes can differ slightly for
    # protected operators and affine fitting on GPU.  Ranking the stale
    # per-round values made adding a proposal capable of evicting an actually
    # better route, even though the archive was otherwise monotone.
    all_choices = torch.tensor(
        [item[0] for item in archive.values()], dtype=torch.long,
    )
    _all_curves, all_rewards = batch_affine_fitted_r2(
        spec, all_choices, x, y, device,
    )
    evaluated += len(all_choices)
    order = all_rewards.argsort(descending=True).cpu()
    keep = order[: max(1, min(int(bank_size), len(order)))]
    choices = all_choices[keep]
    reward_curves, rewards = batch_affine_fitted_r2(spec, choices, x, y, device)
    if semantic_x is None:
        curves = reward_curves
    else:
        curves = execute_hard_choice_batch(
            spec,
            choices.to(device),
            torch.as_tensor(semantic_x, dtype=torch.float32, device=device)[
                :, :spec.num_vars
            ],
        ).float()
    active = torch.zeros(len(choices), spec.num_rows, dtype=torch.bool)
    for index, raw in enumerate(choices.tolist()):
        active[index, list(decode_choices(spec, raw).active_rows)] = True
    return RewardSupportBank(
        choices=choices,
        active_rows=active,
        curves=curves.cpu(),
        rewards=rewards.cpu(),
        initial_best_r2=max(initial),
        evaluated_count=evaluated,
        unique_fibers=len(archive),
    )


__all__ = [
    "RewardSupportBank",
    "batch_affine_fitted_r2",
    "commit_probability_to_choices",
    "expression_structure_metrics",
    "search_reference_support",
]
