"""Bounded reward-guided condition adaptation for graph-flow evaluation."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import torch

from ..data import GraphCandidate, endpoint_for_candidate, sample_sources
from ..geometry import sphere_bridge, sphere_rk2_step, sphere_to_probability
from ..model import GraphTaskContext, GraphVelocity
from ..spec import GraphSpec, pack_graphs
from .rlfm import complete_graph_posterior, trace_coherent_residual_sphere_flow_loss


@dataclass(frozen=True)
class TaskAdaptationConfig:
    steps: int = 4
    time_points: int = 8
    sources: int = 4
    top_fraction: float = 0.10
    temperature: float = 0.10
    lr: float = 0.05
    condition_lr: float = 0.03
    endpoint_epsilon: float = 0.10
    trace_risk_temperature: float = 0.10
    inactive_anchor_weight: float = 1.0
    minimum_candidate_reward: float = -1.0
    realization_check_interval: int = 8
    rollout_steps: int = 4


def adapt_task_context(
    model: GraphVelocity,
    spec: GraphSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    candidates: Sequence[GraphCandidate],
    *,
    probe_count: int,
    config: TaskAdaptationConfig,
    device: torch.device,
    seed: int,
) -> tuple[GraphTaskContext, dict[str, float]]:
    """Optimize only the current task encoding against reward-ranked DAG bridges."""
    usable = [candidate for candidate in candidates if candidate.valid]
    if int(config.steps) <= 0 or not usable:
        context = _base_context(model, x, y, probe_count, device)
        return context, _diagnostics(usable, skipped=True)

    rewards = torch.tensor([candidate.fitted_r2 for candidate in usable], dtype=torch.float32)
    posterior = _adaptation_target_posterior(usable, rewards, config)
    support = torch.nonzero(posterior > 0, as_tuple=False).flatten()
    if int(support.numel()) == 0 or float(rewards.std(unbiased=False)) < 1.0e-8:
        context = _base_context(model, x, y, probe_count, device)
        return context, _diagnostics(usable, skipped=True)

    base = _base_context(model, x, y, probe_count, device)
    task_token = base.task_token.detach().clone().requires_grad_(True)
    variable_token = base.variable_token.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([task_token, variable_token], lr=float(config.lr))
    generator = torch.Generator().manual_seed(int(seed))
    batch, p0, p1, active_rows, count = _fixed_bridge_batch(
        spec, usable, posterior, config, device, generator,
    )
    train_batch, train_p0, train_p1, train_active, train_times, train_count = (
        _expand_bridge_over_time(
            spec, p0, p1, active_rows, count, int(config.time_points), device,
        )
    )
    train_sphere, train_target_velocity = sphere_bridge(
        train_batch, train_p0, train_p1, train_times,
    )
    base_repeated = _repeat_context(base, base.task_token, base.variable_token, count)
    train_base_repeated = _repeat_context(
        base, base.task_token, base.variable_token, train_count,
    )
    with torch.no_grad():
        train_reference_velocity = model.forward_sphere(
            train_batch, train_sphere, train_base_repeated, train_times,
        )
    losses: list[float] = []

    # No field parameter participates in the optimizer. autograd still propagates
    # through the frozen field to estimate a better condition representation.
    with torch.enable_grad():
        fixed_loss_before = _fixed_midpoint_loss(
            model, model, batch, p0, p1, active_rows, base_repeated,
            _repeat_context(base, task_token, variable_token, count), config,
        )
        realization = {"target_active_match": 0.0, "target_active_probability": 0.0}
        for _step in range(int(config.steps)):
            repeated = _repeat_context(
                base, task_token, variable_token, train_count,
            )
            prediction = model.forward_sphere(
                train_batch, train_sphere, repeated, train_times,
            )
            loss, _metrics = trace_coherent_residual_sphere_flow_loss(
                train_batch,
                prediction,
                train_target_velocity,
                train_reference_velocity,
                train_active,
                risk_temperature=float(config.trace_risk_temperature),
                inactive_anchor_weight=float(config.inactive_anchor_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            gradients = torch.autograd.grad(loss, [task_token, variable_token])
            task_token.grad, variable_token.grad = gradients
            torch.nn.utils.clip_grad_norm_([task_token, variable_token], 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if (_step + 1) % max(int(config.realization_check_interval), 1) == 0:
                realization = _target_realization_metrics(
                    model,
                    batch,
                    p0,
                    p1,
                    active_rows,
                    _repeat_context(base, task_token, variable_token, count),
                    int(config.rollout_steps),
                )
                if realization["target_active_match"] >= 1.0:
                    break
        fixed_loss_after = _fixed_midpoint_loss(
            model, model, batch, p0, p1, active_rows, base_repeated,
            _repeat_context(base, task_token, variable_token, count), config,
        )

    adapted = base.with_task_encoding(task_token.detach(), variable_token.detach())
    diagnostics = _diagnostics(usable, skipped=False)
    diagnostics.update({
        "steps": float(config.steps),
        "steps_completed": float(len(losses)),
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "fixed_midpoint_loss_before": fixed_loss_before,
        "fixed_midpoint_loss_after": fixed_loss_after,
        "task_token_shift": float((task_token.detach() - base.task_token).norm().cpu()),
        "variable_token_shift": float((variable_token.detach() - base.variable_token).norm().cpu()),
        **realization,
    })
    return adapted, diagnostics


def adapt_task_velocity(
    model: GraphVelocity,
    spec: GraphSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    candidates: Sequence[GraphCandidate],
    *,
    probe_count: int,
    config: TaskAdaptationConfig,
    device: torch.device,
    seed: int,
) -> tuple[GraphVelocity, GraphTaskContext, dict[str, float]]:
    """Fine-tune one task-local copy of the complete conditional velocity field.

    The returned model is shared by every source for this task. The amortized model
    is never mutated, and no adapted parameter survives beyond task evaluation.
    """
    usable = [candidate for candidate in candidates if candidate.valid]
    adapted_model = copy.deepcopy(model).to(device)
    if int(config.steps) <= 0 or not usable:
        context = _base_context(adapted_model, x, y, probe_count, device)
        return adapted_model, context, _diagnostics(usable, skipped=True)

    rewards = torch.tensor([candidate.fitted_r2 for candidate in usable], dtype=torch.float32)
    posterior = _adaptation_target_posterior(usable, rewards, config)
    support = torch.nonzero(posterior > 0, as_tuple=False).flatten()
    if int(support.numel()) == 0 or float(rewards.std(unbiased=False)) < 1.0e-8:
        context = _base_context(adapted_model, x, y, probe_count, device)
        return adapted_model, context, _diagnostics(usable, skipped=True)

    base_context = _base_context(model, x, y, probe_count, device)
    task_token = base_context.task_token.detach().clone().requires_grad_(True)
    variable_token = base_context.variable_token.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([
        {"params": adapted_model.parameters(), "lr": float(config.lr)},
        {"params": [task_token, variable_token], "lr": float(config.condition_lr)},
    ])
    generator = torch.Generator().manual_seed(int(seed))
    batch, p0, p1, active_rows, count = _fixed_bridge_batch(
        spec, usable, posterior, config, device, generator,
    )
    train_batch, train_p0, train_p1, train_active, train_times, train_count = (
        _expand_bridge_over_time(
            spec, p0, p1, active_rows, count, int(config.time_points), device,
        )
    )
    train_sphere, train_target_velocity = sphere_bridge(
        train_batch, train_p0, train_p1, train_times,
    )
    base_repeated = _repeat_context(
        base_context, base_context.task_token, base_context.variable_token, count,
    )
    train_base_repeated = _repeat_context(
        base_context, base_context.task_token, base_context.variable_token, train_count,
    )
    with torch.no_grad():
        train_reference_velocity = model.forward_sphere(
            train_batch, train_sphere, train_base_repeated, train_times,
        )
    losses: list[float] = []
    base_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    model.eval()
    adapted_model.train()
    with torch.enable_grad():
        fixed_loss_before = _fixed_midpoint_loss(
            adapted_model, model, batch, p0, p1, active_rows, base_repeated,
            _repeat_context(base_context, task_token, variable_token, count), config,
        )
        realization = {"target_active_match": 0.0, "target_active_probability": 0.0}
        for _step in range(int(config.steps)):
            adapted_context = _repeat_context(
                base_context, task_token, variable_token, train_count,
            )
            prediction = adapted_model.forward_sphere(
                train_batch, train_sphere, adapted_context, train_times,
            )
            loss, _metrics = trace_coherent_residual_sphere_flow_loss(
                train_batch,
                prediction,
                train_target_velocity,
                train_reference_velocity,
                train_active,
                risk_temperature=float(config.trace_risk_temperature),
                inactive_anchor_weight=float(config.inactive_anchor_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*adapted_model.parameters(), task_token, variable_token], 1.0,
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if (_step + 1) % max(int(config.realization_check_interval), 1) == 0:
                realization = _target_realization_metrics(
                    adapted_model,
                    batch,
                    p0,
                    p1,
                    active_rows,
                    _repeat_context(base_context, task_token, variable_token, count),
                    int(config.rollout_steps),
                )
                if realization["target_active_match"] >= 1.0:
                    break
        fixed_loss_after = _fixed_midpoint_loss(
            adapted_model, model, batch, p0, p1, active_rows, base_repeated,
            _repeat_context(base_context, task_token, variable_token, count), config,
        )

    adapted_model.eval()
    context = base_context.with_task_encoding(task_token.detach(), variable_token.detach())
    parameter_shift_sq = 0.0
    parameter_base_sq = 0.0
    for base, adapted in zip(base_parameters, adapted_model.parameters()):
        parameter_shift_sq += float((adapted.detach().cpu() - base.cpu()).square().sum())
        parameter_base_sq += float(base.cpu().square().sum())
    diagnostics = _diagnostics(usable, skipped=False)
    diagnostics.update({
        "steps": float(config.steps),
        "steps_completed": float(len(losses)),
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "fixed_midpoint_loss_before": fixed_loss_before,
        "fixed_midpoint_loss_after": fixed_loss_after,
        "relative_parameter_shift": (parameter_shift_sq / max(parameter_base_sq, 1.0e-12)) ** 0.5,
        "task_token_shift": float((task_token.detach() - base_context.task_token).norm().cpu()),
        "variable_token_shift": float(
            (variable_token.detach() - base_context.variable_token).norm().cpu()
        ),
        **realization,
    })
    return adapted_model, context, diagnostics


def repeat_adapted_context(context: GraphTaskContext, count: int) -> GraphTaskContext:
    if context.task_token is None or context.variable_token is None:
        raise ValueError("adapted context must contain encoded task tokens")
    return _repeat_context(context, context.task_token, context.variable_token, int(count))


def _base_context(model, x, y, probe_count, device) -> GraphTaskContext:
    raw = GraphTaskContext.from_tasks([x], [y], probe_count=int(probe_count)).to(device)
    with torch.no_grad():
        return model.encode_task_context(raw)


def _repeat_context(base, task_token, variable_token, count) -> GraphTaskContext:
    return GraphTaskContext(
        probe_x=base.probe_x.expand(count, -1, -1),
        probe_y=base.probe_y.expand(count, -1),
        variable_mask=base.variable_mask.expand(count, -1),
        set_x=base.set_x.expand(count, -1, -1),
        set_y=base.set_y.expand(count, -1),
        point_mask=base.point_mask.expand(count, -1),
        task_token=task_token.expand(count, -1),
        variable_token=variable_token.expand(count, -1, -1),
    )


def _fixed_bridge_batch(spec, candidates, posterior, config, device, generator):
    count = int(config.sources)
    support_count = int((posterior > 0).sum())
    chosen = torch.multinomial(
        posterior, count, replacement=count > support_count, generator=generator,
    )
    targets = [candidates[int(index)] for index in chosen.tolist()]
    sources = sample_sources(spec, count, generator)
    endpoints = []
    active = []
    for source, candidate in zip(sources, targets):
        endpoint, mask = endpoint_for_candidate(
            spec, source, candidate, epsilon=float(config.endpoint_epsilon),
        )
        endpoints.append(endpoint)
        active.append(mask)
    return (
        pack_graphs([spec] * count, device=device),
        torch.cat(list(sources)).to(device),
        torch.cat(endpoints).to(device),
        torch.cat(active).to(device),
        count,
    )


def _adaptation_times(steps: int) -> list[float]:
    count = max(int(steps), 1)
    # With four RK2 steps, eight adaptation samples are exactly the field query
    # grid {0, 1/8, ..., 7/8}. Including t=0 is essential: an incorrect first
    # velocity moves a source off the teacher bridge before later supervision.
    return (torch.arange(count, dtype=torch.float32) / count).tolist()


def _expand_bridge_over_time(spec, p0, p1, active_rows, source_count, time_points, device):
    times = torch.tensor(_adaptation_times(time_points), device=device)
    count = int(source_count)
    total = count * int(times.numel())
    return (
        pack_graphs([spec] * total, device=device),
        p0.repeat(int(times.numel())),
        p1.repeat(int(times.numel())),
        active_rows.repeat(int(times.numel())),
        torch.repeat_interleave(times, count),
        total,
    )


def _fixed_midpoint_loss(
    adapted_model, reference_model, batch, p0, p1, active_rows,
    reference_context, adapted_context, config,
) -> float:
    sphere_t, target_velocity = sphere_bridge(batch, p0, p1, 0.5)
    prediction = adapted_model.forward_sphere(batch, sphere_t, adapted_context, 0.5)
    with torch.no_grad():
        reference = reference_model.forward_sphere(batch, sphere_t, reference_context, 0.5)
    loss, _ = trace_coherent_residual_sphere_flow_loss(
        batch,
        prediction,
        target_velocity,
        reference,
        active_rows,
        risk_temperature=float(config.trace_risk_temperature),
        inactive_anchor_weight=float(config.inactive_anchor_weight),
    )
    return float(loss.detach().cpu())


@torch.no_grad()
def _target_realization_metrics(model, batch, p0, p1, active_rows, context, steps):
    sphere = torch.sqrt(p0.clamp_min(1.0e-12))
    for step in range(max(int(steps), 1)):
        t = step / max(int(steps), 1)
        sphere = sphere_rk2_step(
            batch,
            sphere,
            lambda state, tt: model.forward_sphere(batch, state, context, tt),
            t,
            1.0 / max(int(steps), 1),
        )
    probability = sphere_to_probability(batch, sphere)
    matches = []
    selected = []
    for row in torch.nonzero(active_rows, as_tuple=False).flatten().tolist():
        begin = int(batch.row_ptr[row])
        end = int(batch.row_ptr[row + 1])
        target = int(torch.argmax(p1[begin:end]))
        values = probability[begin:end]
        matches.append(float(int(torch.argmax(values)) == target))
        selected.append(float(values[target].cpu()))
    return {
        "target_active_match": sum(matches) / max(len(matches), 1),
        "target_active_probability": sum(selected) / max(len(selected), 1),
    }


def _diagnostics(candidates, *, skipped: bool) -> dict[str, float]:
    rewards = [float(candidate.fitted_r2) for candidate in candidates]
    return {
        "skipped": float(skipped),
        "candidate_count": float(len(candidates)),
        "candidate_best_r2": max(rewards, default=-1.0),
        "candidate_reward_variance": (
            float(torch.tensor(rewards).var(unbiased=False)) if rewards else 0.0
        ),
    }


def _adaptation_target_posterior(candidates, rewards, config):
    """Choose a stable fiber inside the high-reward support before bridging."""
    threshold = float(config.minimum_candidate_reward)
    if threshold >= 0.0:
        eligible = [
            index for index, candidate in enumerate(candidates)
            if candidate.fitted_r2 >= threshold
        ]
        if eligible:
            selected = min(
                eligible,
                key=lambda index: (
                    len(candidates[index].active_rows),
                    -float(candidates[index].fitted_r2),
                    candidates[index].choices,
                ),
            )
            posterior = torch.zeros_like(rewards)
            posterior[selected] = 1.0
            return posterior
    return complete_graph_posterior(
        rewards,
        top_fraction=float(config.top_fraction),
        temperature=float(config.temperature),
    )
