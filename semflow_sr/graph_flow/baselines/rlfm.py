"""RLFM baseline losses on complete probability-edge graph bridges."""
from __future__ import annotations

import torch

from ..spec import GraphBatch, segment_sum


def complete_graph_posterior(
    reward: torch.Tensor,
    *,
    top_fraction: float = 0.1,
    temperature: float = 0.1,
    minimum_reward: float | None = None,
) -> torch.Tensor:
    """Posterior over complete DAGs, with zero mass outside the reward top set."""
    values = torch.as_tensor(reward).float().detach().clamp(-1.0, 1.0)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("reward must be a non-empty vector")
    eligible = torch.ones_like(values, dtype=torch.bool)
    if minimum_reward is not None:
        eligible &= values >= float(minimum_reward)
    eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
    if int(eligible_indices.numel()) == 0:
        return torch.zeros_like(values)
    keep = max(1, int(torch.ceil(torch.tensor(float(top_fraction) * eligible_indices.numel())).item()))
    local = torch.topk(values[eligible_indices], keep).indices
    selected = eligible_indices[local]
    logits = values[selected] / max(float(temperature), 1.0e-6)
    probability = torch.zeros_like(values)
    probability[selected] = torch.softmax(logits, dim=0)
    return probability


def sample_complete_graph_targets(
    reward: torch.Tensor,
    count: int,
    generator: torch.Generator,
    *,
    top_fraction: float = 0.1,
    temperature: float = 0.1,
    minimum_reward: float | None = None,
) -> torch.Tensor:
    """Sample coherent target indices from the full task-level DAG posterior."""
    probability = complete_graph_posterior(
        reward,
        top_fraction=top_fraction,
        temperature=temperature,
        minimum_reward=minimum_reward,
    )
    positive = int((probability > 0).sum())
    if positive == 0:
        return torch.empty(0, dtype=torch.long)
    replacement = int(count) > positive
    return torch.multinomial(probability, int(count), replacement=replacement, generator=generator)


def grouped_exponential_reward_weights(
    reward: torch.Tensor,
    group: torch.Tensor,
    *,
    alpha: float,
    max_weight: float = 20.0,
) -> torch.Tensor:
    """Detached per-task RLFM weights, normalized to unit group mean."""
    values = torch.as_tensor(reward).float().detach().clamp(-1.0, 1.0)
    groups = torch.as_tensor(group, device=values.device, dtype=torch.long)
    if values.ndim != 1 or groups.shape != values.shape:
        raise ValueError("reward and group must be aligned vectors")
    if values.numel() == 0:
        return values
    count = int(groups.max().item()) + 1
    group_sum = segment_sum(values, groups, count)
    group_count = segment_sum(torch.ones_like(values), groups, count).clamp_min(1.0)
    centered = values - (group_sum / group_count)[groups]
    weights = torch.exp(float(alpha) * centered).clamp(max=float(max_weight))
    normalizer = segment_sum(weights, groups, count) / group_count
    return weights / normalizer[groups].clamp_min(1.0e-8)


def grouped_risk_seeking_weights(
    reward: torch.Tensor,
    group: torch.Tensor,
    *,
    top_fraction: float = 0.25,
) -> torch.Tensor:
    """DSR-style top-quantile weights with exactly zero non-top mass."""
    values = torch.as_tensor(reward).float().detach().clamp(-1.0, 1.0)
    groups = torch.as_tensor(group, device=values.device, dtype=torch.long)
    if values.ndim != 1 or groups.shape != values.shape:
        raise ValueError("reward and group must be aligned vectors")
    weights = torch.zeros_like(values)
    for group_id in torch.unique(groups).tolist():
        indices = torch.nonzero(groups == int(group_id), as_tuple=False).flatten()
        count = int(indices.numel())
        keep = max(1, int(torch.ceil(torch.tensor(float(top_fraction) * count)).item()))
        local = values[indices]
        threshold = torch.topk(local, keep).values[-1]
        top = local >= threshold
        advantage = (local - threshold).clamp_min(0.0) * top
        if float(advantage.sum()) <= 1.0e-12:
            advantage = top.to(local.dtype)
        weights[indices] = advantage * (count / advantage.sum().clamp_min(1.0e-12))
    return weights


def reward_weighted_sphere_flow_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    sample_weight: torch.Tensor,
    inactive_weight: float = 0.05,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Ordinary Fisher sphere-FM regression times one detached graph weight."""
    weights = torch.as_tensor(sample_weight, device=prediction.device, dtype=prediction.dtype).detach()
    if weights.ndim != 1 or int(weights.numel()) != batch.num_graphs:
        raise ValueError("sample_weight must contain one scalar per packed graph")
    per_row = segment_sum((prediction - target).square(), batch.edge_row, batch.num_rows)
    active = active_rows.bool()
    inactive = ~active
    active_sum = segment_sum(per_row * active.to(per_row.dtype), batch.row_graph, batch.num_graphs)
    active_count = segment_sum(active.to(per_row.dtype), batch.row_graph, batch.num_graphs).clamp_min(1.0)
    inactive_sum = segment_sum(per_row * inactive.to(per_row.dtype), batch.row_graph, batch.num_graphs)
    inactive_count = segment_sum(inactive.to(per_row.dtype), batch.row_graph, batch.num_graphs).clamp_min(1.0)
    graph_active = active_sum / active_count
    graph_inactive = inactive_sum / inactive_count
    loss = (weights * (graph_active + float(inactive_weight) * graph_inactive)).mean()
    target_row = segment_sum(target.square(), batch.edge_row, batch.num_rows)
    relative = active_sum.sum() / segment_sum(
        target_row * active.to(target_row.dtype), batch.row_graph, batch.num_graphs,
    ).sum().clamp_min(float(eps))
    return loss, {
        "active_loss": float(graph_active.mean().detach().cpu()),
        "inactive_loss": float(graph_inactive.mean().detach().cpu()),
        "relative_fisher_loss": float(relative.detach().cpu()),
        "reward_weight_mean": float(weights.mean().detach().cpu()),
        "reward_weight_std": float(weights.std(unbiased=False).detach().cpu()),
        "reward_weight_max": float(weights.max().detach().cpu()),
    }


def layer_balanced_sphere_flow_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
    inactive_weight: float = 0.05,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FM loss under the uniform measure on active layers of each trace.

    For graph ``i`` and active layer ``ell``, all rows in that layer share mass
    ``1 / (#active_layers * #rows_in_layer)``. This is the trace-induced
    measure, not a hand-tuned depth multiplier.
    """
    per_row = segment_sum((prediction - target).square(), batch.edge_row, batch.num_rows)
    target_row = segment_sum(target.square(), batch.edge_row, batch.num_rows)
    active = active_rows.bool()
    inactive = ~active
    layer_count = int(batch.row_layer.max().item()) + 1
    layer_key = batch.row_graph * layer_count + batch.row_layer
    active_layer = active.to(per_row.dtype)
    layer_counts = segment_sum(active_layer, layer_key, batch.num_graphs * layer_count)
    active_layer_mask = (layer_counts > 0).to(per_row.dtype)
    graph_key = batch.row_graph
    graph_layer_count = segment_sum(
        active_layer_mask,
        torch.arange(active_layer_mask.numel(), device=active_layer_mask.device) // layer_count,
        batch.num_graphs,
    ).clamp_min(1.0)
    row_weight = active_layer / layer_counts[layer_key].clamp_min(1.0) / graph_layer_count[graph_key]
    graph_active = segment_sum(per_row * row_weight, graph_key, batch.num_graphs)
    inactive_count = segment_sum(inactive.to(per_row.dtype), graph_key, batch.num_graphs).clamp_min(1.0)
    graph_inactive = segment_sum(per_row * inactive.to(per_row.dtype), graph_key, batch.num_graphs) / inactive_count
    weights = (
        torch.ones(batch.num_graphs, device=prediction.device, dtype=prediction.dtype)
        if sample_weight is None
        else torch.as_tensor(sample_weight, device=prediction.device, dtype=prediction.dtype).detach()
    )
    if weights.ndim != 1 or int(weights.numel()) != batch.num_graphs:
        raise ValueError("sample_weight must contain one scalar per packed graph")
    loss = (weights * (graph_active + float(inactive_weight) * graph_inactive)).mean()
    target_active = segment_sum(target_row * row_weight, graph_key, batch.num_graphs)
    relative = graph_active.sum() / target_active.sum().clamp_min(float(eps))
    return loss, {
        "active_loss": float(graph_active.mean().detach().cpu()),
        "inactive_loss": float(graph_inactive.mean().detach().cpu()),
        "relative_fisher_loss": float(relative.detach().cpu()),
        "reward_weight_mean": float(weights.mean().detach().cpu()),
        "reward_weight_std": float(weights.std(unbiased=False).detach().cpu()),
        "reward_weight_max": float(weights.max().detach().cpu()),
    }


def trace_coherent_sphere_flow_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
    risk_temperature: float = 0.1,
    inactive_weight: float = 0.05,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fisher FM with a smooth worst-row risk over each complete target graph.

    Exact graph realization is bottlenecked by the weakest active decision.  A
    row mean under-penalizes that bottleneck, especially for deep traces.  This
    objective is the entropic risk of active-row errors and converges to their
    maximum as ``risk_temperature`` approaches zero.  It changes only the
    measure used by ordinary FM; the field and its inference interface remain
    unchanged.
    """
    temperature = max(float(risk_temperature), 1.0e-6)
    per_row = segment_sum((prediction - target).square(), batch.edge_row, batch.num_rows)
    target_row = segment_sum(target.square(), batch.edge_row, batch.num_rows)
    active = active_rows.bool()
    inactive = ~active
    graph_key = batch.row_graph

    masked = torch.where(active, per_row / temperature, torch.full_like(per_row, -torch.inf))
    maximum = torch.full(
        (batch.num_graphs,), -torch.inf, device=per_row.device, dtype=per_row.dtype,
    )
    maximum.scatter_reduce_(0, graph_key, masked, reduce="amax", include_self=True)
    active_count = segment_sum(active.to(per_row.dtype), graph_key, batch.num_graphs).clamp_min(1.0)
    stabilized = torch.where(active, torch.exp(masked - maximum[graph_key]), torch.zeros_like(per_row))
    graph_active = temperature * (
        maximum + torch.log(segment_sum(stabilized, graph_key, batch.num_graphs) / active_count)
    )

    inactive_count = segment_sum(inactive.to(per_row.dtype), graph_key, batch.num_graphs).clamp_min(1.0)
    graph_inactive = segment_sum(per_row * inactive.to(per_row.dtype), graph_key, batch.num_graphs) / inactive_count
    weights = (
        torch.ones(batch.num_graphs, device=prediction.device, dtype=prediction.dtype)
        if sample_weight is None
        else torch.as_tensor(sample_weight, device=prediction.device, dtype=prediction.dtype).detach()
    )
    if weights.ndim != 1 or int(weights.numel()) != batch.num_graphs:
        raise ValueError("sample_weight must contain one scalar per packed graph")
    loss = (weights * (graph_active + float(inactive_weight) * graph_inactive)).mean()

    active_sum = segment_sum(per_row * active.to(per_row.dtype), graph_key, batch.num_graphs)
    target_sum = segment_sum(target_row * active.to(target_row.dtype), graph_key, batch.num_graphs)
    relative = active_sum.sum() / target_sum.sum().clamp_min(float(eps))
    return loss, {
        "active_loss": float(graph_active.mean().detach().cpu()),
        "inactive_loss": float(graph_inactive.mean().detach().cpu()),
        "relative_fisher_loss": float(relative.detach().cpu()),
        "worst_active_row_loss": float(maximum.mul(temperature).mean().detach().cpu()),
        "reward_weight_mean": float(weights.mean().detach().cpu()),
        "reward_weight_std": float(weights.std(unbiased=False).detach().cpu()),
        "reward_weight_max": float(weights.max().detach().cpu()),
    }


def trace_coherent_residual_sphere_flow_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    corrected_target: torch.Tensor,
    reference_velocity: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
    risk_temperature: float = 0.1,
    inactive_anchor_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fit a corrected bridge while making the field correction zero off trace.

    Active rows follow the reward-selected complete-DAG bridge. Rows outside that
    DAG retain the amortized reference velocity; they must not be driven to zero,
    because the reference field may legitimately move them for another graph mode.
    """
    active = torch.as_tensor(active_rows, device=prediction.device, dtype=torch.bool)
    if active.ndim != 1 or int(active.numel()) != batch.num_rows:
        raise ValueError("active_rows must contain one mask value per packed row")
    edge_active = active[batch.edge_row]
    target = torch.where(edge_active, corrected_target, reference_velocity.detach())
    return trace_coherent_sphere_flow_loss(
        batch,
        prediction,
        target,
        active,
        sample_weight=sample_weight,
        risk_temperature=float(risk_temperature),
        inactive_weight=float(inactive_anchor_weight),
    )
