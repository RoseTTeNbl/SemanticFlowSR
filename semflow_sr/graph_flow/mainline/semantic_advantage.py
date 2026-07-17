"""Complete-graph conditional advantages and their amortized edge critic."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..data import evaluate_candidate, sample_candidate_choices
from ..executor import decode_choices, execute_soft_graph, soft_reachability
from ..geometry import project_sphere_tangent
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch, pack_graphs, segment_sum


@dataclass(frozen=True)
class AdvantageEstimate:
    edge_advantage: torch.Tensor
    active_rows: torch.Tensor
    selected_rows: tuple[int, ...]
    graph_evaluations: int
    baseline_reward: float


def _reward(candidate) -> float:
    if not candidate.valid:
        return -1.0
    return max(-1.0, min(1.0, float(candidate.fitted_r2)))


def select_advantage_rows(batch: GraphBatch, probability: torch.Tensor, soft, *, max_rows: int = 4):
    """Select uncertain reachable rows without consulting reward or GT."""
    entropy = -segment_sum(
        probability * probability.clamp_min(1.0e-12).log(), batch.edge_row, batch.num_rows,
    )
    _node_reach, row_reach = soft_reachability(batch, probability)
    priority = entropy * row_reach
    selected = []
    for graph in range(batch.num_graphs):
        rows = torch.nonzero(batch.row_graph == graph, as_tuple=False).flatten()
        order = rows[torch.argsort(priority[rows], descending=True)]
        selected.append(tuple(int(row) for row in order[: int(max_rows)].tolist()))
    return tuple(selected)


def estimate_conditional_advantage(
    spec,
    probability: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    selected_rows: tuple[int, ...],
    top_actions: int = 3,
    completions: int = 4,
    seed: int = 0,
) -> AdvantageEstimate:
    """Monte-Carlo complete-DAG action advantage at one probability state."""
    probability = torch.as_tensor(probability, dtype=torch.float32).flatten().cpu()
    generator = torch.Generator().manual_seed(int(seed))
    base_choices = sample_candidate_choices(spec, int(completions), generator, prior=probability)
    base_reward = []
    for choices in base_choices:
        candidate = evaluate_candidate(decode_choices(spec, choices.tolist()), spec, x, y)
        base_reward.append(_reward(candidate))
    baseline = float(sum(base_reward) / max(len(base_reward), 1))
    advantage = torch.zeros(spec.num_edges, dtype=torch.float32)
    active = torch.zeros(spec.num_rows, dtype=torch.bool)
    evaluations = len(base_choices)
    for row in selected_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        action_count = min(int(top_actions), end - begin)
        actions = torch.topk(probability[begin:end], action_count).indices.tolist()
        row_used = False
        for action in actions:
            rewards = []
            for base in base_choices:
                choices = base.clone(); choices[row] = int(action)
                candidate = evaluate_candidate(decode_choices(spec, choices.tolist()), spec, x, y)
                evaluations += 1
                if row in candidate.active_rows:
                    rewards.append(_reward(candidate)); row_used = True
            if rewards:
                advantage[begin + int(action)] = float(sum(rewards) / len(rewards) - baseline)
        active[row] = row_used
    return AdvantageEstimate(advantage, active, tuple(selected_rows), evaluations, baseline)


def advantage_to_probability_tangent(
    batch: GraphBatch,
    probability: torch.Tensor,
    advantage: torch.Tensor,
    active_rows: torch.Tensor,
) -> torch.Tensor:
    probability = torch.as_tensor(probability)
    advantage = torch.as_tensor(advantage, device=probability.device, dtype=probability.dtype)
    row_mean = segment_sum(
        probability * advantage, batch.edge_row, batch.num_rows,
    )
    tangent = probability * (advantage - row_mean[batch.edge_row])
    active = torch.as_tensor(active_rows, device=probability.device, dtype=torch.bool)
    return tangent * active[batch.edge_row]


def probability_tangent_to_sphere(
    batch: GraphBatch, sphere: torch.Tensor, probability_tangent: torch.Tensor,
) -> torch.Tensor:
    tangent = probability_tangent / (2.0 * sphere.clamp_min(1.0e-8))
    return project_sphere_tangent(batch, sphere, tangent)


class SemanticAdvantageCritic(nn.Module):
    """Amortize complete-DAG counterfactual advantages for ODE use."""

    def __init__(self, cfg: GraphVelocityConfig | None = None):
        super().__init__()
        self.cfg = cfg or GraphVelocityConfig()
        self.geometry = GraphVelocity(self.cfg)
        feature_dim = 3 * int(self.cfg.hidden) + int(self.geometry.edge_meta_dim)
        self.advantage_head = nn.Sequential(
            nn.Linear(feature_dim, int(self.cfg.hidden)), nn.SiLU(), nn.Linear(int(self.cfg.hidden), 1),
        )

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        return self.geometry.encode_task_context(context)

    def forward_advantage(self, batch, sphere, context, t):
        context = self.encode_task_context(context)
        probability, _soft, features, _nodes, _global = self.geometry._encode_edges(
            batch, sphere, context, t,
        )
        return probability, self.advantage_head(features).squeeze(1)

    def forward_sphere_score(self, batch, sphere, context, t, active_rows=None):
        probability, advantage = self.forward_advantage(batch, sphere, context, t)
        if active_rows is None:
            active_rows = torch.ones(batch.num_rows, dtype=torch.bool, device=sphere.device)
        probability_tangent = advantage_to_probability_tangent(
            batch, probability, advantage, active_rows,
        )
        return probability_tangent_to_sphere(batch, sphere, probability_tangent)


def build_advantage_teacher_batch(spec, probability, x, y, *, seed=0, max_rows=4):
    """Convenience single-graph teacher used by cache builders and exact tests."""
    batch = pack_graphs([spec])
    context = GraphTaskContext.from_tasks([x], [y], probe_count=min(8, len(y)))
    soft = execute_soft_graph(batch, probability, context.probe_x, context.variable_mask)
    rows = select_advantage_rows(batch, probability, soft, max_rows=max_rows)[0]
    return estimate_conditional_advantage(
        spec, probability, x, y, selected_rows=rows, seed=seed,
    )
