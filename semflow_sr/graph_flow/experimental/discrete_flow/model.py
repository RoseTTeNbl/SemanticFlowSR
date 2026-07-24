"""Task-conditioned denoiser for hard complete-DAG Discrete Flow Matching."""
from __future__ import annotations

import torch
from torch import nn

from ...geometry import probability_to_sphere
from ...model import GraphTaskContext, GraphVelocity, GraphVelocityConfig


def choices_to_smoothed_probability(batch, choices, epsilon: float = 1.0e-4):
    choices = torch.as_tensor(choices, dtype=torch.long, device=batch.edge_row.device).flatten()
    if int(choices.numel()) != batch.num_rows:
        raise ValueError("hard choices must contain one local action per packed row")
    width = (batch.row_ptr[1:] - batch.row_ptr[:-1]).to(choices.device)
    if bool(((choices < 0) | (choices >= width)).any()):
        raise ValueError("hard choice lies outside its row alphabet")
    probability = float(epsilon) / width[batch.edge_row].to(torch.float32)
    selected = batch.row_ptr[:-1].to(choices.device) + choices
    probability = probability.clone()
    probability[selected] += 1.0 - float(epsilon)
    return probability


class DiscreteGraphDenoiser(nn.Module):
    """Predict the complete target DAG posterior from a corrupted hard DAG."""

    def __init__(self, cfg: GraphVelocityConfig | None = None):
        super().__init__()
        self.cfg = cfg or GraphVelocityConfig()
        self.backbone = GraphVelocity(self.cfg)
        feature_dim = 3 * int(self.cfg.hidden) + int(self.backbone.edge_meta_dim)
        self.posterior_head = nn.Sequential(
            nn.Linear(feature_dim, int(self.cfg.hidden)),
            nn.SiLU(),
            nn.Linear(int(self.cfg.hidden), 1),
        )

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        return self.backbone.encode_task_context(context)

    def forward_logits(self, batch, choices, context, t):
        probability = choices_to_smoothed_probability(batch, choices)
        sphere = probability_to_sphere(batch, probability)
        encoded = context if context.task_token is not None else self.encode_task_context(context)
        _probability, _soft, features, _nodes, _global = self.backbone._encode_edges(
            batch, sphere, encoded, t,
        )
        return self.posterior_head(features).squeeze(1)
