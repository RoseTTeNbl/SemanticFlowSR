"""Amortized complete-DAG semantic expectation for simplex graph states."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch


@dataclass(frozen=True)
class SimplexSemanticEncoderConfig:
    latent_dim: int = 128
    hidden: int = 128
    probe_count: int = 8
    message_layers: int = 4
    max_layers: int = 8


class SimplexSemanticEncoder(nn.Module):
    """Predict ``E_{C~pi_q}[f(C)]`` without executing a mean graph."""

    def __init__(self, cfg: SimplexSemanticEncoderConfig | None = None):
        super().__init__()
        self.cfg = cfg or SimplexSemanticEncoderConfig()
        self.backbone = GraphVelocity(GraphVelocityConfig(
            hidden=int(self.cfg.hidden),
            probe_count=int(self.cfg.probe_count),
            message_layers=int(self.cfg.message_layers),
            max_layers=int(self.cfg.max_layers),
            reachability_gate=False,
            reachability_feature=True,
        ))
        h = int(self.cfg.hidden)
        self.readout = nn.Sequential(
            nn.Linear(h, h), nn.SiLU(), nn.Linear(h, int(self.cfg.latent_dim)),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @staticmethod
    def y_blind(context: GraphTaskContext) -> GraphTaskContext:
        return GraphTaskContext(
            probe_x=context.probe_x,
            probe_y=torch.zeros_like(context.probe_y),
            variable_mask=context.variable_mask,
            set_x=context.set_x,
            set_y=torch.zeros_like(context.set_y),
            point_mask=context.point_mask,
        )

    def forward(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        blind = self.backbone.encode_task_context(self.y_blind(context))
        _probability, _soft, _edge, _nodes, global_token = self.backbone._encode_edges(
            batch, sphere, blind, t,
        )
        return self.readout(global_token)


def load_simplex_semantic_encoder(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = SimplexSemanticEncoder(
        SimplexSemanticEncoderConfig(**payload["config"]),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload


__all__ = [
    "SimplexSemanticEncoder",
    "SimplexSemanticEncoderConfig",
    "load_simplex_semantic_encoder",
]
