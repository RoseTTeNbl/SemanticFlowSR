"""Full-dimensional endpoint-tilt reaction on the Fisher graph manifold."""
from __future__ import annotations

import copy

import torch
from torch import nn

from ..geometry import project_sphere_tangent
from ..model import GraphTaskContext
from ..spec import GraphBatch


MAINLINE_ALGORITHM = "semantic_tilt_reaction_flow"
LEGACY_MAINLINE_ALGORITHM = "semantic_preconditioned_rlfm"


class FullReactionHead(nn.Module):
    """Full-graph conditional correction on frozen reference semantics."""

    def __init__(self, hidden: int, edge_meta_dim: int, message_layers: int = 2):
        super().__init__()
        hidden = int(hidden)
        edge_meta_dim = int(edge_meta_dim)
        feature_dim = 3 * hidden + edge_meta_dim
        self.hidden = hidden
        self.edge_meta_dim = edge_meta_dim
        self.message = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
            )
            for _ in range(int(message_layers))
        ])
        self.node_update = nn.ModuleList([
            nn.Sequential(nn.Linear(4 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(int(message_layers))
        ])
        self.node_norm = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(int(message_layers))
        ])
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        return self.network(edge_features).squeeze(1)

    def forward_graph(
        self,
        batch: GraphBatch,
        edge_probability: torch.Tensor,
        frozen_features: torch.Tensor,
        node_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate route consequences before producing edge scores."""
        meta = frozen_features[:, -self.edge_meta_dim :]
        normal = ~batch.row_is_root[batch.edge_row]
        for message_layer, update_layer, norm_layer in zip(
            self.message, self.node_update, self.node_norm,
        ):
            source = node_tokens[batch.edge_src]
            target = global_tokens[batch.edge_graph].clone()
            target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
            message = message_layer(torch.cat([
                source, target, global_tokens[batch.edge_graph], meta,
            ], dim=1))
            weighted = message * edge_probability.unsqueeze(1)
            incoming = torch.zeros_like(node_tokens)
            incoming_mass = torch.zeros(
                (batch.num_nodes, 1), device=node_tokens.device, dtype=node_tokens.dtype,
            )
            if bool(normal.any()):
                target_node = batch.row_target[batch.edge_row[normal]]
                incoming.index_add_(0, target_node, weighted[normal])
                incoming_mass.index_add_(
                    0, target_node, edge_probability[normal].unsqueeze(1),
                )
                incoming = incoming / incoming_mass.clamp_min(1.0e-6)
            outgoing = torch.zeros_like(node_tokens)
            outgoing.index_add_(0, batch.edge_src, weighted)
            outgoing_mass = torch.zeros_like(incoming_mass)
            outgoing_mass.index_add_(
                0, batch.edge_src, edge_probability.unsqueeze(1),
            )
            outgoing = outgoing / outgoing_mass.clamp_min(1.0e-6)
            node_tokens = norm_layer(node_tokens + update_layer(torch.cat([
                node_tokens,
                incoming,
                outgoing,
                global_tokens[batch.node_graph],
            ], dim=1)))
        source = node_tokens[batch.edge_src]
        target = global_tokens[batch.edge_graph].clone()
        target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
        features = torch.cat([
            source, target, global_tokens[batch.edge_graph], meta,
        ], dim=1)
        return self.forward(features)

    def task_copy(self) -> "FullReactionHead":
        return copy.deepcopy(self)


class FullReactionField(nn.Module):
    """Frozen conditional reference plus a full edge-tangent reaction head."""

    def __init__(self, reference, reaction_head: FullReactionHead):
        super().__init__()
        self.reference = reference
        self.reaction_head = reaction_head
        self.cfg = reference.cfg

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        return self.reference.encode_task_context(context)

    def edge_encoding(self, batch: GraphBatch, sphere, context, t):
        context = self.encode_task_context(context)
        with torch.no_grad():
            probability, _soft, features, nodes, global_tokens = (
                self.reference.reference._encode_edges(batch, sphere, context, t)
            )
        return probability, features, nodes, global_tokens

    def edge_features(self, batch: GraphBatch, sphere, context, t):
        return self.edge_encoding(batch, sphere, context, t)[1]

    def reaction_sphere(self, batch: GraphBatch, sphere, context, t):
        probability, features, nodes, global_tokens = self.edge_encoding(
            batch, sphere, context, t,
        )
        score = self.reaction_head.forward_graph(
            batch, probability, features, nodes, global_tokens,
        )
        return project_sphere_tangent(batch, sphere, score)

    def forward_sphere(self, batch: GraphBatch, sphere, context, t):
        with torch.no_grad():
            base = self.reference.forward_sphere(batch, sphere, context, t)
        return project_sphere_tangent(
            batch,
            sphere,
            base + self.reaction_sphere(batch, sphere, context, t),
        )


def complete_route_residual_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    endpoint_distance: torch.Tensor,
    *,
    inactive_weight: float = 0.05,
    inactive_ratio_limit: float = 0.02,
) -> tuple[torch.Tensor, dict]:
    """Aggregate residual error by complete source-route pair, not by edge."""
    active_rows = torch.as_tensor(active_rows, device=prediction.device, dtype=torch.bool)
    endpoint_distance = torch.as_tensor(
        endpoint_distance, device=prediction.device, dtype=prediction.dtype,
    ).flatten()
    if endpoint_distance.numel() != batch.num_graphs:
        raise ValueError("endpoint distance must contain one value per graph")
    graph_losses = []
    active_losses = []
    inactive_losses = []
    cosines = []
    for graph in range(batch.num_graphs):
        graph_edges = batch.edge_graph == graph
        active_edges = graph_edges & active_rows[batch.edge_row]
        inactive_edges = graph_edges & (~active_rows[batch.edge_row])
        if not bool(active_edges.any()):
            continue
        local_prediction = prediction[active_edges]
        local_target = target[active_edges]
        active_loss = 4.0 * (local_prediction - local_target).square().sum()
        active_loss = active_loss / endpoint_distance[graph].clamp_min(1.0e-6)
        # Use the same route-scale normalization as the active residual.  A
        # per-edge mean hides small drift repeated over hundreds of inactive
        # edges and previously allowed the terminal inactive FR distance to
        # dominate the intended route correction.
        inactive_loss = (
            4.0 * prediction[inactive_edges].square().sum()
            / endpoint_distance[graph].clamp_min(1.0e-6)
            if bool(inactive_edges.any()) else active_loss * 0.0
        )
        inactive_violation = torch.relu(
            inactive_loss - float(inactive_ratio_limit) * active_loss.detach()
        )
        graph_losses.append(
            active_loss
            + float(inactive_weight) * inactive_loss
            + inactive_violation
        )
        active_losses.append(active_loss)
        inactive_losses.append(inactive_loss)
        denominator = local_prediction.norm() * local_target.norm()
        if float(denominator.detach()) > 1.0e-8:
            cosines.append((local_prediction * local_target).sum() / denominator)
    if not graph_losses:
        raise ValueError("complete route loss requires active target rows")
    loss = torch.stack(graph_losses).mean()
    return loss, {
        "loss": float(loss.detach()),
        "active_loss": float(torch.stack(active_losses).mean().detach()),
        "inactive_loss": float(torch.stack(inactive_losses).mean().detach()),
        "inactive_to_active_ratio": float(
            (torch.stack(inactive_losses).mean()
             / torch.stack(active_losses).mean().clamp_min(1.0e-8)).detach()
        ),
        "active_cosine": float(torch.stack(cosines).mean().detach()) if cosines else 0.0,
    }
