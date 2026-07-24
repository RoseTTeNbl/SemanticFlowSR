"""Task-conditioned edge GNN velocity for variable-shape Occam graphs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from ..sr.ops import N_OPS, get_op
from .executor import execute_soft_graph, soft_reachability
from .geometry import probability_to_sphere, project_sphere_tangent
from .spec import GraphBatch, segment_normalize, segment_sum


@dataclass(frozen=True)
class GraphVelocityConfig:
    hidden: int = 64
    probe_count: int = 8
    message_layers: int = 2
    max_layers: int = 8
    reachability_gate: bool = False
    reachability_feature: bool = False
    mobility_min: float = 0.25
    mobility_max: float = 1.0
    reachability_floor: float = 0.1
    semantic_probability_threshold: float = 0.0


@dataclass(frozen=True)
class GraphTaskContext:
    probe_x: torch.Tensor
    probe_y: torch.Tensor
    variable_mask: torch.Tensor
    set_x: torch.Tensor
    set_y: torch.Tensor
    point_mask: torch.Tensor
    task_token: torch.Tensor | None = None
    variable_token: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "GraphTaskContext":
        return GraphTaskContext(
            probe_x=self.probe_x.to(device),
            probe_y=self.probe_y.to(device),
            variable_mask=self.variable_mask.to(device),
            set_x=self.set_x.to(device),
            set_y=self.set_y.to(device),
            point_mask=self.point_mask.to(device),
            task_token=(None if self.task_token is None else self.task_token.to(device)),
            variable_token=(None if self.variable_token is None else self.variable_token.to(device)),
        )

    def with_task_encoding(
        self, task_token: torch.Tensor, variable_token: torch.Tensor,
    ) -> "GraphTaskContext":
        return GraphTaskContext(
            probe_x=self.probe_x,
            probe_y=self.probe_y,
            variable_mask=self.variable_mask,
            set_x=self.set_x,
            set_y=self.set_y,
            point_mask=self.point_mask,
            task_token=task_token,
            variable_token=variable_token,
        )

    def index_select(self, index: torch.Tensor) -> "GraphTaskContext":
        """Expand/reorder already encoded tasks without recomputing the set encoder."""
        index = torch.as_tensor(index, device=self.probe_x.device, dtype=torch.long)
        return GraphTaskContext(
            probe_x=self.probe_x.index_select(0, index),
            probe_y=self.probe_y.index_select(0, index),
            variable_mask=self.variable_mask.index_select(0, index),
            set_x=self.set_x.index_select(0, index),
            set_y=self.set_y.index_select(0, index),
            point_mask=self.point_mask.index_select(0, index),
            task_token=(
                None if self.task_token is None
                else self.task_token.index_select(0, index)
            ),
            variable_token=(
                None if self.variable_token is None
                else self.variable_token.index_select(0, index)
            ),
        )

    @staticmethod
    def from_tasks(
        xs: Sequence[torch.Tensor],
        ys: Sequence[torch.Tensor],
        *,
        probe_count: int = 8,
    ) -> "GraphTaskContext":
        if len(xs) != len(ys) or not xs:
            raise ValueError("task context requires matching non-empty X/y lists")
        probes = max(int(probe_count), 1)
        max_vars = max(int(x.shape[1]) for x in xs)
        px = torch.zeros((len(xs), probes, max_vars), dtype=torch.float32)
        py = torch.zeros((len(xs), probes), dtype=torch.float32)
        mask = torch.zeros((len(xs), max_vars), dtype=torch.bool)
        max_points = max(int(torch.as_tensor(x).shape[0]) for x in xs)
        set_x = torch.zeros((len(xs), max_points, max_vars), dtype=torch.float32)
        set_y = torch.zeros((len(xs), max_points), dtype=torch.float32)
        point_mask = torch.zeros((len(xs), max_points), dtype=torch.bool)
        for idx, (x, y) in enumerate(zip(xs, ys)):
            x = torch.as_tensor(x).float()
            y = torch.as_tensor(y).float().flatten()
            if int(x.shape[0]) != int(y.numel()) or int(x.shape[0]) == 0:
                raise ValueError("each task must have aligned non-empty X/y")
            pick = torch.linspace(0, int(x.shape[0]) - 1, probes).round().long()
            px[idx, :, : int(x.shape[1])] = x[pick]
            py[idx] = y[pick]
            mask[idx, : int(x.shape[1])] = True
            set_x[idx, : int(x.shape[0]), : int(x.shape[1])] = x
            set_y[idx, : int(y.numel())] = y
            point_mask[idx, : int(x.shape[0])] = True
        return GraphTaskContext(px, py, mask, set_x, set_y, point_mask)


class GraphVelocity(nn.Module):
    """Shared variable-shape conditional vector field `v(theta, D, t)`."""

    def __init__(self, cfg: GraphVelocityConfig | None = None):
        super().__init__()
        self.cfg = cfg or GraphVelocityConfig()
        h = int(self.cfg.hidden)
        p = int(self.cfg.probe_count)
        self.curve_encoder = nn.Sequential(nn.Linear(p + 5, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.target_encoder = nn.Sequential(nn.Linear(p + 3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.task_pair_encoder = nn.Sequential(nn.Linear(5, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.task_variable_encoder = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.task_set_encoder = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        # A shared token of the *current probability graph*.  Complete-trace
        # family basins are source-dependent, so every operator/argument/root
        # edge must see the same smooth state fingerprint.  Local message
        # passing alone cannot reliably transmit a low-level source coordinate
        # across a wide graph in two layers.
        self.state_row_encoder = nn.Sequential(
            nn.Linear(8, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
        )
        self.state_set_encoder = nn.Sequential(
            nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h),
        )
        self.curve_norm = nn.LayerNorm(h)
        self.variable_condition_norm = nn.LayerNorm(h)
        self.global_norm = nn.LayerNorm(h)
        self.type_embedding = nn.Embedding(3, h)
        self.layer_embedding = nn.Embedding(int(self.cfg.max_layers) + 2, h)
        self.op_embedding = nn.Embedding(N_OPS + 2, h)
        self.node_fuse = nn.Sequential(nn.Linear(5 * h, h), nn.SiLU(), nn.Linear(h, h))
        # Six structural/probability features plus six local counterfactual
        # semantic features, optionally augmented by exact soft ancestry.
        self.edge_meta_dim = 12 + (2 if bool(self.cfg.reachability_feature) else 0)
        self.message = nn.ModuleList([
            nn.Sequential(nn.Linear(3 * h + self.edge_meta_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
            for _ in range(int(self.cfg.message_layers))
        ])
        self.node_update = nn.ModuleList([
            nn.Sequential(nn.Linear(4 * h, h), nn.SiLU(), nn.Linear(h, h))
            for _ in range(int(self.cfg.message_layers))
        ])
        self.node_norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(int(self.cfg.message_layers))])
        self.edge_head = nn.Sequential(nn.Linear(3 * h + self.edge_meta_dim, h), nn.SiLU(), nn.Linear(h, 1))
        # Zero-initializing this readout blocks gradients into the semantic GNN
        # during the first bridge updates.  A small symmetric initialization
        # keeps the field near zero while allowing graph/task features to learn
        # immediately; legacy checkpoints still restore their stored weights.
        nn.init.normal_(self.edge_head[-1].weight, mean=0.0, std=1.0e-2)
        nn.init.zeros_(self.edge_head[-1].bias)
        # Explicit task/source-node interaction.  The old edge head received
        # the task token only as one concatenated feature and could ignore it;
        # this direct branch gives new reference training a conditional edge
        # response path while remaining compatible with old checkpoints.
        self.condition_edge_head = nn.Sequential(
            nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1),
        )
        nn.init.normal_(self.condition_edge_head[-1].weight, mean=0.0, std=1.0e-2)
        nn.init.zeros_(self.condition_edge_head[-1].bias)

    def forward(
        self,
        batch: GraphBatch,
        edge_prob: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
    ) -> torch.Tensor:
        if int(edge_prob.numel()) != batch.num_edges:
            raise ValueError("edge probability shape does not match graph batch")
        if int(context.probe_x.shape[0]) != batch.num_graphs:
            raise ValueError("task context graph count mismatch")
        if int(context.probe_x.shape[1]) != int(self.cfg.probe_count):
            raise ValueError("task context probe count does not match model")
        edge_prob = segment_normalize(edge_prob, batch.edge_row, batch.num_rows)
        sphere = probability_to_sphere(batch, edge_prob)
        sphere_velocity = self.forward_sphere(batch, sphere, context, t)
        return 2.0 * sphere * sphere_velocity

    def forward_sphere(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
    ) -> torch.Tensor:
        if int(sphere.numel()) != batch.num_edges:
            raise ValueError("sphere state shape does not match graph batch")
        context = self.encode_task_context(context)
        edge_prob, _soft, edge_features, _node_tokens, _global_tokens = self._encode_edges(batch, sphere, context, t)
        score = self.edge_head(edge_features).squeeze(1)
        source_nodes = edge_features[:, : self.cfg.hidden]
        # Keep the task condition separate from the LayerNorm'ed graph token.
        # The latter mixes target statistics and current graph state; using it
        # here made the explicit condition branch almost invariant under D.
        if context.task_token is None:
            raise RuntimeError("encoded task context is missing task_token")
        task_nodes = context.task_token[batch.edge_graph]
        score = score + self.condition_edge_head(
            torch.cat([source_nodes, task_nodes], dim=1)
        ).squeeze(1)
        row_gate = None
        if bool(self.cfg.reachability_gate):
            _, reachability = soft_reachability(batch, edge_prob)
            # A hard reachability mask is self-defeating at the diffuse source:
            # rows needed by a future deep route can initially have tiny mass.
            # Keep a positive mobility floor so the conditional field can open
            # those routes, while suppressing drift in unsupported branches.
            floor = float(self.cfg.reachability_floor)
            row_gate = floor + (1.0 - floor) * reachability
        return project_sphere_tangent(batch, sphere, score, row_gate=row_gate)

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        """Encode the fixed point-set condition once and cache it for an ODE rollout."""
        if context.task_token is not None and context.variable_token is not None:
            return context
        x = context.set_x
        y = context.set_y
        point = context.point_mask.to(x.dtype)
        variables = context.variable_mask.to(x.dtype)
        point_count = point.sum(dim=1, keepdim=True).clamp_min(1.0)
        x_mean = (x * point.unsqueeze(2)).sum(dim=1) / point_count
        x_centered = x - x_mean.unsqueeze(1)
        x_var = (x_centered.square() * point.unsqueeze(2)).sum(dim=1) / point_count
        x_norm = x_centered / x_var.clamp_min(1.0e-6).sqrt().unsqueeze(1)
        y_mean = (y * point).sum(dim=1, keepdim=True) / point_count
        y_centered = y - y_mean
        y_var = (y_centered.square() * point).sum(dim=1, keepdim=True) / point_count
        y_norm = y_centered / y_var.clamp_min(1.0e-6).sqrt()
        pair_mask = point.unsqueeze(2) * variables.unsqueeze(1)
        y_expand = y_norm.unsqueeze(2).expand_as(x_norm)
        pair_features = torch.stack([
            x_norm,
            y_expand,
            x_norm * y_expand,
            (x_norm - y_expand).abs(),
            pair_mask,
        ], dim=3)
        pair_token = self.task_pair_encoder(pair_features.reshape(-1, 5)).reshape(
            *pair_features.shape[:3], -1,
        )
        pair_token = pair_token * pair_mask.unsqueeze(3)
        variable_mean = pair_token.sum(dim=1) / point_count.unsqueeze(2)
        masked_points = pair_token.masked_fill(~context.point_mask.unsqueeze(2).unsqueeze(3), -torch.inf)
        variable_max = masked_points.max(dim=1).values
        variable_max = torch.where(
            torch.isfinite(variable_max), variable_max, torch.zeros_like(variable_max),
        )
        variable_token = self.task_variable_encoder(torch.cat([variable_mean, variable_max], dim=2))
        variable_token = variable_token * variables.unsqueeze(2)
        variable_count = variables.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_mean = variable_token.sum(dim=1) / variable_count
        masked_variables = variable_token.masked_fill(~context.variable_mask.unsqueeze(2), -torch.inf)
        global_max = masked_variables.max(dim=1).values
        global_max = torch.where(torch.isfinite(global_max), global_max, torch.zeros_like(global_max))
        task_token = self.task_set_encoder(torch.cat([global_mean, global_max], dim=1))
        return context.with_task_encoding(task_token, variable_token)

    def _encode_edges(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
    ):
        edge_prob = segment_normalize(sphere.square(), batch.edge_row, batch.num_rows)
        soft = execute_soft_graph(
            batch, edge_prob, context.probe_x, context.variable_mask,
            probability_threshold=float(self.cfg.semantic_probability_threshold),
        )
        y = context.probe_y.to(edge_prob.device, edge_prob.dtype)
        if context.task_token is None or context.variable_token is None:
            raise RuntimeError("task context must be encoded before graph execution")
        state_token = self._state_token(batch, edge_prob)
        node_tokens, global_tokens = self._node_tokens(
            batch, soft.node_values, y, context.task_token, context.variable_token,
            state_token,
        )
        meta = self._edge_meta(batch, edge_prob, soft, y, t)
        for message_layer, update_layer, norm_layer in zip(self.message, self.node_update, self.node_norm):
            src = node_tokens[batch.edge_src]
            target_graph = global_tokens[batch.edge_graph]
            target = target_graph.clone()
            normal = ~batch.row_is_root[batch.edge_row]
            target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
            edge_global = global_tokens[batch.edge_graph]
            msg = message_layer(torch.cat([src, target, edge_global, meta], dim=1))
            weighted = msg * edge_prob.unsqueeze(1)
            if bool(normal.any()):
                incoming_index = batch.row_target[batch.edge_row[normal]]
                incoming = segment_sum(
                    weighted[normal], incoming_index, batch.num_nodes,
                )
                incoming_mass = segment_sum(
                    edge_prob[normal].unsqueeze(1), incoming_index, batch.num_nodes,
                )
                incoming = incoming / incoming_mass.clamp_min(1.0e-6)
            else:
                incoming = torch.zeros_like(node_tokens)
            outgoing = segment_sum(weighted, batch.edge_src, batch.num_nodes)
            outgoing_mass = segment_sum(
                edge_prob.unsqueeze(1), batch.edge_src, batch.num_nodes,
            )
            outgoing = outgoing / outgoing_mass.clamp_min(1.0e-6)
            node_tokens = norm_layer(node_tokens + update_layer(torch.cat([
                node_tokens,
                incoming,
                outgoing,
                global_tokens[batch.node_graph],
            ], dim=1)))
        src = node_tokens[batch.edge_src]
        target = global_tokens[batch.edge_graph].clone()
        normal = ~batch.row_is_root[batch.edge_row]
        target[normal] = node_tokens[batch.row_target[batch.edge_row[normal]]]
        features = torch.cat([src, target, global_tokens[batch.edge_graph], meta], dim=1)
        return edge_prob, soft, features, node_tokens, global_tokens


    def _node_tokens(
        self,
        batch: GraphBatch,
        node_values: torch.Tensor,
        y: torch.Tensor,
        task_token: torch.Tensor,
        variable_token: torch.Tensor,
        state_token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        curves = node_values.transpose(0, 1)
        graph_y_mean = y.mean(dim=1, keepdim=True)
        graph_y_std = y.std(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-6)
        graph_y_norm = ((y - graph_y_mean) / graph_y_std).clamp(-10.0, 10.0)
        y_mean_feature = torch.sign(graph_y_mean) * torch.log1p(graph_y_mean.abs())
        y_std_feature = torch.log1p(graph_y_std)
        target_stats = torch.cat([
            graph_y_norm,
            y_mean_feature,
            y_std_feature,
            torch.isfinite(y).all(dim=1, keepdim=True).to(y.dtype),
        ], dim=1)
        target = self.target_encoder(target_stats)
        means = curves.mean(dim=1, keepdim=True)
        stds = curves.std(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-6)
        normalized = ((curves - means) / stds).clamp(-10.0, 10.0)
        node_y = y[batch.node_graph]
        y_mean = node_y.mean(dim=1, keepdim=True)
        y_std = node_y.std(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-6)
        y_norm = (node_y - y_mean) / y_std
        corr = (normalized * y_norm).mean(dim=1, keepdim=True)
        nmse = ((curves - node_y).square().mean(dim=1, keepdim=True) / node_y.var(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-6)).clamp(max=1.0e6)
        finite = torch.isfinite(curves).all(dim=1, keepdim=True).to(curves.dtype)
        mean_feature = torch.sign(means) * torch.log1p(means.abs())
        std_feature = torch.log1p(stds)
        nmse_feature = torch.log1p(nmse)
        curve_token = self.curve_norm(self.curve_encoder(torch.cat([
            normalized, mean_feature, std_feature, corr, nmse_feature, finite,
        ], dim=1)))
        variable_mask = batch.node_type == 0
        local_node = torch.arange(batch.num_nodes, device=curves.device) - batch.graph_node_ptr[batch.node_graph]
        curve_token = curve_token.clone()
        curve_token[variable_mask] = self.variable_condition_norm(
            curve_token[variable_mask]
            + variable_token[batch.node_graph[variable_mask], local_node[variable_mask]],
        )
        variable_sum = segment_sum(
            curve_token[variable_mask], batch.node_graph[variable_mask], batch.num_graphs,
        )
        variable_count = torch.bincount(batch.node_graph[variable_mask], minlength=batch.num_graphs).to(curves.dtype).clamp_min(1.0).unsqueeze(1)
        variable_mean = variable_sum / variable_count
        global_token = self.global_norm(target + variable_mean + task_token + state_token)
        op_index = torch.where(
            batch.node_primitive == -2,
            torch.ones_like(batch.node_primitive),
            torch.where(batch.node_primitive < 0, torch.zeros_like(batch.node_primitive), batch.node_primitive + 2),
        )
        layer_index = (batch.node_layer + 1).clamp(0, int(self.cfg.max_layers) + 1)
        node = self.node_fuse(torch.cat([
            curve_token,
            self.type_embedding(batch.node_type),
            self.layer_embedding(layer_index),
            self.op_embedding(op_index),
            global_token[batch.node_graph],
        ], dim=1))
        return node, global_token

    def _state_token(self, batch: GraphBatch, edge_prob: torch.Tensor) -> torch.Tensor:
        """Permutation-stable graph-level summary of the current simplex state."""
        row_count = batch.num_rows
        edge_begin = batch.row_ptr[batch.edge_row]
        edge_width = (batch.row_ptr[batch.edge_row + 1] - edge_begin).clamp_min(1)
        local_edge = torch.arange(batch.num_edges, device=edge_prob.device) - edge_begin
        position = local_edge.to(edge_prob.dtype) / (edge_width - 1).clamp_min(1).to(edge_prob.dtype)
        expected = segment_sum(edge_prob * position, batch.edge_row, row_count)
        variance = segment_sum(
            edge_prob * (position - expected[batch.edge_row]).square(),
            batch.edge_row,
            row_count,
        )
        entropy = -segment_sum(
            edge_prob * edge_prob.clamp_min(1.0e-12).log(),
            batch.edge_row,
            row_count,
        )
        maximum = torch.full(
            (row_count,), -torch.inf, device=edge_prob.device, dtype=edge_prob.dtype,
        )
        maximum.scatter_reduce_(
            0, batch.edge_row, edge_prob, reduce="amax", include_self=True,
        )
        local_row = torch.arange(row_count, device=edge_prob.device) - batch.graph_row_ptr[batch.row_graph]
        graph_rows = (
            batch.graph_row_ptr[batch.row_graph + 1] - batch.graph_row_ptr[batch.row_graph]
        ).clamp_min(1)
        row_position = local_row.to(edge_prob.dtype) / (graph_rows - 1).clamp_min(1).to(edge_prob.dtype)
        layer = batch.row_layer.to(edge_prob.dtype) / max(int(self.cfg.max_layers), 1)
        features = torch.stack([
            expected,
            variance,
            entropy,
            maximum,
            row_position,
            layer,
            batch.row_slot.to(edge_prob.dtype),
            batch.row_is_root.to(edge_prob.dtype),
        ], dim=1)
        row_token = self.state_row_encoder(features)
        graph_sum = segment_sum(row_token, batch.row_graph, batch.num_graphs)
        counts = torch.bincount(
            batch.row_graph, minlength=batch.num_graphs,
        ).to(row_token.dtype).clamp_min(1.0).unsqueeze(1)
        graph_mean = graph_sum / counts
        graph_max = torch.full_like(graph_sum, -torch.inf)
        graph_max.scatter_reduce_(
            0,
            batch.row_graph.unsqueeze(1).expand_as(row_token),
            row_token,
            reduce="amax",
            include_self=True,
        )
        graph_max = torch.where(torch.isfinite(graph_max), graph_max, torch.zeros_like(graph_max))
        return self.state_set_encoder(torch.cat([graph_mean, graph_max], dim=1))

    def _edge_meta(self, batch: GraphBatch, edge_prob: torch.Tensor, soft, y: torch.Tensor, t) -> torch.Tensor:
        entropy = -segment_sum(edge_prob * edge_prob.clamp_min(1.0e-12).log(), batch.edge_row, batch.num_rows)
        tt = torch.as_tensor(t, device=edge_prob.device, dtype=edge_prob.dtype).flatten()
        if int(tt.numel()) == 1:
            edge_time = tt.expand_as(edge_prob)
        elif int(tt.numel()) == batch.num_graphs:
            edge_time = tt[batch.edge_graph]
        else:
            raise ValueError("velocity time must be scalar or contain one value per graph")
        structural = torch.stack([
            edge_prob,
            edge_prob.clamp_min(1.0e-12).log(),
            entropy[batch.edge_row],
            batch.row_slot[batch.edge_row].to(edge_prob.dtype),
            batch.row_is_root[batch.edge_row].to(edge_prob.dtype),
            edge_time,
        ], dim=1)
        candidate = self._candidate_edge_curves(batch, soft)
        edge_y = y[batch.edge_graph].transpose(0, 1)
        mean = candidate.mean(dim=0)
        scale = candidate.std(dim=0, unbiased=False).clamp_min(1.0e-6)
        normalized = (candidate - mean.unsqueeze(0)) / scale.unsqueeze(0)
        y_mean = edge_y.mean(dim=0)
        y_scale = edge_y.std(dim=0, unbiased=False).clamp_min(1.0e-6)
        y_normalized = (edge_y - y_mean.unsqueeze(0)) / y_scale.unsqueeze(0)
        corr = (normalized * y_normalized).mean(dim=0).clamp(-1.0, 1.0)
        affine_error = (1.0 - corr.square()).clamp(0.0, 1.0)
        current_target = soft.root_values[:, batch.edge_graph].clone()
        normal = ~batch.row_is_root[batch.edge_row]
        if bool(normal.any()):
            current_target[:, normal] = soft.node_values[:, batch.row_target[batch.edge_row[normal]]]
        # The exact zero case is common for the currently selected edge.  A
        # bare sqrt has an infinite derivative there and poisoned the first
        # SDDS update even though every forward value was finite.
        delta = ((candidate - current_target).square().mean(dim=0) + 1.0e-8).sqrt()
        finite = torch.isfinite(candidate).all(dim=0).to(edge_prob.dtype)
        mean_feature = torch.nan_to_num(mean, nan=0.0, posinf=1.0e6, neginf=-1.0e6).clamp(-1.0e6, 1.0e6)
        scale_feature = torch.nan_to_num(scale, nan=1.0, posinf=1.0e6).clamp(0.0, 1.0e6)
        delta_feature = torch.nan_to_num(delta, nan=1.0e6, posinf=1.0e6).clamp(0.0, 1.0e6)
        semantic = torch.stack([
            torch.sign(mean_feature) * torch.log1p(mean_feature.abs()),
            torch.log1p(scale_feature),
            torch.nan_to_num(corr, nan=0.0),
            torch.nan_to_num(affine_error, nan=1.0),
            torch.log1p(delta_feature),
            finite,
        ], dim=1)
        parts = [structural, semantic]
        if bool(self.cfg.reachability_feature):
            node_reach, row_reach = soft_reachability(batch, edge_prob)
            parts.append(torch.stack([
                row_reach[batch.edge_row],
                node_reach[batch.edge_src],
            ], dim=1))
        return torch.cat(parts, dim=1)

    def _candidate_edge_curves(self, batch: GraphBatch, soft) -> torch.Tensor:
        """Low-cost semantic output if each candidate edge were selected."""
        source = soft.node_values[:, batch.edge_src]
        candidate = source.clone()
        normal = ~batch.row_is_root[batch.edge_row]
        if not bool(normal.any()):
            return candidate
        normal_edges = torch.nonzero(normal, as_tuple=False).flatten()
        target_nodes = batch.row_target[batch.edge_row[normal_edges]]
        primitives = batch.node_primitive[target_nodes]
        slots = batch.row_slot[batch.edge_row[normal_edges]]
        for primitive in torch.unique(primitives).tolist():
            primitive_mask = primitives == int(primitive)
            chosen = normal_edges[primitive_mask]
            if int(primitive) == -2:
                candidate = candidate.index_copy(1, chosen, source[:, chosen])
                continue
            op = get_op(int(primitive))
            if op.arity == 1:
                value = op.fn(source[:, chosen])
            else:
                target = batch.row_target[batch.edge_row[chosen]]
                rows = batch.node_arg_rows[target]
                slot = slots[primitive_mask]
                other_row = torch.where(slot == 0, rows[:, 1], rows[:, 0])
                other = soft.row_arguments[:, other_row]
                left = op.fn(source[:, chosen], other)
                right = op.fn(other, source[:, chosen])
                value = torch.where(slot.unsqueeze(0) == 0, left, right)
            value = torch.nan_to_num(
                value, nan=0.0, posinf=1.0e6, neginf=-1.0e6,
            ).clamp(-1.0e6, 1.0e6)
            candidate = candidate.index_copy(1, chosen, value)
        return candidate
