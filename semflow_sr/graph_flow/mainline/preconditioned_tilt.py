"""WarpGrad-style PSD Fisher preconditioning for semantic task scores."""
from __future__ import annotations

from dataclasses import replace
import math

import torch
from torch import nn

from ..geometry import project_sphere_tangent
from ..executor import soft_reachability
from ..model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from ..spec import GraphBatch, segment_sum


MAINLINE_ALGORITHM = "semantic_preconditioned_rlfm"


def time_gate_matrix(t, graph_count: int, channels: int, *, device, dtype):
    """Low-dimensional generation-time basis for task reaction coefficients."""
    channels = int(channels)
    if channels not in (1, 2):
        raise ValueError("reaction time channels must be 1 or 2")
    value = torch.as_tensor(t, device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.expand(int(graph_count))
    value = value.flatten()
    if value.numel() != int(graph_count):
        raise ValueError("one generation time is required per graph")
    if channels == 1:
        return torch.ones((int(graph_count), 1), device=device, dtype=dtype)
    value = value.clamp(0.0, 1.0)
    return torch.stack([1.0 - value, value], dim=1)


def expand_time_basis(batch: GraphBatch, basis: torch.Tensor, t, channels: int):
    """Expand B(q,D,t) with a tiny deterministic time basis."""
    gates = time_gate_matrix(
        t, batch.num_graphs, channels, device=basis.device, dtype=basis.dtype,
    )[batch.edge_graph]
    return (basis[:, :, None] * gates[:, None, :]).permute(0, 2, 1).reshape(
        basis.shape[0], int(channels) * basis.shape[1],
    )


def orthonormalize_fisher_basis(
    batch: GraphBatch,
    basis: torch.Tensor,
    *,
    epsilon: float = 1.0e-4,
) -> torch.Tensor:
    """Fix the scale/rotation gauge of a low-rank sphere-tangent frame.

    Without this constraint ``B`` and the task coefficient have a bilinear
    zero-scale solution: ridge regression shrinks the coefficient when the
    learned columns are small, while the meta loss receives almost no gradient
    to grow those columns.  A per-graph Fisher-orthonormal frame makes the
    projected coefficient identifiable and leaves only the intended rotation
    freedom inside the shared response subspace.
    """
    if basis.ndim != 2 or int(basis.shape[0]) != batch.num_edges:
        raise ValueError("basis must have shape [num_edges, rank]")
    output = torch.empty_like(basis)
    rank = int(basis.shape[1])
    eye = torch.eye(rank, dtype=basis.dtype, device=basis.device)
    for graph in range(batch.num_graphs):
        mask = batch.edge_graph == graph
        local = basis[mask]
        gram = 4.0 * local.transpose(0, 1) @ local + float(epsilon) * eye
        eigenvalue, eigenvector = torch.linalg.eigh(gram)
        inverse_root = eigenvector @ torch.diag(
            eigenvalue.clamp_min(float(epsilon)).rsqrt()
        ) @ eigenvector.transpose(0, 1)
        output[mask] = local @ inverse_root
    return output


class SharedTangentBasis(nn.Module):
    """Task-independent Fisher tangent basis for endpoint-tilt projection."""

    def __init__(
        self,
        cfg: GraphVelocityConfig | None = None,
        *,
        rank: int = 8,
        message_layers: int | None = None,
        explicit_features: bool = False,
        task_conditioned: bool = False,
        downstream_features: bool = False,
    ):
        super().__init__()
        base_cfg = cfg or GraphVelocityConfig()
        self.cfg = replace(
            base_cfg,
            message_layers=(
                int(base_cfg.message_layers)
                if message_layers is None
                else int(message_layers)
            ),
        )
        self.rank = int(rank)
        self.explicit_features = bool(explicit_features)
        self.task_conditioned = bool(task_conditioned)
        self.downstream_features = bool(downstream_features)
        if self.rank <= 0:
            raise ValueError("shared tangent basis rank must be positive")
        self.geometry = GraphVelocity(self.cfg)
        # Four explicit state/ancestry features keep the source basin visible to
        # every edge after graph-level pooling: anchor-row expected coordinate,
        # anchor entropy, row reachability and candidate-source reachability.
        feature_dim = 3 * int(self.cfg.hidden) + int(self.geometry.edge_meta_dim)
        if self.explicit_features:
            feature_dim += 4
        if self.downstream_features:
            feature_dim += 3
        self.basis_head = nn.Sequential(
            nn.Linear(feature_dim, int(self.cfg.hidden)), nn.SiLU(),
            nn.Linear(int(self.cfg.hidden), self.rank),
        )

    def encode_context(self, context: GraphTaskContext) -> GraphTaskContext:
        # Reward still determines the task coefficient. The shared response
        # frame is allowed to read D so it can express how a source-state edge
        # affects the target semantics; this is not an endpoint planner.
        if self.task_conditioned:
            return self.geometry.encode_task_context(context)
        zero_target = GraphTaskContext(
            probe_x=context.probe_x,
            probe_y=torch.zeros_like(context.probe_y),
            variable_mask=context.variable_mask,
            set_x=context.set_x,
            set_y=torch.zeros_like(context.set_y),
            point_mask=context.point_mask,
        )
        return self.geometry.encode_task_context(zero_target)

    def forward(self, batch: GraphBatch, sphere, context, t):
        context = self.encode_context(context)
        probability, soft, features, _nodes, _global = self.geometry._encode_edges(
            batch, sphere, context, t,
        )
        node_reachability = row_reachability = None
        if self.explicit_features:
            edge_begin = batch.row_ptr[batch.edge_row]
            edge_width = (batch.row_ptr[batch.edge_row + 1] - edge_begin).clamp_min(1)
            local_edge = torch.arange(batch.num_edges, device=probability.device) - edge_begin
            position = local_edge.to(probability.dtype) / (
                edge_width - 1
            ).clamp_min(1).to(probability.dtype)
            expected = segment_sum(
                probability * position, batch.edge_row, batch.num_rows,
            )
            entropy = -segment_sum(
                probability * probability.clamp_min(1.0e-12).log(),
                batch.edge_row,
                batch.num_rows,
            )
            anchor_rows = batch.graph_row_ptr[:-1]
            anchor_expected = expected[anchor_rows][batch.edge_graph]
            anchor_entropy = entropy[anchor_rows][batch.edge_graph]
            node_reachability, row_reachability = soft_reachability(batch, probability)
            explicit = torch.stack([
                anchor_expected,
                anchor_entropy,
                row_reachability[batch.edge_row],
                node_reachability[batch.edge_src],
            ], dim=1)
            features = torch.cat([features, explicit], dim=1)
        if self.downstream_features:
            if row_reachability is None:
                node_reachability, row_reachability = soft_reachability(batch, probability)
            candidate = self.geometry._candidate_edge_curves(batch, soft)
            current_target = soft.root_values[:, batch.edge_graph].clone()
            normal = ~batch.row_is_root[batch.edge_row]
            if bool(normal.any()):
                current_target[:, normal] = soft.node_values[
                    :, batch.row_target[batch.edge_row[normal]]
                ]
            root = soft.root_values[:, batch.edge_graph]
            consequence = root + row_reachability[batch.edge_row].unsqueeze(0) * (
                candidate - current_target
            )
            edge_y = context.probe_y[batch.edge_graph].transpose(0, 1).to(consequence)

            def affine_error(curve):
                centered = curve - curve.mean(dim=0, keepdim=True)
                target = edge_y - edge_y.mean(dim=0, keepdim=True)
                scale = centered.square().mean(dim=0).sqrt().clamp_min(1.0e-6)
                target_scale = target.square().mean(dim=0).sqrt().clamp_min(1.0e-6)
                correlation = (
                    centered * target
                ).mean(dim=0) / (scale * target_scale)
                return (1.0 - correlation.clamp(-1.0, 1.0).square()).clamp(0.0, 1.0)

            current_error = affine_error(root)
            consequence_error = affine_error(consequence)
            downstream = torch.stack([
                current_error,
                consequence_error,
                current_error - consequence_error,
            ], dim=1)
            features = torch.cat([features, downstream], dim=1)
        ambient = self.basis_head(features)
        tangent = torch.stack([
            project_sphere_tangent(batch, sphere, ambient[:, column])
            for column in range(self.rank)
        ], dim=1)
        return orthonormalize_fisher_basis(batch, tangent)


def centered_reward_tilt(
    reward: torch.Tensor, beta: float,
) -> tuple[torch.Tensor, float]:
    """Return K*(softmax(beta*R)-1/K) and the normalized ESS."""
    reward = torch.as_tensor(reward, dtype=torch.float32).flatten().clamp(-1.0, 1.0)
    if reward.numel() == 0:
        raise ValueError("reward tilt requires a non-empty population")
    weight = torch.softmax(float(beta) * reward, dim=0)
    tilt = float(reward.numel()) * weight - 1.0
    ess_ratio = float(1.0 / weight.square().sum().clamp_min(1.0e-8) / reward.numel())
    return tilt, ess_ratio


def solve_projected_coefficient(
    batch: GraphBatch,
    basis: torch.Tensor,
    residual: torch.Tensor,
    active_rows: torch.Tensor,
    reward: torch.Tensor,
    *,
    beta: float = 2.0,
    ridge: float = 1.0e-3,
    graph_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Project centered endpoint tilt residuals onto a shared tangent basis."""
    if graph_indices is None:
        graph_indices = torch.arange(batch.num_graphs, device=basis.device)
    graph_indices = torch.as_tensor(graph_indices, device=basis.device, dtype=torch.long)
    reward = torch.as_tensor(reward, device=basis.device, dtype=basis.dtype)[graph_indices]
    weight = torch.softmax(float(beta) * reward, dim=0)
    tilt = float(reward.numel()) * weight - 1.0
    ess_ratio = float(
        1.0 / weight.detach().square().sum().clamp_min(1.0e-8)
        / reward.numel()
    )
    tilt = tilt.to(basis)
    rank = int(basis.shape[1])
    gram = float(ridge) * torch.eye(rank, device=basis.device, dtype=basis.dtype)
    rhs = torch.zeros(rank, device=basis.device, dtype=basis.dtype)
    active_rows = torch.as_tensor(active_rows, device=basis.device, dtype=torch.bool)
    for local, graph in enumerate(graph_indices.tolist()):
        edge_mask = (batch.edge_graph == int(graph)) & active_rows[batch.edge_row]
        local_basis = basis[edge_mask]
        local_residual = residual[edge_mask]
        if local_basis.numel() == 0:
            continue
        # The finite endpoint tilt changes both the first and second moments.
        # Keep the centered RHS (so equal rewards imply zero correction), but
        # use the tilted Fisher Gram rather than the old uniform projection.
        gram = gram + 4.0 * weight[local] * (
            local_basis.transpose(0, 1) @ local_basis
        )
        rhs = rhs + 4.0 * tilt[local] * (local_basis.transpose(0, 1) @ local_residual) / len(graph_indices)
    coefficient = torch.linalg.solve(gram, rhs)
    return coefficient, {
        "ess_ratio": ess_ratio,
        "coefficient_norm": float(coefficient.detach().norm().cpu()),
        "reward_variance": float(reward.detach().var(unbiased=False).cpu()),
    }


def solve_bridge_delta_coefficient(
    batch: GraphBatch,
    basis: torch.Tensor,
    bridge_delta: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    ridge: float = 1.0e-3,
    inactive_weight: float = 0.05,
    graph_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Project a finite source-key endpoint-tilt bridge variation onto B."""
    if graph_indices is None:
        graph_indices = torch.arange(batch.num_graphs, device=basis.device)
    graph_indices = torch.as_tensor(graph_indices, device=basis.device, dtype=torch.long)
    active_rows = torch.as_tensor(active_rows, device=basis.device, dtype=torch.bool)
    rank = int(basis.shape[1])
    gram = float(ridge) * torch.eye(rank, device=basis.device, dtype=basis.dtype)
    rhs = torch.zeros(rank, device=basis.device, dtype=basis.dtype)
    target_norm = []
    for graph in graph_indices.tolist():
        graph_edges = batch.edge_graph == int(graph)
        active_edges = graph_edges & active_rows[batch.edge_row]
        inactive_edges = graph_edges & (~active_rows[batch.edge_row])
        active_basis = basis[active_edges]
        active_target = bridge_delta[active_edges]
        if active_basis.numel() == 0:
            continue
        active_count = max(int(active_edges.sum()), 1)
        graph_gram = (
            active_basis.transpose(0, 1) @ active_basis
        ) / active_count
        if bool(inactive_edges.any()) and float(inactive_weight) > 0.0:
            inactive_basis = basis[inactive_edges]
            graph_gram = graph_gram + float(inactive_weight) * (
                inactive_basis.transpose(0, 1) @ inactive_basis
            ) / max(int(inactive_edges.sum()), 1)
        gram = gram + 4.0 * graph_gram / max(len(graph_indices), 1)
        rhs = rhs + 4.0 * (
            active_basis.transpose(0, 1) @ active_target
        ) / active_count / max(len(graph_indices), 1)
        target_norm.append(active_target.square().mean().sqrt())
    coefficient = torch.linalg.solve(gram, rhs)
    return coefficient, {
        "coefficient_norm": float(coefficient.detach().norm().cpu()),
        "bridge_delta_rms": float(
            torch.stack(target_norm).mean().detach().cpu()
        ) if target_norm else 0.0,
    }


class CoefficientReactionField(nn.Module):
    """Frozen reference plus a shared tangent basis with task coefficients."""

    def __init__(
        self,
        reference,
        basis: SharedTangentBasis,
        coefficient: torch.Tensor,
        *,
        time_channels: int = 1,
    ):
        super().__init__()
        self.reference = reference
        self.basis = basis
        self.time_channels = int(time_channels)
        coefficient = torch.as_tensor(coefficient).float().flatten()
        if coefficient.numel() != self.time_channels * self.basis.rank:
            raise ValueError("reaction coefficient does not match rank and time channels")
        self.register_buffer("coefficient", coefficient)
        self.cfg = reference.cfg

    def encode_task_context(self, context):
        return context

    def forward_sphere(self, batch, sphere, context, t):
        with torch.no_grad():
            base = self.reference.forward_sphere(batch, sphere, context, t)
        tangent_basis = self.basis(batch, sphere, context, t)
        tangent_basis = expand_time_basis(
            batch, tangent_basis, t, self.time_channels,
        )
        return project_sphere_tangent(
            batch, sphere, base + tangent_basis @ self.coefficient.to(tangent_basis),
        )


class FisherPreconditioner(nn.Module):
    """Shared low-rank-plus-identity PSD operator on sphere tangents."""

    def __init__(self, cfg: GraphVelocityConfig | None = None, *, rank: int = 8, identity: float = 0.1):
        super().__init__()
        self.cfg = cfg or GraphVelocityConfig()
        self.rank = int(rank)
        self.identity = float(identity)
        if self.rank <= 0 or self.identity <= 0.0:
            raise ValueError("Fisher preconditioner needs positive rank and identity floor")
        self.geometry = GraphVelocity(self.cfg)
        feature_dim = 3 * int(self.cfg.hidden) + int(self.geometry.edge_meta_dim)
        self.basis_head = nn.Sequential(
            nn.Linear(feature_dim, int(self.cfg.hidden)), nn.SiLU(),
            nn.Linear(int(self.cfg.hidden), self.rank),
        )

    def encode_task_context(self, context: GraphTaskContext) -> GraphTaskContext:
        # The shared geometry may read X and the current graph. Task reward enters
        # only through the explicit score supplied to ``forward``.
        zero_target = GraphTaskContext(
            probe_x=context.probe_x,
            probe_y=torch.zeros_like(context.probe_y),
            variable_mask=context.variable_mask,
            set_x=context.set_x,
            set_y=torch.zeros_like(context.set_y),
            point_mask=context.point_mask,
        )
        return self.geometry.encode_task_context(zero_target)

    def basis(self, batch: GraphBatch, sphere, context, t):
        context = self.encode_task_context(context)
        _probability, _soft, features, _nodes, _global = self.geometry._encode_edges(
            batch, sphere, context, t,
        )
        ambient = self.basis_head(features)
        return torch.stack([
            project_sphere_tangent(batch, sphere, ambient[:, column])
            for column in range(self.rank)
        ], dim=1)

    def forward(self, batch: GraphBatch, sphere, context, t, task_score):
        score = project_sphere_tangent(batch, sphere, task_score)
        basis = self.basis(batch, sphere, context, t)
        coefficient = segment_sum(
            4.0 * basis * score[:, None], batch.edge_graph, batch.num_graphs,
        )
        low_rank = (basis * coefficient[batch.edge_graph]).sum(dim=1)
        return project_sphere_tangent(
            batch, sphere, self.identity * score + low_rank,
        )

    def quadratic_form(self, batch: GraphBatch, sphere, context, t, task_score):
        output = self.forward(batch, sphere, context, t, task_score)
        return segment_sum(4.0 * task_score * output, batch.edge_graph, batch.num_graphs)


class PreconditionedReferenceField(nn.Module):
    """Frozen structural reference plus a task-score preconditioned correction."""

    def __init__(self, reference, critic, preconditioner, active_rows=None):
        super().__init__()
        self.reference = reference
        self.critic = critic
        self.preconditioner = preconditioner
        self.active_rows = active_rows
        self.cfg = reference.cfg

    def encode_task_context(self, context):
        return context

    def forward_sphere(self, batch, sphere, context, t):
        with torch.no_grad():
            base = self.reference.forward_sphere(batch, sphere, context, t)
            task_score = self.critic.forward_sphere_score(
                batch, sphere, context, t, self.active_rows,
            )
        return base + self.preconditioner(batch, sphere, context, t, task_score)


def complete_bridge_residual_loss(
    batch: GraphBatch,
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    inactive_weight: float = 0.05,
):
    row_error = segment_sum(4.0 * (prediction - target).square(), batch.edge_row, batch.num_rows)
    active = torch.as_tensor(active_rows, device=row_error.device, dtype=torch.bool)
    inactive = ~active
    active_sum = segment_sum(row_error * active, batch.row_graph, batch.num_graphs)
    active_count = segment_sum(active.to(row_error.dtype), batch.row_graph, batch.num_graphs)
    inactive_sum = segment_sum(row_error * inactive, batch.row_graph, batch.num_graphs)
    inactive_count = segment_sum(inactive.to(row_error.dtype), batch.row_graph, batch.num_graphs)
    active_loss = active_sum / active_count.clamp_min(1.0)
    inactive_loss = inactive_sum / inactive_count.clamp_min(1.0)
    loss = (active_loss + float(inactive_weight) * inactive_loss).mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "active_loss": float(active_loss.mean().detach().cpu()),
        "inactive_loss": float(inactive_loss.mean().detach().cpu()),
    }


class TaskLocalRankAdapter(nn.Module):
    """Zero-initialized rank-r PSD task adapter shared by all source particles."""

    def __init__(self, num_edges: int, *, rank: int = 4, identity: float = 0.1):
        super().__init__()
        self.num_edges = int(num_edges)
        self.rank = int(rank)
        self.identity = float(identity)
        if self.identity <= 0.0:
            raise ValueError("task adapter identity floor must be positive")
        self.left_time = nn.Parameter(torch.zeros(self.num_edges, self.rank, 4))
        edge = torch.arange(self.num_edges, dtype=torch.float32)[:, None]
        column = torch.arange(self.rank, dtype=torch.float32)[None, :]
        fixed = torch.cos((edge + 1.0) * (column + 1.0) * math.pi / max(self.num_edges, 1))
        fixed = fixed / fixed.square().sum(dim=0, keepdim=True).clamp_min(1.0e-8).sqrt()
        self.register_buffer("right", fixed)

    def forward(self, batch: GraphBatch, sphere, t, task_score):
        if any(spec.num_edges != self.num_edges for spec in batch.specs):
            raise ValueError("task adapter requires one fixed graph specification")
        time = torch.as_tensor(t, device=sphere.device, dtype=sphere.dtype).flatten()
        if time.numel() == 1:
            time = time.expand(batch.num_graphs)
        features = torch.stack([
            torch.ones_like(time), time, time.square(), torch.sin(torch.pi * time),
        ], dim=1)
        local_edge = torch.arange(batch.num_edges, device=sphere.device) - batch.graph_edge_ptr[
            batch.edge_graph
        ]
        left = (self.left_time[local_edge] * features[batch.edge_graph, None, :]).sum(dim=2)
        right = self.right[local_edge].to(sphere)
        # W=sqrt(lambda)I+A, A=L R^T.  Adding
        # (W W^T-lambda I)g to the shared (lambda I+U U^T)g yields
        # (U U^T+W W^T)g: PSD, zero at adapter initialization, and with non-zero
        # gradients with respect to the zero-initialized left factor.
        r_t_g = segment_sum(right * task_score[:, None], batch.edge_graph, batch.num_graphs)
        a_g = (left * r_t_g[batch.edge_graph]).sum(dim=1)
        l_t_g = segment_sum(left * task_score[:, None], batch.edge_graph, batch.num_graphs)
        at_g = (right * l_t_g[batch.edge_graph]).sum(dim=1)
        r_t_at_g = segment_sum(right * at_g[:, None], batch.edge_graph, batch.num_graphs)
        a_at_g = (left * r_t_at_g[batch.edge_graph]).sum(dim=1)
        linear_scale = math.sqrt(self.identity)
        return project_sphere_tangent(
            batch, sphere, linear_scale * (a_g + at_g) + a_at_g,
        )


class TaskAdaptedField(nn.Module):
    """One frozen shared field plus a task-local rank adapter."""

    def __init__(self, shared: PreconditionedReferenceField, adapter: TaskLocalRankAdapter):
        super().__init__()
        self.shared = shared
        self.adapter = adapter
        self.cfg = shared.cfg

    def encode_task_context(self, context):
        return context

    def forward_sphere(self, batch, sphere, context, t):
        with torch.no_grad():
            base = self.shared.forward_sphere(batch, sphere, context, t)
            score = self.shared.critic.forward_sphere_score(
                batch, sphere, context, t, self.shared.active_rows,
            )
        return base + self.adapter(batch, sphere, t, score)
