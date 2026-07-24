"""Endpoint-anchored semantic posterior for probability-edge graphs.

The corrupted probability graph is *not* executed and declared to be a
function.  Instead a y-blind graph network is trained under a known Fisher
corruption kernel to predict the functional feature of the clean complete-DAG
endpoint.  With squared loss its population optimum is

    E_omega(q, X, t) = E[zeta_X(C_1) | Q_t=q, X],

the kernel mean embedding of the posterior clean-expression semantics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from ..geometry import project_sphere_tangent, sphere_to_probability
from ..model import GraphTaskContext
from ..spec import GraphBatch, segment_sum
from ...sr.ops import N_OPS


@dataclass(frozen=True)
class FunctionalSemanticConfig:
    probe_count: int = 16
    feature_dim: int = 32
    kernel_bandwidth: float | None = None
    affine_invariant: bool = True
    sign_invariant: bool = False
    rff_seed: int = 1729


class FunctionalSemanticAnchor(nn.Module):
    """Fixed functional feature map used only on clean complete expressions."""

    def __init__(self, cfg: FunctionalSemanticConfig | None = None):
        super().__init__()
        self.cfg = cfg or FunctionalSemanticConfig()
        if self.cfg.probe_count <= 0 or self.cfg.feature_dim <= 0:
            raise ValueError("semantic probe and feature counts must be positive")
        bandwidth = (
            math.sqrt(float(self.cfg.probe_count))
            if self.cfg.kernel_bandwidth is None
            else float(self.cfg.kernel_bandwidth)
        )
        if bandwidth <= 0.0:
            raise ValueError("kernel bandwidth must be positive")
        generator = torch.Generator(device="cpu").manual_seed(int(self.cfg.rff_seed))
        omega = torch.randn(
            self.cfg.feature_dim, self.cfg.probe_count, generator=generator,
        ) / bandwidth
        phase = 2.0 * math.pi * torch.rand(
            self.cfg.feature_dim, generator=generator,
        )
        self.register_buffer("rff_omega", omega)
        self.register_buffer("rff_phase", phase)
        self.register_buffer("feature_mean", torch.zeros(self.cfg.feature_dim))
        self.register_buffer("mean_is_fitted", torch.tensor(False))

    def canonicalize(self, curves: torch.Tensor) -> torch.Tensor:
        value = torch.nan_to_num(
            torch.as_tensor(curves), nan=0.0, posinf=1.0e6, neginf=-1.0e6,
        ).clamp(-1.0e6, 1.0e6)
        if int(value.shape[-1]) != int(self.cfg.probe_count):
            raise ValueError("clean curve probe count does not match semantic anchor")
        if not self.cfg.affine_invariant:
            return value
        centered = value - value.mean(dim=-1, keepdim=True)
        rms = centered.square().mean(dim=-1, keepdim=True).sqrt()
        normalized = centered / rms.clamp_min(1.0e-6)
        normalized = torch.where(rms > 1.0e-6, normalized, torch.zeros_like(normalized))
        if self.cfg.sign_invariant:
            pivot = normalized.abs().argmax(dim=-1, keepdim=True)
            sign = torch.gather(normalized, -1, pivot).sign()
            normalized = normalized * torch.where(sign == 0, torch.ones_like(sign), sign)
        return normalized

    def raw_features(self, curves: torch.Tensor) -> torch.Tensor:
        canonical = self.canonicalize(curves)
        omega = self.rff_omega.to(device=canonical.device, dtype=canonical.dtype)
        phase = self.rff_phase.to(device=canonical.device, dtype=canonical.dtype)
        return math.sqrt(2.0 / float(self.cfg.feature_dim)) * torch.cos(
            canonical @ omega.transpose(0, 1) + phase,
        )

    def forward(self, curves: torch.Tensor) -> torch.Tensor:
        feature = self.raw_features(curves)
        if bool(self.mean_is_fitted):
            feature = feature - self.feature_mean.to(feature)
        return feature

    @torch.no_grad()
    def fit_center(self, clean_features: torch.Tensor) -> None:
        """Fix the semantic origin without changing any pairwise RKHS distance."""
        value = torch.as_tensor(clean_features, dtype=self.feature_mean.dtype)
        if value.ndim != 2 or int(value.shape[1]) != int(self.cfg.feature_dim):
            raise ValueError("semantic centering needs [endpoint, feature] raw anchors")
        self.feature_mean.copy_(value.mean(dim=0).to(self.feature_mean))
        self.mean_is_fitted.fill_(True)

    def config_dict(self) -> dict:
        return asdict(self.cfg)


@dataclass(frozen=True)
class DenoisedSemanticMapConfig:
    hidden: int = 96
    probe_count: int = 16
    feature_dim: int = 32
    max_layers: int = 10


class DenoisedSemanticMap(nn.Module):
    """Learned neural executor for posterior clean-endpoint semantics.

    Inputs are restricted to ``(q, GraphSpec, X, t)``.  In particular this
    module never receives y, a fitted reward, a route identifier, or a clean
    endpoint.  Probability-weighted graph propagation is a learned latent
    computation; it is not numerical soft execution of the symbolic program.
    """

    def __init__(self, cfg: DenoisedSemanticMapConfig | None = None):
        super().__init__()
        self.cfg = cfg or DenoisedSemanticMapConfig()
        h = int(self.cfg.hidden)
        p = int(self.cfg.probe_count)
        self.variable_curve = nn.Sequential(
            nn.Linear(p + 3, h), nn.SiLU(), nn.Linear(h, h),
        )
        self.constant_embedding = nn.Embedding(6, h)
        self.primitive_embedding = nn.Embedding(N_OPS + 2, h)
        self.layer_embedding = nn.Embedding(int(self.cfg.max_layers) + 2, h)
        self.time_encoder = nn.Sequential(
            nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h),
        )
        self.node_update = nn.Sequential(
            nn.Linear(5 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h),
        )
        self.node_norm = nn.LayerNorm(h)
        self.root_head = nn.Sequential(
            nn.Linear(4 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, self.cfg.feature_dim),
        )

    def forward(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        t: float | torch.Tensor,
    ) -> torch.Tensor:
        if int(sphere.numel()) != batch.num_edges:
            raise ValueError("semantic map sphere state does not match graph batch")
        if int(context.probe_x.shape[0]) != batch.num_graphs:
            raise ValueError("semantic map context does not match graph batch")
        if int(context.probe_x.shape[1]) != int(self.cfg.probe_count):
            raise ValueError("semantic map probe count mismatch")
        probability = sphere_to_probability(batch, sphere)
        time = _graph_time(t, batch.num_graphs, sphere)
        time_feature = torch.stack([time, torch.sin(math.pi * time), torch.cos(math.pi * time)], dim=1)
        time_token = self.time_encoder(time_feature)
        node = torch.zeros(
            batch.num_nodes, self.cfg.hidden, dtype=sphere.dtype, device=sphere.device,
        )
        variable_tokens: list[torch.Tensor] = []
        for graph, spec in enumerate(batch.specs):
            nb = int(batch.graph_node_ptr[graph])
            raw_curves = context.probe_x[graph, :, :spec.num_vars].to(sphere).transpose(0, 1)
            mean = raw_curves.mean(dim=1, keepdim=True)
            centered = raw_curves - mean
            scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
            normalized = centered / scale
            curve_feature = torch.cat([
                normalized,
                mean,
                torch.log1p(scale),
                torch.ones_like(mean),
            ], dim=1)
            encoded = self.variable_curve(curve_feature)
            node[nb:nb + spec.num_vars] = encoded
            variable_tokens.append(encoded.mean(dim=0))
            # +1, -1 and optional coefficient slots are structural constants.
            constant_count = spec.base_count - spec.num_vars
            ids = torch.arange(constant_count, device=sphere.device).clamp_max(5)
            node[nb + spec.num_vars:nb + spec.base_count] = self.constant_embedding(ids)

        for layer in range(batch.num_layers):
            row_mask = (batch.row_layer == layer) & ~batch.row_is_root
            rows = torch.nonzero(row_mask, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            edge_mask = row_mask[batch.edge_row]
            edges = torch.nonzero(edge_mask, as_tuple=False).flatten()
            argument = segment_sum(
                node[batch.edge_src[edges]] * probability[edges, None],
                batch.edge_row[edges], batch.num_rows,
            )
            targets = torch.nonzero(batch.node_layer == layer, as_tuple=False).flatten()
            first_rows = batch.node_arg_rows[targets, 0]
            second_rows = batch.node_arg_rows[targets, 1]
            first = argument[first_rows]
            second = torch.zeros_like(first)
            binary = second_rows >= 0
            if bool(binary.any()):
                second[binary] = argument[second_rows[binary]]
            primitive = batch.node_primitive[targets]
            primitive_index = torch.where(
                primitive < 0,
                torch.full_like(primitive, N_OPS),
                primitive,
            ).clamp_max(N_OPS + 1)
            primitive_token = self.primitive_embedding(primitive_index)
            layer_token = self.layer_embedding(
                torch.full_like(primitive_index, min(layer + 1, self.cfg.max_layers + 1))
            )
            graph_token = time_token[batch.node_graph[targets]]
            updated = self.node_update(torch.cat([
                first, second, primitive_token, layer_token, graph_token,
            ], dim=1))
            node[targets] = self.node_norm(updated)

        root_edges = torch.nonzero(batch.row_is_root[batch.edge_row], as_tuple=False).flatten()
        root = segment_sum(
            node[batch.edge_src[root_edges]] * probability[root_edges, None],
            batch.edge_graph[root_edges], batch.num_graphs,
        )
        entropy_edge = -probability * probability.clamp_min(1.0e-12).log()
        row_entropy = segment_sum(entropy_edge, batch.edge_row, batch.num_rows)
        graph_entropy = segment_sum(
            row_entropy, batch.row_graph, batch.num_graphs,
        ) / torch.bincount(batch.row_graph, minlength=batch.num_graphs).to(sphere).clamp_min(1.0)
        entropy_token = time_token * graph_entropy[:, None]
        variable_token = torch.stack(variable_tokens)
        return self.root_head(torch.cat([
            root, variable_token, time_token, entropy_token,
        ], dim=1))


def semantic_jacobian_transpose(
    model: DenoisedSemanticMap,
    batch: GraphBatch,
    sphere: torch.Tensor,
    context: GraphTaskContext,
    t: float | torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(E_omega(q), D_q E_omega(q)^T)`` in sphere coordinates."""
    state = sphere if sphere.requires_grad else sphere.detach().requires_grad_(True)
    semantic = model(batch, state, context, t)
    columns = []
    for feature in range(int(semantic.shape[1])):
        gradient = torch.autograd.grad(
            semantic[:, feature].sum(), state,
            retain_graph=True, create_graph=create_graph,
        )[0]
        columns.append(project_sphere_tangent(batch, state, gradient))
    return semantic, torch.stack(columns, dim=1)


def _graph_time(t: float | torch.Tensor, count: int, like: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(t, dtype=like.dtype, device=like.device).flatten()
    if int(value.numel()) == 1:
        return value.expand(count)
    if int(value.numel()) != int(count):
        raise ValueError("time must be scalar or contain one value per graph")
    return value


__all__ = [
    "DenoisedSemanticMap",
    "DenoisedSemanticMapConfig",
    "FunctionalSemanticAnchor",
    "FunctionalSemanticConfig",
    "semantic_jacobian_transpose",
]
