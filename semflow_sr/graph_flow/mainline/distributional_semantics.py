"""Distributional semantic quotient geometry for probability-edge graphs.

The semantic state is the kernel mean embedding of *complete hard DAG*
executions, not the execution of the mean graph.  The module also provides a
score-function estimate of the differential of that embedding in square-root
simplex coordinates and the corresponding minimum-Fisher horizontal lift.

The Monte-Carlo objects in this file are teachers/diagnostics.  They are not
intended to run inside every deployed ODE evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn

from ..executor import execute_hard_choice_batch
from ..geometry import project_sphere_tangent, sphere_to_probability
from ..model import GraphTaskContext
from ..spec import GraphBatch, GraphSpec, segment_normalize


@dataclass(frozen=True)
class DistributionalSemanticConfig:
    sample_count: int = 8
    feature_dim: int = 32
    probe_count: int = 8
    kernel_bandwidth: float | None = None
    affine_invariant: bool = True
    sign_invariant: bool = True
    min_probability: float = 1.0e-6
    rff_seed: int = 1729
    sample_seed: int = 2718
    lift_damping: float = 1.0e-5
    rank_rtol: float = 1.0e-5


@dataclass(frozen=True)
class DistributionalSemanticEstimate:
    embedding: torch.Tensor  # [graph, feature]
    jacobian_transpose: torch.Tensor  # [packed_edge, feature], sphere coordinates
    sample_features: tuple[torch.Tensor, ...]  # graph-local [sample, feature]
    sample_outputs: tuple[torch.Tensor, ...]  # graph-local [sample, probe]
    sample_choices: tuple[torch.Tensor, ...]  # graph-local [sample, row]
    sample_weights: tuple[torch.Tensor, ...]  # graph-local [sample]


@dataclass(frozen=True)
class HorizontalLiftResult:
    velocity: torch.Tensor  # [packed_edge]
    achieved_velocity: torch.Tensor  # [graph, feature]
    reachable_target: torch.Tensor  # [graph, feature]
    residual_norm: torch.Tensor  # [graph]
    effective_rank: torch.Tensor  # [graph]
    condition_number: torch.Tensor  # [graph]


@dataclass(frozen=True)
class VerticalProjectionResult:
    velocity: torch.Tensor
    removed_horizontal: torch.Tensor
    semantic_leakage_before: torch.Tensor
    semantic_leakage_after: torch.Tensor


class DistributionalSemanticEncoder(nn.Module):
    """Fixed RBF random-feature KME with a coherent-DAG score Jacobian.

    The encoder is deliberately X-aware and y-blind.  It only reads probe
    inputs and complete graph executions.  A finite random-feature map is an
    approximation to a characteristic RBF kernel; increasing ``feature_dim``
    controls this approximation independently of the graph size.
    """

    def __init__(self, cfg: DistributionalSemanticConfig | None = None):
        super().__init__()
        self.cfg = cfg or DistributionalSemanticConfig()
        if self.cfg.sample_count <= 0 or self.cfg.feature_dim <= 0:
            raise ValueError("sample_count and feature_dim must be positive")
        if self.cfg.probe_count <= 0:
            raise ValueError("probe_count must be positive")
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

    @property
    def feature_dim(self) -> int:
        return int(self.cfg.feature_dim)

    def canonicalize_curves(self, curves: torch.Tensor) -> torch.Tensor:
        curves = torch.nan_to_num(
            torch.as_tensor(curves), nan=0.0, posinf=1.0e6, neginf=-1.0e6,
        ).clamp(-1.0e6, 1.0e6)
        if int(curves.shape[-1]) != int(self.cfg.probe_count):
            raise ValueError("hard execution probe count does not match semantic encoder")
        if not self.cfg.affine_invariant:
            return curves
        centered = curves - curves.mean(dim=-1, keepdim=True)
        rms = centered.square().mean(dim=-1, keepdim=True).sqrt()
        normalized = centered / rms.clamp_min(1.0e-6)
        normalized = torch.where(rms > 1.0e-6, normalized, torch.zeros_like(normalized))
        if self.cfg.sign_invariant:
            pivot = normalized.abs().argmax(dim=-1, keepdim=True)
            sign = torch.gather(normalized, -1, pivot).sign()
            sign = torch.where(sign == 0, torch.ones_like(sign), sign)
            normalized = normalized * sign
        return normalized

    def feature_map(self, curves: torch.Tensor) -> torch.Tensor:
        canonical = self.canonicalize_curves(curves)
        omega = self.rff_omega.to(device=canonical.device, dtype=canonical.dtype)
        phase = self.rff_phase.to(device=canonical.device, dtype=canonical.dtype)
        return math.sqrt(2.0 / float(self.feature_dim)) * torch.cos(
            canonical @ omega.transpose(0, 1) + phase,
        )

    def forward(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        *,
        sample_count: int | None = None,
        seed: int | None = None,
    ) -> DistributionalSemanticEstimate:
        """Estimate the semantic KME and its score Jacobian.

        Sampling is graph-local and every sample is a coherent complete DAG.
        A leave-one-out baseline keeps the score estimator unbiased while
        reducing the large constant component of random Fourier features.
        """
        count = int(self.cfg.sample_count if sample_count is None else sample_count)
        if count <= 0:
            raise ValueError("sample_count must be positive")
        probability = sphere_to_probability(batch, sphere)
        choices = []
        weights = []
        base_seed = int(self.cfg.sample_seed if seed is None else seed)
        for graph, spec in enumerate(batch.specs):
            eb = int(batch.graph_edge_ptr[graph])
            ee = int(batch.graph_edge_ptr[graph + 1])
            generator = torch.Generator(device="cpu").manual_seed(base_seed + 104729 * graph)
            choices.append(_sample_complete_choices(spec, probability[eb:ee], count, generator))
            weights.append(torch.full((count,), 1.0 / count, dtype=sphere.dtype, device=sphere.device))
        return self.estimate_choices(
            batch, sphere, context, choices, weights_by_graph=weights,
            leave_one_out=True,
        )

    def estimate_choices(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        choices_by_graph: Sequence[torch.Tensor],
        *,
        weights_by_graph: Sequence[torch.Tensor] | None = None,
        leave_one_out: bool = False,
    ) -> DistributionalSemanticEstimate:
        """Evaluate user-provided complete DAGs.

        ``weights_by_graph`` may hold exact enumeration probabilities.  For
        ordinary Monte Carlo use uniform weights and ``leave_one_out=True``.
        """
        if len(choices_by_graph) != batch.num_graphs:
            raise ValueError("one complete-choice matrix is required per graph")
        if int(context.probe_x.shape[0]) != batch.num_graphs:
            raise ValueError("task context and graph batch must align")
        if int(context.probe_x.shape[1]) != int(self.cfg.probe_count):
            raise ValueError("context probe count does not match semantic encoder")
        probability = sphere_to_probability(batch, sphere)
        embedding = torch.zeros(
            batch.num_graphs, self.feature_dim, dtype=sphere.dtype, device=sphere.device,
        )
        jacobian_t = torch.zeros(
            batch.num_edges, self.feature_dim, dtype=sphere.dtype, device=sphere.device,
        )
        all_features: list[torch.Tensor] = []
        all_outputs: list[torch.Tensor] = []
        all_choices: list[torch.Tensor] = []
        all_weights: list[torch.Tensor] = []
        for graph, (spec, raw_choices) in enumerate(zip(batch.specs, choices_by_graph)):
            local_choices = torch.as_tensor(raw_choices, dtype=torch.long, device="cpu")
            if local_choices.ndim != 2 or tuple(local_choices.shape[1:]) != (spec.num_rows,):
                raise ValueError("complete choices must have shape [sample, spec.num_rows]")
            count = int(local_choices.shape[0])
            if count <= 0:
                raise ValueError("each graph needs at least one complete DAG sample")
            graph_weights = (
                torch.full((count,), 1.0 / count, dtype=sphere.dtype, device=sphere.device)
                if weights_by_graph is None
                else torch.as_tensor(weights_by_graph[graph], dtype=sphere.dtype, device=sphere.device)
            )
            if tuple(graph_weights.shape) != (count,):
                raise ValueError("semantic sample weights must have shape [sample]")
            graph_weights = graph_weights.clamp_min(0.0)
            graph_weights = graph_weights / graph_weights.sum().clamp_min(1.0e-12)
            x = context.probe_x[graph, :, :spec.num_vars].to(device=sphere.device, dtype=sphere.dtype)
            outputs = execute_hard_choice_batch(spec, local_choices.to(sphere.device), x)
            features = self.feature_map(outputs)
            mean_feature = (graph_weights[:, None] * features).sum(dim=0)
            embedding[graph] = mean_feature
            eb = int(batch.graph_edge_ptr[graph])
            ee = int(batch.graph_edge_ptr[graph + 1])
            local_sphere = sphere[eb:ee]
            if leave_one_out and count > 1:
                # Each sample's baseline depends only on the other samples.
                feature_sum = features.sum(dim=0, keepdim=True)
                score_feature = (features * count - feature_sum) / float(count - 1)
                score_weight = torch.full(
                    (count,), 1.0 / count, dtype=sphere.dtype, device=sphere.device,
                )
            else:
                score_feature = features - mean_feature.unsqueeze(0)
                score_weight = graph_weights
            ambient = torch.zeros(
                spec.num_edges, self.feature_dim, dtype=sphere.dtype, device=sphere.device,
            )
            local_rows = torch.arange(spec.num_rows, dtype=torch.long)
            row_begins = spec.row_ptr[:-1].long()
            for sample in range(count):
                selected = row_begins + local_choices[sample, local_rows]
                selected_device = selected.to(sphere.device)
                contribution = (
                    2.0 * score_weight[sample] * score_feature[sample].unsqueeze(0)
                    / local_sphere[selected_device].clamp_min(self.cfg.min_probability).unsqueeze(1)
                )
                ambient[selected_device] = ambient[selected_device] + contribution
            local_batch = _single_graph_batch(batch, graph)
            jacobian_t[eb:ee] = torch.stack([
                project_sphere_tangent(local_batch, local_sphere, ambient[:, feature])
                for feature in range(self.feature_dim)
            ], dim=1)
            all_features.append(features)
            all_outputs.append(outputs)
            all_choices.append(local_choices)
            all_weights.append(graph_weights)
        return DistributionalSemanticEstimate(
            embedding=embedding,
            jacobian_transpose=jacobian_t,
            sample_features=tuple(all_features),
            sample_outputs=tuple(all_outputs),
            sample_choices=tuple(all_choices),
            sample_weights=tuple(all_weights),
        )

    def estimate_importance_bank(
        self,
        batch: GraphBatch,
        sphere: torch.Tensor,
        context: GraphTaskContext,
        choices_by_graph: Sequence[torch.Tensor],
        proposal_log_prob_by_graph: Sequence[torch.Tensor],
    ) -> tuple[DistributionalSemanticEstimate, torch.Tensor]:
        """Reuse a fixed complete-DAG proposal bank with self-normalized weights.

        Common samples across time remove the route-switching noise caused by
        resampling a new set of hard graphs at every state.  The estimate is
        valid only while the importance ESS remains adequate; callers must
        refresh the bank or fall back to local Monte Carlo when it collapses.
        """
        if len(choices_by_graph) != batch.num_graphs:
            raise ValueError("one completion bank is required per graph")
        if len(proposal_log_prob_by_graph) != batch.num_graphs:
            raise ValueError("one proposal log-probability vector is required per graph")
        probability = sphere_to_probability(batch, sphere)
        weights = []
        ess = []
        for graph, (spec, raw_choices, raw_proposal) in enumerate(zip(
            batch.specs, choices_by_graph, proposal_log_prob_by_graph,
        )):
            choices = torch.as_tensor(raw_choices, dtype=torch.long, device="cpu")
            proposal = torch.as_tensor(
                raw_proposal, dtype=sphere.dtype, device=sphere.device,
            ).flatten()
            if tuple(proposal.shape) != (int(choices.shape[0]),):
                raise ValueError("proposal log probabilities must be [completion]")
            eb = int(batch.graph_edge_ptr[graph])
            ee = int(batch.graph_edge_ptr[graph + 1])
            local_probability = probability[eb:ee].clamp_min(self.cfg.min_probability)
            log_probability = torch.zeros_like(proposal)
            for row in range(spec.num_rows):
                begin = int(spec.row_ptr[row])
                selected = begin + choices[:, row]
                log_probability = log_probability + local_probability[selected.to(sphere.device)].log()
            weight = torch.softmax(log_probability - proposal, dim=0)
            weights.append(weight)
            ess.append(1.0 / (int(weight.numel()) * weight.square().sum().clamp_min(1.0e-12)))
        estimate = self.estimate_choices(
            batch, sphere, context, choices_by_graph,
            weights_by_graph=weights, leave_one_out=False,
        )
        return estimate, torch.stack(ess)


def semantic_pushforward(
    batch: GraphBatch,
    jacobian_transpose: torch.Tensor,
    sphere_velocity: torch.Tensor,
) -> torch.Tensor:
    """Apply ``J`` to one or more packed sphere tangents."""
    if jacobian_transpose.ndim != 2 or int(jacobian_transpose.shape[0]) != batch.num_edges:
        raise ValueError("jacobian_transpose must be [packed_edge, semantic_feature]")
    squeeze = sphere_velocity.ndim == 1
    velocity = sphere_velocity.unsqueeze(1) if squeeze else sphere_velocity
    if int(velocity.shape[0]) != batch.num_edges:
        raise ValueError("sphere velocity must be packed by graph edges")
    outputs = []
    for graph in range(batch.num_graphs):
        eb = int(batch.graph_edge_ptr[graph])
        ee = int(batch.graph_edge_ptr[graph + 1])
        outputs.append(jacobian_transpose[eb:ee].transpose(0, 1) @ velocity[eb:ee])
    result = torch.stack(outputs, dim=0)
    return result.squeeze(-1) if squeeze else result


def minimum_fisher_horizontal_lift(
    batch: GraphBatch,
    sphere: torch.Tensor,
    jacobian_transpose: torch.Tensor,
    semantic_velocity: torch.Tensor,
    *,
    damping: float = 1.0e-5,
    rank_rtol: float = 1.0e-5,
) -> HorizontalLiftResult:
    """Minimum-norm lift ``J^T (J J^T)^dagger u`` in sphere coordinates."""
    target = torch.as_tensor(semantic_velocity, dtype=sphere.dtype, device=sphere.device)
    if tuple(target.shape) != (batch.num_graphs, int(jacobian_transpose.shape[1])):
        raise ValueError("semantic velocity must be [graph, semantic_feature]")
    packed = torch.zeros_like(sphere)
    achieved = torch.zeros_like(target)
    reachable = torch.zeros_like(target)
    ranks = torch.zeros(batch.num_graphs, dtype=torch.long, device=sphere.device)
    conditions = torch.full((batch.num_graphs,), float("inf"), dtype=sphere.dtype, device=sphere.device)
    for graph in range(batch.num_graphs):
        eb = int(batch.graph_edge_ptr[graph])
        ee = int(batch.graph_edge_ptr[graph + 1])
        jt = jacobian_transpose[eb:ee]
        gram = jt.transpose(0, 1) @ jt
        eigenvalue, eigenvector = torch.linalg.eigh(gram.double())
        largest = eigenvalue.max().clamp_min(0.0)
        threshold = max(float(rank_rtol) * float(largest.item()), 1.0e-12)
        keep = eigenvalue > threshold
        ranks[graph] = int(keep.sum().item())
        if bool(keep.any()):
            positive = eigenvalue[keep]
            conditions[graph] = (positive.max() / positive.min()).to(sphere.dtype)
            basis = eigenvector[:, keep]
            reachable_graph = basis @ (basis.transpose(0, 1) @ target[graph].double())
            inverse = 1.0 / (positive + float(damping))
            alpha = basis @ (inverse * (basis.transpose(0, 1) @ target[graph].double()))
            local = jt.double() @ alpha
            reachable[graph] = reachable_graph.to(sphere.dtype)
            packed[eb:ee] = local.to(sphere.dtype)
        else:
            reachable[graph].zero_()
    packed = project_sphere_tangent(batch, sphere, packed)
    achieved = semantic_pushforward(batch, jacobian_transpose, packed)
    residual = (achieved - reachable).square().sum(dim=1).sqrt()
    return HorizontalLiftResult(
        velocity=packed,
        achieved_velocity=achieved,
        reachable_target=reachable,
        residual_norm=residual,
        effective_rank=ranks,
        condition_number=conditions,
    )


def vertical_projection(
    batch: GraphBatch,
    sphere: torch.Tensor,
    jacobian_transpose: torch.Tensor,
    velocity: torch.Tensor,
    *,
    damping: float = 0.0,
    rank_rtol: float = 1.0e-5,
) -> VerticalProjectionResult:
    """Project a field onto the approximate semantic fiber ``ker J``."""
    tangent = project_sphere_tangent(batch, sphere, velocity)
    before = semantic_pushforward(batch, jacobian_transpose, tangent)
    horizontal = minimum_fisher_horizontal_lift(
        batch, sphere, jacobian_transpose, before,
        damping=damping, rank_rtol=rank_rtol,
    ).velocity
    vertical = project_sphere_tangent(batch, sphere, tangent - horizontal)
    after = semantic_pushforward(batch, jacobian_transpose, vertical)
    return VerticalProjectionResult(
        velocity=vertical,
        removed_horizontal=horizontal,
        semantic_leakage_before=before,
        semantic_leakage_after=after,
    )


def commutation_loss(
    batch: GraphBatch,
    jacobian_transpose: torch.Tensor,
    predicted_velocity: torch.Tensor,
    reachable_semantic_target: torch.Tensor,
) -> torch.Tensor:
    pushed = semantic_pushforward(batch, jacobian_transpose, predicted_velocity)
    target = torch.as_tensor(reachable_semantic_target, dtype=pushed.dtype, device=pushed.device)
    return (pushed - target).square().sum(dim=-1).mean()


def semantic_reward_tilt_velocity(
    sample_features: Sequence[torch.Tensor],
    rewards: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact finite-population semantic tilt direction ``Cov(psi, reward)``."""
    outputs = []
    for graph, (feature, reward) in enumerate(zip(sample_features, rewards)):
        reward = torch.as_tensor(reward, dtype=feature.dtype, device=feature.device).flatten()
        if int(reward.numel()) != int(feature.shape[0]):
            raise ValueError("one reward is required per semantic sample")
        probability = (
            torch.full_like(reward, 1.0 / max(int(reward.numel()), 1))
            if weights is None
            else torch.as_tensor(weights[graph], dtype=feature.dtype, device=feature.device)
        )
        probability = probability / probability.sum().clamp_min(1.0e-12)
        centered_feature = feature - (probability[:, None] * feature).sum(dim=0, keepdim=True)
        centered_reward = reward - (probability * reward).sum()
        outputs.append((probability[:, None] * centered_feature * centered_reward[:, None]).sum(dim=0))
    return torch.stack(outputs, dim=0)


def _sample_complete_choices(
    spec: GraphSpec,
    probability: torch.Tensor,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    probability = segment_normalize(
        probability.detach().cpu(), spec.edge_row, spec.num_rows,
    )
    choices = torch.empty(count, spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin = int(spec.row_ptr[row])
        end = int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            probability[begin:end].expand(count, -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return choices


def _single_graph_batch(batch: GraphBatch, graph: int) -> GraphBatch:
    """Pack one existing spec on the same device without changing local order."""
    from ..spec import pack_graphs

    return pack_graphs([batch.specs[graph]], device=batch.edge_src.device)
