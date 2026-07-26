"""Task-local reward adaptation through stochastic latent flow matching.

Reward changes only the empirical complete-endpoint law.  Every optimization
sample retains its own complete endpoint and latent path velocity.  The sole
trainable object is a zero-initialized correction to the final score layer of
the existing simplex velocity field.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..data import endpoint_for_candidate
from ..geometry import (
    probability_to_sphere,
    replicator_sphere_velocity,
    sphere_bridge,
    sphere_rk2_step,
)
from ..model import GraphTaskContext
from ..spec import pack_graphs
from .endpoint_population import ess_controlled_gibbs_law
from .semantic_field import (
    DirectSemanticSimplexField,
    TaskLocalEdgeAdapter,
    direct_semantic_field_loss,
    hierarchical_mirror_score,
)
from .semantic_refinement import (
    analytic_semantic_mirror_score,
    FiniteSemanticSupport,
    finite_support_semantic_state,
    support_edge_consequence_features,
)
from .support_search import _decoder_fiber_key


@dataclass(frozen=True)
class LatentTaskAdaptationConfig:
    branch: str = "rlfm"
    steps: int = 24
    batch_size: int = 8
    query_size: int = 16
    rollout_consistent: bool = True
    rollout_steps: int = 4
    lr: float = 3.0e-3
    target_ess_ratio: float = 0.50
    beta_max: float = 16.0
    tilt_step: float = 0.25
    minimum_time: float = 0.50
    maximum_time: float = 0.90
    endpoint_epsilon: float = 0.05
    projection_step: float = 0.05
    adapter_anchor: float = 1.0e-3
    grad_clip: float = 1.0
    log_every: int = 4
    endpoint_free: bool = True
    early_score_gain: float = 0.25
    lower_layer_gain: float = 0.50
    latent_kernel_neighbors: int = 16
    latent_kernel_floor: float = 0.05


@dataclass(frozen=True)
class EmpiricalLatentConditionalFlow:
    """Kernel estimate of a stochastic-interpolant latent velocity field.

    The endpoint bank is used only to estimate ``E[dot Z_t | Z_t=z]``.  The
    simplex field receives the resulting latent velocity, never an endpoint
    index or a complete route.  Keeping all source/endpoint pairs preserves
    the empirical multimodal law that a barycenter target destroys.
    """

    source: torch.Tensor
    endpoint: torch.Tensor
    endpoint_probability: torch.Tensor
    start_time: float = 0.50
    neighbors: int = 16
    bandwidth_floor: float = 0.05

    def __post_init__(self):
        source = torch.as_tensor(self.source)
        endpoint = torch.as_tensor(self.endpoint)
        probability = torch.as_tensor(self.endpoint_probability)
        if source.ndim != 2 or endpoint.ndim != 2:
            raise ValueError("latent flow source and endpoint must be matrices")
        if int(source.shape[1]) != int(endpoint.shape[1]):
            raise ValueError("latent flow source and endpoint dimensions differ")
        if probability.ndim != 1 or len(probability) != len(endpoint):
            raise ValueError("latent flow requires one probability per endpoint")
        if not 0.0 <= float(self.start_time) < 1.0:
            raise ValueError("latent flow start_time must lie in [0,1)")

    def to(self, device) -> "EmpiricalLatentConditionalFlow":
        return EmpiricalLatentConditionalFlow(
            source=self.source.to(device),
            endpoint=self.endpoint.to(device),
            endpoint_probability=self.endpoint_probability.to(device),
            start_time=float(self.start_time),
            neighbors=int(self.neighbors),
            bandwidth_floor=float(self.bandwidth_floor),
        )

    def velocity(self, state: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        query = torch.as_tensor(state)
        if query.ndim != 2 or int(query.shape[1]) != int(self.source.shape[1]):
            raise ValueError("latent-flow query has the wrong shape")
        source = self.source.to(query)
        endpoint = self.endpoint.to(query)
        endpoint_probability = self.endpoint_probability.to(query).clamp_min(1.0e-12)
        endpoint_probability = endpoint_probability / endpoint_probability.sum()
        value = torch.as_tensor(time, dtype=query.dtype, device=query.device).flatten()
        if int(value.numel()) == 1:
            value = value.expand(len(query))
        elif int(value.numel()) != len(query):
            raise ValueError("latent-flow time must be scalar or one value per query")
        tau = ((value - float(self.start_time)) / max(
            1.0 - float(self.start_time), 1.0e-6,
        )).clamp(0.0, 1.0)
        pair_source = source[:, None, :].expand(-1, len(endpoint), -1).reshape(
            -1, int(source.shape[1]),
        )
        pair_endpoint = endpoint[None, :, :].expand(len(source), -1, -1).reshape(
            -1, int(endpoint.shape[1]),
        )
        pair_velocity = (pair_endpoint - pair_source) / max(
            1.0 - float(self.start_time), 1.0e-6,
        )
        pair_log_probability = (
            endpoint_probability.log()[None, :].expand(len(source), -1).reshape(-1)
            - torch.log(torch.tensor(float(len(source)), dtype=query.dtype, device=query.device))
        )
        result = []
        for row, local_tau in zip(query, tau):
            center = (1.0 - local_tau) * pair_source + local_tau * pair_endpoint
            distance2 = (center - row.unsqueeze(0)).square().sum(dim=1)
            neighbor_count = min(max(int(self.neighbors), 1), len(center))
            nearest = torch.topk(distance2, k=neighbor_count, largest=False).indices
            local_distance2 = distance2[nearest]
            # The local kth-neighbor radius is the standard adaptive bandwidth
            # for a conditional-mean estimator.  The floor only prevents a
            # duplicated latent atom from making the estimator singular.
            bandwidth2 = local_distance2.max().clamp_min(
                float(self.bandwidth_floor) ** 2,
            )
            log_weight = (
                pair_log_probability[nearest]
                - 0.5 * local_distance2 / bandwidth2
            )
            weight = torch.softmax(log_weight, dim=0)
            result.append((weight[:, None] * pair_velocity[nearest]).sum(dim=0))
        return torch.stack(result)


@dataclass(frozen=True)
class AnnealedLatentConditionalFlow:
    """One explicit tilt step between two empirical latent fields."""

    base: EmpiricalLatentConditionalFlow
    target: EmpiricalLatentConditionalFlow
    step: float = 0.25

    def to(self, device) -> "AnnealedLatentConditionalFlow":
        return AnnealedLatentConditionalFlow(
            base=self.base.to(device), target=self.target.to(device),
            step=float(self.step),
        )

    def velocity(self, state: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        base = self.base.velocity(state, time)
        target = self.target.velocity(state, time)
        return base + float(self.step) * (target - base)


@dataclass(frozen=True)
class EmpiricalLatentFlowEstimate:
    base_probability: torch.Tensor
    target_probability: torch.Tensor
    endpoint_embeddings: torch.Tensor
    base_semantic: torch.Tensor
    target_semantic: torch.Tensor
    base_flow: EmpiricalLatentConditionalFlow
    target_flow: EmpiricalLatentConditionalFlow
    beta: float
    ess_ratio: float


def semantic_conditioned_velocity(
    field,
    batch,
    sphere,
    context,
    semantic_velocity,
    t,
    supports,
    *,
    current_semantic,
    edge_consequence,
    task_adapter=None,
    early_score_gain: float = 0.25,
    lower_layer_gain: float = 0.50,
):
    """Shared train/deploy parameterization of the endpoint-free field.

    The analytic score is the complete-support estimate of how a simplex edge
    changes the requested latent velocity.  It is not a selected route.  The
    learned field and task-local adapter predict only its state-dependent
    residual, after which a positive layer/time gain preserves score ordering.
    """
    probability = sphere.square()
    analytic = []
    for graph, support in enumerate(supports):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        analytic.append(analytic_semantic_mirror_score(
            batch.specs[graph], probability[begin:end], support,
            semantic_velocity[graph],
        ).score)
    score = field.forward_scores(
        batch, sphere, context, semantic_velocity, t,
        current_semantic=current_semantic,
        edge_consequence=edge_consequence,
        task_adapter=task_adapter,
        analytic_score=torch.cat(analytic, dim=0),
    )
    shaped, _gain = hierarchical_mirror_score(
        batch, probability, score, t,
        early_gain=float(early_score_gain),
        lower_layer_gain=float(lower_layer_gain),
    )
    return replicator_sphere_velocity(batch, sphere, shaped)


@dataclass(frozen=True)
class LatentTaskAdaptationResult:
    adapter: TaskLocalEdgeAdapter
    curve: tuple[dict, ...]
    base_probability: torch.Tensor
    target_probability: torch.Tensor
    endpoint_embeddings: torch.Tensor
    base_semantic: torch.Tensor
    target_semantic: torch.Tensor
    base_flow: EmpiricalLatentConditionalFlow
    target_flow: EmpiricalLatentConditionalFlow
    beta: float
    ess_ratio: float
    query_before: dict
    query_after: dict


def refinement_bridge_coordinates(
    model_time: torch.Tensor,
    start_time: float,
) -> tuple[torch.Tensor, float]:
    """Map a late refinement window to its unit source--endpoint bridge."""
    remaining = max(1.0 - float(start_time), 1.0e-6)
    bridge_time = ((model_time - float(start_time)) / remaining).clamp(0.0, 1.0)
    return bridge_time, remaining


def _fiber_embedding_indices(spec, support, candidates):
    support_keys = [
        _decoder_fiber_key(spec, choices)
        for choices in support.choices.detach().cpu().tolist()
    ]
    result = []
    for candidate in candidates:
        key = _decoder_fiber_key(spec, candidate.choices)
        indices = [index for index, value in enumerate(support_keys) if value == key]
        if not indices:
            raise ValueError("adaptation endpoint is absent from semantic support")
        result.append(indices)
    return result


@torch.no_grad()
def _candidate_law(spec, source_pool, support, candidates, rewards, cfg):
    groups = _fiber_embedding_indices(spec, support, candidates)
    rows = []
    for probability in torch.as_tensor(source_pool):
        _state, support_weight = finite_support_semantic_state(
            spec, probability.to(support.embeddings.device), support,
        )
        rows.append(torch.stack([
            support_weight[torch.tensor(indices, device=support_weight.device)].sum()
            for indices in groups
        ]))
    base = torch.stack(rows).mean(dim=0).clamp_min(1.0e-12)
    base = base / base.sum()
    law = ess_controlled_gibbs_law(
        rewards,
        base_probability=base,
        target_ess_ratio=float(cfg.target_ess_ratio),
        minimum_base_ess_ratio=max(float(cfg.target_ess_ratio), 0.50),
        beta_max=float(cfg.beta_max),
    )
    embeddings = torch.stack([
        support.embeddings[torch.tensor(indices, device=support.embeddings.device)].mean(dim=0)
        for indices in groups
    ])
    return base, law, embeddings


@torch.no_grad()
def estimate_empirical_latent_flows(
    spec,
    source_pool: torch.Tensor,
    support: FiniteSemanticSupport,
    candidates,
    rewards: torch.Tensor,
    config: LatentTaskAdaptationConfig,
) -> EmpiricalLatentFlowEstimate:
    """Estimate base and reward-tilted latent fields from a complete-DAG bank."""
    reward = torch.as_tensor(
        rewards, dtype=support.embeddings.dtype, device=support.embeddings.device,
    ).flatten().clamp(-1.0, 1.0)
    base, law, embeddings = _candidate_law(
        spec, source_pool, support, candidates, reward, config,
    )
    base = base.to(support.embeddings.device)
    target = law.probability.to(support.embeddings.device)
    source_latent = torch.stack([
        finite_support_semantic_state(
            spec, probability.to(support.embeddings.device), support,
        )[0]
        for probability in torch.as_tensor(source_pool)
    ])
    base_semantic = (base[:, None] * embeddings).sum(dim=0)
    target_semantic = (target[:, None] * embeddings).sum(dim=0)
    kwargs = {
        "source": source_latent,
        "endpoint": embeddings,
        "start_time": float(config.minimum_time),
        "neighbors": int(config.latent_kernel_neighbors),
        "bandwidth_floor": float(config.latent_kernel_floor),
    }
    return EmpiricalLatentFlowEstimate(
        base_probability=base,
        target_probability=target,
        endpoint_embeddings=embeddings,
        base_semantic=base_semantic,
        target_semantic=target_semantic,
        base_flow=EmpiricalLatentConditionalFlow(
            endpoint_probability=base, **kwargs,
        ),
        target_flow=EmpiricalLatentConditionalFlow(
            endpoint_probability=target, **kwargs,
        ),
        beta=float(law.beta),
        ess_ratio=float(law.ess_ratio),
    )


def adapt_task_latent_field(
    field: DirectSemanticSimplexField,
    cache,
    spec,
    source_pool: torch.Tensor,
    support: FiniteSemanticSupport,
    candidates,
    rewards: torch.Tensor,
    *,
    config: LatentTaskAdaptationConfig,
    seed: int,
    device: torch.device | str,
) -> LatentTaskAdaptationResult:
    """Fit a small task-local adapter with RLFM or explicit Tilt Matching."""
    branch = str(config.branch).lower()
    if branch not in {"rlfm", "tilt_matching"}:
        raise ValueError("latent task adaptation branch must be rlfm or tilt_matching")
    if len(candidates) < 2:
        raise ValueError("latent task adaptation requires at least two endpoints")
    field.eval().requires_grad_(False)
    adapter = TaskLocalEdgeAdapter(int(field.cfg.hidden)).to(device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(config.lr))
    generator = torch.Generator().manual_seed(int(seed))
    reward = torch.as_tensor(
        rewards, dtype=support.embeddings.dtype, device=device,
    ).flatten().clamp(-1.0, 1.0)
    estimate = estimate_empirical_latent_flows(
        spec, source_pool, support, candidates, reward, config,
    )
    base_probability = estimate.base_probability.to(device)
    target_probability = estimate.target_probability.to(device)
    endpoint_embeddings = estimate.endpoint_embeddings.to(device)
    reward_mean = (base_probability * reward).sum()
    reward_scale = (
        base_probability * (reward - reward_mean).square()
    ).sum().sqrt().clamp_min(0.05)
    base_semantic = estimate.base_semantic.to(device)
    target_semantic_mean = estimate.target_semantic.to(device)
    source_pool = torch.as_tensor(source_pool).detach().cpu()
    base_flow = estimate.base_flow.to(device)
    target_flow = estimate.target_flow.to(device)

    def make_batch(
        local_generator, endpoint_probability, *, count=None, local_adapter=None,
    ):
        count = int(config.batch_size) if count is None else int(count)
        count = max(count, 2)
        endpoint_index = (
            torch.zeros(count, dtype=torch.long)
            if bool(config.endpoint_free)
            else torch.multinomial(
                endpoint_probability.detach().cpu(), count,
                replacement=True, generator=local_generator,
            )
        )
        source_index = torch.randint(
            len(source_pool), (count,), generator=local_generator,
        )
        sources = source_pool[source_index]
        endpoints = []
        if not bool(config.endpoint_free):
            for source, index in zip(sources, endpoint_index.tolist()):
                endpoint, _ = endpoint_for_candidate(
                    spec, source, candidates[index],
                    epsilon=float(config.endpoint_epsilon),
                )
                endpoints.append(endpoint)
            endpoints = torch.stack(endpoints)
        sampled_time = float(config.minimum_time) + (
            float(config.maximum_time) - float(config.minimum_time)
        ) * torch.rand((), generator=local_generator)
        times = sampled_time.expand(count).clone()
        batch = pack_graphs([spec] * count, device=device)
        context = GraphTaskContext.from_tasks(
            [cache.x] * count, [cache.y] * count,
            probe_count=int(field.cfg.probe_count),
        ).to(device)
        target_semantic = endpoint_embeddings[endpoint_index.to(device)]
        source_semantic = torch.stack([
            finite_support_semantic_state(
                spec, source.to(device), support,
            )[0]
            for source in sources
        ])
        if bool(config.rollout_consistent):
            sphere = probability_to_sphere(
                batch, sources.to(device).flatten(),
            )

            def rollout_velocity(state, model_time):
                probability = state.square().reshape(count, spec.num_edges)
                current_rows = []
                consequence_rows = []
                for particle in range(count):
                    current_rows.append(finite_support_semantic_state(
                        spec, probability[particle], support,
                    )[0])
                current_state = torch.stack(current_rows)
                time_value = torch.full(
                    (count,), float(model_time), dtype=state.dtype, device=device,
                )
                requested = (
                    base_flow.velocity(current_state, time_value)
                    if bool(config.endpoint_free) else
                    (target_semantic - current_state)
                    / (1.0 - time_value[:, None]).clamp_min(0.05)
                )
                for particle in range(count):
                    consequence_rows.append(support_edge_consequence_features(
                        spec, probability[particle], support, requested[particle],
                    ))
                return semantic_conditioned_velocity(
                    field, batch, state, context, requested, time_value,
                    tuple(support for _ in range(count)),
                    current_semantic=current_state,
                    edge_consequence=torch.cat(consequence_rows, dim=0),
                    task_adapter=local_adapter,
                    early_score_gain=float(config.early_score_gain),
                    lower_layer_gain=float(config.lower_layer_gain),
                )

            duration = max(float(sampled_time) - float(config.minimum_time), 0.0)
            rollout_steps = max(int(config.rollout_steps), 1)
            rollout_dt = duration / rollout_steps
            with torch.no_grad():
                for rollout_step in range(rollout_steps):
                    sphere = sphere_rk2_step(
                        batch, sphere, rollout_velocity,
                        float(config.minimum_time) + rollout_step * rollout_dt,
                        rollout_dt,
                    )
            probability = sphere.square().reshape(count, spec.num_edges)
            current = torch.stack([
                finite_support_semantic_state(
                    spec, probability[particle], support,
                )[0]
                for particle in range(count)
            ])
            if bool(config.endpoint_free):
                tilted_velocity = target_flow.velocity(current, times.to(device))
                base_path_velocity = base_flow.velocity(current, times.to(device))
            else:
                tilted_velocity = (
                    target_semantic - current
                ) / (1.0 - times.to(device)[:, None]).clamp_min(0.05)
                base_path_velocity = tilted_velocity
            path_velocity = (
                tilted_velocity if branch == "rlfm" else
                base_path_velocity + float(config.tilt_step) * (
                    tilted_velocity - base_path_velocity
                )
            )
        else:
            if bool(config.endpoint_free):
                raise ValueError(
                    "endpoint-free task adaptation requires rollout_consistent=True"
                )
            bridge_time, remaining_time = refinement_bridge_coordinates(
                times, float(config.minimum_time),
            )
            sphere, _bridge_velocity = sphere_bridge(
                batch,
                sources.to(device).flatten(),
                endpoints.to(device).flatten(),
                bridge_time.to(device),
            )
            current = None
            path_velocity = (target_semantic - source_semantic) / remaining_time
            base_path_velocity = path_velocity
        current = []
        consequence = []
        probability = sphere.square().reshape(count, spec.num_edges)
        for particle in range(count):
            state, _ = finite_support_semantic_state(
                spec, probability[particle], support,
            )
            current.append(state)
            consequence.append(support_edge_consequence_features(
                spec, probability[particle], support, path_velocity[particle],
            ))
        current = torch.stack(current)
        return {
            "count": count,
            "endpoint_index": endpoint_index.to(device),
            "batch": batch,
            "sphere": sphere,
            "times": times.to(device),
            "path_velocity": path_velocity,
            "base_path_velocity": base_path_velocity,
            "current": current,
            "consequence": torch.cat(consequence, dim=0),
            "context": context,
        }

    def objectives(payload, local_adapter):
        count = int(payload["count"])
        base_requested = (
            payload["base_path_velocity"]
            if bool(config.endpoint_free) and branch == "tilt_matching"
            else payload["path_velocity"]
        )
        with torch.no_grad():
            base_velocity = semantic_conditioned_velocity(
                field,
                payload["batch"], payload["sphere"], payload["context"],
                base_requested, payload["times"],
                tuple(support for _ in range(count)),
                current_semantic=payload["current"],
                edge_consequence=payload["consequence"],
                early_score_gain=float(config.early_score_gain),
                lower_layer_gain=float(config.lower_layer_gain),
            )
            base_objective = direct_semantic_field_loss(
                payload["batch"], payload["sphere"], base_velocity,
                base_requested,
                tuple(support for _ in range(count)),
                step_size=float(config.projection_step),
                kinetic_weight=0.0, inactive_weight=0.0,
            )
        adapted_velocity = semantic_conditioned_velocity(
            field,
            payload["batch"], payload["sphere"], payload["context"],
            payload["path_velocity"], payload["times"],
            tuple(support for _ in range(count)),
            current_semantic=payload["current"],
            edge_consequence=payload["consequence"],
            task_adapter=local_adapter,
            early_score_gain=float(config.early_score_gain),
            lower_layer_gain=float(config.lower_layer_gain),
        )
        adapted_objective = direct_semantic_field_loss(
            payload["batch"], payload["sphere"], adapted_velocity,
            payload["path_velocity"],
            tuple(support for _ in range(count)),
            step_size=float(config.projection_step),
            kinetic_weight=0.0, inactive_weight=0.0,
        )
        if branch == "rlfm" and not bool(config.endpoint_free):
            ratio = (
                target_probability[payload["endpoint_index"]]
                / base_probability[payload["endpoint_index"]].clamp_min(1.0e-12)
            )
            ratio = ratio / ratio.mean().clamp_min(1.0e-12)
            target_velocity = payload["path_velocity"]
            per_sample = (
                adapted_objective.induced_velocity - target_velocity
            ).square().sum(dim=1) / target_velocity.square().sum(dim=1).clamp_min(1.0e-4)
            loss = (ratio * per_sample).mean()
        elif branch == "tilt_matching" and not bool(config.endpoint_free):
            advantage = (
                reward[payload["endpoint_index"]] - reward_mean
            ) / reward_scale
            target_correction = (
                float(config.tilt_step) * advantage[:, None]
                * (payload["path_velocity"] - base_objective.induced_velocity)
            ).detach()
            target_velocity = (
                base_objective.induced_velocity + target_correction
            ).detach()
            predicted_correction = (
                adapted_objective.induced_velocity - base_objective.induced_velocity
            )
            per_sample = (
                predicted_correction - target_correction
            ).square().sum(dim=1) / target_correction.square().sum(
                dim=1,
            ).clamp_min(1.0e-4)
            loss = per_sample.mean()
        else:
            # The support bank estimates the empirical latent endpoint law;
            # it does not choose a route for this sample.  The adapter is fit
            # only through the latent velocity induced by a simplex step.
            target_velocity = payload["path_velocity"].detach()
            per_sample = (
                adapted_objective.induced_velocity - target_velocity
            ).square().sum(dim=1) / target_velocity.square().sum(
                dim=1,
            ).clamp_min(1.0e-4)
            loss = per_sample.mean()
        return base_objective, adapted_objective, target_velocity, loss

    @torch.no_grad()
    def evaluate_query(payload):
        base_objective, adapted_objective, target_velocity, _loss = objectives(
            payload, adapter,
        )
        path = payload["path_velocity"]
        target_error = (
            adapted_objective.induced_velocity - target_velocity
        ).square().sum(dim=1) / target_velocity.square().sum(dim=1).clamp_min(1.0e-4)
        required_correction = target_velocity - base_objective.induced_velocity
        learned_correction = (
            adapted_objective.induced_velocity - base_objective.induced_velocity
        )
        correction_energy = required_correction.square().sum(dim=1)
        informative = correction_energy > 1.0e-6
        if bool(informative.any()):
            correction_cosine = torch.nn.functional.cosine_similarity(
                learned_correction[informative], required_correction[informative], dim=1,
            ).mean()
            correction_error = (
                learned_correction[informative] - required_correction[informative]
            ).square().sum(dim=1) / correction_energy[informative].clamp_min(1.0e-6)
            correction_norm_ratio = (
                learned_correction[informative].norm(dim=1).mean()
                / required_correction[informative].norm(dim=1).mean().clamp_min(1.0e-8)
            )
        else:
            correction_cosine = torch.zeros((), device=path.device)
            correction_error = torch.zeros((), device=path.device)
            correction_norm_ratio = torch.zeros((), device=path.device)
        return {
            "target_cosine": float(torch.nn.functional.cosine_similarity(
                adapted_objective.induced_velocity, target_velocity, dim=1,
            ).mean()),
            "path_cosine": float(torch.nn.functional.cosine_similarity(
                adapted_objective.induced_velocity, path, dim=1,
            ).mean()),
            "base_path_cosine": float(torch.nn.functional.cosine_similarity(
                base_objective.induced_velocity, path, dim=1,
            ).mean()),
            "relative_target_error": float(target_error.mean()),
            "relative_path_error": float(adapted_objective.semantic_error.mean()),
            "induced_norm_ratio": float(
                adapted_objective.induced_velocity.norm(dim=1).mean()
                / path.norm(dim=1).mean().clamp_min(1.0e-8)
            ),
            "informative_correction_fraction": float(informative.float().mean()),
            "correction_cosine": float(correction_cosine),
            "relative_correction_error": float(correction_error.mean()),
            "correction_norm_ratio": float(correction_norm_ratio),
            "latent_velocity_dispersion": float(
                path.std(dim=0, unbiased=False).square().sum().sqrt()
            ),
            "latent_velocity_mean_norm": float(path.mean(dim=0).norm()),
        }

    query_probability = target_probability if branch == "rlfm" else base_probability
    query = make_batch(
        torch.Generator().manual_seed(int(seed) + 900001), query_probability,
        count=int(config.query_size), local_adapter=adapter,
    )
    query_before = evaluate_query(query)
    curve = []
    for step in range(int(config.steps)):
        payload = make_batch(
            generator, base_probability, local_adapter=adapter,
        )
        base_objective, adapted_objective, target_velocity, loss = objectives(
            payload, adapter,
        )
        anchor = adapter.weight.square().mean() + adapter.bias.square()
        total = loss + float(config.adapter_anchor) * anchor
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(config.grad_clip))
        optimizer.step()
        if step == 0 or (step + 1) % max(int(config.log_every), 1) == 0:
            curve.append({
                "step": step + 1,
                "branch": branch,
                "loss": float(loss.detach()),
                "target_cosine": float(torch.nn.functional.cosine_similarity(
                    adapted_objective.induced_velocity.detach(), target_velocity, dim=1,
                ).mean()),
                "path_cosine": float(torch.nn.functional.cosine_similarity(
                    adapted_objective.induced_velocity.detach(), payload["path_velocity"], dim=1,
                ).mean()),
                "base_path_cosine": float(torch.nn.functional.cosine_similarity(
                    base_objective.induced_velocity, payload["path_velocity"], dim=1,
                ).mean()),
                "relative_path_error": float(adapted_objective.semantic_error.mean().detach()),
                "adapter_norm": float(adapter.weight.norm().detach()),
            })
    query_after = evaluate_query(query)
    return LatentTaskAdaptationResult(
        adapter=adapter,
        curve=tuple(curve),
        base_probability=base_probability.detach().cpu(),
        target_probability=target_probability.detach().cpu(),
        endpoint_embeddings=endpoint_embeddings.detach().cpu(),
        base_semantic=base_semantic.detach().cpu(),
        target_semantic=target_semantic_mean.detach().cpu(),
        base_flow=base_flow.to("cpu"),
        target_flow=target_flow.to("cpu"),
        beta=float(estimate.beta),
        ess_ratio=float(estimate.ess_ratio),
        query_before=query_before,
        query_after=query_after,
    )


__all__ = [
    "AnnealedLatentConditionalFlow",
    "EmpiricalLatentConditionalFlow",
    "EmpiricalLatentFlowEstimate",
    "LatentTaskAdaptationConfig",
    "LatentTaskAdaptationResult",
    "adapt_task_latent_field",
    "estimate_empirical_latent_flows",
    "refinement_bridge_coordinates",
    "semantic_conditioned_velocity",
]
