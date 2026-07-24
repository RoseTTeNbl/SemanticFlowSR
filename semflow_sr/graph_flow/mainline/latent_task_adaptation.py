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
from ..geometry import probability_to_sphere, sphere_bridge, sphere_rk2_step
from ..model import GraphTaskContext
from ..spec import pack_graphs
from .endpoint_population import ess_controlled_gibbs_law
from .semantic_field import (
    DirectSemanticSimplexField,
    TaskLocalEdgeAdapter,
    direct_semantic_field_loss,
)
from .semantic_refinement import (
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


@dataclass(frozen=True)
class LatentTaskAdaptationResult:
    adapter: TaskLocalEdgeAdapter
    curve: tuple[dict, ...]
    base_probability: torch.Tensor
    target_probability: torch.Tensor
    endpoint_embeddings: torch.Tensor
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
    base_probability, law, endpoint_embeddings = _candidate_law(
        spec, source_pool, support, candidates, reward, config,
    )
    base_probability = base_probability.to(device)
    target_probability = law.probability.to(device)
    endpoint_embeddings = endpoint_embeddings.to(device)
    reward_mean = (base_probability * reward).sum()
    reward_scale = (
        base_probability * (reward - reward_mean).square()
    ).sum().sqrt().clamp_min(0.05)
    source_pool = torch.as_tensor(source_pool).detach().cpu()

    def make_batch(
        local_generator, endpoint_probability, *, count=None, local_adapter=None,
    ):
        count = int(config.batch_size) if count is None else int(count)
        count = max(count, 2)
        endpoint_index = torch.multinomial(
            endpoint_probability.detach().cpu(), count,
            replacement=True, generator=local_generator,
        )
        source_index = torch.randint(
            len(source_pool), (count,), generator=local_generator,
        )
        sources = source_pool[source_index]
        endpoints = []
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
                    target_semantic - current_state
                ) / (1.0 - time_value[:, None]).clamp_min(0.05)
                for particle in range(count):
                    consequence_rows.append(support_edge_consequence_features(
                        spec, probability[particle], support, requested[particle],
                    ))
                return field.forward_sphere(
                    batch, state, context, requested, time_value,
                    current_semantic=current_state,
                    edge_consequence=torch.cat(consequence_rows, dim=0),
                    task_adapter=local_adapter,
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
            path_velocity = (
                target_semantic - current
            ) / (1.0 - times.to(device)[:, None]).clamp_min(0.05)
        else:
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
            "current": current,
            "consequence": torch.cat(consequence, dim=0),
            "context": context,
        }

    def objectives(payload, local_adapter):
        count = int(payload["count"])
        with torch.no_grad():
            base_velocity = field.forward_sphere(
                payload["batch"], payload["sphere"], payload["context"],
                payload["path_velocity"], payload["times"],
                current_semantic=payload["current"],
                edge_consequence=payload["consequence"],
            )
            base_objective = direct_semantic_field_loss(
                payload["batch"], payload["sphere"], base_velocity,
                payload["path_velocity"],
                tuple(support for _ in range(count)),
                step_size=float(config.projection_step),
                kinetic_weight=0.0, inactive_weight=0.0,
            )
        adapted_velocity = field.forward_sphere(
            payload["batch"], payload["sphere"], payload["context"],
            payload["path_velocity"], payload["times"],
            current_semantic=payload["current"],
            edge_consequence=payload["consequence"],
            task_adapter=local_adapter,
        )
        adapted_objective = direct_semantic_field_loss(
            payload["batch"], payload["sphere"], adapted_velocity,
            payload["path_velocity"],
            tuple(support for _ in range(count)),
            step_size=float(config.projection_step),
            kinetic_weight=0.0, inactive_weight=0.0,
        )
        if branch == "rlfm":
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
        else:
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
        beta=float(law.beta),
        ess_ratio=float(law.ess_ratio),
        query_before=query_before,
        query_after=query_after,
    )


__all__ = [
    "LatentTaskAdaptationConfig",
    "LatentTaskAdaptationResult",
    "adapt_task_latent_field",
    "refinement_bridge_coordinates",
]
