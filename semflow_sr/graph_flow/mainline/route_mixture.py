"""Exact semantic mirror dynamics on a finite mixture of complete routes.

This chart deliberately treats a decoded route as an atom.  Its probability is
``w_i``, rather than the product of independently parameterized row
probabilities.  Row probabilities are only a derived marginal for diagnostics
and for consumers that require a graph-shaped view of the mixture.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import torch

from ..data import endpoint_for_candidate, evaluate_candidate, sample_sources
from ..executor import decode_choices, decode_graph, execute_hard_choice_batch
from ..spec import GraphSpec, GraphState
from ..spec import build_graph_spec, uniform_edge_prob
from .data_loading import load_task_caches
from .endpoint_population import (
    compile_endpoint_family,
    ess_controlled_gibbs_law,
    load_endpoint_cache,
)
from .importance_semantic_support import build_importance_semantic_support
from .semantic_coordinate import task_semantic_coordinate
from .semantic_refinement import FiniteSemanticSupport
from .semantic_metric_training import load_semantic_metric
from .reference import load_reference_checkpoint, rollout_task_endpoint
from .support_search import search_reference_support


@dataclass(frozen=True)
class ParticleRoutePriors:
    """Source-conditioned priors for a mixture of complete-route laws."""

    weight: torch.Tensor  # [particle,route]
    route_log_likelihood: torch.Tensor  # [particle,route]
    basin_route: torch.Tensor  # [particle]
    unique_basins: int
    effective_sample_ratio: torch.Tensor  # [particle]


def complete_route_log_likelihood(
    spec: GraphSpec,
    probability: torch.Tensor,
    support: FiniteSemanticSupport,
    *,
    minimum: float = 1.0e-30,
) -> torch.Tensor:
    """Exact decoder-fiber log likelihood for every particle and route.

    Inactive rows are marginalized, so they never contribute spurious factors.
    This is the joint route event, not a sum of independently normalized edge
    marginals.
    """
    value = torch.as_tensor(probability)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2 or int(value.shape[1]) != spec.num_edges:
        raise ValueError("particle route likelihood expects [particle,edge]")
    choices = support.choices.to(value.device)
    active = support.active_rows.to(value.device)
    row_begin = spec.row_ptr[:-1].to(value.device, torch.long)
    selected = row_begin.unsqueeze(0) + choices
    selected_probability = value[:, selected].clamp_min(float(minimum))
    return torch.where(
        active.unsqueeze(0),
        selected_probability.log(),
        torch.zeros_like(selected_probability),
    ).sum(dim=2)


def particle_route_priors(
    spec: GraphSpec,
    support: FiniteSemanticSupport,
    particle_count: int,
    *,
    source_probability: torch.Tensor | None = None,
    temperature: float = 1.0,
    basin_mass: float = 0.25,
    uniform_particles: int = 0,
    target_ess_ratio: float | None = None,
    particle_logit_noise: float = 0.0,
    minimum: float = 1.0e-8,
) -> ParticleRoutePriors:
    """Build diverse, source-aware complete-route priors.

    Reference endpoints supply the natural route likelihood.  A bounded,
    reward-blind basin mass prevents diffuse sources from all starting at the
    same conditional mean.  Basin routes are selected without replacement when
    possible, using each particle's own likelihood ranking.
    """
    count = max(int(particle_count), 1)
    route_count = int(len(support.choices))
    device = support.embeddings.device
    dtype = support.embeddings.dtype
    if source_probability is None:
        probability = torch.empty(count, spec.num_edges, device=device, dtype=dtype)
        base = uniform_edge_prob(spec).to(device=device, dtype=dtype)
        probability[:] = base
    else:
        raw = torch.as_tensor(source_probability, device=device, dtype=dtype)
        if raw.ndim == 1:
            raw = raw.unsqueeze(0)
        if int(raw.shape[1]) != spec.num_edges:
            raise ValueError("source probability does not match graph edges")
        if len(raw) < count:
            raw = raw[torch.arange(count, device=device) % len(raw)]
        probability = raw[:count]
    log_likelihood = complete_route_log_likelihood(spec, probability, support)
    scaled = log_likelihood / max(float(temperature), 1.0e-6)
    if target_ess_ratio is not None and float(target_ess_ratio) > 0.0:
        target = min(max(float(target_ess_ratio), 1.0 / max(route_count, 1)), 1.0)
        # Increase temperature only when the source likelihood has collapsed
        # below the requested route-support ESS.  This is a deterministic
        # source warm-start, not a reward-dependent route selector.
        for particle in range(count):
            trial = scaled[particle].clone()
            for _ in range(24):
                probability = torch.softmax(trial, dim=0)
                ess = 1.0 / (float(route_count) * probability.square().sum()).clamp_min(1.0e-12)
                if float(ess) >= target:
                    break
                trial = trial * 0.75
            scaled[particle] = trial
    base_weight = torch.softmax(scaled, dim=1)
    if float(particle_logit_noise) > 0.0 and count > 1:
        # Reward-blind source diversification.  This samples nearby source
        # basins before the reward tilt; it is not a route target or planner.
        noise = torch.randn_like(scaled) * float(particle_logit_noise)
        base_weight = torch.softmax(scaled + noise, dim=1)
    uniform_count = min(max(int(uniform_particles), 0), count)
    if uniform_count:
        base_weight[:uniform_count] = 1.0 / float(route_count)
    used: set[int] = set()
    basin = []
    for particle in range(count):
        order = scaled[particle].argsort(descending=True).tolist()
        chosen = next((int(index) for index in order if int(index) not in used), int(order[0]))
        basin.append(chosen)
        used.add(chosen)
    basin_route = torch.tensor(basin, device=device, dtype=torch.long)
    seed_weight = torch.full_like(base_weight, float(minimum))
    seed_weight[torch.arange(count, device=device), basin_route] = 1.0
    seed_weight /= seed_weight.sum(dim=1, keepdim=True)
    amount = min(max(float(basin_mass), 0.0), 1.0)
    weight = (1.0 - amount) * base_weight + amount * seed_weight
    weight = weight.clamp_min(float(minimum))
    weight /= weight.sum(dim=1, keepdim=True)
    effective_sample_ratio = 1.0 / (
        float(route_count) * weight.square().sum(dim=1).clamp_min(1.0e-12)
    )
    return ParticleRoutePriors(
        weight=weight,
        route_log_likelihood=log_likelihood,
        basin_route=basin_route,
        unique_basins=len(set(basin)),
        effective_sample_ratio=effective_sample_ratio,
    )


def reward_tilted_route_weights(
    base_weight: torch.Tensor,
    reward: torch.Tensor,
    beta: float | torch.Tensor,
) -> torch.Tensor:
    """Exact Esscher tilt of each particle's complete-route prior."""
    base = torch.as_tensor(base_weight)
    if base.ndim == 1:
        base = base.unsqueeze(0)
    value = torch.as_tensor(reward, device=base.device, dtype=base.dtype).flatten()
    if int(base.shape[1]) != int(value.numel()):
        raise ValueError("reward count does not match route prior")
    amount = torch.as_tensor(beta, device=base.device, dtype=base.dtype)
    return torch.softmax(base.clamp_min(1.0e-30).log() + amount * value.unsqueeze(0), dim=1)


def analytic_projective_route_scores(
    support: FiniteSemanticSupport,
    target: torch.Tensor,
) -> torch.Tensor:
    """Approximate affine-fitted R2 from the shared projective coordinate.

    Before JL compression, the inner product of two unit projective curve
    features is their squared correlation.  Cosine normalization removes the
    small fixed-projection norm distortion while preserving that ordering.
    """
    embedding = torch.as_tensor(support.embeddings)
    goal = torch.as_tensor(target, device=embedding.device, dtype=embedding.dtype)
    return torch.nn.functional.cosine_similarity(
        embedding, goal.unsqueeze(0), dim=1, eps=1.0e-8,
    )


def _finite_pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    x = torch.as_tensor(left).float().flatten()
    y = torch.as_tensor(right).float().flatten()
    mask = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return None
    x, y = x - x.mean(), y - y.mean()
    denominator = x.norm() * y.norm()
    return None if float(denominator) <= 1.0e-12 else float((x * y).sum() / denominator)


def particle_reward_tilt_betas(
    base_weight: torch.Tensor,
    reward: torch.Tensor,
    *,
    target_ess_ratio: float,
    beta_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose a stable reward-tilt beta separately for each particle prior.

    The ESS target is relative to each particle's available support.  This is
    the correct discrete Gibbs continuation when source particles have
    different route likelihoods; using one beta computed from a uniform law
    silently over-tilts some particles and under-tilts others.
    """
    base = torch.as_tensor(base_weight)
    if base.ndim == 1:
        base = base.unsqueeze(0)
    value = torch.as_tensor(reward, device=base.device, dtype=base.dtype).flatten()
    route_count = int(base.shape[1])
    base_ess = 1.0 / (
        float(route_count) * base.square().sum(dim=1).clamp_min(1.0e-12)
    )
    target = (base_ess * float(target_ess_ratio)).clamp(
        min=1.0 / max(route_count, 1), max=1.0,
    )
    betas = torch.zeros(len(base), dtype=base.dtype, device=base.device)
    for particle in range(len(base)):
        def ess(beta: float) -> torch.Tensor:
            tilted = reward_tilted_route_weights(
                base[particle], value, beta,
            )[0]
            return 1.0 / (
                float(route_count) * tilted.square().sum().clamp_min(1.0e-12)
            )
        if float(ess(float(beta_max))) >= float(target[particle]):
            betas[particle] = float(beta_max)
            continue
        left, right = 0.0, float(beta_max)
        for _ in range(32):
            middle = 0.5 * (left + right)
            if float(ess(middle)) >= float(target[particle]):
                left = middle
            else:
                right = middle
        betas[particle] = left
    return betas, base_ess


def normalize_route_weights(
    weight: torch.Tensor | None,
    count: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a strictly positive probability vector over complete routes."""
    if int(count) < 1:
        raise ValueError("route mixture needs at least one complete route")
    if weight is None:
        return torch.full((int(count),), 1.0 / float(count), device=device, dtype=dtype)
    value = torch.as_tensor(weight, dtype=dtype, device=device).flatten()
    if int(value.numel()) != int(count):
        raise ValueError("route mixture weight count does not match support")
    return value.clamp_min(1.0e-12) / value.clamp_min(1.0e-12).sum()


def route_mixture_state(
    support: FiniteSemanticSupport,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Return the exact mixture mean in the shared semantic coordinate."""
    embedding = torch.as_tensor(support.embeddings)
    value = normalize_route_weights(
        weight, len(embedding), device=embedding.device, dtype=embedding.dtype,
    )
    return (value[:, None] * embedding).sum(dim=0)


def route_mixture_edge_marginals(
    spec: GraphSpec,
    support: FiniteSemanticSupport,
    weight: torch.Tensor,
    *,
    inactive_fallback: torch.Tensor | None = None,
) -> torch.Tensor:
    """Marginalize route atoms into valid categorical probabilities per row.

    A decoded route may leave graph rows inactive.  Their missing mass is filled
    from ``inactive_fallback`` (uniform if omitted), so this conversion never
    alters the route law and cannot be used to reconstruct a route probability.
    """
    embedding = support.embeddings
    value = normalize_route_weights(
        weight, len(embedding), device=embedding.device, dtype=embedding.dtype,
    )
    choices = support.choices.to(embedding.device)
    active = support.active_rows.to(embedding.device)
    if inactive_fallback is None:
        fallback = torch.empty(spec.num_edges, dtype=embedding.dtype, device=embedding.device)
        for row in range(spec.num_rows):
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            fallback[begin:end] = 1.0 / float(end - begin)
    else:
        fallback = torch.as_tensor(inactive_fallback, dtype=embedding.dtype, device=embedding.device)
        if int(fallback.numel()) != spec.num_edges:
            raise ValueError("route-mixture fallback does not match graph edges")
    result = torch.zeros(spec.num_edges, dtype=embedding.dtype, device=embedding.device)
    row_begin = spec.row_ptr[:-1].to(device=embedding.device, dtype=torch.long)
    selected = row_begin.unsqueeze(0) + choices
    for row in range(spec.num_rows):
        used = active[:, row]
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        if bool(used.any()):
            result.index_add_(0, selected[used, row], value[used])
        active_mass = value[used].sum()
        result[begin:end] += (1.0 - active_mass) * fallback[begin:end]
    return result


def _known_task_support(cache, spec, metric, stage, generator, device):
    coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
    family = list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        family.append(cache.bootstrap_candidate)
    family = [item for item in family if item.valid]
    if not family:
        raise ValueError(f"task {cache.task_id} has no bootstrap family")
    base = uniform_edge_prob(spec)
    proposals = [base]
    for candidate in family:
        endpoint, _ = endpoint_for_candidate(
            spec, base, candidate,
            epsilon=float(stage.get("support_endpoint_epsilon", 0.05)),
        )
        proposals.append(endpoint)
    support = build_importance_semantic_support(
        spec, torch.stack(proposals), coordinate,
        samples_per_proposal=int(stage.get("support_samples_per_proposal", 8)),
        generator=generator, device=device,
        required_choices=torch.tensor([item.choices for item in family], dtype=torch.long),
    )
    return support, coordinate.target, {
        "support_source": "known_bootstrap",
        "rewards": None,
        "source_probabilities": None,
        "initial_reference_best_r2": None,
        "evaluated_count": 0,
        "unique_fibers": len(support.choices),
    }


@torch.no_grad()
def _gt_free_task_support(cache, spec, metric, reference, stage, seed, device):
    """Build a complete-route bank from frozen reference rollouts and CEM."""
    coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
    particles = int(stage.get("proposal_particles", 8))
    sources = sample_sources(
        spec, particles, torch.Generator().manual_seed(int(seed)),
    )
    endpoints = rollout_task_endpoint(
        reference, cache, spec, sources, device,
        steps=int(stage.get("proposal_ode_steps", 8)),
    ).detach().cpu()
    bank = search_reference_support(
        spec, endpoints, cache.x, cache.y, device,
        seed=int(seed) + 1031,
        threshold=float(stage.get("support_threshold", 0.01)),
        proposal_power=float(stage.get("support_proposal_power", 0.5)),
        rounds=int(stage.get("support_rounds", 3)),
        samples=int(stage.get("support_samples", 64)),
        elites=int(stage.get("support_elites", 8)),
        smoothing=float(stage.get("support_smoothing", 0.6)),
        floor=float(stage.get("support_floor", 0.05)),
        bank_size=int(stage.get("support_bank_size", 32)),
        complexity_weight=float(stage.get("complexity_weight", 0.0)),
        protected_chain_weight=float(stage.get("protected_chain_weight", 0.0)),
        cancellation_weight=float(stage.get("cancellation_weight", 0.0)),
        semantic_x=coordinate.x,
        route_coordinate_alternatives=int(
            stage.get("route_coordinate_alternatives", 0)
        ),
        route_coordinate_sweeps=int(stage.get("route_coordinate_sweeps", 1)),
    )
    embeddings = coordinate.embed(bank.curves.to(device))
    support = FiniteSemanticSupport(
        choices=bank.choices.to(device),
        active_rows=bank.active_rows.to(device),
        embeddings=embeddings,
        base_weights=None,
        length_normalize=False,
    )
    return support, coordinate.target, {
        "support_source": "gt_free_reference_cem",
        "rewards": bank.rewards.to(device=device, dtype=embeddings.dtype),
        "source_probabilities": endpoints.to(device=device, dtype=embeddings.dtype),
        "initial_reference_best_r2": float(bank.initial_best_r2),
        "evaluated_count": int(bank.evaluated_count),
        "unique_fibers": int(bank.unique_fibers),
    }


def _support_from_candidates(cache, spec, coordinate, candidates, device):
    choices = torch.tensor([candidate.choices for candidate in candidates], dtype=torch.long)
    active = torch.zeros(len(choices), spec.num_rows, dtype=torch.bool)
    for index, candidate in enumerate(candidates):
        active[index, list(candidate.active_rows)] = True
    curves = execute_hard_choice_batch(spec, choices.to(device), coordinate.x)
    embeddings = coordinate.embed(curves)
    rewards = torch.tensor(
        [float(candidate.fitted_r2) for candidate in candidates],
        device=device, dtype=embeddings.dtype,
    )
    return FiniteSemanticSupport(
        choices=choices.to(device), active_rows=active.to(device),
        embeddings=embeddings, base_weights=None, length_normalize=False,
    ), rewards


def _merge_reward_supports(parts, *, bank_size: int):
    retained = {}
    for support, reward in parts:
        for index, (choice, active) in enumerate(zip(
            support.choices.detach().cpu(), support.active_rows.detach().cpu(),
        )):
            key = _fiber_key(choice, active)
            previous = retained.get(key)
            score = float(reward[index])
            if previous is None or score > previous[0]:
                retained[key] = (score, support, index)
    selected = sorted(retained.values(), key=lambda item: item[0], reverse=True)[
        : max(int(bank_size), 1)
    ]
    if not selected:
        raise ValueError("hybrid route proposal produced an empty bank")
    choices = torch.stack([item[1].choices[item[2]] for item in selected])
    active = torch.stack([item[1].active_rows[item[2]] for item in selected])
    embeddings = torch.stack([item[1].embeddings[item[2]] for item in selected])
    rewards = torch.tensor(
        [item[0] for item in selected], device=embeddings.device, dtype=embeddings.dtype,
    )
    return FiniteSemanticSupport(
        choices=choices, active_rows=active, embeddings=embeddings,
        base_weights=None, length_normalize=False,
    ), rewards


@torch.no_grad()
def _hybrid_task_support(
    cache, spec, metric, reference, solver_records, stage, seed, device,
):
    """Use cached fast-GP routes first, then reference+CEM only as fallback."""
    coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
    payload = solver_records.get(cache.task_id)
    candidates = () if payload is None else compile_endpoint_family(
        spec, payload, cache.x, cache.y,
        minimum_r2=float(stage.get("solver_minimum_r2", 0.0)),
        max_modes=int(stage.get("solver_max_modes", 8)),
    )
    parts = []
    solver_best = -1.0
    if candidates:
        solver_support, solver_reward = _support_from_candidates(
            cache, spec, coordinate, candidates, device,
        )
        parts.append((solver_support, solver_reward))
        solver_best = float(solver_reward.max())
    skip_threshold = float(stage.get("skip_cem_if_solver_r2", 0.95))
    cem_info = {
        "initial_reference_best_r2": None,
        "evaluated_count": 0,
        "unique_fibers": 0,
        "source_probabilities": None,
    }
    if solver_best <= skip_threshold:
        cem_support, _target, cem_info = _gt_free_task_support(
            cache, spec, metric, reference, stage, seed, device,
        )
        parts.append((cem_support, cem_info["rewards"]))
    support, rewards = _merge_reward_supports(
        parts, bank_size=int(stage.get("support_bank_size", 32)),
    )
    return support, coordinate.target, {
        "support_source": "gt_free_fast_gp_reference_cem",
        "rewards": rewards,
        "source_probabilities": cem_info.get("source_probabilities"),
        "solver_best_r2": solver_best,
        "solver_route_count": len(candidates),
        "initial_reference_best_r2": cem_info["initial_reference_best_r2"],
        "evaluated_count": cem_info["evaluated_count"],
        "unique_fibers": cem_info["unique_fibers"],
    }


def _fiber_key(choices, active_rows):
    return tuple(
        (int(row), int(choices[row]))
        for row in torch.as_tensor(active_rows).nonzero().flatten().tolist()
    )


def _family_mass(support, weight, cache):
    family = list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        family.append(cache.bootstrap_candidate)
    keys = {
        tuple((int(row), int(candidate.choices[row])) for row in candidate.active_rows)
        for candidate in family if candidate.valid
    }
    support_keys = [_fiber_key(choice, active) for choice, active in zip(
        support.choices.detach().cpu(), support.active_rows.detach().cpu(),
    )]
    selected = torch.tensor(
        [key in keys for key in support_keys], device=weight.device, dtype=torch.bool,
    )
    return weight[selected].sum(), int(selected.sum())


def _evaluate_route(spec, support, index, cache):
    choices = support.choices[int(index)].detach().cpu().tolist()
    return evaluate_candidate(
        decode_choices(spec, choices), spec, cache.x, cache.y, coefficient_steps=12,
    )


def _candidate_fiber_key(candidate) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(row), int(candidate.choices[row])) for row in candidate.active_rows
    )


def _support_fiber_keys(support: FiniteSemanticSupport) -> set[tuple[tuple[int, int], ...]]:
    return {
        _fiber_key(choices, active)
        for choices, active in zip(
            support.choices.detach().cpu(), support.active_rows.detach().cpu(),
        )
    }


def _evaluate_probability(spec, probability, cache):
    state = GraphState(spec, torch.as_tensor(probability).detach().cpu())
    return evaluate_candidate(
        decode_graph(state), spec, cache.x, cache.y, coefficient_steps=12,
    )


def _rollout_route_particles(
    support: FiniteSemanticSupport,
    initial_weight: torch.Tensor,
    target: torch.Tensor,
    *,
    target_law: str,
    reward: torch.Tensor | None,
    rollout_steps: int,
    stage: dict,
    record_trajectory: bool,
):
    """Evolve independent complete-route laws without averaging particles."""
    weight = torch.as_tensor(initial_weight)
    if weight.ndim != 2:
        raise ValueError("particle route rollout expects [particle,route] priors")
    base_weight = weight.clone()
    dt = 1.0 / max(int(rollout_steps), 1)
    curves = [[] for _ in range(len(weight))]
    gibbs_beta = None
    gibbs_ess_ratio = None
    gibbs_base_ess_ratio = None
    gibbs_beta_particles = None
    gibbs_ess_ratio_particles = None
    if target_law in {"reward_gibbs", "analytic_projective"}:
        if reward is None:
            raise ValueError("reward-Gibbs route flow requires evaluated support")
        # Each source particle has a different complete-route prior.  The
        # reward tilt therefore has to be calibrated against that particle's
        # own ESS; a single beta from a uniform law can collapse one basin
        # while barely moving another.
        gibbs_beta_particles, base_ess_particles = particle_reward_tilt_betas(
            base_weight,
            reward,
            target_ess_ratio=float(stage.get("target_ess_ratio", 0.50)),
            beta_max=float(stage.get("beta_max", 64.0)),
        )
        gibbs_beta = float(gibbs_beta_particles.mean())
        gibbs_base_ess_ratio = float(base_ess_particles.mean())
        gibbs_ess_ratio_particles = []
        for step_index in range(rollout_steps):
            fraction = float(step_index + 1) / rollout_steps
            next_beta_particles = gibbs_beta_particles * fraction
            next_weight = torch.stack([
                reward_tilted_route_weights(
                    base_weight[particle], reward, next_beta_particles[particle],
                )[0]
                for particle in range(len(weight))
            ])
            for particle in range(len(weight)):
                beta_particle = float(gibbs_beta_particles[particle])
                beta = beta_particle * float(step_index) / rollout_steps
                state = route_mixture_state(support, weight[particle])
                expected_reward = (weight[particle] * reward).sum()
                score = beta_particle * (reward - expected_reward)
                derivative = (
                    weight[particle, :, None]
                    * score[:, None]
                    * (support.embeddings - state.unsqueeze(0))
                ).sum(dim=0)
                next_state = route_mixture_state(support, next_weight[particle])
                finite_velocity = (next_state - state) / dt
                curves[particle].append({
                    "step": step_index,
                    "beta": beta,
                    "relative_error": float(
                        (finite_velocity - derivative).square().sum()
                        / derivative.square().sum().clamp_min(1.0e-12)
                    ),
                    "cosine": float(torch.nn.functional.cosine_similarity(
                        finite_velocity, derivative, dim=0,
                    )),
                    "maximum_route_mass": float(weight[particle].max()),
                    "route_entropy": float(-(
                        weight[particle] * weight[particle].clamp_min(1.0e-12).log()
                    ).sum()),
                    "latent_distance": float((target - state).norm()),
                    "expected_reward": float(expected_reward),
                    **({
                        "route_weights": weight[particle].detach().cpu().tolist(),
                        "latent_state": state.detach().cpu().tolist(),
                    } if record_trajectory else {}),
                })
            gibbs_ess_ratio_particles = [
                float(1.0 / (
                    len(weight[particle]) * next_weight[particle].square().sum()
                ).clamp_min(1.0e-12))
                for particle in range(len(weight))
            ]
            gibbs_ess_ratio = float(sum(gibbs_ess_ratio_particles) / len(gibbs_ess_ratio_particles))
            weight = next_weight
    return (
        weight, curves, gibbs_beta, gibbs_ess_ratio,
        gibbs_beta_particles, gibbs_ess_ratio_particles,
        gibbs_base_ess_ratio,
    )


@torch.no_grad()
def train_route_mixture_semantic_gate(cfg: dict, *, profile_only: bool = False) -> dict:
    """Controlled finite-support gate for the complete-route mixture chart.

    There is intentionally no learned edge field here.  Every held-out route
    evolves by the same exact mixture mirror rule from uniform route weights.
    Existing bootstrap routes remain in the bank only to measure the state
    representation under a known-support condition; this is not an inference
    claim for an unseeded candidate generator.
    """
    stage = cfg.get("route_mixture_stage", {})
    support_source = str(stage.get("support_source", "known_bootstrap"))
    split = str(stage.get("split", "train"))
    seed, device, _root, caches = load_task_caches(
        cfg, split=split,
        limit=int(stage.get("task_limit", cfg.get("data", {}).get(
            "train_limit" if split == "train" else "test_limit", 0,
        ))) or None,
        allow_gt_bootstrap=support_source == "known_bootstrap",
    )
    metric, _payload = load_semantic_metric(stage["semantic_checkpoint"], device)
    metric.requires_grad_(False).eval()
    if support_source not in {
        "known_bootstrap", "gt_free_reference_cem", "gt_free_fast_gp_reference_cem",
    }:
        raise ValueError(f"unknown route-mixture support source: {support_source!r}")
    reference = None
    if support_source in {"gt_free_reference_cem", "gt_free_fast_gp_reference_cem"}:
        reference = load_reference_checkpoint(stage["reference_checkpoint"], device).freeze()
    solver_records = {}
    if support_source == "gt_free_fast_gp_reference_cem":
        solver_records = load_endpoint_cache(stage["solver_cache"])
    graph_cfg = cfg.get("graph", {})
    usable = (
        [cache for cache in caches if cache.bootstrap_family or cache.bootstrap_candidate]
        if support_source == "known_bootstrap" else list(caches)
    )
    validation_count = min(int(stage.get("validation_tasks", 4)), len(usable))
    validation = usable[-validation_count:]
    if not validation:
        raise ValueError("route-mixture gate needs at least two usable tasks")
    rollout_steps = max(int(stage.get("rollout_steps", 8)), 1)
    dt = 1.0 / rollout_steps
    out = Path(stage.get("results_root", "results/graph_flow/reference")) / str(
        stage.get("run_tag", "route_mixture_semantic_gate"),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    started = time.perf_counter()
    records = []
    record_trajectory = bool(stage.get("record_trajectory", False))
    for task_index, cache in enumerate(validation):
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        task_seed = seed + 730001 + task_index
        if support_source == "known_bootstrap":
            support, target, support_info = _known_task_support(
                cache, spec, metric, stage,
                torch.Generator().manual_seed(task_seed), device,
            )
        elif support_source == "gt_free_reference_cem":
            support, target, support_info = _gt_free_task_support(
                cache, spec, metric, reference, stage, task_seed, device,
            )
        else:
            support, target, support_info = _hybrid_task_support(
                cache, spec, metric, reference, solver_records, stage, task_seed, device,
            )
        particle_count = max(int(stage.get("mixture_particles", 1)), 1)
        priors = particle_route_priors(
            spec, support, particle_count,
            source_probability=support_info.get("source_probabilities"),
            temperature=float(stage.get("source_prior_temperature", 1.0)),
            basin_mass=float(stage.get("source_basin_mass", 0.0)),
            uniform_particles=int(stage.get("uniform_exploration_particles", 0)),
            target_ess_ratio=stage.get("source_prior_ess_ratio"),
            particle_logit_noise=float(stage.get("particle_logit_noise", 0.0)),
        )
        initial_weight = priors.weight
        initial_states = torch.stack([
            route_mixture_state(support, row) for row in initial_weight
        ])
        if support_info["rewards"] is None:
            quality_mask = None
            initial_particle_mass = torch.stack([
                _family_mass(support, row, cache)[0] for row in initial_weight
            ])
            initial_mass = initial_particle_mass.mean()
            _unused, family_routes = _family_mass(support, initial_weight[0], cache)
            support_best_r2 = 1.0
        else:
            reward = support_info["rewards"]
            quality_mask = reward > float(stage.get("success_threshold", 0.95))
            initial_particle_mass = initial_weight[:, quality_mask].sum(dim=1)
            initial_mass = initial_particle_mass.mean()
            family_routes = int(quality_mask.sum())
            support_best_r2 = float(reward.max())
        target_law = str(stage.get("target_law", "analytic_projective"))
        if target_law not in {"reward_gibbs", "analytic_projective"}:
            raise ValueError(f"unknown route-mixture target law: {target_law!r}")
        if target_law == "reward_gibbs" and support_info["rewards"] is None:
            raise ValueError("reward-Gibbs route flow requires evaluated GT-free support")
        analytic_scores = analytic_projective_route_scores(support, target)
        rollout_reward = (
            analytic_scores if target_law == "analytic_projective"
            else support_info["rewards"]
        )
        (
            weight,
            particle_curves,
            gibbs_beta,
            gibbs_ess_ratio,
            gibbs_beta_particles,
            gibbs_ess_ratio_particles,
            gibbs_base_ess_ratio,
        ) = _rollout_route_particles(
            support, initial_weight, target,
            target_law=target_law,
            reward=(rollout_reward if target_law in {"reward_gibbs", "analytic_projective"} else None),
            rollout_steps=rollout_steps,
            stage=stage,
            record_trajectory=record_trajectory,
        )
        final_states = torch.stack([
            route_mixture_state(support, row) for row in weight
        ])
        if quality_mask is None:
            final_particle_mass = torch.stack([
                _family_mass(support, row, cache)[0] for row in weight
            ])
            final_mass = final_particle_mass.mean()
        else:
            final_particle_mass = weight[:, quality_mask].sum(dim=1)
            final_mass = final_particle_mass.mean()
        route_indices = weight.argmax(dim=1)
        library_candidates = [
            _evaluate_route(spec, support, int(route_index), cache)
            for route_index in route_indices
        ]
        marginals = torch.stack([
            route_mixture_edge_marginals(spec, support, row) for row in weight
        ])
        candidates = [
            _evaluate_probability(spec, marginal, cache) for marginal in marginals
        ]
        best_particle = max(range(len(candidates)), key=lambda index: candidates[index].fitted_r2)
        route_index = int(route_indices[best_particle])
        candidate = candidates[best_particle]
        library_candidate = library_candidates[best_particle]
        support_fibers = _support_fiber_keys(support)
        particle_off_library = [
            _candidate_fiber_key(item) not in support_fibers for item in candidates
        ]
        particle_delta_support_best = [
            float(item.fitted_r2) - float(support_best_r2) for item in candidates
        ]
        support_examples = []
        if support_info["rewards"] is not None:
            example_count = min(4, len(support.choices))
            example_indices = torch.topk(
                support_info["rewards"], k=example_count,
            ).indices.tolist()
            for example_index in example_indices:
                example = _evaluate_route(spec, support, example_index, cache)
                support_examples.append({
                    "expression": example.expression,
                    "fitted_r2": float(example.fitted_r2),
                    "route_mass_mean": float(weight[:, int(example_index)].mean()),
                    "route_mass_max": float(weight[:, int(example_index)].max()),
                })
        particle_r2 = torch.tensor(
            [float(item.fitted_r2) for item in candidates], dtype=torch.float32,
        )
        library_particle_r2 = torch.tensor(
            [float(item.fitted_r2) for item in library_candidates], dtype=torch.float32,
        )
        particle_success = particle_r2 > float(stage.get("success_threshold", 0.95))
        particle_expressions = [item.expression for item in candidates]
        record = {
            "task_id": cache.task_id,
            "support_routes": len(support.choices),
            "support_source": support_info["support_source"],
            "target_law": target_law,
            "analytic_projective_reward_correlation": (
                None if support_info["rewards"] is None else _finite_pearson(
                    analytic_scores, support_info["rewards"],
                )
            ),
            "gibbs_beta": gibbs_beta,
            "gibbs_ess_ratio": gibbs_ess_ratio,
            "gibbs_base_ess_ratio": gibbs_base_ess_ratio,
            "gibbs_beta_particles": (
                None if gibbs_beta_particles is None
                else gibbs_beta_particles.detach().cpu().tolist()
            ),
            "gibbs_ess_ratio_particles": gibbs_ess_ratio_particles,
            "quality_routes_in_support": family_routes,
            "support_best_r2": support_best_r2,
            "support_has_success": bool(support_best_r2 > float(stage.get("success_threshold", 0.95))),
            "initial_quality_route_mass": float(initial_mass),
            "final_quality_route_mass": float(final_mass),
            "particle_initial_quality_route_mass": initial_particle_mass.detach().cpu().tolist(),
            "particle_final_quality_route_mass": final_particle_mass.detach().cpu().tolist(),
            "mixture_particles": int(particle_count),
            "source_unique_basins": int(priors.unique_basins),
            "source_basin_routes": priors.basin_route.detach().cpu().tolist(),
            "source_prior_ess_ratio": priors.effective_sample_ratio.detach().cpu().tolist(),
            "particle_success_rate": float(particle_success.float().mean()),
            "particle_best_r2": float(particle_r2.max()),
            "particle_mean_r2": float(particle_r2.mean()),
            "particle_unique_expressions": int(len(set(particle_expressions))),
            "particle_fitted_r2": particle_r2.tolist(),
            "particle_expressions": particle_expressions,
            "particle_off_library": particle_off_library,
            "particle_off_library_rate": sum(particle_off_library) / max(len(particle_off_library), 1),
            "particle_off_library_win_rate": sum(
                off_library and delta > 0.0
                for off_library, delta in zip(
                    particle_off_library, particle_delta_support_best,
                )
            ) / max(len(particle_off_library), 1),
            "particle_r2_minus_support_best": particle_delta_support_best,
            "library_particle_fitted_r2": library_particle_r2.tolist(),
            "library_particle_expressions": [item.expression for item in library_candidates],
            "initial_reference_best_r2": support_info["initial_reference_best_r2"],
            "solver_best_r2": support_info.get("solver_best_r2"),
            "solver_route_count": support_info.get("solver_route_count", 0),
            "support_evaluated_count": support_info["evaluated_count"],
            "support_unique_fibers": support_info["unique_fibers"],
            "initial_latent_distance": float(
                (target.unsqueeze(0) - initial_states).norm(dim=1).mean()
            ),
            "final_latent_distance": float(
                (target.unsqueeze(0) - final_states).norm(dim=1).mean()
            ),
            "maximum_route_mass": float(weight.max()),
            "hard_route_index": route_index,
            "hard_route_mass": float(weight[best_particle, route_index]),
            "library_argmax_fitted_r2": float(library_candidate.fitted_r2),
            "library_argmax_expression": library_candidate.expression,
            "decoded_off_library": bool(particle_off_library[best_particle]),
            "decoded_r2_minus_support_best": float(
                candidate.fitted_r2 - support_best_r2
            ),
            "fitted_r2": float(candidate.fitted_r2),
            "valid": bool(candidate.valid),
            "expression": candidate.expression,
            "high_reward_support_examples": support_examples,
            "edge_marginal_sum_error": float(max(
                (marginals[particle, int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].sum() - 1.0).abs()
                for particle in range(particle_count) for row in range(spec.num_rows)
            )),
            "curve": particle_curves[best_particle],
            "particle_curves": particle_curves if record_trajectory else None,
        }
        if record_trajectory:
            record.update({
                "support_choices": support.choices.detach().cpu().tolist(),
                "support_active_rows": support.active_rows.detach().cpu().tolist(),
                "support_embeddings": support.embeddings.detach().cpu().tolist(),
                "final_route_weights": weight.detach().cpu().tolist(),
                "final_latent_state": final_states.detach().cpu().tolist(),
                "final_edge_marginals": marginals.detach().cpu().tolist(),
            })
        records.append(record)
        completed = len(records)
        (out / "progress.json").write_text(json.dumps({
            "status": "running",
            "completed_tasks": completed,
            "total_tasks": len(validation),
            "population_success": sum(
                item["fitted_r2"] > float(stage.get("success_threshold", 0.95))
                for item in records
            ) / completed,
            "support_success_rate": sum(
                item["support_has_success"] for item in records
            ) / completed,
            "elapsed_seconds": time.perf_counter() - started,
            "latest": records[-1],
        }, indent=2))
    summary = {
        "status": "profiled" if profile_only else "complete",
        "algorithm": "multi_particle_complete_route_mixture_mirror",
        "support_source": support_source,
        "controlled_support": {
            "known_bootstrap": "bootstrap routes are present only for known-support diagnosis",
            "gt_free_reference_cem": "GT-free frozen-reference rollout plus fitted-R2 CEM",
            "gt_free_fast_gp_reference_cem": (
                "GT-free cached fast-GP routes with frozen-reference CEM fallback"
            ),
        }[support_source],
        "records": records,
        "population_success": float(torch.tensor([
            item["fitted_r2"] > 0.95 for item in records
        ], dtype=torch.float32).mean()),
        "particle_population_success": float(torch.tensor([
            value > 0.95
            for item in records for value in item["particle_fitted_r2"]
        ], dtype=torch.float32).mean()),
        "off_library_rate": float(torch.tensor([
            value
            for item in records for value in item["particle_off_library"]
        ], dtype=torch.float32).mean()),
        "off_library_win_rate": float(torch.tensor([
            off_library and delta > 0.0
            for item in records
            for off_library, delta in zip(
                item["particle_off_library"], item["particle_r2_minus_support_best"],
            )
        ], dtype=torch.float32).mean()),
        "off_library_conditional_mean_r2": (
            float(torch.tensor([
                value
                for item in records
                for value, off_library in zip(
                    item["particle_fitted_r2"], item["particle_off_library"],
                ) if off_library
            ], dtype=torch.float32).mean())
            if any(value for item in records for value in item["particle_off_library"])
            else None
        ),
        "mean_r2_minus_support_best": float(torch.tensor([
            delta
            for item in records for delta in item["particle_r2_minus_support_best"]
        ], dtype=torch.float32).mean()),
        "mean_source_unique_basins": float(torch.tensor([
            item["source_unique_basins"] for item in records
        ], dtype=torch.float32).mean()),
        "mean_source_prior_ess_ratio": float(torch.tensor([
            sum(item["source_prior_ess_ratio"]) / max(len(item["source_prior_ess_ratio"]), 1)
            for item in records
        ], dtype=torch.float32).mean()),
        "mean_particle_unique_expressions": float(torch.tensor([
            item["particle_unique_expressions"] for item in records
        ], dtype=torch.float32).mean()),
        "support_success_rate": float(torch.tensor([
            item["support_has_success"] for item in records
        ], dtype=torch.float32).mean()),
        "minimum_final_quality_route_mass": min(item["final_quality_route_mass"] for item in records),
        "quality_route_mass_improved_fraction": float(torch.tensor([
            item["final_quality_route_mass"] > item["initial_quality_route_mass"]
            for item in records
        ], dtype=torch.float32).mean()),
        "particle_quality_mass_improved_fraction": float(torch.tensor([
            after > before
            for item in records
            for before, after in zip(
                item["particle_initial_quality_route_mass"],
                item["particle_final_quality_route_mass"],
            )
        ], dtype=torch.float32).mean()),
        "supported_task_recovery_rate": float(torch.tensor([
            item["fitted_r2"] > 0.95
            for item in records if item["support_has_success"]
        ], dtype=torch.float32).mean()) if any(
            item["support_has_success"] for item in records
        ) else 0.0,
        "supported_quality_mass_improved_rate": float(torch.tensor([
            item["final_quality_route_mass"] > item["initial_quality_route_mass"]
            for item in records if item["support_has_success"]
        ], dtype=torch.float32).mean()) if any(
            item["support_has_success"] for item in records
        ) else 0.0,
        "supported_quality_mass_preserved_rate": float(torch.tensor([
            item["final_quality_route_mass"] + 1.0e-6
            >= item["initial_quality_route_mass"]
            for item in records if item["support_has_success"]
        ], dtype=torch.float32).mean()) if any(
            item["support_has_success"] for item in records
        ) else 0.0,
        "all_edge_marginals_normalized": all(
            item["edge_marginal_sum_error"] < 1.0e-5 for item in records
        ),
        "seconds": time.perf_counter() - started,
    }
    summary["mechanism_gate_pass"] = bool(
        summary["supported_task_recovery_rate"] >= 0.75
        and summary["supported_quality_mass_preserved_rate"] >= 0.95
        and summary["all_edge_marginals_normalized"]
    )
    summary["coverage_gate_pass"] = bool(summary["population_success"] >= 0.75)
    summary["gate_pass"] = bool(
        summary["mechanism_gate_pass"] and summary["coverage_gate_pass"]
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "progress.json").write_text(json.dumps({
        "status": "complete",
        "completed_tasks": len(records),
        "total_tasks": len(records),
        "population_success": summary["population_success"],
        "support_success_rate": summary["support_success_rate"],
        "elapsed_seconds": summary["seconds"],
    }, indent=2))
    return summary


__all__ = [
    "ParticleRoutePriors",
    "analytic_projective_route_scores",
    "complete_route_log_likelihood",
    "normalize_route_weights",
    "particle_route_priors",
    "particle_reward_tilt_betas",
    "reward_tilted_route_weights",
    "route_mixture_edge_marginals",
    "route_mixture_state",
    "train_route_mixture_semantic_gate",
]
