#!/usr/bin/env python3
"""End-to-end hard-R2 gate for the latent-pushforward simplex field.

The script keeps five result contracts separate:

* frozen GT-reference rollout;
* latent field with a fixed GT-free reference proposal bank;
* latent field after a reward-selected GT-free support refresh;
* GP-only and GP-supported latent flow;
* controlled train-only/GT support, reported only as a realization diagnostic.

Supplied support expressions are never counted as flow samples.  Candidate
unions are reported separately, so a solver hit cannot masquerade as a learned
rollout improvement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from semflow_sr.graph_flow import (
    GraphState,
    GraphTaskContext,
    build_graph_spec,
    decode_graph,
    pack_graphs,
    probability_to_sphere,
    sphere_to_probability,
)
from semflow_sr.graph_flow.data import (
    endpoint_for_candidate,
    evaluate_candidate,
    sample_sources,
)
from semflow_sr.graph_flow.geometry import sphere_rk2_step
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.endpoint_population import (
    compile_endpoint_family,
    ess_controlled_gibbs_law,
    load_endpoint_cache,
)
from semflow_sr.graph_flow.mainline.importance_semantic_support import (
    build_importance_semantic_support,
    importance_support_state,
)
from semflow_sr.graph_flow.mainline.semantic_coordinate import task_semantic_coordinate
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.semantic_field_training import load_semantic_field
from semflow_sr.graph_flow.mainline.semantic_field import direct_semantic_field_loss
from semflow_sr.graph_flow.mainline.latent_task_adaptation import (
    AnnealedLatentConditionalFlow,
    LatentTaskAdaptationConfig,
    adapt_task_latent_field,
    estimate_empirical_latent_flows,
    semantic_conditioned_velocity,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    finite_support_semantic_state,
    support_edge_consequence_features,
)
from semflow_sr.graph_flow.mainline.support_search import (
    _decoder_fiber_key,
    batch_affine_fitted_r2,
    search_reference_support,
)
from semflow_sr.graph_flow.spec import uniform_edge_prob


def _spec(cache, graph_cfg):
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


@torch.no_grad()
def _score_population(spec, cache, probabilities, *, coefficient_steps=12):
    return [
        evaluate_candidate(
            decode_graph(GraphState(spec, value)), spec, cache.x, cache.y,
            coefficient_steps=int(coefficient_steps),
        )
        for value in torch.as_tensor(probabilities).cpu()
    ]


def _population_summary(candidates):
    values = [float(item.fitted_r2) for item in candidates]
    valid = [bool(item.valid) for item in candidates]
    unique = {item.expression for item in candidates if item.expression}
    return {
        "count": len(candidates),
        "best_r2": max(values) if values else -1.0,
        "mean_r2": sum(values) / max(len(values), 1),
        "median_r2": float(torch.tensor(values).median()) if values else -1.0,
        "population_success": sum(value > 0.95 for value in values) / max(len(values), 1),
        "task_success": bool(values and max(values) > 0.95),
        "valid_rate": sum(valid) / max(len(valid), 1),
        "constant_rate": 1.0 - sum(valid) / max(len(valid), 1),
        "unique_expressions": len(unique),
    }


def _population_records(candidates):
    return [
        {
            "particle": index,
            "expression": item.expression,
            "fitted_expression": item.fitted_expression,
            "fitted_r2": float(item.fitted_r2),
            "raw_r2": float(item.raw_r2),
            "valid": bool(item.valid),
            "active_rows": len(item.active_rows),
        }
        for index, item in enumerate(candidates)
    ]


def _candidate_union(*populations):
    unique = {}
    for population in populations:
        for candidate in population:
            key = candidate.expression or tuple(candidate.choices)
            previous = unique.get(key)
            if previous is None or float(candidate.fitted_r2) > float(previous.fitted_r2):
                unique[key] = candidate
    return list(unique.values())


def _task_semantic_views(cache, spec, metric, device):
    coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
    return coordinate.x, coordinate.target, coordinate


@torch.no_grad()
def _build_chart(
    spec,
    cache,
    metric,
    reference_probabilities,
    supplied_candidates,
    *,
    samples_per_proposal,
    endpoint_epsilon,
    seed,
    device,
):
    x, observed_target, coordinate = _task_semantic_views(cache, spec, metric, device)
    base = uniform_edge_prob(spec)
    proposals = [base]
    proposals.extend(torch.as_tensor(reference_probabilities).cpu())
    required = []
    for candidate in supplied_candidates:
        endpoint, _ = endpoint_for_candidate(
            spec, base, candidate, epsilon=float(endpoint_epsilon),
        )
        proposals.append(endpoint)
        required.append(candidate.choices)
    required_tensor = (
        torch.tensor(required, dtype=torch.long) if required else None
    )
    support = build_importance_semantic_support(
        spec,
        torch.stack(proposals),
        coordinate,
        samples_per_proposal=int(samples_per_proposal),
        generator=torch.Generator().manual_seed(int(seed)),
        device=device,
        required_choices=required_tensor,
    )
    curves, rewards = batch_affine_fitted_r2(
        spec, support.choices.detach().cpu(), cache.x, cache.y, device,
    )
    return support, observed_target, rewards.to(device), curves


def _base_support_probability(spec, probabilities, support):
    weights = []
    for probability in torch.as_tensor(probabilities):
        _state, weight = finite_support_semantic_state(
            spec, probability.to(support.embeddings.device), support,
        )
        weights.append(weight)
    return torch.stack(weights).mean(dim=0)


def _gibbs_target(spec, probabilities, support, rewards, *, ess_ratio, beta_max):
    base = _base_support_probability(spec, probabilities, support)
    law = ess_controlled_gibbs_law(
        rewards,
        base_probability=base,
        target_ess_ratio=float(ess_ratio),
        minimum_base_ess_ratio=max(float(ess_ratio), 0.50),
        beta_max=float(beta_max),
    )
    weight = law.probability.to(support.embeddings)
    target = (weight[:, None] * support.embeddings).sum(dim=0)
    return target, law


@torch.no_grad()
def _latent_rollout(
    field,
    cache,
    spec,
    initial_probability,
    support,
    target,
    *,
    steps,
    start_time,
    end_time,
    terminal_epsilon,
    device,
    task_adapter=None,
    latent_flow=None,
    chart_refresh=None,
    chart_refresh_every=0,
):
    count = len(initial_probability)
    batch = pack_graphs([spec] * count, device=device)
    sphere = probability_to_sphere(
        batch, torch.as_tensor(initial_probability).to(device).flatten(),
    )
    context = GraphTaskContext.from_tasks(
        [cache.x] * count,
        [cache.y] * count,
        probe_count=int(field.cfg.probe_count),
    ).to(device)
    target = torch.as_tensor(target, dtype=sphere.dtype, device=device)
    if target.ndim == 1:
        target = target.unsqueeze(0).expand(count, -1)
    if tuple(target.shape) != (count, int(field.cfg.latent_dim)):
        raise ValueError("latent rollout target has the wrong shape")
    diagnostic = {
        "minimum_ess_ratio": 1.0,
        "mean_initial_distance": 0.0,
        "trajectory": [],
        "chart_refresh": [],
    }
    active_support = support
    active_flow = latent_flow
    active_target = target

    def state_terms(state, t):
        probability = state.square().reshape(count, spec.num_edges)
        current_rows = []
        consequence_rows = []
        ess_rows = []
        for particle in range(count):
            current, _weight, ess = importance_support_state(
                spec, probability[particle], active_support,
            )
            current_rows.append(current)
            ess_rows.append(float(ess))
        current = torch.stack(current_rows)
        time = torch.full((count,), float(t), dtype=state.dtype, device=device)
        semantic_velocity = (
            active_flow.velocity(current, time)
            if active_flow is not None else
            (active_target - current)
            / (1.0 - time[:, None]).clamp_min(float(terminal_epsilon))
        )
        for particle in range(count):
            consequence_rows.append(support_edge_consequence_features(
                spec, probability[particle], active_support, semantic_velocity[particle],
            ))
        diagnostic["minimum_ess_ratio"] = min(
            diagnostic["minimum_ess_ratio"], min(ess_rows),
        )
        consequence = torch.cat(consequence_rows, dim=0)
        return current, semantic_velocity, consequence, ess_rows

    def velocity_fn(state, t):
        current, semantic_velocity, consequence, _ess = state_terms(state, t)
        local_time = torch.full(
            (count,), float(t), dtype=state.dtype, device=device,
        )
        return semantic_conditioned_velocity(
            field,
            batch,
            state,
            context,
            semantic_velocity,
            local_time,
            tuple(active_support for _ in range(count)),
            current_semantic=current,
            edge_consequence=consequence,
            task_adapter=task_adapter,
        )

    initial_probability = sphere.square().reshape(count, spec.num_edges)
    initial_state = torch.stack([
        importance_support_state(spec, value, active_support)[0]
        for value in initial_probability
    ])
    diagnostic["mean_initial_distance"] = float(
        (active_target - initial_state).square().sum(dim=1).sqrt().mean()
    )
    start_time = float(start_time)
    end_time = float(end_time)
    if not 0.0 <= start_time < end_time <= 1.0:
        raise ValueError("latent rollout time window must satisfy 0 <= start < end <= 1")
    dt = (end_time - start_time) / max(int(steps), 1)
    for step in range(int(steps)):
        step_time = start_time + step * dt
        if (
            chart_refresh is not None
            and int(chart_refresh_every) > 0
            and step > 0
            and step % int(chart_refresh_every) == 0
        ):
            refreshed = chart_refresh(
                sphere.square().reshape(count, spec.num_edges).detach().cpu(),
                step, step_time,
            )
            active_support, active_flow, active_target = refreshed
            active_target = torch.as_tensor(
                active_target, dtype=sphere.dtype, device=device,
            )
            if active_target.ndim == 1:
                active_target = active_target.unsqueeze(0).expand(count, -1)
            diagnostic["chart_refresh"].append({
                "step": step,
                "time": float(step_time),
                "support_size": int(len(active_support.choices)),
            })
        current, target_velocity, consequence, ess_rows = state_terms(
            sphere, step_time,
        )
        time = torch.full(
            (count,), float(step_time), dtype=sphere.dtype, device=device,
        )
        simplex_velocity = semantic_conditioned_velocity(
            field,
            batch, sphere, context, target_velocity, time,
            tuple(active_support for _ in range(count)),
            current_semantic=current, edge_consequence=consequence,
            task_adapter=task_adapter,
        )
        local = direct_semantic_field_loss(
            batch, sphere, simplex_velocity, target_velocity,
            tuple(support for _ in range(count)),
            step_size=min(float(dt), 0.05),
            kinetic_weight=0.0, inactive_weight=0.0,
        )
        next_sphere = sphere_rk2_step(
            batch, sphere, velocity_fn,
            step_time, dt,
        )
        next_probability = next_sphere.square().reshape(count, spec.num_edges)
        next_state = torch.stack([
            importance_support_state(spec, value, active_support)[0]
            for value in next_probability
        ])
        actual_velocity = (next_state - current) / float(dt)
        target_energy = target_velocity.square().sum(dim=1).clamp_min(1.0e-4)
        diagnostic["trajectory"].append({
            "step": step + 1,
            "time": float(step_time),
            "target_norm": float(target_velocity.norm(dim=1).mean()),
            "local_cosine": float(torch.nn.functional.cosine_similarity(
                local.induced_velocity, target_velocity, dim=1,
            ).mean()),
            "local_relative_error": float(local.semantic_error.mean()),
            "integrated_cosine": float(torch.nn.functional.cosine_similarity(
                actual_velocity, target_velocity, dim=1,
            ).mean()),
            "integrated_relative_error": float((
                (actual_velocity - target_velocity).square().sum(dim=1)
                / target_energy
            ).mean()),
            "mean_ess_ratio": float(torch.tensor(ess_rows).mean()),
            "minimum_ess_ratio": float(min(ess_rows)),
            "distance_before": float(
                (active_target - current).square().sum(dim=1).sqrt().mean()
            ),
            "distance_after": float(
                (active_target - next_state).square().sum(dim=1).sqrt().mean()
            ),
        })
        sphere = next_sphere
    probability = sphere_to_probability(batch, sphere).reshape(count, spec.num_edges)
    final_state = torch.stack([
        importance_support_state(spec, value, active_support)[0]
        for value in probability
    ])
    diagnostic.update({
        "mean_final_distance": float(
            (active_target - final_state).square().sum(dim=1).sqrt().mean()
        ),
        "semantic_distance_reduction": float(
            (target - initial_state).square().sum(dim=1).sqrt().mean()
            - (active_target - final_state).square().sum(dim=1).sqrt().mean()
        ),
    })
    return probability.cpu(), diagnostic


def _fiber_mass_metrics(spec, probabilities, candidates):
    if not candidates:
        return {}
    routes = []
    keys = set()
    for candidate in candidates:
        key = _decoder_fiber_key(spec, candidate.choices)
        if key in keys:
            continue
        keys.add(key)
        routes.append(candidate)
    masses = []
    hits = []
    minimum_margins = []
    for probability in torch.as_tensor(probabilities):
        route_mass = []
        route_margin = []
        decoded_key = _decoder_fiber_key(
            spec,
            [
                int(probability[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].argmax())
                for row in range(spec.num_rows)
            ],
        )
        hits.append(decoded_key in keys)
        for candidate in routes:
            log_mass = probability.new_zeros(())
            margins = []
            for row in candidate.active_rows:
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                local = probability[begin:end]
                selected = int(candidate.choices[row])
                log_mass = log_mass + local[selected].clamp_min(1.0e-30).log()
                alternatives = torch.cat([local[:selected], local[selected + 1:]])
                margins.append(
                    local[selected] - (alternatives.max() if len(alternatives) else 0.0)
                )
            route_mass.append(log_mass.exp())
            route_margin.append(torch.stack(margins).min())
        masses.append(torch.stack(route_mass).sum().clamp_max(1.0))
        minimum_margins.append(torch.stack(route_margin).max())
    return {
        "route_mass_mean": float(torch.stack(masses).mean()),
        "complete_hit_rate": sum(hits) / max(len(hits), 1),
        "best_route_minimum_margin_mean": float(torch.stack(minimum_margins).mean()),
    }


def _paired_fiber_mass_metrics(spec, probabilities, candidates):
    """Measure each particle against its own sampled complete endpoint."""
    probabilities = torch.as_tensor(probabilities)
    if len(probabilities) != len(candidates):
        raise ValueError("paired route metrics require one candidate per particle")
    masses = []
    hits = []
    margins = []
    for probability, candidate in zip(probabilities, candidates):
        decoded_key = _decoder_fiber_key(
            spec,
            [
                int(probability[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].argmax())
                for row in range(spec.num_rows)
            ],
        )
        hits.append(decoded_key == _decoder_fiber_key(spec, candidate.choices))
        log_mass = probability.new_zeros(())
        row_margins = []
        for row in candidate.active_rows:
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            local = probability[begin:end]
            selected = int(candidate.choices[row])
            log_mass = log_mass + local[selected].clamp_min(1.0e-30).log()
            alternatives = torch.cat([local[:selected], local[selected + 1:]])
            row_margins.append(
                local[selected] - (alternatives.max() if len(alternatives) else 0.0)
            )
        masses.append(log_mass.exp())
        margins.append(torch.stack(row_margins).min())
    return {
        "paired_route_mass_mean": float(torch.stack(masses).mean()),
        "paired_complete_hit_rate": sum(hits) / max(len(hits), 1),
        "paired_minimum_margin_mean": float(torch.stack(margins).mean()),
    }


def _support_target_distance(spec, support, candidates, target):
    if not candidates:
        return None
    route_keys = {_decoder_fiber_key(spec, item.choices) for item in candidates}
    indices = [
        index for index, choices in enumerate(support.choices.detach().cpu().tolist())
        if _decoder_fiber_key(spec, choices) in route_keys
    ]
    if not indices:
        return None
    embedding = support.embeddings[torch.tensor(indices, device=support.embeddings.device)]
    distance = (embedding - target.to(embedding)).square().sum(dim=1).sqrt()
    return {
        "matched_atoms": len(indices),
        "minimum": float(distance.min()),
        "mean": float(distance.mean()),
    }


def _candidate_from_choices(spec, cache, choices):
    probability = torch.zeros(spec.num_edges)
    for row, selected in enumerate(choices):
        probability[int(spec.row_ptr[row]) + int(selected)] = 1.0
    return evaluate_candidate(
        decode_graph(GraphState(spec, probability)), spec, cache.x, cache.y,
        coefficient_steps=12,
    )


def _search_candidates(spec, cache, probabilities, args, *, seed):
    bank = search_reference_support(
        spec, torch.as_tensor(probabilities), cache.x, cache.y, args.device,
        seed=int(seed), threshold=float(args.support_threshold),
        rounds=int(args.support_rounds), samples=int(args.support_samples),
        elites=int(args.support_elites), bank_size=int(args.support_size),
    )
    candidates = [
        _candidate_from_choices(spec, cache, choices)
        for choices in bank.choices.tolist()
    ]
    candidates = [item for item in candidates if item.valid]
    return candidates, bank


def _accept(proposal, current):
    a = _population_summary(proposal)
    b = _population_summary(current)
    key_a = (
        a["population_success"], a["best_r2"], a["median_r2"],
        a["mean_r2"], a["valid_rate"],
    )
    key_b = (
        b["population_success"], b["best_r2"], b["median_r2"],
        b["mean_r2"], b["valid_rate"],
    )
    return key_a > key_b


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg,
        split=args.split,
        limit=int(args.task_offset) + int(args.task_limit),
        allow_gt_bootstrap=bool(args.controlled_support),
    )
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    caches = caches[int(args.task_offset):]
    reference = load_reference_checkpoint(args.reference, device)
    metric, _metric_payload = load_semantic_metric(args.semantic_metric, device)
    field, field_payload = load_semantic_field(args.latent_field, device)
    if field_payload.get("algorithm") not in {
        "latent_pushforward_reference",
        "on_policy_semantic_mirror_reference",
    }:
        raise ValueError("the supplied field is not a latent-pushforward reference")
    gp_records = load_endpoint_cache(args.gp_cache) if args.gp_cache else {}
    graph_cfg = cfg.get("graph", {})
    task_rows = []
    started = time.perf_counter()
    for task_index, cache in enumerate(caches):
        spec = _spec(cache, graph_cfg)
        local_seed = seed + 100003 * (int(args.task_offset) + task_index)
        source = sample_sources(
            spec, int(args.particles), torch.Generator().manual_seed(local_seed),
        )
        reference_endpoint = rollout_task_endpoint(
            reference, cache, spec, source, device, steps=int(args.reference_steps),
        )
        reference_candidates = _score_population(spec, cache, reference_endpoint)
        row = {
            "task_id": cache.task_id,
            "reference": _population_summary(reference_candidates),
            "reference_samples": _population_records(reference_candidates),
        }

        # The ordinary latent field uses only frozen reference particles as its
        # fixed complete-DAG proposal bank.  It receives the observed target
        # semantic coordinate but no reward-selected route.
        chart, observed_target, _chart_rewards, _curves = _build_chart(
            spec, cache, metric, reference_endpoint, (),
            samples_per_proposal=int(args.chart_samples),
            endpoint_epsilon=float(args.support_endpoint_epsilon),
            seed=local_seed + 17, device=device,
        )
        latent_endpoint, latent_diag = _latent_rollout(
            field, cache, spec, reference_endpoint, chart, observed_target,
            steps=int(args.latent_steps),
            start_time=float(args.latent_start_time),
            end_time=float(args.latent_end_time),
            terminal_epsilon=float(args.terminal_epsilon),
            device=device,
        )
        latent_candidates = _score_population(spec, cache, latent_endpoint)
        row.update({
            "latent": _population_summary(latent_candidates),
            "latent_samples": _population_records(latent_candidates),
            "latent_diagnostics": latent_diag,
        })

        # Reward adaptation: discover coherent complete-DAG supports from the
        # union of frozen-reference and latent endpoints, rebuild one fixed
        # chart, and rerun the same frozen field from the same sources.
        current_endpoint = latent_endpoint
        current_candidates = latent_candidates
        support_union = []
        adaptation_curve = []
        for round_index in range(int(args.adaptation_rounds)):
            search_endpoint = torch.cat([
                reference_endpoint, current_endpoint,
            ], dim=0)
            discovered, bank = _search_candidates(
                spec, cache, search_endpoint, args,
                seed=local_seed + 1009 * (round_index + 1),
            )
            support_union = _candidate_union(support_union, discovered)
            best_support = max(
                [float(item.fitted_r2) for item in support_union] or [-1.0]
            )
            curve_row = {
                "round": round_index + 1,
                "support_best_r2": best_support,
                "support_size": len(support_union),
                "evaluated_count": int(bank.evaluated_count),
            }
            if best_support < float(args.minimum_adaptation_support_r2):
                curve_row["accepted"] = False
                curve_row["reason"] = "insufficient_reward_support"
                adaptation_curve.append(curve_row)
                break
            adapt_chart, _observed, adapt_rewards, _ = _build_chart(
                spec, cache, metric, search_endpoint, support_union,
                samples_per_proposal=int(args.chart_samples),
                endpoint_epsilon=float(args.support_endpoint_epsilon),
                seed=local_seed + 4001 + round_index, device=device,
            )
            target, law = _gibbs_target(
                spec, search_endpoint, adapt_chart, adapt_rewards,
                ess_ratio=float(args.target_ess_ratio),
                beta_max=float(args.reward_beta),
            )
            proposal_endpoint, proposal_diag = _latent_rollout(
                field, cache, spec, current_endpoint, adapt_chart, target,
                steps=int(args.latent_steps),
                start_time=float(args.latent_start_time),
                end_time=float(args.latent_end_time),
                terminal_epsilon=float(args.terminal_epsilon), device=device,
            )
            proposal_candidates = _score_population(spec, cache, proposal_endpoint)
            accepted = _accept(proposal_candidates, current_candidates)
            curve_row.update({
                "accepted": accepted,
                "beta": float(law.beta),
                "ess_ratio": float(law.ess_ratio),
                "proposal": _population_summary(proposal_candidates),
                "semantic": proposal_diag,
            })
            adaptation_curve.append(curve_row)
            if accepted:
                current_endpoint = proposal_endpoint
                current_candidates = proposal_candidates
        row.update({
            "adapted": _population_summary(current_candidates),
            "adapted_samples": _population_records(current_candidates),
            "adaptation_curve": adaptation_curve,
            "gtfree_support": {
                "size": len(support_union),
                "best_r2": max(
                    [float(item.fitted_r2) for item in support_union] or [-1.0]
                ),
            },
        })

        # Reference-style stochastic latent FM task adaptation.  Unlike the
        # legacy Gibbs-mean refinement above, every optimization sample keeps
        # its own complete endpoint and latent path velocity.  RLFM and Tilt
        # Matching differ only in the loss used to update the same small
        # task-local final-score adapter.
        row["stochastic_adaptation"] = {}
        row["stochastic_base"] = None
        if (
            len(support_union) >= 2
            and max(float(item.fitted_r2) for item in support_union)
            >= float(args.minimum_adaptation_support_r2)
            and int(args.task_adaptation_steps) > 0
        ):
            adaptation_sources = torch.cat([
                reference_endpoint, latent_endpoint,
            ], dim=0)
            stochastic_chart, stochastic_target, _support_rewards, _ = _build_chart(
                spec, cache, metric, adaptation_sources, support_union,
                samples_per_proposal=int(args.chart_samples),
                endpoint_epsilon=float(args.support_endpoint_epsilon),
                seed=local_seed + 6001, device=device,
            )
            candidate_rewards = torch.tensor([
                float(item.fitted_r2) for item in support_union
            ], dtype=stochastic_chart.embeddings.dtype, device=device)
            deployment_seed = local_seed + 88001
            adaptation_config = LatentTaskAdaptationConfig(
                branch="rlfm",
                steps=int(args.task_adaptation_steps),
                batch_size=int(args.task_adaptation_batch_size),
                query_size=max(16, int(args.task_adaptation_batch_size)),
                lr=float(args.task_adaptation_lr),
                target_ess_ratio=float(args.target_ess_ratio),
                beta_max=float(args.reward_beta),
                tilt_step=float(args.tilt_matching_step),
                minimum_time=float(args.latent_start_time),
                maximum_time=min(float(args.latent_end_time), 0.90),
                endpoint_epsilon=float(args.support_endpoint_epsilon),
                projection_step=float(args.task_adaptation_projection_step),
                adapter_anchor=float(args.task_adapter_anchor),
                log_every=max(int(args.task_adaptation_steps) // 4, 1),
            )
            for branch_index, branch in enumerate(("rlfm", "tilt_matching")):
                with torch.enable_grad():
                    adaptation = adapt_task_latent_field(
                        field, cache, spec, adaptation_sources,
                        stochastic_chart, support_union, candidate_rewards,
                        config=LatentTaskAdaptationConfig(
                            **{
                                **adaptation_config.__dict__,
                                "branch": branch,
                            }
                        ),
                        # The two branches see identical source/endpoint/time
                        # samples.  Their only algorithmic difference is the
                        # reward-adaptation loss.
                        seed=local_seed + 70001,
                        device=device,
                    )
                # Deployment receives one empirical latent-flow direction, not
                # a sampled support route.  The support union was used only to
                # estimate the reward-tilted latent law during adaptation.
                sampled_target = adaptation.target_semantic.to(device).unsqueeze(0).expand(
                    len(reference_endpoint), -1,
                )
                deployment_flow = (
                    adaptation.target_flow.to(device)
                    if branch == "rlfm" else
                    AnnealedLatentConditionalFlow(
                        adaptation.base_flow, adaptation.target_flow,
                        step=float(args.tilt_matching_step),
                    ).to(device)
                )
                target_index = torch.empty(0, dtype=torch.long)
                sampled_candidates = []

                def refresh_chart(probability, refresh_step, refresh_time):
                    refreshed_chart, _observed, _reward, _curve = _build_chart(
                        spec, cache, metric, probability, support_union,
                        samples_per_proposal=int(args.chart_samples),
                        endpoint_epsilon=float(args.support_endpoint_epsilon),
                        seed=deployment_seed + 101 * branch_index + int(refresh_step),
                        device=device,
                    )
                    refreshed_estimate = estimate_empirical_latent_flows(
                        spec, probability, refreshed_chart, support_union,
                        candidate_rewards,
                        LatentTaskAdaptationConfig(
                            **{
                                **adaptation_config.__dict__,
                                "branch": branch,
                                "minimum_time": float(refresh_time),
                            }
                        ),
                    )
                    refreshed_flow = (
                        refreshed_estimate.target_flow
                        if branch == "rlfm" else
                        AnnealedLatentConditionalFlow(
                            refreshed_estimate.base_flow,
                            refreshed_estimate.target_flow,
                            step=float(args.tilt_matching_step),
                        )
                    )
                    return (
                        refreshed_chart,
                        refreshed_flow.to(device),
                        refreshed_estimate.target_semantic.to(device),
                    )
                if branch_index == 0:
                    base_endpoint, base_diag = _latent_rollout(
                        field, cache, spec, reference_endpoint,
                        stochastic_chart, sampled_target,
                        steps=int(args.latent_steps),
                        start_time=float(args.latent_start_time),
                        end_time=float(args.latent_end_time),
                        terminal_epsilon=float(args.terminal_epsilon),
                        device=device, task_adapter=None,
                        latent_flow=adaptation.base_flow.to(device),
                    )
                    base_candidates = _score_population(
                        spec, cache, base_endpoint,
                    )
                    row["stochastic_base"] = {
                        "population": _population_summary(base_candidates),
                        "samples": _population_records(base_candidates),
                        "route_before": None,
                        "route_after": None,
                        "semantic": base_diag,
                    }
                branch_endpoint, branch_diag = _latent_rollout(
                    field, cache, spec, reference_endpoint,
                    stochastic_chart, sampled_target,
                    steps=int(args.latent_steps),
                    start_time=float(args.latent_start_time),
                    end_time=float(args.latent_end_time),
                    terminal_epsilon=float(args.terminal_epsilon),
                    device=device, task_adapter=adaptation.adapter,
                    latent_flow=deployment_flow,
                    chart_refresh=(
                        refresh_chart if int(args.chart_refresh_every) > 0 else None
                    ),
                    chart_refresh_every=int(args.chart_refresh_every),
                )
                branch_candidates = _score_population(
                    spec, cache, branch_endpoint,
                )
                row["stochastic_adaptation"][branch] = {
                    "population": _population_summary(branch_candidates),
                    "samples": _population_records(branch_candidates),
                    "curve": list(adaptation.curve),
                    "beta": adaptation.beta,
                    "ess_ratio": adaptation.ess_ratio,
                    "query_before": adaptation.query_before,
                    "query_after": adaptation.query_after,
                    "sampled_endpoint_indices": [],
                    "sampled_endpoint_rewards": [],
                    "latent_target": adaptation.target_semantic.tolist(),
                    "latent_flow": "kernel_conditional_stochastic_interpolant",
                    "base_probability": adaptation.base_probability.tolist(),
                    "target_probability": adaptation.target_probability.tolist(),
                    "route_before": None,
                    "route_after": None,
                    "paired_route_before": None,
                    "paired_route_after": None,
                    "semantic": branch_diag,
                }

        # Controlled support is an upper-bound realization diagnostic only.
        if args.controlled_support:
            controlled = list(cache.bootstrap_family or ())
            if cache.bootstrap_candidate is not None:
                controlled.append(cache.bootstrap_candidate)
            controlled = [item for item in controlled if item.valid]
            if controlled:
                controlled_chart, controlled_target, _reward, _ = _build_chart(
                    spec, cache, metric, reference_endpoint, controlled,
                    samples_per_proposal=int(args.chart_samples),
                    endpoint_epsilon=float(args.support_endpoint_epsilon),
                    seed=local_seed + 7001, device=device,
                )
                controlled_endpoint, controlled_diag = _latent_rollout(
                    field, cache, spec, reference_endpoint,
                    controlled_chart, controlled_target,
                    steps=int(args.latent_steps),
                    start_time=float(args.latent_start_time),
                    end_time=float(args.latent_end_time),
                    terminal_epsilon=float(args.terminal_epsilon), device=device,
                )
                controlled_candidates = _score_population(
                    spec, cache, controlled_endpoint,
                )
                row["controlled_support"] = {
                    "support_best_r2": max(float(item.fitted_r2) for item in controlled),
                    "before_route": _fiber_mass_metrics(
                        spec, reference_endpoint, controlled,
                    ),
                    "after_route": _fiber_mass_metrics(
                        spec, controlled_endpoint, controlled,
                    ),
                    "flow": _population_summary(controlled_candidates),
                    "flow_samples": _population_records(controlled_candidates),
                    "semantic": controlled_diag,
                    "target_atom_distance": _support_target_distance(
                        spec, controlled_chart, controlled, controlled_target,
                    ),
                }

        # GP support remains explicitly solver-assisted.  Flow samples exclude
        # the supplied expressions; the union is reported in a separate field.
        payload = gp_records.get(str(cache.task_id))
        if payload is not None:
            gp_candidates = list(compile_endpoint_family(
                spec, payload, cache.x, cache.y,
                minimum_r2=float(args.minimum_gp_r2),
                max_modes=int(args.gp_modes),
            ))
            if gp_candidates:
                gp_chart, _observed, gp_rewards, _ = _build_chart(
                    spec, cache, metric,
                    torch.cat([reference_endpoint, latent_endpoint], dim=0),
                    gp_candidates,
                    samples_per_proposal=int(args.chart_samples),
                    endpoint_epsilon=float(args.support_endpoint_epsilon),
                    seed=local_seed + 9001, device=device,
                )
                gp_target, gp_law = _gibbs_target(
                    spec,
                    torch.cat([reference_endpoint, latent_endpoint], dim=0),
                    gp_chart,
                    gp_rewards,
                    ess_ratio=float(args.target_ess_ratio),
                    beta_max=float(args.reward_beta),
                )
                gp_endpoint, gp_diag = _latent_rollout(
                    field, cache, spec, reference_endpoint, gp_chart, gp_target,
                    steps=int(args.latent_steps),
                    start_time=float(args.latent_start_time),
                    end_time=float(args.latent_end_time),
                    terminal_epsilon=float(args.terminal_epsilon), device=device,
                )
                gp_flow_candidates = _score_population(spec, cache, gp_endpoint)
                row["gp_assisted"] = {
                    "gp_only": _population_summary(gp_candidates),
                    "gp_samples": _population_records(gp_candidates),
                    "flow_only": _population_summary(gp_flow_candidates),
                    "flow_samples": _population_records(gp_flow_candidates),
                    "candidate_union": _population_summary(_candidate_union(
                        gp_candidates, gp_flow_candidates,
                    )),
                    "route_before": _fiber_mass_metrics(
                        spec, reference_endpoint, gp_candidates,
                    ),
                    "route_after": _fiber_mass_metrics(
                        spec, gp_endpoint, gp_candidates,
                    ),
                    "beta": float(gp_law.beta),
                    "ess_ratio": float(gp_law.ess_ratio),
                    "semantic": gp_diag,
                    "target_atom_distance": _support_target_distance(
                        spec, gp_chart, gp_candidates, gp_target,
                    ),
                }
        task_rows.append(row)
        partial = Path(args.output).with_suffix(".partial.json")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps({
            "status": "running",
            "completed_tasks": len(task_rows),
            "tasks": task_rows,
        }, indent=2))
        print(json.dumps({
            "task": cache.task_id,
            "reference_best": row["reference"]["best_r2"],
            "latent_best": row["latent"]["best_r2"],
            "adapted_best": row["adapted"]["best_r2"],
            "support_best": row["gtfree_support"]["best_r2"],
            "gp": row.get("gp_assisted", {}).get("flow_only", {}).get("best_r2"),
        }), flush=True)

    def aggregate(name):
        values = [row[name] for row in task_rows if name in row]
        if not values:
            return {"task_count": 0}
        return {
            "task_count": len(values),
            "task_success_rate": sum(bool(value["task_success"]) for value in values) / len(values),
            "population_success": sum(value["population_success"] for value in values) / len(values),
            "best_r2_mean": sum(value["best_r2"] for value in values) / len(values),
            "median_r2_mean": sum(value["median_r2"] for value in values) / len(values),
            "mean_r2": sum(value["mean_r2"] for value in values) / len(values),
            "valid_rate": sum(value["valid_rate"] for value in values) / len(values),
            "constant_rate": sum(value["constant_rate"] for value in values) / len(values),
        }

    controlled_rows = [row["controlled_support"] for row in task_rows if "controlled_support" in row]
    gp_rows = [row["gp_assisted"] for row in task_rows if "gp_assisted" in row]
    result = {
        "status": "complete",
        "algorithm": "latent_pushforward_e2e_gate",
        "task_count": len(task_rows),
        "reference": aggregate("reference"),
        "latent": aggregate("latent"),
        "adapted": aggregate("adapted"),
        "controlled": {
            "task_count": len(controlled_rows),
            "route_mass_before": sum(
                row["before_route"]["route_mass_mean"] for row in controlled_rows
            ) / max(len(controlled_rows), 1),
            "route_mass_after": sum(
                row["after_route"]["route_mass_mean"] for row in controlled_rows
            ) / max(len(controlled_rows), 1),
            "complete_hit_before": sum(
                row["before_route"]["complete_hit_rate"] for row in controlled_rows
            ) / max(len(controlled_rows), 1),
            "complete_hit_after": sum(
                row["after_route"]["complete_hit_rate"] for row in controlled_rows
            ) / max(len(controlled_rows), 1),
            "flow_task_success_rate": sum(
                bool(row["flow"]["task_success"]) for row in controlled_rows
            ) / max(len(controlled_rows), 1),
        },
        "gp_assisted": {
            "task_count": len(gp_rows),
            "gp_only_task_success_rate": sum(
                bool(row["gp_only"]["task_success"]) for row in gp_rows
            ) / max(len(gp_rows), 1),
            "flow_only_task_success_rate": sum(
                bool(row["flow_only"]["task_success"]) for row in gp_rows
            ) / max(len(gp_rows), 1),
            "flow_only_population_success": sum(
                row["flow_only"]["population_success"] for row in gp_rows
            ) / max(len(gp_rows), 1),
            "route_mass_before": sum(
                row["route_before"]["route_mass_mean"] for row in gp_rows
            ) / max(len(gp_rows), 1),
            "route_mass_after": sum(
                row["route_after"]["route_mass_mean"] for row in gp_rows
            ) / max(len(gp_rows), 1),
        },
        "gtfree_support_task_rate": sum(
            row["gtfree_support"]["best_r2"] > 0.95 for row in task_rows
        ) / max(len(task_rows), 1),
        "seconds": time.perf_counter() - started,
        "gt_inference": bool(args.controlled_support),
        "tasks": task_rows,
    }
    for branch in ("rlfm", "tilt_matching"):
        values = [
            row["stochastic_adaptation"][branch]["population"]
            for row in task_rows
            if branch in row.get("stochastic_adaptation", {})
        ]
        result[f"{branch}_adapted"] = {
            "task_count": len(values),
            "task_success_rate": sum(bool(value["task_success"]) for value in values) / max(len(values), 1),
            "population_success": sum(value["population_success"] for value in values) / max(len(values), 1),
            "best_r2_mean": sum(value["best_r2"] for value in values) / max(len(values), 1),
            "median_r2_mean": sum(value["median_r2"] for value in values) / max(len(values), 1),
            "mean_r2": sum(value["mean_r2"] for value in values) / max(len(values), 1),
            "valid_rate": sum(value["valid_rate"] for value in values) / max(len(values), 1),
        }
    base_values = [
        row["stochastic_base"]["population"]
        for row in task_rows if row.get("stochastic_base") is not None
    ]
    result["stochastic_base"] = {
        "task_count": len(base_values),
        "task_success_rate": sum(bool(value["task_success"]) for value in base_values) / max(len(base_values), 1),
        "population_success": sum(value["population_success"] for value in base_values) / max(len(base_values), 1),
        "best_r2_mean": sum(value["best_r2"] for value in base_values) / max(len(base_values), 1),
        "median_r2_mean": sum(value["median_r2"] for value in base_values) / max(len(base_values), 1),
        "mean_r2": sum(value["mean_r2"] for value in base_values) / max(len(base_values), 1),
        "valid_rate": sum(value["valid_rate"] for value in base_values) / max(len(base_values), 1),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", required=True)
    parser.add_argument("--latent-field", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=20)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--reference-steps", type=int, default=8)
    parser.add_argument("--latent-steps", type=int, default=8)
    parser.add_argument("--latent-start-time", type=float, default=0.50)
    parser.add_argument("--latent-end-time", type=float, default=0.95)
    parser.add_argument("--chart-samples", type=int, default=8)
    parser.add_argument("--chart-refresh-every", type=int, default=0)
    parser.add_argument("--terminal-epsilon", type=float, default=0.05)
    parser.add_argument("--support-endpoint-epsilon", type=float, default=0.02)
    parser.add_argument("--support-threshold", type=float, default=0.01)
    parser.add_argument("--support-rounds", type=int, default=2)
    parser.add_argument("--support-samples", type=int, default=32)
    parser.add_argument("--support-elites", type=int, default=8)
    parser.add_argument("--support-size", type=int, default=16)
    parser.add_argument("--adaptation-rounds", type=int, default=2)
    parser.add_argument("--minimum-adaptation-support-r2", type=float, default=0.50)
    parser.add_argument("--reward-beta", type=float, default=16.0)
    parser.add_argument("--target-ess-ratio", type=float, default=0.35)
    parser.add_argument("--controlled-support", action="store_true")
    parser.add_argument("--gp-cache", default="")
    parser.add_argument("--minimum-gp-r2", type=float, default=0.50)
    parser.add_argument("--gp-modes", type=int, default=4)
    parser.add_argument("--task-adaptation-steps", type=int, default=0)
    parser.add_argument("--task-adaptation-batch-size", type=int, default=8)
    parser.add_argument("--task-adaptation-lr", type=float, default=0.003)
    parser.add_argument("--task-adaptation-projection-step", type=float, default=0.05)
    parser.add_argument("--task-adapter-anchor", type=float, default=0.001)
    parser.add_argument("--tilt-matching-step", type=float, default=0.25)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    output.with_suffix(".partial.json").unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
