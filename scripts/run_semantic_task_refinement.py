#!/usr/bin/env python3
"""Evaluate the direct semantic-conditioned simplex field on unseen tasks."""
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
from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices, execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.importance_semantic_support import (
    build_importance_route_bank,
)
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_field_training import load_semantic_field
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    analytic_route_tilt_teacher,
    analytic_score_teacher,
    condition_support_on_particle,
    finite_support_semantic_state,
    particle_route_responsibilities,
    semantic_reward_endpoint_flow,
    support_pushforward_velocity,
    trust_region_velocity,
)
from semflow_sr.graph_flow.mainline.support_search import (
    expression_structure_metrics,
    search_reference_support,
)
from semflow_sr.graph_flow.spec import segment_sum
from semflow_sr.graph_flow.geometry import replicator_sphere_velocity, replicator_step
from semflow_sr.eval.symbolic_metrics import with_skeleton_metrics
from semflow_sr.sr.parser import parse_formula
from semflow_sr.sr.printer import to_string as expression_to_infix


def _normalized_expression(expression: str, num_vars: int) -> str:
    """Render the protected prefix DSL in canonical infix for GT comparison."""
    try:
        variables = [f"x{index}" for index in range(int(num_vars))]
        return expression_to_infix(
            parse_formula(str(expression), variables), int(num_vars), simplify=True,
        )
    except Exception:
        return str(expression)


def _structure_of_string(expression: str, num_vars: int):
    """expression_structure_metrics expects an AST; parse the string first."""
    from semflow_sr.graph_flow.mainline.support_search import (
        expression_structure_metrics,
    )
    try:
        variables = [f"x{index}" for index in range(int(num_vars))]
        return expression_structure_metrics(
            parse_formula(str(expression), variables),
        )
    except Exception:
        return None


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


def _retract(batch, value):
    positive = value.clamp_min(1.0e-8)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).sqrt()
    return positive / norm[batch.edge_row].clamp_min(1.0e-12)


def _route_log_mass(spec, endpoint_population, choices, active_rows):
    """True active-route log likelihood, averaged over reference particles."""
    values = []
    for probability in endpoint_population:
        row_terms = []
        for row in torch.as_tensor(active_rows).nonzero().flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            row_terms.append(
                probability[begin + int(choices[row])].clamp_min(1.0e-30).log()
            )
        values.append(torch.stack(row_terms).sum())
    return torch.stack(values).logsumexp(0) - torch.log(
        torch.tensor(float(len(values)), dtype=values[0].dtype)
    )


def _ess_tilt(log_base, rewards, *, target_ratio, max_beta):
    count = max(int(rewards.numel()), 1)

    def weights(beta):
        return torch.softmax(log_base + float(beta) * rewards, dim=0)

    def ratio(value):
        return float(1.0 / value.square().sum().clamp_min(1.0e-12) / count)

    high = float(max_beta)
    high_weight = weights(high)
    if ratio(high_weight) > float(target_ratio):
        return high_weight, high
    zero_weight = weights(0.0)
    if ratio(zero_weight) <= float(target_ratio):
        # The reference prior is already more concentrated than the requested
        # ESS.  No positive reward temperature can restore ESS, so use the
        # strongest bounded tilt instead of silently falling back to beta=0.
        return high_weight, high
    low = 0.0
    for _ in range(32):
        middle = 0.5 * (low + high)
        value = weights(middle)
        if ratio(value) > float(target_ratio):
            low = middle
        else:
            high = middle
    return weights(high), high


@torch.no_grad()
def _score_population(spec, cache, probabilities):
    rows = []
    for probability in probabilities:
        candidate = evaluate_candidate(
            decode_graph(GraphState(spec, probability)), spec, cache.x, cache.y,
            coefficient_steps=12,
        )
        rows.append(candidate)
    return rows


def _score_population_on(spec, probabilities, x, y):
    rows = []
    for probability in probabilities:
        rows.append(evaluate_candidate(
            decode_graph(GraphState(spec, probability)), spec, x, y,
            coefficient_steps=12,
        ))
    return rows


def _score_choices_on(spec, choices, x, y):
    return [
        evaluate_candidate(
            decode_choices(spec, choice), spec, x, y, coefficient_steps=12,
        )
        for choice in choices
    ]


def _population_summary(candidates):
    values = [float(item.fitted_r2) for item in candidates]
    return {
        "best_r2": max(values) if values else -1.0,
        "mean_r2": sum(values) / max(len(values), 1),
        "median_r2": float(torch.tensor(values).median()) if values else -1.0,
        "success_rate": sum(value > 0.95 for value in values) / max(len(values), 1),
        "valid_rate": sum(item.valid for item in candidates) / max(len(candidates), 1),
        "constant_rate": sum(not item.valid or not item.expression for item in candidates) / max(len(candidates), 1),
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


def _assigned_route_metrics(spec, probabilities, choices, active_rows, assignments):
    log_likelihood = []
    minimum_margin = []
    complete_hit = []
    for particle, route_index in enumerate(assignments.tolist()):
        probability = probabilities[particle]
        row_log = []
        row_margin = []
        row_hit = []
        for row in active_rows[route_index].nonzero().flatten().tolist():
            begin = int(spec.row_ptr[row]); end = int(spec.row_ptr[row + 1])
            local = probability[begin:end]
            target = int(choices[route_index, row])
            target_probability = local[target]
            alternatives = torch.cat([local[:target], local[target + 1:]])
            alternative = alternatives.max() if alternatives.numel() else local.new_zeros(())
            row_log.append(target_probability.clamp_min(1.0e-30).log())
            row_margin.append(target_probability - alternative)
            row_hit.append(int(local.argmax()) == target)
        log_likelihood.append(torch.stack(row_log).sum())
        minimum_margin.append(torch.stack(row_margin).min())
        complete_hit.append(all(row_hit))
    return {
        "assigned_log_likelihood": float(torch.stack(log_likelihood).mean()),
        "assigned_minimum_margin": float(torch.stack(minimum_margin).mean()),
        "assigned_complete_hit_rate": sum(complete_hit) / max(len(complete_hit), 1),
    }


def _route_law_marginal_metrics(spec, choices, active_rows, route_weights):
    """Check whether each finite route law's dominant fiber is row-decodable."""
    minimum_margin = []
    complete_hit = []
    for weights in route_weights:
        dominant = int(weights.argmax())
        route_hit = []
        route_margin = []
        for row in active_rows[dominant].nonzero().flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            local = weights.new_zeros(end - begin)
            used = active_rows[:, row]
            local.index_add_(0, choices[used, row], weights[used])
            target = int(choices[dominant, row])
            alternatives = torch.cat([local[:target], local[target + 1:]])
            alternative = alternatives.max() if alternatives.numel() else local.new_zeros(())
            route_margin.append(local[target] - alternative)
            route_hit.append(int(local.argmax()) == target)
        minimum_margin.append(
            torch.stack(route_margin).min() if route_margin else weights.new_zeros(())
        )
        complete_hit.append(all(route_hit))
    return {
        "minimum_margin": float(torch.stack(minimum_margin).mean()),
        "complete_hit_rate": sum(complete_hit) / max(len(complete_hit), 1),
    }


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    offset = int(args.task_offset)
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=offset + int(args.task_limit), allow_gt_bootstrap=False,
    )
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    caches = caches[offset:]
    noise_level = float(getattr(args, "noise_level", 0.0))
    noise_seed = int(getattr(args, "noise_seed", 0))
    if noise_level > 0.0:
        for task_index, cache in enumerate(caches):
            generator = torch.Generator().manual_seed(
                int(seed) + noise_seed * 1_000_003 + task_index * 1009,
            )
            # sigma = level * RMS(y_train), train-side targets only, clean
            # eval targets — the external-baseline noise protocol.
            scale = cache.y.float().square().mean().sqrt().clamp_min(1.0e-8)
            cache.y = cache.y + noise_level * scale * torch.randn(
                cache.y.shape, generator=generator, dtype=cache.y.dtype,
            )
    reference = load_reference_checkpoint(args.reference, device)
    metric, metric_payload = load_semantic_metric(args.semantic_metric, device)
    semantic_field = None
    field_payload = None
    if args.projector == "learned":
        if not args.semantic_field:
            raise ValueError("--semantic-field is required for the learned projector")
        semantic_field, field_payload = load_semantic_field(args.semantic_field, device)
    graph_cfg = cfg.get("graph", {})
    rows = []
    for task_index, cache in enumerate(caches):
        task_started = time.perf_counter()
        global_task_index = offset + task_index
        spec = _spec(cache, graph_cfg)
        generator = torch.Generator().manual_seed(seed + 1009 * global_task_index)
        source = sample_sources(spec, int(args.particles), generator)
        endpoint = rollout_task_endpoint(
            reference, cache, spec, source, device, steps=int(args.ode_steps),
        )
        reference_candidates = _score_population(spec, cache, endpoint)
        support_bank = search_reference_support(
            spec, endpoint, cache.x, cache.y, device,
            seed=seed + 7919 * global_task_index,
            threshold=float(args.support_threshold), rounds=int(args.support_rounds),
            samples=int(args.support_samples), elites=int(args.support_elites),
            bank_size=int(args.support_size),
        )
        if len(support_bank.choices) < 2:
            rows.append({
                "task_id": cache.task_id,
                "status": "support_failure",
                "reference": _population_summary(reference_candidates),
                "reference_samples": _population_records(reference_candidates),
                "support_best_r2": float(support_bank.rewards.max()) if len(support_bank.rewards) else -1.0,
            })
            continue
        if float(support_bank.rewards.max()) < float(args.minimum_support_r2):
            reference_summary = _population_summary(reference_candidates)
            rows.append({
                "task_id": cache.task_id,
                "status": "insufficient_reward_support",
                "reference": reference_summary,
                "reference_samples": _population_records(reference_candidates),
                "support": {
                    "initial_best_r2": float(support_bank.initial_best_r2),
                    "best_r2": float(support_bank.rewards.max()),
                    "evaluated_count": int(support_bank.evaluated_count),
                    "size": int(len(support_bank.choices)),
                    "unique_fibers": int(support_bank.unique_fibers),
                },
                "refined": reference_summary,
                "refined_samples": _population_records(reference_candidates),
            })
            continue
        target_choices = support_bank.choices.to(device)
        target_active = support_bank.active_rows.to(device)
        target_curves = support_bank.curves.to(device)
        target_rewards = support_bank.rewards.to(device).clamp(-1.0, 1.0)
        target_x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(
            len(target_choices), -1, -1,
        )
        with torch.no_grad():
            target_embeddings = metric(target_x, target_curves)
        target_support = FiniteSemanticSupport(
            choices=target_choices, active_rows=target_active,
            embeddings=target_embeddings, base_weights=None,
            length_normalize=False,
        )

        # The sensor chart estimates Phi(q) from fibers sampled from the
        # reference population only. CEM routes define the task target law but
        # must not be injected as deterministic samples of q; doing so gives
        # rare good routes invalid inverse-proposal mass and makes a poor q
        # appear semantically solved before any simplex motion occurs.
        importance_bank = None
        if int(args.importance_chart_samples) > 0:
            importance_bank = build_importance_route_bank(
                spec, endpoint,
                samples_per_proposal=int(args.importance_chart_samples),
                generator=torch.Generator().manual_seed(
                    seed + 104729 * global_task_index,
                ),
            )
            sensor_choices = importance_bank.choices.to(device)
            sensor_active = importance_bank.active_rows.to(device)
            sensor_curves = execute_hard_choice_batch(
                spec, sensor_choices, cache.x[:, :spec.num_vars].to(device),
            )
            sensor_x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(
                len(sensor_choices), -1, -1,
            )
            with torch.no_grad():
                sensor_embeddings = metric(sensor_x, sensor_curves)
            sensor_support = FiniteSemanticSupport(
                choices=sensor_choices, active_rows=sensor_active,
                embeddings=sensor_embeddings,
                base_weights=importance_bank.base_weights.to(
                    device=device, dtype=sensor_embeddings.dtype,
                ),
                length_normalize=False,
            )
        else:
            sensor_support = target_support
        choices = target_choices
        active = target_active
        embeddings = target_embeddings
        rewards = target_rewards
        support = target_support
        # Analytic embedding of the observed target in the same chart; used
        # only for reported latent diagnostics, never by the algorithm.
        with torch.no_grad():
            observed_embedding = metric(
                cache.x[:, :spec.num_vars].to(device).unsqueeze(0),
                cache.y.to(device).unsqueeze(0),
            )[0].float().cpu()
        if args.particle_local_law:
            responsibilities = particle_route_responsibilities(
                spec, endpoint.to(device), target_support,
                temperature=float(args.responsibility_temperature),
            )
            local_supports = [
                condition_support_on_particle(
                    target_support, responsibilities[particle],
                )
                for particle in range(len(endpoint))
            ]
        else:
            responsibilities = torch.full(
                (len(endpoint), len(choices)), 1.0 / max(len(endpoint), 1),
                dtype=embeddings.dtype, device=device,
            )
            local_supports = [target_support] * len(endpoint)
        state_supports = [sensor_support] * len(endpoint)
        reference_weights = torch.stack([
            finite_support_semantic_state(spec, probability.to(device), support)[1]
            for probability in endpoint
        ]).mean(dim=0)
        proposal_mass = float(args.support_prior_mass)
        base_weights = (
            (1.0 - proposal_mass) * reference_weights
            + proposal_mass * torch.full_like(
                reference_weights, 1.0 / max(len(reference_weights), 1)
            )
        )
        prior_log = base_weights.clamp_min(1.0e-30).log()
        target_ratio = float(args.target_ess_ratio)
        if float(args.terminal_ess) > 0.0:
            target_ratio = min(
                max(float(args.terminal_ess) / max(len(rewards), 1), 1.0 / max(len(rewards), 1)),
                1.0,
            )
        target_weights, selected_beta = _ess_tilt(
            prior_log, rewards,
            target_ratio=target_ratio, max_beta=float(args.reward_beta),
        )
        local_endpoint_bases = []
        local_target_weights = []
        local_selected_betas = []
        for particle in range(len(endpoint)):
            local_base = base_weights * responsibilities[particle]
            local_base = local_base / local_base.sum().clamp_min(1.0e-30)
            local_endpoint_bases.append(local_base)
            local_beta = selected_beta
            if float(args.terminal_ess) > 0.0:
                _local_target, local_beta = _ess_tilt(
                    local_base.clamp_min(1.0e-30).log(), rewards,
                    target_ratio=target_ratio, max_beta=float(args.reward_beta),
                )
            local_selected_betas.append(float(local_beta))
            local_target_weights.append(torch.softmax(
                local_base.clamp_min(1.0e-30).log() + float(local_beta) * rewards,
                dim=0,
            ))
        field_model_cfg = cfg.get("semantic_field_stage", {}).get("model", {})
        probe_count = int(field_model_cfg.get("probe_count", 8))
        context = GraphTaskContext.from_tasks(
            [cache.x] * len(endpoint), [cache.y] * len(endpoint),
            probe_count=probe_count,
        ).to(device)
        batch = pack_graphs([spec] * len(endpoint), device=device)
        sphere = probability_to_sphere(batch, endpoint.to(device).flatten())
        initial_sphere = sphere.clone()
        round_diagnostics = []
        for _round in range(int(args.refinement_rounds)):
            latent_time = (_round + 0.5) / max(int(args.refinement_rounds), 1)
            anneal_fraction = latent_time ** float(args.anneal_power)
            anneal_rate = (
                float(args.anneal_power)
                * latent_time ** max(float(args.anneal_power) - 1.0, 0.0)
            )
            current = []
            for particle in range(len(endpoint)):
                begin = particle * spec.num_edges; end = begin + spec.num_edges
                state, _ = finite_support_semantic_state(
                    spec, sphere[begin:end].square(), state_supports[particle],
                )
                current.append(state)
            current = torch.stack(current)
            with torch.no_grad():
                endpoint_flows = [
                    semantic_reward_endpoint_flow(
                        embeddings, local_endpoint_bases[particle], rewards,
                        beta=anneal_fraction * local_selected_betas[particle],
                        beta_rate=anneal_rate * local_selected_betas[particle],
                    )
                    for particle in range(len(endpoint))
                ]
                semantic_velocity = torch.stack([
                    flow.velocity for flow in endpoint_flows
                ])
                teacher_rows = []
                teacher_cosine = []
                teacher_relative_error = []
                teacher_condition = []
                teacher_elite_minimum_score = []
                if args.projector in {"analytic", "route_tilt"}:
                    score_rows = []
                    for particle in range(len(endpoint)):
                        begin = particle * spec.num_edges
                        end = begin + spec.num_edges
                        particle_best_route = int(local_target_weights[particle].argmax())
                        best_choices = support.choices[particle_best_route]
                        best_active = support.active_rows[particle_best_route]
                        if args.projector == "route_tilt":
                            if importance_bank is not None:
                                raise ValueError(
                                    "route_tilt cannot use a separate MC sensor chart; "
                                    "use the analytic latent pushforward teacher"
                                )
                            teacher = analytic_route_tilt_teacher(
                                spec, sphere[begin:end].square(),
                                local_supports[particle], rewards,
                                ridge=float(args.teacher_ridge),
                                balance_active_rows=bool(args.balance_route_rows),
                                reward_rate=float(
                                    anneal_rate * local_selected_betas[particle]
                                ),
                            )
                            induced_semantic = support_pushforward_velocity(
                                spec, sphere[begin:end].square(),
                                teacher.probability_velocity,
                                local_supports[particle],
                            )
                            semantic_cosine = torch.nn.functional.cosine_similarity(
                                induced_semantic.unsqueeze(0),
                                semantic_velocity[particle].unsqueeze(0),
                            ).squeeze(0)
                            advantage_rms = (
                                teacher.route_weights
                                * teacher.target_advantage.square()
                            ).sum().sqrt().clamp_min(1.0e-12)
                            relative_error = teacher.weighted_rmse / advantage_rms
                            condition = teacher.condition_number
                            teacher_rows.append({
                                "route_rate_cosine": teacher.rate_cosine,
                                "expected_reward_derivative": teacher.expected_reward_derivative,
                            })
                            teacher_score = teacher.score
                        else:
                            teacher = analytic_score_teacher(
                                spec, sphere[begin:end].square(),
                                state_supports[particle],
                                semantic_velocity[particle], ridge=float(args.teacher_ridge),
                            )
                            semantic_cosine = torch.nn.functional.cosine_similarity(
                                teacher.induced_velocity.unsqueeze(0),
                                semantic_velocity[particle].unsqueeze(0),
                            ).squeeze(0)
                            relative_error = (
                                teacher.residual_norm
                                / teacher.target_norm.clamp_min(1.0e-12)
                            )
                            condition = teacher.condition_number
                            teacher_score = teacher.score
                        score_rows.append(teacher_score)
                        teacher_relative_error.append(relative_error)
                        teacher_cosine.append(semantic_cosine)
                        teacher_condition.append(condition)
                        selected = []
                        for row in best_active.nonzero().flatten().tolist():
                            if int(spec.row_ptr[row + 1] - spec.row_ptr[row]) <= 1:
                                continue
                            selected.append(
                                teacher_score[int(spec.row_ptr[row]) + int(best_choices[row])]
                            )
                        teacher_elite_minimum_score.append(
                            torch.stack(selected).min() if selected else teacher.score.new_zeros(())
                        )
                    score = torch.cat(score_rows)
                    raw = replicator_sphere_velocity(batch, sphere, score)
                else:
                    raw = semantic_field.forward_sphere(
                        batch, sphere, context, semantic_velocity, latent_time,
                    )
                if args.exact_replicator_step and args.projector in {"analytic", "route_tilt"}:
                    next_sphere = replicator_step(
                        batch, sphere, score, float(args.refinement_step),
                    )
                    velocity = (next_sphere - sphere) / float(args.refinement_step)
                    scale = torch.ones(batch.num_graphs, dtype=sphere.dtype, device=sphere.device)
                else:
                    velocity, scale = trust_region_velocity(
                        batch, sphere, raw,
                        radius=float(args.trust_radius) / float(args.refinement_step),
                    )
                    next_sphere = _retract(
                        batch, sphere + float(args.refinement_step) * velocity,
                    )
            after_state = []
            for particle in range(len(endpoint)):
                begin = particle * spec.num_edges; end = begin + spec.num_edges
                state, _ = finite_support_semantic_state(
                    spec, next_sphere[begin:end].square(), state_supports[particle],
                )
                after_state.append(state)
            after_state = torch.stack(after_state)
            target_state = current + float(args.refinement_step) * semantic_velocity
            target_energy = (
                float(args.refinement_step) ** 2
                * semantic_velocity.square().sum(dim=1)
            ).clamp_min(1.0e-12)
            round_row = {
                "round": _round + 1,
                "latent_time": float(latent_time),
                "endpoint_beta": float(
                    anneal_fraction * sum(local_selected_betas)
                    / max(len(local_selected_betas), 1)
                ),
                "relative_semantic_exchange_error": float(
                    ((after_state - target_state).square().sum(dim=1) / target_energy).mean()
                ),
                "probability_l1": float(
                    (next_sphere.square() - sphere.square()).abs().reshape(
                        len(endpoint), spec.num_edges,
                    ).sum(dim=1).mean()
                ),
                "trust_scale": float(scale.mean()),
            }
            round_row["endpoint_expected_reward"] = float(torch.stack([
                flow.expected_reward for flow in endpoint_flows
            ]).mean())
            round_row["endpoint_semantic_speed"] = float(torch.stack([
                flow.velocity.norm() for flow in endpoint_flows
            ]).mean())
            if args.projector in {"analytic", "route_tilt"}:
                round_row.update({
                    "teacher_cosine": float(torch.stack(teacher_cosine).mean()),
                    "teacher_relative_error": float(torch.stack(teacher_relative_error).mean()),
                    "teacher_condition_number": float(torch.stack(teacher_condition).median()),
                    "teacher_elite_minimum_active_score": float(
                        torch.stack(teacher_elite_minimum_score).mean()
                    ),
                    "teacher_elite_positive_minimum_fraction": float(
                        (torch.stack(teacher_elite_minimum_score) > 0).float().mean()
                    ),
                })
                if args.projector == "route_tilt":
                    round_row.update({
                        "teacher_route_rate_cosine": float(torch.stack([
                            row["route_rate_cosine"] for row in teacher_rows
                        ]).mean()),
                        "teacher_expected_reward_derivative": float(torch.stack([
                            row["expected_reward_derivative"] for row in teacher_rows
                        ]).mean()),
                    })
            round_diagnostics.append(round_row)
            sphere = next_sphere
        before_reward = []
        after_reward = []
        before_elite_mass = []
        after_elite_mass = []
        before_states = []
        after_states = []
        after_weights = []
        elite = rewards > 0.95
        for particle in range(len(endpoint)):
            begin = particle * spec.num_edges; end = begin + spec.num_edges
            before_state, before_weight = finite_support_semantic_state(
                spec, initial_sphere[begin:end].square(), local_supports[particle],
            )
            after_state, after_weight = finite_support_semantic_state(
                spec, sphere[begin:end].square(), local_supports[particle],
            )
            before_states.append(before_state.detach().float().cpu())
            after_states.append(after_state.detach().float().cpu())
            after_weights.append(after_weight.detach().float().cpu())
            before_reward.append((before_weight * rewards).sum())
            after_reward.append((after_weight * rewards).sum())
            before_elite_mass.append(before_weight[elite].sum())
            after_elite_mass.append(after_weight[elite].sum())
        refined = sphere_to_probability(batch, sphere).reshape(len(endpoint), spec.num_edges).cpu()
        refined_candidates = _score_population(spec, cache, refined)
        support_choices = {
            tuple(int(value) for value in raw)
            for raw in support.choices.detach().cpu().tolist()
        }
        support_best_r2 = float(support_bank.rewards.max())
        eval_x = getattr(cache, "eval_x", cache.x)
        eval_y = getattr(cache, "eval_y", cache.y)
        clean_refined_candidates = _score_population_on(
            spec, refined, eval_x, eval_y,
        )
        clean_support_candidates = _score_choices_on(
            spec, support.choices.cpu(), eval_x, eval_y,
        )
        clean_support_best_r2 = max(
            (float(candidate.fitted_r2) for candidate in clean_support_candidates),
            default=-1.0,
        )
        particle_off_library = [
            tuple(candidate.choices) not in support_choices
            for candidate in refined_candidates
        ]
        particle_gain = [
            float(candidate.fitted_r2) - clean_support_best_r2
            for candidate in clean_refined_candidates
        ]
        refined_records = _population_records(refined_candidates)
        for index, record in enumerate(refined_records):
            decoded = decode_choices(spec, refined_candidates[index].choices)
            record.update({
                "off_library": bool(particle_off_library[index]),
                "r2_minus_support_best": float(particle_gain[index]),
                "heldout_fitted_r2": float(clean_refined_candidates[index].fitted_r2),
                "structure": expression_structure_metrics(decoded.expression),
            })
        # Latent diagnostics against the observed-target embedding, and the
        # Prop-5 dominant-fiber recovery check (m > 1/2 and the argmax decode
        # realizes exactly that fiber's active rows).
        before_stack = torch.stack(before_states)
        after_stack = torch.stack(after_states)
        observed_direction = observed_embedding.unsqueeze(0) - before_stack
        terminal_motion = after_stack - before_stack
        latent_distance_initial = observed_direction.norm(dim=1)
        latent_distance_terminal = (
            observed_embedding.unsqueeze(0) - after_stack
        ).norm(dim=1)
        latent_cosine_terminal = (
            (terminal_motion * observed_direction).sum(dim=1)
            / (terminal_motion.norm(dim=1) * observed_direction.norm(dim=1)).clamp_min(1.0e-8)
        )
        dominant_hits = []
        for particle, weight in enumerate(after_weights):
            dominant = int(weight.argmax())
            local = local_supports[particle]
            route_choice = local.choices[dominant].detach().cpu().long()
            route_active = local.active_rows[dominant].detach().cpu().bool()
            candidate_choices = torch.as_tensor(
                refined_candidates[particle].choices, dtype=torch.long,
            )
            dominant_hits.append(bool(
                float(weight[dominant]) > 0.5
                and bool(route_active.any())
                and torch.equal(
                    candidate_choices[route_active], route_choice[route_active],
                )
            ))
        gt_expression = str(
            getattr(cache, "expression", "")
            or (getattr(cache, "diagnostics", {}) or {}).get("ground_truth", "")
            or ""
        )
        structural_metrics = {}
        if clean_refined_candidates:
            best_particle = max(
                range(len(clean_refined_candidates)),
                key=lambda index: float(clean_refined_candidates[index].fitted_r2),
            )
            best_expression = str(
                clean_refined_candidates[best_particle].expression or ""
            )
            structural_metrics = {
                "best_expression": best_expression,
                "complexity_best": _structure_of_string(
                    best_expression, spec.num_vars,
                ),
            }
            if gt_expression:
                # Both sides pass through the DSL→infix normalizer: prefix
                # protected formulas convert, infix ground truth falls
                # through unchanged.
                enriched = with_skeleton_metrics({
                    "ground_truth": _normalized_expression(
                        gt_expression, spec.num_vars,
                    ),
                    "expression": _normalized_expression(
                        best_expression, spec.num_vars,
                    ),
                })
                structural_metrics.update({
                    key: enriched[key]
                    for key in (
                        "skeleton_match",
                        "simplified_symbolic_equivalence",
                        "operator_dependency_match",
                        "structural_metric_status",
                        "formula_bleu",
                        "formula_token_accuracy",
                        "formula_edit_distance",
                    )
                    if key in enriched
                })
                structural_metrics["gt_expression"] = gt_expression
        assigned_routes = torch.tensor([
            int(weight.argmax()) for weight in local_target_weights
        ], dtype=torch.long)
        assigned_before = _assigned_route_metrics(
            spec, endpoint, support.choices.cpu(), support.active_rows.cpu(),
            assigned_routes,
        )
        assigned_after = _assigned_route_metrics(
            spec, refined, support.choices.cpu(), support.active_rows.cpu(),
            assigned_routes,
        )
        assigned_rewards = rewards[assigned_routes.to(rewards.device)]
        best_route = int(rewards.argmax())
        elite_log_likelihood_before = _route_log_mass(
            spec, endpoint, support.choices[best_route].cpu(),
            support.active_rows[best_route].cpu(),
        )
        elite_log_likelihood_after = _route_log_mass(
            spec, refined, support.choices[best_route].cpu(),
            support.active_rows[best_route].cpu(),
        )
        rows.append({
            "task_id": cache.task_id,
            "status": "complete",
            "reference": _population_summary(reference_candidates),
            "reference_samples": _population_records(reference_candidates),
            "support": {
                "initial_best_r2": float(support_bank.initial_best_r2),
                "best_r2": float(support_bank.rewards.max()),
                "evaluated_count": int(support_bank.evaluated_count),
                "size": int(len(support_bank.choices)),
                "chart_size": int(len(choices)),
                "sensor_chart_size": int(len(sensor_support.choices)),
                "sensor_chart_source": (
                    "reference_mc" if importance_bank is not None
                    else "target_support_legacy"
                ),
                "unique_fibers": int(support_bank.unique_fibers),
                "selected_beta": float(selected_beta),
                "local_selected_beta_mean": float(
                    sum(local_selected_betas) / max(len(local_selected_betas), 1)
                ),
                "local_selected_beta_min": float(min(local_selected_betas)),
                "local_selected_beta_max": float(max(local_selected_betas)),
                "support_prior_mass": proposal_mass,
                "target_ess_ratio": float(
                    1.0 / target_weights.square().sum().clamp_min(1.0e-12)
                    / len(target_weights)
                ),
                "target_elite_mass": float(target_weights[rewards > 0.95].sum()),
            },
            "refined": _population_summary(refined_candidates),
            "refined_samples": refined_records,
            "evaluation": {
                "support_best_r2": clean_support_best_r2,
                "r2": max(
                    (float(candidate.fitted_r2) for candidate in clean_refined_candidates),
                    default=-1.0,
                ),
                "r2_mean": sum(
                    float(candidate.fitted_r2) for candidate in clean_refined_candidates
                ) / max(len(clean_refined_candidates), 1),
                "sr_0_95": sum(
                    float(candidate.fitted_r2) > 0.95
                    for candidate in clean_refined_candidates
                ) / max(len(clean_refined_candidates), 1),
                "off_library_rate": sum(particle_off_library) / max(len(particle_off_library), 1),
                "off_library_win_rate": sum(
                    off_library and gain > 0.0
                    for off_library, gain in zip(particle_off_library, particle_gain)
                ) / max(len(particle_off_library), 1),
                "flow_marginal_gain": max(
                    (float(candidate.fitted_r2) for candidate in clean_refined_candidates),
                    default=-1.0,
                ) - clean_support_best_r2,
                "eval_time_s": time.perf_counter() - task_started,
                **structural_metrics,
            },
            "semantic_diagnostics": {
                "particle_local_law": bool(args.particle_local_law),
                "responsibility_temperature": float(args.responsibility_temperature),
                "responsibility_normalized_entropy": float(
                    (-(responsibilities.clamp_min(1.0e-30).log() * responsibilities).sum(dim=0)
                     / torch.log(torch.tensor(
                         float(max(len(endpoint), 2)),
                         dtype=responsibilities.dtype, device=responsibilities.device,
                     ))).mean()
                ),
                "responsibility_max_mean": float(responsibilities.max(dim=0).values.mean()),
                "assigned_target_reward_mean": float(assigned_rewards.mean()),
                "assigned_target_reward_max": float(assigned_rewards.max()),
                "assigned_target_elite_fraction": float((assigned_rewards > 0.95).float().mean()),
                "terminal_local_dominant_mass_mean": float(torch.stack([
                    weight.max() for weight in local_target_weights
                ]).mean()),
                "terminal_local_dominant_mass_min": float(torch.stack([
                    weight.max() for weight in local_target_weights
                ]).min()),
                "terminal_local_dominant_mass_over_half_fraction": float(torch.stack([
                    weight.max() for weight in local_target_weights
                ]).gt(0.5).float().mean()),
                "terminal_local_ess_mean": float(torch.stack([
                    1.0 / weight.square().sum().clamp_min(1.0e-30)
                    for weight in local_target_weights
                ]).mean()),
                "terminal_local_ess_max": float(torch.stack([
                    1.0 / weight.square().sum().clamp_min(1.0e-30)
                    for weight in local_target_weights
                ]).max()),
                "target_law_marginals": _route_law_marginal_metrics(
                    spec, support.choices, support.active_rows,
                    local_target_weights,
                ),
                "assigned_route_before": assigned_before,
                "assigned_route_after": assigned_after,
                "expected_reward_before": float(torch.stack(before_reward).mean()),
                "expected_reward_after": float(torch.stack(after_reward).mean()),
                "elite_mass_before": float(torch.stack(before_elite_mass).mean()),
                "elite_mass_after": float(torch.stack(after_elite_mass).mean()),
                "probability_l1_mean": float(
                    (sphere.square() - initial_sphere.square()).abs().reshape(
                        len(endpoint), spec.num_edges,
                    ).sum(dim=1).mean()
                ),
                "elite_route_log_likelihood_before": float(elite_log_likelihood_before),
                "elite_route_log_likelihood_after": float(elite_log_likelihood_after),
                "elite_route_log_likelihood_gain": float(
                    elite_log_likelihood_after - elite_log_likelihood_before
                ),
                "latent_target_distance_initial_mean": float(latent_distance_initial.mean()),
                "latent_target_distance_terminal_mean": float(latent_distance_terminal.mean()),
                "latent_target_cosine_terminal_mean": float(latent_cosine_terminal.mean()),
                "dominant_fiber_hit_fraction": float(
                    sum(dominant_hits) / max(len(dominant_hits), 1)
                ),
                "dominant_fiber_hit_any": bool(any(dominant_hits)),
                "rounds": round_diagnostics,
            },
        })
    complete = [row for row in rows if "refined" in row]
    result = {
        "status": "complete",
        "algorithm": {
            "analytic": "analytic_score_teacher",
            "route_tilt": "analytic_route_tilt_teacher",
            "learned": "direct_semantic_simplex_field",
        }[args.projector],
        "reference": str(args.reference),
        "semantic_metric": str(args.semantic_metric),
        "semantic_field": str(args.semantic_field),
        "task_count": len(rows),
        "complete_task_count": len(complete),
        "reference_success_rate": sum(row["reference"]["success_rate"] for row in complete) / max(len(complete), 1),
        "refined_success_rate": sum(
            row.get("evaluation", {}).get("r2", -1.0) > 0.95 for row in complete
        ) / max(len(complete), 1),
        "reference_mean_best_r2": sum(row["reference"]["best_r2"] for row in complete) / max(len(complete), 1),
        "refined_mean_best_r2": sum(
            row.get("evaluation", {}).get("r2", -1.0) for row in complete
        ) / max(len(complete), 1),
        "support_success_rate": sum(row["support"]["best_r2"] > 0.95 for row in complete) / max(len(complete), 1),
        "tasks": rows,
        "gt_inference": False,
        "semantic_velocity": "finite_gibbs_reward_covariance",
        "support_prior_mass": float(args.support_prior_mass),
        "noise_level_rms": noise_level,
        "noise_seed": noise_seed,
        "off_library_rate": sum(
            row.get("evaluation", {}).get("off_library_rate", 0.0)
            for row in complete
        ) / max(len(complete), 1),
        "off_library_win_rate": sum(
            row.get("evaluation", {}).get("off_library_win_rate", 0.0)
            for row in complete
        ) / max(len(complete), 1),
        "flow_marginal_gain_mean": sum(
            row.get("evaluation", {}).get("flow_marginal_gain", 0.0)
            for row in complete
        ) / max(len(complete), 1),
        "skeleton_match_rate": sum(
            bool(row.get("evaluation", {}).get("skeleton_match", False))
            for row in complete
        ) / max(len(complete), 1),
        "symbolic_equivalence_rate": sum(
            bool(row.get("evaluation", {}).get("simplified_symbolic_equivalence", False))
            for row in complete
        ) / max(len(complete), 1),
        "dominant_fiber_hit_rate": sum(
            row.get("semantic_diagnostics", {}).get("dominant_fiber_hit_fraction", 0.0)
            for row in complete
        ) / max(len(complete), 1),
        "latent_target_cosine_terminal_mean": sum(
            row.get("semantic_diagnostics", {}).get("latent_target_cosine_terminal_mean", 0.0)
            for row in complete
        ) / max(len(complete), 1),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", required=True)
    parser.add_argument("--semantic-field", default="")
    parser.add_argument(
        "--projector", choices=("learned", "analytic", "route_tilt"),
        default="learned",
    )
    parser.add_argument("--teacher-ridge", type=float, default=0.001)
    parser.add_argument("--balance-route-rows", action="store_true")
    parser.add_argument("--exact-replicator-step", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=8)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--support-threshold", type=float, default=0.01)
    parser.add_argument("--support-rounds", type=int, default=2)
    parser.add_argument("--support-samples", type=int, default=32)
    parser.add_argument("--support-elites", type=int, default=8)
    parser.add_argument("--support-size", type=int, default=16)
    parser.add_argument("--importance-chart-samples", type=int, default=0)
    parser.add_argument("--minimum-support-r2", type=float, default=0.50)
    parser.add_argument("--reward-beta", type=float, default=16.0)
    parser.add_argument("--target-ess-ratio", type=float, default=0.35)
    parser.add_argument("--terminal-ess", type=float, default=0.0)
    parser.add_argument("--anneal-power", type=float, default=1.0)
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--refinement-step", type=float, default=0.05)
    parser.add_argument("--trust-radius", type=float, default=0.05)
    parser.add_argument("--support-prior-mass", type=float, default=0.0)
    parser.add_argument("--particle-local-law", action="store_true")
    parser.add_argument("--responsibility-temperature", type=float, default=1.0)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=0)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
