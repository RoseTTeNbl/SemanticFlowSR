"""SLFM inference. Support construction and refinement see observed points only."""
from __future__ import annotations

from pathlib import Path
import time

import torch
import yaml

from semflow_sr.graph_flow import (
    GraphTaskContext,
    build_graph_spec,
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
from semflow_sr.graph_flow.mainline.support_search import search_reference_support
from semflow_sr.graph_flow.spec import segment_sum
from semflow_sr.graph_flow.geometry import replicator_sphere_velocity, replicator_step
from semflow_sr.eval.slfm import (
    _population_records,
    _population_summary,
    _score_population,
    compare_populations,
    evaluate_population,
    summarize_tasks,
)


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
            begin = int(spec.row_ptr[row])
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
                int(seed) + noise_seed * 1_000_003 + (offset + task_index) * 1009,
            )
            # sigma = level * RMS(y_train), train-side targets only, clean
            # eval targets — the external-baseline noise protocol.
            scale = cache.y.float().square().mean().sqrt().clamp_min(1.0e-8)
            cache.y = cache.y + noise_level * scale * torch.randn(
                cache.y.shape, generator=generator, dtype=cache.y.dtype,
            )
    reference = load_reference_checkpoint(args.reference, device)
    metric, _ = load_semantic_metric(args.semantic_metric, device)
    semantic_field = None
    if args.projector == "learned":
        from .semantic_field_training import load_semantic_field
        if not args.semantic_field:
            raise ValueError("--semantic-field is required for the learned projector")
        semantic_field, _ = load_semantic_field(args.semantic_field, device)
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
        row = {
            "task_id": cache.task_id,
            "status": "complete",
            "reference": _population_summary(reference_candidates),
            "reference_samples": _population_records(reference_candidates),
        }
        if not args.refinement_rounds:
            candidates = reference_candidates
        elif len(support_bank.choices) < 2:
            row["status"] = "support_failure"
            candidates = []
        elif float(support_bank.rewards.max()) < float(args.minimum_support_r2):
            row["status"] = "insufficient_reward_support"
            candidates = []
        else:
            candidates, diagnostics = _refine(
                args, spec, cache, endpoint, support_bank, metric, semantic_field,
                device, seed + 104729 * global_task_index,
                cfg.get("semantic_field_stage", {}).get("model", {}),
            )
            row.update(diagnostics)

        # Only now score each method's selected prediction on unseen points.
        support_candidates = [
            evaluate_candidate(decode_choices(spec, choice), spec, cache.x, cache.y)
            for choice in support_bank.choices.cpu()
        ]
        evaluation, records = compare_populations(spec, cache, candidates, support_candidates)
        if candidates is reference_candidates:
            row["reference_selected"] = {
                key: evaluation[key] for key in ("status", "selected_index", "r2", "r2_positive")
            }
        else:
            row["reference_selected"] = evaluate_population(spec, cache, reference_candidates)
        evaluation["eval_time_s"] = time.perf_counter() - task_started
        row.update(
            evaluation=evaluation,
            refined=_population_summary(candidates),
            refined_samples=records,
        )
        rows.append(row)
    return {
        **summarize_tasks(rows),
        "support_heads_loaded": sum(
            bool(getattr(head, "requires_support_features", False))
            for head in reference.corrections
        ),
        "rollout_support_features_supplied": False,
        "status": "complete",
        "algorithm": {
            "analytic": "analytic_score_teacher",
            "route_tilt": "analytic_route_tilt_teacher",
            "learned": "direct_semantic_simplex_field",
        }[args.projector],
        "reference": str(args.reference),
        "semantic_metric": str(args.semantic_metric),
        "semantic_field": str(args.semantic_field),
        "gt_inference": False,
        "semantic_velocity": "finite_gibbs_reward_covariance",
        "support_prior_mass": float(args.support_prior_mass),
        "noise_level_rms": noise_level,
        "noise_seed": noise_seed,
    }


def _refine(
    args, spec, cache, endpoint, support_bank, metric, semantic_field,
    device, chart_seed, field_model_cfg,
):
    """Refine the reference population and collect training-side diagnostics."""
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

    # By default the chart uses the target support. The optional importance
    # estimator builds a separate chart from fresh reference samples.
    importance_bank = None
    if int(args.importance_chart_samples) > 0:
        importance_bank = build_importance_route_bank(
            spec, endpoint,
            samples_per_proposal=int(args.importance_chart_samples),
            generator=torch.Generator().manual_seed(chart_seed),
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
    if args.projector == "learned":
        context = GraphTaskContext.from_tasks(
            [cache.x] * len(endpoint), [cache.y] * len(endpoint),
            probe_count=int(field_model_cfg.get("probe_count", 8)),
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
    return refined_candidates, {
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
    }
