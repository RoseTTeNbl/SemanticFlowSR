#!/usr/bin/env python3
"""Evaluate the direct semantic-conditioned simplex field on unseen tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_field_training import load_semantic_field
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
    trust_region_velocity,
)
from semflow_sr.graph_flow.mainline.support_search import search_reference_support
from semflow_sr.graph_flow.spec import segment_sum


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


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    offset = int(args.task_offset)
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=offset + int(args.task_limit), allow_gt_bootstrap=False,
    )
    caches = caches[offset:]
    reference = load_reference_checkpoint(args.reference, device)
    metric, metric_payload = load_semantic_metric(args.semantic_metric, device)
    semantic_field, field_payload = load_semantic_field(args.semantic_field, device)
    graph_cfg = cfg.get("graph", {})
    rows = []
    for task_index, cache in enumerate(caches):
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
        choices = support_bank.choices.to(device)
        curves = support_bank.curves.to(device)
        x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(len(choices), -1, -1)
        with torch.no_grad():
            embeddings = metric(x, curves)
        route_log = torch.stack([
            _route_log_mass(spec, endpoint, raw, active_row)
            for raw, active_row in zip(choices.cpu(), support_bank.active_rows)
        ]).to(device)
        reference_weights = torch.softmax(route_log, dim=0)
        proposal_mass = float(args.support_prior_mass)
        base_weights = (
            (1.0 - proposal_mass) * reference_weights
            + proposal_mass * torch.full_like(
                reference_weights, 1.0 / max(len(reference_weights), 1)
            )
        )
        prior_log = base_weights.clamp_min(1.0e-30).log()
        rewards = support_bank.rewards.to(device).clamp(-1.0, 1.0)
        target_weights, selected_beta = _ess_tilt(
            prior_log, rewards,
            target_ratio=float(args.target_ess_ratio), max_beta=float(args.reward_beta),
        )
        active = support_bank.active_rows.to(device)
        support = FiniteSemanticSupport(
            choices=choices, active_rows=active, embeddings=embeddings,
            # The current simplex already supplies route likelihood.  Reusing
            # the reference endpoint mass here would count the prior twice.
            base_weights=None, length_normalize=False,
        )
        context = GraphTaskContext.from_tasks(
            [cache.x] * len(endpoint), [cache.y] * len(endpoint),
            probe_count=int(semantic_field.cfg.probe_count),
        ).to(device)
        batch = pack_graphs([spec] * len(endpoint), device=device)
        sphere = probability_to_sphere(batch, endpoint.to(device).flatten())
        initial_sphere = sphere.clone()
        round_diagnostics = []
        for _round in range(int(args.refinement_rounds)):
            latent_time = (_round + 0.5) / max(int(args.refinement_rounds), 1)
            current = []
            for particle in range(len(endpoint)):
                begin = particle * spec.num_edges; end = begin + spec.num_edges
                state, _ = finite_support_semantic_state(
                    spec, sphere[begin:end].square(), support,
                )
                current.append(state)
            current = torch.stack(current)
            with torch.no_grad():
                endpoint_flow = semantic_reward_endpoint_flow(
                    embeddings, base_weights, rewards,
                    beta=latent_time * selected_beta,
                    beta_rate=selected_beta,
                )
                semantic_velocity = endpoint_flow.velocity.unsqueeze(0).expand(
                    len(endpoint), -1,
                )
                raw = semantic_field.forward_sphere(
                    batch, sphere, context, semantic_velocity, latent_time,
                )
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
                    spec, next_sphere[begin:end].square(), support,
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
                "endpoint_beta": float(latent_time * selected_beta),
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
            round_row["endpoint_expected_reward"] = float(endpoint_flow.expected_reward)
            round_row["endpoint_semantic_speed"] = float(endpoint_flow.velocity.norm())
            round_diagnostics.append(round_row)
            sphere = next_sphere
        before_reward = []
        after_reward = []
        before_elite_mass = []
        after_elite_mass = []
        elite = rewards > 0.95
        for particle in range(len(endpoint)):
            begin = particle * spec.num_edges; end = begin + spec.num_edges
            _before_state, before_weight = finite_support_semantic_state(
                spec, initial_sphere[begin:end].square(), support,
            )
            _after_state, after_weight = finite_support_semantic_state(
                spec, sphere[begin:end].square(), support,
            )
            before_reward.append((before_weight * rewards).sum())
            after_reward.append((after_weight * rewards).sum())
            before_elite_mass.append(before_weight[elite].sum())
            after_elite_mass.append(after_weight[elite].sum())
        refined = sphere_to_probability(batch, sphere).reshape(len(endpoint), spec.num_edges).cpu()
        refined_candidates = _score_population(spec, cache, refined)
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
                "unique_fibers": int(support_bank.unique_fibers),
                "selected_beta": float(selected_beta),
                "support_prior_mass": proposal_mass,
                "target_ess_ratio": float(
                    1.0 / target_weights.square().sum().clamp_min(1.0e-12)
                    / len(target_weights)
                ),
                "target_elite_mass": float(target_weights[rewards > 0.95].sum()),
            },
            "refined": _population_summary(refined_candidates),
            "refined_samples": _population_records(refined_candidates),
            "semantic_diagnostics": {
                "expected_reward_before": float(torch.stack(before_reward).mean()),
                "expected_reward_after": float(torch.stack(after_reward).mean()),
                "elite_mass_before": float(torch.stack(before_elite_mass).mean()),
                "elite_mass_after": float(torch.stack(after_elite_mass).mean()),
                "probability_l1_mean": float(
                    (sphere.square() - initial_sphere.square()).abs().reshape(
                        len(endpoint), spec.num_edges,
                    ).sum(dim=1).mean()
                ),
                "rounds": round_diagnostics,
            },
        })
    complete = [row for row in rows if "refined" in row]
    result = {
        "status": "complete",
        "algorithm": "direct_semantic_simplex_field",
        "reference": str(args.reference),
        "semantic_metric": str(args.semantic_metric),
        "semantic_field": str(args.semantic_field),
        "task_count": len(rows),
        "complete_task_count": len(complete),
        "reference_success_rate": sum(row["reference"]["success_rate"] for row in complete) / max(len(complete), 1),
        "refined_success_rate": sum(row["refined"]["success_rate"] for row in complete) / max(len(complete), 1),
        "reference_mean_best_r2": sum(row["reference"]["best_r2"] for row in complete) / max(len(complete), 1),
        "refined_mean_best_r2": sum(row["refined"]["best_r2"] for row in complete) / max(len(complete), 1),
        "support_success_rate": sum(row["support"]["best_r2"] > 0.95 for row in complete) / max(len(complete), 1),
        "tasks": rows,
        "gt_inference": False,
        "semantic_velocity": "finite_gibbs_reward_covariance",
        "support_prior_mass": float(args.support_prior_mass),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", required=True)
    parser.add_argument("--semantic-field", required=True)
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
    parser.add_argument("--minimum-support-r2", type=float, default=0.50)
    parser.add_argument("--reward-beta", type=float, default=16.0)
    parser.add_argument("--target-ess-ratio", type=float, default=0.35)
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--refinement-step", type=float, default=0.05)
    parser.add_argument("--trust-radius", type=float, default=0.05)
    parser.add_argument("--support-prior-mass", type=float, default=0.0)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
