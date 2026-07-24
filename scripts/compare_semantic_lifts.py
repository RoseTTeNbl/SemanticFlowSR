#!/usr/bin/env python3
"""Strict fixed-window mean-vs-atomic lift comparison on identical data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import GraphState, GraphTaskContext, pack_graphs, probability_to_sphere, sphere_to_probability, build_graph_spec, decode_graph
from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.mainline.atomic_route_lift import (
    atomic_route_geodesic_step,
    atomic_route_lift,
    largest_remainder_route_quota,
    semantic_route_weights,
)
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint, rollout_task_endpoint
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_projector_training import load_semantic_projector
from semflow_sr.graph_flow.mainline.semantic_refinement import FiniteSemanticSupport, finite_support_semantic_state, trust_region_velocity
from semflow_sr.graph_flow.mainline.support_search import search_reference_support
from semflow_sr.graph_flow.spec import segment_sum
from run_semantic_task_refinement import _assigned_route_metrics, _ess_tilt, _population_summary, _route_log_mass, _retract, _score_population, _spec


def _route_summary(spec, sphere, choices, active, assignments):
    return _assigned_route_metrics(
        spec,
        sphere.square().reshape(len(assignments), spec.num_edges),
        choices,
        active,
        assignments,
    )


def _semantic_states(spec, sphere, support, count):
    states = []
    for particle in range(count):
        begin = particle * spec.num_edges; end = begin + spec.num_edges
        state, _ = finite_support_semantic_state(spec, sphere[begin:end].square(), support)
        states.append(state)
    return torch.stack(states)


def _movement_summary(spec, before, after, active_rows, assignments=None):
    delta = (after.square() - before.square()).abs().reshape(-1, spec.num_edges)
    active_mass = []
    inactive_mass = []
    union_active = active_rows.any(dim=0)
    for particle in range(len(delta)):
        row_mask = (
            active_rows[int(assignments[particle])]
            if assignments is not None else union_active
        )
        edge_mask = torch.zeros(spec.num_edges, dtype=torch.bool, device=delta.device)
        for row in row_mask.nonzero().flatten().tolist():
            edge_mask[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])] = True
        active_mass.append(delta[particle, edge_mask].sum())
        inactive_mass.append(delta[particle, ~edge_mask].sum())
    active_value = torch.stack(active_mass).mean()
    inactive_value = torch.stack(inactive_mass).mean()
    return {
        "active_probability_l1": float(active_value),
        "inactive_probability_l1": float(inactive_value),
        "inactive_drift_ratio": float(
            inactive_value / (active_value + inactive_value).clamp_min(1.0e-12)
        ),
    }


def _trust_components(batch, sphere, velocity, radius, coordinate_fraction=0.1):
    graph_norm = (
        segment_sum(velocity.square(), batch.edge_graph, batch.num_graphs) + 1.0e-24
    ).sqrt()
    graph_scale = (float(radius) / graph_norm).clamp_max(1.0)
    coordinate_scale = torch.ones_like(graph_scale)
    nonzero = velocity.abs() > 1.0e-12
    for graph in range(batch.num_graphs):
        mask = (batch.edge_graph == graph) & nonzero
        if bool(mask.any()):
            coordinate_scale[graph] = (
                float(coordinate_fraction) * sphere[mask] / velocity[mask].abs()
            ).min().clamp(max=1.0)
    return {
        "raw_graph_norm_mean": float(graph_norm.mean()),
        "graph_norm_scale_mean": float(graph_scale.mean()),
        "coordinate_scale_mean": float(coordinate_scale.mean()),
        "coordinate_limited_fraction": float(
            (coordinate_scale < graph_scale).float().mean()
        ),
    }


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    offset = int(args.task_offset)
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=offset + 1, allow_gt_bootstrap=False,
    )
    cache = caches[offset]
    spec = _spec(cache, cfg.get("graph", {}))
    reference = load_reference_checkpoint(args.reference, device)
    metric, _metric_payload = load_semantic_metric(args.semantic_metric, device)
    projector, _projector_payload = load_semantic_projector(
        args.projector, device, residual_fraction=0.0,
    )
    source = sample_sources(
        spec, int(args.particles), torch.Generator().manual_seed(seed + 1009 * offset),
    )
    endpoint = rollout_task_endpoint(reference, cache, spec, source, device, steps=args.ode_steps)
    support_bank = search_reference_support(
        spec, endpoint, cache.x, cache.y, device,
        seed=seed + 7919 * offset, threshold=args.support_threshold,
        rounds=args.support_rounds, samples=args.support_samples,
        elites=args.support_elites, bank_size=args.support_size,
    )
    if len(support_bank.choices) < 2 or float(support_bank.rewards.max()) < args.minimum_support_r2:
        return {"status": "support_failure", "support_best_r2": float(support_bank.rewards.max())}
    choices = support_bank.choices.to(device)
    active = support_bank.active_rows.to(device)
    curves = support_bank.curves.to(device)
    x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(len(choices), -1, -1)
    embeddings = metric(x, curves)
    route_log = torch.stack([
        _route_log_mass(spec, endpoint, raw, row_active)
        for raw, row_active in zip(choices.cpu(), support_bank.active_rows)
    ]).to(device)
    reference_weights = torch.softmax(route_log, dim=0)
    base_weights = (
        (1.0 - float(args.support_prior_mass)) * reference_weights
        + float(args.support_prior_mass) * torch.full_like(
            reference_weights, 1.0 / max(len(reference_weights), 1)
        )
    )
    prior_log = base_weights.clamp_min(1.0e-30).log()
    rewards = support_bank.rewards.to(device).clamp(-1.0, 1.0)
    target_weights, beta = _ess_tilt(
        prior_log, rewards, target_ratio=args.target_ess_ratio, max_beta=args.reward_beta,
    )
    current_batch = pack_graphs([spec] * len(endpoint), device=device)
    initial = probability_to_sphere(current_batch, endpoint.to(device).flatten())
    states = _semantic_states(spec, initial, FiniteSemanticSupport(
        choices, active, embeddings, length_normalize=False,
    ), len(endpoint))
    target_mean = (target_weights[:, None] * embeddings).sum(dim=0)
    semantic_velocity = target_mean.unsqueeze(0) - states
    support = FiniteSemanticSupport(choices, active, embeddings, length_normalize=False)
    context = GraphTaskContext.from_tasks(
        [cache.x] * len(endpoint), [cache.y] * len(endpoint),
        probe_count=projector.cfg.probe_count,
    ).to(device)
    edge_support = torch.zeros(spec.num_edges, dtype=torch.bool, device=device)
    for route in range(len(choices)):
        for row in active[route].nonzero().flatten().tolist():
            edge_support[int(spec.row_ptr[row]) + int(choices[route, row])] = True
    route_weights = semantic_route_weights(
        embeddings, states.mean(dim=0), semantic_velocity.mean(dim=0), target_weights,
        temperature=args.route_alignment_temperature,
    )
    assignments = largest_remainder_route_quota(
        route_weights, len(endpoint), seed=seed + 104729 * offset,
    ).to(device)
    def snapshot(value, assignment=None):
        next_states = _semantic_states(spec, value, support, len(endpoint))
        result = {
            "expected_reward": float((
                torch.stack([
                    finite_support_semantic_state(
                        spec, value[p * spec.num_edges:(p + 1) * spec.num_edges].square(), support,
                    )[1] @ rewards for p in range(len(endpoint))
                ]).mean()
            )),
            "elite_mass": float(torch.stack([
                finite_support_semantic_state(
                    spec, value[p * spec.num_edges:(p + 1) * spec.num_edges].square(), support,
                )[1][rewards > 0.95].sum() for p in range(len(endpoint))
            ]).mean()),
            "probability_l1": float((value.square() - initial.square()).abs().reshape(len(endpoint), spec.num_edges).sum(dim=1).mean()),
            "population": _population_summary(_score_population(spec, cache, sphere_to_probability(current_batch, value).reshape(len(endpoint), spec.num_edges).cpu())),
        }
        if assignment is not None:
            result["route"] = {
                "current": _route_summary(spec, value, choices, active, assignment),
                "assignments": assignment.cpu().tolist(),
            }
        return result

    def advance(value, *, atomic):
        current_states = _semantic_states(spec, value, support, len(endpoint))
        current_velocity = target_mean.unsqueeze(0) - current_states
        if atomic:
            raw = atomic_route_lift(
                current_batch, value, choices, active, assignments,
                epsilon=args.atomic_endpoint_epsilon,
            )
        else:
            raw = projector.forward_sphere(
                current_batch, value, context, current_velocity, 0.75,
                edge_support=tuple(edge_support for _ in endpoint),
                semantic_supports=tuple(support for _ in endpoint),
            )
        trust_components = _trust_components(
            current_batch, value, raw, args.trust_radius / args.step_size,
        )
        if atomic and args.atomic_integrator == "geodesic":
            next_value = atomic_route_geodesic_step(
                current_batch, value, choices, active, assignments,
                fraction=args.step_size, epsilon=args.atomic_endpoint_epsilon,
            )
            scale = torch.ones(
                current_batch.num_graphs, dtype=value.dtype, device=value.device,
            )
        else:
            velocity, scale = trust_region_velocity(
                current_batch, value, raw,
                radius=args.trust_radius / args.step_size,
            )
            next_value = _retract(
                current_batch, value + args.step_size * velocity,
            )
        next_states = _semantic_states(spec, next_value, support, len(endpoint))
        target = current_states + args.step_size * current_velocity
        energy = (
            args.step_size ** 2 * current_velocity.square().sum(dim=1)
        ).clamp_min(1.0e-12)
        diagnostic = snapshot(next_value, assignments if atomic else None)
        diagnostic.update({
            "semantic_exchange_error": float(
                ((next_states - target).square().sum(dim=1) / energy).mean()
            ),
            "trust_scale_mean": float(scale.mean()),
            "integrator": args.atomic_integrator if atomic else "trust_retract",
            **trust_components,
            **_movement_summary(
                spec, value, next_value, active,
                assignments if atomic else None,
            ),
        })
        return next_value, diagnostic

    mean_value = initial.clone()
    atomic_value = initial.clone()
    mean_rounds = []
    atomic_rounds = []
    for round_index in range(int(args.rounds)):
        mean_value, mean_diagnostic = advance(mean_value, atomic=False)
        atomic_value, atomic_diagnostic = advance(atomic_value, atomic=True)
        mean_diagnostic["round"] = round_index + 1
        atomic_diagnostic["round"] = round_index + 1
        mean_rounds.append(mean_diagnostic)
        atomic_rounds.append(atomic_diagnostic)

    def report(value, rounds, assignment=None):
        result = snapshot(value, assignment)
        result["rounds"] = rounds
        result["total_movement"] = _movement_summary(
            spec, initial, value, active, assignment,
        )
        if assignment is not None:
            result["route"]["before"] = _route_summary(
                spec, initial, choices, active, assignment,
            )
            result["route"]["after"] = result["route"].pop("current")
        return result
    return {
        "status": "complete",
        "task_id": cache.task_id,
        "support_best_r2": float(support_bank.rewards.max()),
        "selected_beta": float(beta),
        "target_ess_ratio": float(1.0 / target_weights.square().sum() / len(target_weights)),
        "target_elite_mass": float(target_weights[rewards > 0.95].sum()),
        "support_prior_mass": float(args.support_prior_mass),
        "round_count": int(args.rounds),
        "mean": report(mean_value, mean_rounds),
        "atomic": report(atomic_value, atomic_rounds, assignments),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", required=True)
    parser.add_argument("--projector", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task-offset", type=int, default=3)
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
    parser.add_argument("--route-alignment-temperature", type=float, default=4.0)
    parser.add_argument("--atomic-endpoint-epsilon", type=float, default=0.10)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--trust-radius", type=float, default=0.05)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--support-prior-mass", type=float, default=0.0)
    parser.add_argument(
        "--atomic-integrator", choices=("trust_retract", "geodesic"),
        default="geodesic",
    )
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
