#!/usr/bin/env python3
"""Measure whether the finite semantic chart admits the requested simplex step."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.geometry import (
    probability_to_sphere,
    project_sphere_tangent,
    replicator_sphere_velocity,
    sphere_to_probability,
)
from semflow_sr.graph_flow.mainline.data_loading import load_training_caches
from semflow_sr.graph_flow.mainline.on_policy_semantic_reference import (
    _context,
    _packed_support_features,
    _roll_to_time,
    _spec,
    _support_for_task,
)
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    analytic_semantic_mirror_score,
    finite_support_semantic_state,
)
from semflow_sr.graph_flow.data import sample_grammar_sources
from semflow_sr.graph_flow.spec import pack_graphs, segment_sum


def _retract(batch, value):
    positive = value.clamp_min(1.0e-8)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).clamp_min(1.0e-12).sqrt()
    return positive / norm[batch.edge_row]


def _statistics(spec, state, support, target, next_state, dt):
    probability = state.square()
    next_probability = next_state.square()
    current, weight = finite_support_semantic_state(spec, probability, support)
    after, next_weight = finite_support_semantic_state(spec, next_probability, support)
    wanted = target - current
    achieved = after - current
    cosine = torch.nn.functional.cosine_similarity(achieved, wanted, dim=0, eps=1.0e-8)
    return current, after, weight, next_weight, wanted, achieved, cosine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--optimization-steps", type=int, default=120)
    parser.add_argument("--state-time", type=float, default=0.50)
    parser.add_argument("--semantic-step", type=float, default=0.125)
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.train_limit is not None:
        cfg.setdefault("data", {})["train_limit"] = int(args.train_limit)
    stage = cfg["on_policy_reference_stage"]
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    encoder, _ = load_semantic_metric(stage["semantic_checkpoint"], device)
    model = load_reference_checkpoint(
        args.checkpoint or stage["initial_checkpoint"], device,
    )
    generator = torch.Generator().manual_seed(seed + 1889)
    records = []
    for cache in caches[int(args.task_offset):]:
        if len(records) >= int(args.tasks):
            break
        spec = _spec(cache, cfg.get("graph", {}))
        support, metadata = _support_for_task(cache, spec, encoder, device, stage)
        if support is None:
            continue
        batch = pack_graphs([spec], device=device)
        source = sample_grammar_sources(spec, 1, generator)[0].to(device)
        initial = probability_to_sphere(batch, source)
        context = _context(cache, model, device)
        target = metadata["target"].to(device)
        state = _roll_to_time(
            model, batch, context, initial, float(args.state_time),
            int(stage.get("rollout_steps", 8)),
            supports=[support], targets=[target],
        ).detach()
        dt = float(args.semantic_step)
        with torch.no_grad():
            correction_features = _packed_support_features(
                batch, state, [support], [target], float(args.state_time),
            )
            model_velocity = model.forward_sphere(
                batch, state, context, float(args.state_time),
                correction_features=correction_features,
            )
            model_next = _retract(batch, state + dt * model_velocity)
            model_stats = _statistics(spec, state, support, target, model_next, dt)
            probability = sphere_to_probability(batch, state)
            current = model_stats[0]
            semantic_velocity = (
                target - current
            ) / max(1.0 - float(args.state_time), 0.05)
            mirror = analytic_semantic_mirror_score(
                spec, probability, support, semantic_velocity,
            )
            mirror_velocity = replicator_sphere_velocity(
                batch, state, mirror.score,
            )
            mirror_direction_cosine = float(torch.nn.functional.cosine_similarity(
                mirror.induced_velocity, semantic_velocity, dim=0, eps=1.0e-8,
            ))
            mirror_candidates = []
            for gain in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
                candidate = _retract(batch, state + dt * float(gain) * mirror_velocity)
                stats = _statistics(spec, state, support, target, candidate, dt)
                error = float((stats[5] - stats[4]).norm() / stats[4].norm().clamp_min(1.0e-8))
                mirror_candidates.append((error, gain, stats))
            mirror_error, mirror_gain, mirror_stats = min(
                mirror_candidates, key=lambda item: item[0],
            )
        ambient = torch.zeros_like(state, requires_grad=True)
        optimizer = torch.optim.Adam([ambient], lr=0.2)
        for _ in range(int(args.optimization_steps)):
            tangent = project_sphere_tangent(batch, state, ambient)
            trial = _retract(batch, state + dt * tangent)
            current, after, _weight, _next_weight, wanted, achieved, _cosine = _statistics(
                spec, state, support, target, trial, dt,
            )
            scale = wanted.square().mean().detach().clamp_min(1.0e-4)
            objective = (achieved - wanted).square().mean() / scale + 1.0e-5 * tangent.square().mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            tangent = project_sphere_tangent(batch, state, ambient)
            oracle_next = _retract(batch, state + dt * tangent)
            oracle_stats = _statistics(spec, state, support, target, oracle_next, dt)
            reward = metadata["reward"]
            elite = reward > 0.95
            model_before = model_stats[2].cpu()
            model_after = model_stats[3].cpu()
            oracle_before = oracle_stats[2].cpu()
            oracle_after = oracle_stats[3].cpu()
            mirror_before = mirror_stats[2].cpu()
            mirror_after = mirror_stats[3].cpu()
            records.append({
                "task_id": str(cache.task_id),
                "target_norm": float(model_stats[4].norm()),
                "model_cosine": float(model_stats[6]),
                "model_relative_error": float((model_stats[5] - model_stats[4]).norm() / model_stats[4].norm().clamp_min(1.0e-8)),
                "mirror_direction_cosine": mirror_direction_cosine,
                "mirror_finite_cosine": float(mirror_stats[6]),
                "mirror_relative_error": mirror_error,
                "mirror_gain": float(mirror_gain),
                "mirror_elite_mass_before": float(mirror_before[elite].sum()) if bool(elite.any()) else 0.0,
                "mirror_elite_mass_after": float(mirror_after[elite].sum()) if bool(elite.any()) else 0.0,
                "oracle_cosine": float(oracle_stats[6]),
                "oracle_relative_error": float((oracle_stats[5] - oracle_stats[4]).norm() / oracle_stats[4].norm().clamp_min(1.0e-8)),
                "model_elite_mass_before": float(model_before[elite].sum()) if bool(elite.any()) else 0.0,
                "model_elite_mass_after": float(model_after[elite].sum()) if bool(elite.any()) else 0.0,
                "oracle_elite_mass_before": float(oracle_before[elite].sum()) if bool(elite.any()) else 0.0,
                "oracle_elite_mass_after": float(oracle_after[elite].sum()) if bool(elite.any()) else 0.0,
                "oracle_tangent_norm": float(tangent.norm()),
            })
    result = {
        "task_count": len(records),
        "model_cosine_mean": sum(x["model_cosine"] for x in records) / max(len(records), 1),
        "mirror_direction_cosine_mean": sum(x["mirror_direction_cosine"] for x in records) / max(len(records), 1),
        "mirror_finite_cosine_mean": sum(x["mirror_finite_cosine"] for x in records) / max(len(records), 1),
        "mirror_relative_error_mean": sum(x["mirror_relative_error"] for x in records) / max(len(records), 1),
        "oracle_cosine_mean": sum(x["oracle_cosine"] for x in records) / max(len(records), 1),
        "oracle_relative_error_mean": sum(x["oracle_relative_error"] for x in records) / max(len(records), 1),
        "records": records,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
