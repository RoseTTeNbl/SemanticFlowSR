#!/usr/bin/env python3
"""Held-out exchange-relation gate for a frozen semantic simplex projector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import (
    GraphTaskContext,
    probability_to_sphere,
    project_sphere_tangent,
    sphere_log_map,
)
from semflow_sr.graph_flow.data import endpoint_for_candidate, sample_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.finite_bank_lift import restrict_tangent_to_edge_support
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_projector_training import load_semantic_projector
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
    semantic_projection_loss,
    support_edge_consequence_features,
    trust_region_velocity,
)
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, segment_sum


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
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=int(args.task_limit), allow_gt_bootstrap=False,
    )
    projector, payload = load_semantic_projector(args.projector, device)
    metric, _metric_payload = load_semantic_metric(payload["semantic_checkpoint"], device)
    stage = cfg.get("semantic_projector_stage", {})
    graph_cfg = cfg.get("graph", {})
    rows = []
    for task_index, cache in enumerate(caches):
        pool = list({tuple(item.choices): item for item in cache.candidates if item.valid}.values())
        if len(pool) < 2:
            continue
        generator = torch.Generator().manual_seed(seed + 1009 * task_index)
        bank_size = min(int(stage.get("bank_size", 8)), len(pool))
        index = torch.randperm(len(pool), generator=generator)[:bank_size]
        bank = [pool[int(item)] for item in index]
        spec = _spec(cache, graph_cfg)
        choices = torch.tensor([item.choices for item in bank], dtype=torch.long)
        curves = execute_hard_choice_batch(
            spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
        )
        repeated_x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(len(bank), -1, -1)
        embeddings = metric(repeated_x, curves)
        current_index = int(torch.randint(len(bank), (), generator=generator))
        distance = (embeddings - embeddings[current_index]).square().sum(dim=1).sqrt()
        target_index = int(distance.argmax())
        active = torch.zeros(len(bank), spec.num_rows, dtype=torch.bool)
        edge_support = torch.zeros(spec.num_edges, dtype=torch.bool)
        for candidate_index, candidate in enumerate(bank):
            active[candidate_index, list(candidate.active_rows)] = True
            for row in candidate.active_rows:
                edge_support[int(spec.row_ptr[row]) + int(candidate.choices[row])] = True
        support = FiniteSemanticSupport(
            choices=choices.to(device), active_rows=active.to(device),
            embeddings=embeddings, length_normalize=True,
        )
        source = sample_sources(spec, 1, generator)[0]
        current_atom, _ = endpoint_for_candidate(
            spec, source, bank[current_index], epsilon=float(stage.get("endpoint_epsilon", 0.2)),
        )
        target_atom, _ = endpoint_for_candidate(
            spec, source, bank[target_index], epsilon=float(stage.get("endpoint_epsilon", 0.2)),
        )
        probability = 0.5 * (current_atom + target_atom)
        batch = pack_graphs([spec], device=device)
        sphere = probability_to_sphere(batch, probability.to(device))
        before, _ = finite_support_semantic_state(spec, probability.to(device), support)
        step_size = float(stage.get("projection_step", 0.05))
        target_sphere = probability_to_sphere(batch, target_atom.to(device))
        teacher = restrict_tangent_to_edge_support(
            spec, sphere, sphere_log_map(batch, sphere, target_sphere), edge_support.to(device),
        )
        teacher, _ = trust_region_velocity(
            batch, sphere, teacher,
            radius=float(stage.get("trust_radius", 0.05)) / step_size,
        )
        next_sphere = (sphere + step_size * teacher).clamp_min(1.0e-8)
        norm = segment_sum(next_sphere.square(), batch.edge_row, batch.num_rows).sqrt()
        next_sphere /= norm[batch.edge_row].clamp_min(1.0e-12)
        after, _ = finite_support_semantic_state(spec, next_sphere.square(), support)
        semantic_velocity = (after - before) / step_size
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=int(projector.cfg.probe_count),
        ).to(device)
        raw = projector.forward_sphere(
            batch, sphere, context, semantic_velocity.unsqueeze(0), 0.5,
            edge_support=(edge_support,), semantic_supports=(support,),
        )
        velocity, trust_scale = trust_region_velocity(
            batch, sphere, raw,
            radius=float(stage.get("trust_radius", 0.05)) / step_size,
        )
        objective = semantic_projection_loss(
            batch, sphere, velocity, semantic_velocity.unsqueeze(0), (support,),
            step_size=step_size, kinetic_weight=0.0,
        )
        consequence = support_edge_consequence_features(
            spec, probability.to(device), support, semantic_velocity,
        )
        analytic_raw = project_sphere_tangent(batch, sphere, consequence[:, 0])
        analytic_raw = restrict_tangent_to_edge_support(
            spec, sphere, analytic_raw, edge_support.to(device),
        )
        analytic_velocity, analytic_scale = trust_region_velocity(
            batch, sphere, analytic_raw,
            radius=float(stage.get("trust_radius", 0.05)) / step_size,
        )
        analytic_objective = semantic_projection_loss(
            batch, sphere, analytic_velocity, semantic_velocity.unsqueeze(0), (support,),
            step_size=step_size, kinetic_weight=0.0,
        )
        rows.append({
            "task_id": cache.task_id,
            "relative_exchange_error": float(objective.semantic_error[0]),
            "semantic_target_norm": float(semantic_velocity.norm()),
            "trust_scale": float(trust_scale[0]),
            "analytic_relative_exchange_error": float(
                analytic_objective.semantic_error[0]
            ),
            "analytic_trust_scale": float(analytic_scale[0]),
        })
    errors = torch.tensor([row["relative_exchange_error"] for row in rows])
    targets = torch.tensor([row["semantic_target_norm"] for row in rows])
    analytic_errors = torch.tensor([
        row["analytic_relative_exchange_error"] for row in rows
    ])
    return {
        "status": "complete",
        "task_count": len(rows),
        "relative_error_mean": float(errors.mean()) if len(errors) else float("inf"),
        "relative_error_median": float(errors.median()) if len(errors) else float("inf"),
        "fraction_better_than_zero_field": float((errors < 1.0).float().mean()) if len(errors) else 0.0,
        "analytic_relative_error_mean": float(analytic_errors.mean()) if len(analytic_errors) else float("inf"),
        "analytic_relative_error_median": float(analytic_errors.median()) if len(analytic_errors) else float("inf"),
        "analytic_fraction_better_than_zero_field": float(
            (analytic_errors < 1.0).float().mean()
        ) if len(analytic_errors) else 0.0,
        "semantic_target_norm_mean": float(targets.mean()) if len(targets) else 0.0,
        "tasks": rows,
        "gt_inference": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--projector", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=8)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
