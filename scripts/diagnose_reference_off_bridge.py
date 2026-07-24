#!/usr/bin/env python3
"""Locate the first free-rollout departure from a task's GT bridge family."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import endpoint_for_candidate, evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import GraphState, decode_graph
from semflow_sr.graph_flow.geometry import (
    fisher_distance_sq,
    probability_to_sphere,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.runner import _ensure_dataset, _load_or_build_caches, _resolve_device
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs


def _row_distances(spec, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    batch = pack_graphs([spec])
    return fisher_distance_sq(batch, left, right)


@torch.no_grad()
def diagnose_task(model, cache, spec, sources, *, device, steps: int, epsilon: float, threshold: float):
    count = int(sources.shape[0])
    family = tuple(cache.bootstrap_family)
    batch = pack_graphs([spec] * count, device=device)
    sphere = probability_to_sphere(batch, sources.flatten().to(device))
    task = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=model.cfg.probe_count,
    ).to(device)
    task = model.encode_task_context(task)
    context = task.index_select(torch.zeros(count, dtype=torch.long, device=device))
    endpoint_bank = []
    active_bank = []
    for candidate in family:
        endpoints = []
        for source in sources:
            endpoint, _active = endpoint_for_candidate(spec, source, candidate, epsilon=epsilon)
            endpoints.append(endpoint)
        endpoint_bank.append(torch.stack(endpoints))
        active_bank.append(tuple(int(row) for row in candidate.active_rows))

    records = []
    first_departure = [None] * count
    for step in range(steps + 1):
        t = step / steps
        probability = sphere_to_probability(batch, sphere).reshape(count, -1).cpu()
        for particle in range(count):
            mode_rows = []
            for mode, (candidate, endpoints, active_rows) in enumerate(
                zip(family, endpoint_bank, active_bank)
            ):
                local_batch = pack_graphs([spec])
                bridge_sphere, _ = sphere_bridge(
                    local_batch,
                    sources[particle],
                    endpoints[particle],
                    t,
                )
                bridge_probability = sphere_to_probability(local_batch, bridge_sphere).cpu()
                row_distance = _row_distances(spec, probability[particle], bridge_probability)
                active_index = torch.tensor(active_rows, dtype=torch.long)
                active_distance = float(row_distance.index_select(0, active_index).mean())
                mode_rows.append((active_distance, mode, row_distance, candidate, bridge_probability))
            distance, mode, row_distance, candidate, bridge_probability = min(
                mode_rows, key=lambda item: item[0]
            )
            active_rows = tuple(int(row) for row in candidate.active_rows)
            worst_row = max(active_rows, key=lambda row: float(row_distance[row]))
            begin, end = int(spec.row_ptr[worst_row]), int(spec.row_ptr[worst_row + 1])
            current_values = probability[particle, begin:end]
            bridge_values = bridge_probability[begin:end]
            target_action = int(candidate.choices[worst_row])
            decoded = decode_graph(GraphState(spec, probability[particle]))
            evaluated = evaluate_candidate(decoded, spec, cache.x, cache.y)
            departed = bool(step > 0 and distance > threshold)
            if departed and first_departure[particle] is None:
                first_departure[particle] = {
                    "time": t,
                    "nearest_mode": mode,
                    "distance": distance,
                    "first_row": int(worst_row),
                    "target_action": target_action,
                    "target_probability": float(current_values[target_action]),
                    "bridge_target_probability": float(bridge_values[target_action]),
                    "expression": evaluated.expression,
                    "fitted_r2": float(evaluated.fitted_r2),
                    "valid": bool(evaluated.valid),
                }
            records.append({
                "particle": particle,
                "time": t,
                "nearest_mode": mode,
                "active_mean_fr2": distance,
                "worst_row": int(worst_row),
                "target_probability": float(current_values[target_action]),
                "expression": evaluated.expression,
                "fitted_r2": float(evaluated.fitted_r2),
                "valid": bool(evaluated.valid),
            })
        if step < steps:
            sphere = sphere_rk2_step(
                batch,
                sphere,
                lambda state, time: model.forward_sphere(batch, state, context, time),
                t,
                1.0 / steps,
            )

    final = [row for row in records if row["time"] == 1.0]
    return {
        "task_id": cache.task_id,
        "gt_family_size": len(family),
        "departed_fraction": sum(item is not None for item in first_departure) / count,
        "first_departures": first_departure,
        "final_valid_rate": sum(row["valid"] for row in final) / max(len(final), 1),
        "final_mean_r2": sum(row["fitted_r2"] for row in final) / max(len(final), 1),
        "trajectory": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_depthbalanced_gt_reference.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = int(cfg.get("seed", 20260719))
    device = _resolve_device(args.device)
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(root, splits=(args.split,), rng=random.Random(seed + 73))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(cfg.get("cache_tag"))
    caches = _load_or_build_caches(
        tasks,
        args.split,
        cache_root,
        cfg.get("reference", {}),
        cfg.get("graph", {}),
        seed + 73,
        limit=max(args.tasks * 4, args.tasks),
        allow_gt_bootstrap=True,
    )
    caches = [cache for cache in caches if cache.bootstrap_family][: args.tasks]
    if not caches:
        raise RuntimeError("no compiled GT families available for diagnosis")
    model = load_reference_checkpoint(args.checkpoint, device)
    rows = []
    for index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        source = sample_sources(
            spec,
            args.particles,
            torch.Generator().manual_seed(seed + 1009 * (index + 1)),
        )
        rows.append(diagnose_task(
            model,
            cache,
            spec,
            source,
            device=device,
            steps=args.steps,
            epsilon=float(cfg.get("reference", {}).get("endpoint_epsilon", 0.20)),
            threshold=args.threshold,
        ))
    summary = {
        "checkpoint": args.checkpoint,
        "task_count": len(rows),
        "threshold_active_mean_fr2": args.threshold,
        "departed_fraction": sum(row["departed_fraction"] for row in rows) / len(rows),
        "final_valid_rate": sum(row["final_valid_rate"] for row in rows) / len(rows),
        "final_mean_r2": sum(row["final_mean_r2"] for row in rows) / len(rows),
        "tasks": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
