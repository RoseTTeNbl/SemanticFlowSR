#!/usr/bin/env python3
"""Visualize graph-flow edge density and decoded semantics over ODE time."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import GraphState, decode_graph
from semflow_sr.graph_flow.geometry import (
    probability_to_sphere,
    sphere_rk2_step,
    sphere_to_probability,
)
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.runner import _ensure_dataset, _load_or_build_caches, _resolve_device
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs
from semflow_sr.sr.ast import eval_expr


def _parse_checkpoint(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    target = Path(path if separator else label)
    return (label if separator else target.stem), target


def _pca(values: torch.Tensor) -> torch.Tensor:
    values = torch.nan_to_num(values.float())
    centered = values - values.mean(dim=0, keepdim=True)
    if int(centered.shape[0]) < 2 or float(centered.square().sum()) == 0.0:
        return torch.zeros((centered.shape[0], 2))
    _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
    basis = vh[: min(2, int(vh.shape[0]))].T
    projected = centered @ basis
    if int(projected.shape[1]) == 1:
        projected = torch.cat([projected, torch.zeros_like(projected)], dim=1)
    return projected[:, :2]


def _semantic_curve(expression, x: torch.Tensor, points: int = 64) -> torch.Tensor:
    values = torch.nan_to_num(
        eval_expr(expression, x).float().flatten(), nan=0.0, posinf=1.0e6, neginf=-1.0e6,
    ).clamp(-1.0e6, 1.0e6)
    pick = torch.linspace(0, max(int(values.numel()) - 1, 0), points).round().long()
    values = values[pick]
    centered = values - values.mean()
    return centered / centered.std(unbiased=False).clamp_min(1.0e-6)


@torch.no_grad()
def _rollout(model, cache, spec, sources, device, *, steps: int, snapshots: tuple[int, ...]):
    k = int(sources.shape[0])
    batch = pack_graphs([spec] * k, device=device)
    probability = sources.flatten().to(device)
    sphere = probability_to_sphere(batch, probability)
    base_context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=model.cfg.probe_count,
    ).to(device)
    base_context = model.encode_task_context(base_context)
    context = base_context.index_select(torch.zeros(k, dtype=torch.long, device=device))
    states = {0: probability.reshape(k, -1).cpu()}
    for step in range(steps):
        sphere = sphere_rk2_step(
            batch, sphere,
            lambda state, time: model.forward_sphere(batch, state, context, time),
            step / steps, 1.0 / steps,
        )
        if step + 1 in snapshots:
            states[step + 1] = sphere_to_probability(batch, sphere).reshape(k, -1).cpu()
    return states


def _edge_matrix(spec, probability: torch.Tensor) -> torch.Tensor:
    width = max(int(spec.row_ptr[row + 1] - spec.row_ptr[row]) for row in range(spec.num_rows))
    matrix = torch.full((spec.num_rows, width), float("nan"))
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        matrix[row, : end - begin] = probability[begin:end]
    return matrix


def _limits(coordinates: torch.Tensor) -> tuple[tuple[float, float], tuple[float, float]]:
    low = coordinates.min(dim=0).values
    high = coordinates.max(dim=0).values
    span = (high - low).clamp_min(1.0e-3)
    padding = 0.08 * span
    return (
        (float(low[0] - padding[0]), float(high[0] + padding[0])),
        (float(low[1] - padding[1]), float(high[1] + padding[1])),
    )


def _short_expression(value: str, width: int = 34) -> str:
    return value if len(value) <= width else value[: width - 3] + "..."


def _draw_layer_boundaries(axis, spec) -> None:
    for layer in range(spec.num_layers):
        rows = torch.nonzero(spec.row_layer == layer, as_tuple=False).flatten()
        if rows.numel():
            axis.axhline(float(rows.min()) - 0.5, color="white", linewidth=0.45, alpha=0.8)
    axis.axhline(float(spec.root_row) - 0.5, color="#ff4d4d", linewidth=1.0, alpha=0.9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_gt_reference.yaml")
    parser.add_argument("--checkpoint", action="append", required=True, help="LABEL=PATH; repeat for rows")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--particle", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = _resolve_device(args.device)
    checkpoints = [_parse_checkpoint(value) for value in args.checkpoint]
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for _, path in checkpoints]
    graph = payloads[0]["graph"]
    if any(payload["graph"] != graph for payload in payloads[1:]):
        raise ValueError("all checkpoints must use the same graph specification")

    seed = int(cfg.get("seed", 20260717))
    data_root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        data_root, splits=(args.split,), rng=random.Random(seed + 10000),
    )
    if not 0 <= args.task_index < len(tasks):
        raise IndexError("task index is outside the selected split")
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(cfg.get("cache_tag"))
    cache = _load_or_build_caches(
        [tasks[args.task_index]], args.split, cache_root,
        cfg.get("reference", {}), graph, seed + 10000 + args.task_index,
        limit=1, allow_gt_bootstrap=False,
    )[0]
    spec = build_graph_spec(cache.num_vars, **graph)
    sources = sample_sources(
        spec, args.particles, torch.Generator().manual_seed(seed + 20000 + args.task_index),
    )
    snapshot_steps = tuple(sorted({0, round(args.steps * 0.25), round(args.steps * 0.5), round(args.steps * 0.75), args.steps}))
    times = [step / args.steps for step in snapshot_steps]

    records = []
    parameter_vectors = []
    semantic_vectors = []
    lookup = {}
    for checkpoint_index, (label, path) in enumerate(checkpoints):
        model = load_reference_checkpoint(path, device)
        states = _rollout(
            model, cache, spec, sources, device,
            steps=args.steps, snapshots=snapshot_steps,
        )
        for time_index, step in enumerate(snapshot_steps):
            probability = states[step]
            for particle in range(args.particles):
                decoded = decode_graph(GraphState(spec, probability[particle]))
                candidate = evaluate_candidate(decoded, spec, cache.x, cache.y)
                key = (checkpoint_index, time_index, particle)
                lookup[key] = len(records)
                parameter_vectors.append(probability[particle].clamp_min(0.0).sqrt())
                semantic_vectors.append(_semantic_curve(decoded.expression, cache.x))
                row_metrics = []
                for row in range(spec.num_rows):
                    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                    values = probability[particle, begin:end]
                    top = torch.topk(values, min(3, int(values.numel())))
                    row_metrics.append({
                        "row": row,
                        "layer": int(spec.row_layer[row]),
                        "slot": int(spec.row_slot[row]),
                        "root": bool(spec.row_is_root[row]),
                        "entropy": float(-(values * values.clamp_min(1.0e-12).log()).sum()),
                        "top_actions": top.indices.tolist(),
                        "top_probabilities": top.values.tolist(),
                    })
                records.append({
                    "checkpoint": label,
                    "checkpoint_path": str(path),
                    "time": times[time_index],
                    "particle": particle,
                    "expression": candidate.expression,
                    "fitted_r2": candidate.fitted_r2,
                    "raw_r2": candidate.raw_r2,
                    "valid": candidate.valid,
                    "active_rows": list(candidate.active_rows),
                    "rows": row_metrics,
                })

    parameter_xy = _pca(torch.stack(parameter_vectors))
    semantic_xy = _pca(torch.stack(semantic_vectors))
    parameter_limits = _limits(parameter_xy)
    semantic_limits = _limits(semantic_xy)
    colors = plt.cm.tab20(torch.linspace(0, 1, args.particles).numpy())
    figure, axes = plt.subplots(
        len(checkpoints), 2 * len(times),
        figsize=(4.2 * len(times), 3.8 * len(checkpoints)), squeeze=False,
    )
    for checkpoint_index, (label, _path) in enumerate(checkpoints):
        for time_index, time in enumerate(times):
            for space_index, (coordinates, title, limits) in enumerate((
                (parameter_xy, "Fisher edge state", parameter_limits),
                (semantic_xy, "decoded semantics", semantic_limits),
            )):
                axis = axes[checkpoint_index, 2 * time_index + space_index]
                for particle in range(args.particles):
                    history = [lookup[(checkpoint_index, past, particle)] for past in range(time_index + 1)]
                    axis.plot(
                        coordinates[history, 0], coordinates[history, 1],
                        color=colors[particle], linewidth=1.0, alpha=0.55,
                    )
                    current = history[-1]
                    axis.scatter(
                        coordinates[current, 0], coordinates[current, 1],
                        color=colors[particle], s=24, edgecolor="black", linewidth=0.25,
                    )
                axis.set_title(f"{title}\nt={time:.2f}", fontsize=9)
                axis.set_xlim(*limits[0]); axis.set_ylim(*limits[1])
                axis.set_xticks([]); axis.set_yticks([])
                if time_index == 0 and space_index == 0:
                    axis.set_ylabel(label)
    figure.suptitle(
        f"{cache.task_id}: full edge-probability flow and decoded semantic flow",
        y=1.02,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "flow_embedding.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    heat, axes = plt.subplots(
        len(checkpoints), len(times),
        figsize=(3.4 * len(times), 3.8 * len(checkpoints)), squeeze=False,
    )
    for checkpoint_index, (label, _path) in enumerate(checkpoints):
        for time_index, time in enumerate(times):
            record_index = lookup[(checkpoint_index, time_index, args.particle)]
            probability = parameter_vectors[record_index].square()
            matrix = _edge_matrix(spec, probability)
            axis = axes[checkpoint_index, time_index]
            image = axis.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
            axis.set_title(
                f"t={time:.2f}, R2={records[record_index]['fitted_r2']:.3f}\n"
                f"{_short_expression(records[record_index]['expression'])}",
                fontsize=8,
            )
            _draw_layer_boundaries(axis, spec)
            axis.set_xlabel("local action")
            if time_index == 0:
                axis.set_ylabel(f"{label}\nsimplex row")
            else:
                axis.set_yticks([])
    heat.suptitle(
        f"Particle {args.particle}: row-by-action probability density", y=1.02,
    )
    heat.subplots_adjust(top=0.82, right=0.90, wspace=0.20)
    color_axis = heat.add_axes((0.92, 0.18, 0.012, 0.62))
    heat.colorbar(image, cax=color_axis, label="edge probability")
    heat.savefig(output / "edge_probability_density.png", dpi=180, bbox_inches="tight")
    plt.close(heat)

    change, axes = plt.subplots(
        len(checkpoints), len(times),
        figsize=(3.4 * len(times), 3.8 * len(checkpoints)), squeeze=False,
    )
    maximum_change = 0.0
    matrices = {}
    for checkpoint_index in range(len(checkpoints)):
        base_index = lookup[(checkpoint_index, 0, args.particle)]
        base = _edge_matrix(spec, parameter_vectors[base_index].square())
        for time_index in range(len(times)):
            record_index = lookup[(checkpoint_index, time_index, args.particle)]
            delta = _edge_matrix(spec, parameter_vectors[record_index].square()) - base
            matrices[(checkpoint_index, time_index)] = delta
            maximum_change = max(
                maximum_change,
                float(torch.nan_to_num(delta).abs().max()),
            )
    maximum_change = max(maximum_change, 1.0e-3)
    for checkpoint_index, (label, _path) in enumerate(checkpoints):
        for time_index, time in enumerate(times):
            record_index = lookup[(checkpoint_index, time_index, args.particle)]
            axis = axes[checkpoint_index, time_index]
            image = axis.imshow(
                matrices[(checkpoint_index, time_index)], aspect="auto",
                vmin=-maximum_change, vmax=maximum_change, cmap="coolwarm",
            )
            axis.set_title(
                f"t={time:.2f}, R2={records[record_index]['fitted_r2']:.3f}\n"
                f"{_short_expression(records[record_index]['expression'])}",
                fontsize=8,
            )
            _draw_layer_boundaries(axis, spec)
            axis.set_xlabel("local action")
            if time_index == 0:
                axis.set_ylabel(f"{label}\nsimplex row")
            else:
                axis.set_yticks([])
    change.suptitle(
        f"Particle {args.particle}: edge probability movement", y=1.02,
    )
    change.subplots_adjust(top=0.82, right=0.90, wspace=0.20)
    color_axis = change.add_axes((0.92, 0.18, 0.012, 0.62))
    change.colorbar(image, cax=color_axis, label="probability change from t=0")
    change.savefig(output / "edge_probability_change.png", dpi=180, bbox_inches="tight")
    plt.close(change)

    for index, record in enumerate(records):
        record["parameter_pca"] = parameter_xy[index].tolist()
        record["semantic_pca"] = semantic_xy[index].tolist()
    (output / "trajectory.json").write_text(json.dumps({
        "task_id": cache.task_id,
        "ground_truth": cache.diagnostics.get("ground_truth", ""),
        "gt_role": "oracle_diagnostic_only",
        "particles": args.particles,
        "times": times,
        "records": records,
    }, indent=2))
    print(json.dumps({
        "output": str(output), "task_id": cache.task_id,
        "figures": [
            "flow_embedding.png", "edge_probability_density.png",
            "edge_probability_change.png",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
