#!/usr/bin/env python3
"""Compact paper figure for graph-simplex flow and semantic transport.

The default ``bridge`` mode visualizes an exact source-preserving Fisher bridge
to a train-only compiled expression family.  It is a mechanism/geometry
diagnostic, not a claim about a learned rollout.  ``reference`` mode instead
loads a checkpoint and visualizes its free ODE rollout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import (
    assign_family_to_sources,
    compile_bootstrap_candidate_family,
    endpoint_for_candidate,
    evaluate_candidate,
    sample_sources,
)
from semflow_sr.graph_flow.executor import (
    GraphState,
    decode_graph,
    execute_soft_graph,
    soft_reachability,
)
from semflow_sr.graph_flow.geometry import (
    probability_to_sphere,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.runner import _ensure_dataset, _load_or_build_caches, _resolve_device
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs
from semflow_sr.sr.ops import get_op
from semflow_sr.sr.parser import parse_formula


BLUE = "#4C78A8"
TARGET = "#9A6A44"
PATH_GREY = "#9B9B9B"
LIGHT_GREY = "#D6D6D6"


def _pca_fit_transform(values: torch.Tensor) -> torch.Tensor:
    values = torch.nan_to_num(values.float())
    centered = values - values.mean(dim=0, keepdim=True)
    if centered.shape[0] < 2 or float(centered.square().sum()) == 0.0:
        return torch.zeros((centered.shape[0], 2))
    _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
    basis = vh[: min(2, vh.shape[0])].T
    result = centered @ basis
    if result.shape[1] == 1:
        result = torch.cat((result, torch.zeros_like(result)), dim=1)
    return result[:, :2]


def _normalise_curves(values: torch.Tensor) -> torch.Tensor:
    values = torch.nan_to_num(values.float(), nan=0.0, posinf=1.0e6, neginf=-1.0e6)
    values = values.clamp(-1.0e6, 1.0e6)
    values = values - values.mean(dim=1, keepdim=True)
    # Protected nonlinear operators can create a few very large values even
    # when a low-temperature graph is nearly discrete.  A robust saturation
    # prevents those isolated probes from determining the whole 2-D layout;
    # this transform is only for visualization, never for reward evaluation.
    scale = torch.quantile(values.abs(), 0.90, dim=1, keepdim=True).clamp_min(1.0e-6)
    values = torch.tanh(values / (2.0 * scale))
    return values / values.std(dim=1, keepdim=True, unbiased=False).clamp_min(1.0e-6)


def _limits(values: torch.Tensor, padding: float = 0.10):
    low, high = values.min(dim=0).values, values.max(dim=0).values
    span = (high - low).clamp_min(0.1)
    pad = padding * span
    return (float(low[0] - pad[0]), float(high[0] + pad[0])), (
        float(low[1] - pad[1]), float(high[1] + pad[1])
    )


@torch.no_grad()
def _reference_rollout(model, cache, spec, sources, device, steps, snapshot_steps):
    count = int(sources.shape[0])
    batch = pack_graphs([spec] * count, device=device)
    sphere = probability_to_sphere(batch, sources.flatten().to(device))
    base = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=model.cfg.probe_count,
    ).to(device)
    base = model.encode_task_context(base)
    context = base.index_select(torch.zeros(count, dtype=torch.long, device=device))
    states = {0: sources.cpu()}
    for step in range(steps):
        sphere = sphere_rk2_step(
            batch,
            sphere,
            lambda state, time: model.forward_sphere(batch, state, context, time),
            step / steps,
            1.0 / steps,
        )
        if step + 1 in snapshot_steps:
            states[step + 1] = sphere_to_probability(batch, sphere).reshape(count, -1).cpu()
    return states


@torch.no_grad()
def _bridge_rollout(spec, sources, family, epsilon, snapshot_steps, steps):
    assignments = assign_family_to_sources(sources, len(family), spec.row_ptr)
    endpoints = []
    selected = []
    for source, family_index in zip(sources, assignments.tolist()):
        candidate = family[int(family_index)]
        endpoint, _active = endpoint_for_candidate(spec, source, candidate, epsilon=epsilon)
        endpoints.append(endpoint)
        selected.append(candidate)
    endpoints = torch.stack(endpoints)
    batch = pack_graphs([spec] * len(sources))
    states = {}
    for step in snapshot_steps:
        sphere, _velocity = sphere_bridge(batch, sources.flatten(), endpoints.flatten(), step / steps)
        states[step] = sphere_to_probability(batch, sphere).reshape(len(sources), -1).cpu()
    return states, selected


@torch.no_grad()
def _soft_semantics(spec, probabilities, context):
    count = int(probabilities.shape[0])
    batch = pack_graphs([spec] * count)
    output = execute_soft_graph(
        batch, probabilities.flatten(), context.probe_x, context.variable_mask,
    ).root_values.T
    return _normalise_curves(output)


def _node_label(spec, node: int) -> str:
    if node < spec.num_vars:
        return f"x{node}"
    if node == spec.num_vars:
        return "+1"
    if node == spec.num_vars + 1:
        return "−1"
    if node < spec.base_count:
        return f"c{node - spec.coefficient_start + 1}"
    primitive = int(spec.node_primitive[node])
    return "id" if primitive == -2 else get_op(primitive).name.replace("protected_", "")


def _route_nodes(spec, candidate) -> set[int]:
    root_begin = int(spec.row_ptr[spec.root_row])
    root_node = int(spec.edge_src[root_begin + int(candidate.choices[spec.root_row])])
    nodes = {root_node}
    for row in candidate.active_rows:
        if int(row) == spec.root_row:
            continue
        nodes.add(int(spec.row_target[int(row)]))
        begin = int(spec.row_ptr[int(row)])
        nodes.add(int(spec.edge_src[begin + int(candidate.choices[int(row)])]))
    return nodes


def _graph_positions(spec, nodes: set[int]):
    by_layer: dict[int, list[int]] = {}
    for node in nodes:
        layer = int(spec.node_layer[node])
        by_layer.setdefault(layer, []).append(node)
    positions = {}
    for layer, group in by_layer.items():
        group = sorted(group)
        center = (len(group) - 1) / 2
        x = 0.0 if layer < 0 else float(layer + 1)
        for index, node in enumerate(group):
            positions[node] = (x, center - index)
    positions[-1] = (float(spec.num_layers + 1), 0.0)
    return positions


def _draw_probability_graph(axis, spec, probability, candidate):
    batch = pack_graphs([spec])
    _node_reach, row_reach = soft_reachability(batch, probability)
    active_rows = tuple(int(row) for row in candidate.active_rows)
    nodes = _route_nodes(spec, candidate)
    shown_edges = []
    for row in active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        values = probability[begin:end]
        target_local = int(candidate.choices[row])
        selected = {target_local}
        selected.update(torch.topk(values, min(2, values.numel())).indices.tolist())
        for local in sorted(selected):
            source = int(spec.edge_src[begin + local])
            target = -1 if row == spec.root_row else int(spec.row_target[row])
            nodes.add(source)
            if target >= 0:
                nodes.add(target)
            shown_edges.append((row, local, source, target, float(values[local])))
    positions = _graph_positions(spec, nodes)

    for row, local, source, target, value in shown_edges:
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        darkness = 0.88 - 0.80 * value
        colour = str(max(0.05, min(0.92, darkness)))
        axis.plot(
            (x0 + 0.09, x1 - 0.09), (y0, y1), color=colour,
            linewidth=0.25 + 1.15 * value, alpha=0.35 + 0.65 * value,
            zorder=1, solid_capstyle="round",
        )

    target_nodes = _route_nodes(spec, candidate)
    for node, (x, y) in positions.items():
        if node == -1:
            label, radius, fill = "out", 0.13, "white"
        else:
            label = _node_label(spec, node)
            radius = 0.12 if int(spec.node_layer[node]) >= 0 else 0.105
            fill = "#F2F2F2" if node in target_nodes else "white"
        axis.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor="#333333", linewidth=0.45, zorder=3))
        axis.text(x, y, label, ha="center", va="center", fontsize=5.2, zorder=4)

    x_values = [value[0] for value in positions.values()]
    y_values = [value[1] for value in positions.values()]
    axis.set_xlim(min(x_values) - 0.35, max(x_values) + 0.35)
    axis.set_ylim(min(y_values) - 0.45, max(y_values) + 0.45)
    axis.set_aspect("auto")
    axis.set_xticks([]); axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _choose_task(tasks, graph, requested, max_scan=64):
    indices = [requested] if requested >= 0 else list(range(min(max_scan, len(tasks))))
    fallback = None
    for index in indices:
        task = tasks[index]
        if not task.expression:
            continue
        spec = build_graph_spec(task.X_train.shape[1], **graph)
        try:
            expression = parse_formula(task.expression, [f"x{i}" for i in range(task.X_train.shape[1])])
        except Exception:
            continue
        cache_x = torch.tensor(task.X_train, dtype=torch.float32)
        cache_y = torch.tensor(task.y_train, dtype=torch.float32)
        family = compile_bootstrap_candidate_family(
            spec, expression, cache_x, cache_y, max_variants=4, minimum_fitted_r2=0.95,
        )
        if not family:
            continue
        score = max(len(candidate.active_rows) for candidate in family)
        fallback = (index, spec, family)
        if requested >= 0 or score >= 6:
            return index, spec, family
    if fallback is None:
        raise RuntimeError("no compilable nontrivial task found for the requested graph")
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_solver_reaction.yaml")
    parser.add_argument("--mode", choices=("bridge", "reference"), default="bridge")
    parser.add_argument("--checkpoint", help="required only for reference mode")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--task-index", type=int, default=-1, help="-1 selects a nontrivial compilable task")
    parser.add_argument("--particles", type=int, default=12)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--particle", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    graph = dict(cfg["graph"])
    seed = int(cfg.get("seed", 20260718))
    data_root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        data_root, splits=(args.split,), rng=random.Random(seed + 10000),
    )
    task_index, spec, family = _choose_task(tasks, graph, args.task_index)
    task = tasks[task_index]
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(cfg.get("cache_tag"))
    cache = _load_or_build_caches(
        [task], args.split, cache_root, cfg.get("reference", {}), graph,
        seed + 10000 + task_index, limit=1, allow_gt_bootstrap=False,
    )[0]
    sources = sample_sources(
        spec, args.particles, torch.Generator().manual_seed(seed + 20000 + task_index),
    )
    snapshot_steps = tuple(sorted({0, round(args.steps * .25), round(args.steps * .5), round(args.steps * .75), args.steps}))
    times = [step / args.steps for step in snapshot_steps]

    if args.mode == "bridge":
        states, selected = _bridge_rollout(spec, sources, family, args.epsilon, snapshot_steps, args.steps)
        figure_kind = "source-preserving Fisher bridge (mechanism diagnostic)"
    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required in reference mode")
        device = _resolve_device(args.device)
        model = load_reference_checkpoint(Path(args.checkpoint), device)
        states = _reference_rollout(model, cache, spec, sources, device, args.steps, snapshot_steps)
        assignments = assign_family_to_sources(sources, len(family), spec.row_ptr)
        selected = [family[int(index)] for index in assignments.tolist()]
        figure_kind = "learned reference ODE rollout"

    particle = max(0, min(int(args.particle), args.particles - 1))
    base_semantic_context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=64,
    )
    semantic_context = base_semantic_context.index_select(torch.zeros(args.particles, dtype=torch.long))
    semantic_blocks = [_soft_semantics(spec, states[step], semantic_context) for step in snapshot_steps]
    target_probs = torch.stack([
        endpoint_for_candidate(spec, sources[index], selected[index], epsilon=args.epsilon)[0]
        for index in range(args.particles)
    ])
    target_semantics = _soft_semantics(spec, target_probs, semantic_context)
    all_semantics = torch.cat((*semantic_blocks, target_semantics), dim=0)
    semantic_xy = _pca_fit_transform(all_semantics)
    block_size = args.particles
    target_xy = semantic_xy[len(snapshot_steps) * block_size:]
    semantic_limits = _limits(semantic_xy)

    figure, axes = plt.subplots(
        2, len(times), figsize=(2.15 * len(times), 3.75),
        gridspec_kw={"height_ratios": (0.90, 1.0), "hspace": 0.12, "wspace": 0.12},
        squeeze=False,
    )
    for time_index, (step, time) in enumerate(zip(snapshot_steps, times)):
        probability = states[step][particle]
        decoded = decode_graph(GraphState(spec, probability))
        decoded_candidate = evaluate_candidate(decoded, spec, cache.x, cache.y)
        _draw_probability_graph(axes[0, time_index], spec, probability, selected[particle])
        axes[0, time_index].set_title(f"$t={time:.2f}$", fontsize=8.5, pad=2)

        axis = axes[1, time_index]
        for source_index in range(args.particles):
            history = [past * block_size + source_index for past in range(time_index + 1)]
            axis.plot(
                semantic_xy[history, 0], semantic_xy[history, 1],
                color=PATH_GREY, linewidth=0.55, alpha=0.62, zorder=1,
            )
        current = semantic_xy[time_index * block_size:(time_index + 1) * block_size]
        axis.scatter(
            semantic_xy[:block_size, 0], semantic_xy[:block_size, 1],
            s=8, color=LIGHT_GREY, linewidths=0, alpha=0.75, zorder=1,
        )
        axis.scatter(current[:, 0], current[:, 1], s=12, color=BLUE, linewidths=0, zorder=3)
        axis.scatter(
            target_xy[:, 0], target_xy[:, 1], s=22, marker="x", color=TARGET,
            linewidths=0.8, zorder=4,
        )
        axis.scatter(
            current[particle, 0], current[particle, 1], s=27, facecolor="white",
            edgecolor="#222222", linewidth=0.65, zorder=5,
        )
        axis.set_xlim(*semantic_limits[0]); axis.set_ylim(*semantic_limits[1])
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#B8B8B8"); spine.set_linewidth(0.45)
        axis.text(
            0.03, 0.04, f"decoded $R^2={decoded_candidate.fitted_r2:.2f}$",
            transform=axis.transAxes, fontsize=6.5, color="#444444",
        )

    axes[0, 0].set_ylabel("graph simplex", fontsize=8, labelpad=5)
    axes[1, 0].set_ylabel("semantic PCA", fontsize=8, labelpad=5)
    legend = [
        Line2D([0], [0], marker="o", linestyle="", color=BLUE, markersize=4, label="current particles"),
        Line2D([0], [0], marker="x", linestyle="", color=TARGET, markersize=5, label="target modes"),
        Line2D([0], [0], color=PATH_GREY, linewidth=.7, label="particle paths"),
    ]
    figure.legend(
        handles=legend, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.57, -0.01), fontsize=7, handletextpad=.4, columnspacing=1.2,
    )
    figure.suptitle(
        f"{task.expression}  ·  {figure_kind}", fontsize=9.3, y=0.995,
    )
    figure.text(0.015, 0.755, "edge darkness = probability", rotation=90, fontsize=6.5, color="#555555")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    png = output / "graph_simplex_semantic_flow.png"
    pdf = output / "graph_simplex_semantic_flow.pdf"
    figure.savefig(png, dpi=240, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    records = []
    for time_index, (step, time) in enumerate(zip(snapshot_steps, times)):
        for source_index in range(args.particles):
            probability = states[step][source_index]
            decoded = decode_graph(GraphState(spec, probability))
            candidate = evaluate_candidate(decoded, spec, cache.x, cache.y)
            row_probabilities = []
            for row in selected[source_index].active_rows:
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                values = probability[begin:end]
                target_action = int(selected[source_index].choices[row])
                rank = int((values > values[target_action]).sum()) + 1
                row_probabilities.append({
                    "row": int(row), "target_action": target_action,
                    "probability": float(values[target_action]), "rank": rank,
                    "entropy": float(-(values * values.clamp_min(1e-12).log()).sum()),
                })
            records.append({
                "time": time, "particle": source_index,
                "expression": candidate.expression, "fitted_r2": candidate.fitted_r2,
                "semantic_pca": semantic_xy[time_index * block_size + source_index].tolist(),
                "active_edges": row_probabilities,
            })
    metadata = {
        "task_id": task.name,
        "task_index": task_index,
        "ground_truth": task.expression,
        "gt_role": "target diagnostic only; not an inference input",
        "mode": args.mode,
        "figure_kind": figure_kind,
        "times": times,
        "particles": args.particles,
        "target_family_size": len(family),
        "graph_spec": {
            "num_vars": spec.num_vars,
            "num_layers": spec.num_layers,
            "row_ptr": spec.row_ptr.tolist(),
            "edge_src": spec.edge_src.tolist(),
            "row_target": spec.row_target.tolist(),
            "row_layer": spec.row_layer.tolist(),
            "row_is_root": spec.row_is_root.tolist(),
        },
        "simplex_states": {
            f"{step / args.steps:.6f}": states[step].tolist()
            for step in snapshot_steps
        },
        "records": records,
    }
    (output / "trajectory.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({
        "output": str(output), "task_id": task.name, "task_index": task_index,
        "figure": str(png), "target_family_size": len(family),
    }, indent=2))


if __name__ == "__main__":
    main()
