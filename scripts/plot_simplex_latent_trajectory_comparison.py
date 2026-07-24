#!/usr/bin/env python3
"""Compare recorded direct-Fisher and SLFM simplex/latent trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import compile_bootstrap_candidate_family
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs
from semflow_sr.graph_flow.executor import soft_reachability
from semflow_sr.sr.ops import get_op
from semflow_sr.sr.parser import parse_formula


matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


BLUE = "#456A8A"
RED = "#8F3F3F"
GREY = "#B8B8B8"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _node_label(spec, node: int) -> str:
    if node < spec.num_vars:
        return f"x{node}"
    if node == spec.num_vars:
        return "+1"
    if node == spec.num_vars + 1:
        return "-1"
    if node < spec.base_count:
        return f"c{node - spec.coefficient_start + 1}"
    primitive = int(spec.node_primitive[node])
    if primitive == -2:
        return "id"
    name = get_op(primitive).name.replace("protected_", "")
    return {
        "identity": "id", "add": "add", "sub": "sub", "mul": "mul",
        "div": "div", "sin": "sin", "cos": "cos", "square": "sq",
        "cube": "cu", "exp": "exp", "log": "log", "sqrt": "sqrt",
    }.get(name, name[:5])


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


def _positions(spec, nodes: set[int]):
    by_layer: dict[int, list[int]] = {}
    for node in nodes:
        by_layer.setdefault(int(spec.node_layer[node]), []).append(node)
    positions = {}
    for layer, group in by_layer.items():
        group = sorted(group)
        center = (len(group) - 1) / 2
        x = 0.0 if layer < 0 else float(layer + 1)
        for index, node in enumerate(group):
            positions[node] = (x, center - index)
    positions[-1] = (float(spec.num_layers + 1), 0.0)
    return positions


def _draw_graph(axis, spec, probability, candidate):
    probability = torch.as_tensor(probability).float()
    batch = pack_graphs([spec])
    _node_reach, row_reach = soft_reachability(batch, probability)
    nodes = _route_nodes(spec, candidate)
    edges = []
    for row in candidate.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end]
        actions = {int(candidate.choices[row])}
        actions.update(torch.topk(local, min(2, len(local))).indices.tolist())
        for action in sorted(actions):
            source = int(spec.edge_src[begin + action])
            target = -1 if int(row) == spec.root_row else int(spec.row_target[row])
            nodes.add(source)
            if target >= 0:
                nodes.add(target)
            edges.append((source, target, float(local[action]), float(row_reach[row])))
    positions = _positions(spec, nodes)
    for source, target, value, reach in edges:
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        shade = str(0.92 - 0.82 * value)
        axis.plot(
            (x0 + 0.08, x1 - 0.08), (y0, y1),
            color=shade, linewidth=0.25 + 1.25 * value,
            alpha=0.30 + 0.70 * max(value, reach), zorder=1,
        )
    route_nodes = _route_nodes(spec, candidate)
    for node, (x, y) in positions.items():
        label = "out" if node == -1 else _node_label(spec, node)
        fill = "#EEEEEE" if node in route_nodes else "white"
        axis.add_patch(Circle((x, y), 0.11, facecolor=fill, edgecolor="#333333", linewidth=0.45, zorder=3))
        axis.text(x, y, label, ha="center", va="center", fontsize=5.1, zorder=4)
    xs, ys = zip(*positions.values())
    axis.set_xlim(min(xs) - 0.3, max(xs) + 0.3)
    axis.set_ylim(min(ys) - 0.4, max(ys) + 0.4)
    axis.set_xticks([]); axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _pca(values: np.ndarray):
    centered = values - values.mean(axis=0, keepdims=True)
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[:2].T
    result = centered @ basis
    if result.shape[1] == 1:
        result = np.column_stack((result[:, 0], np.zeros(len(result))))
    return result[:, :2], basis, values.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--direct-trajectory", required=True)
    parser.add_argument("--mainline-summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    direct_path = Path(args.direct_trajectory)
    mainline_path = Path(args.mainline_summary)
    config = yaml.safe_load(config_path.read_text())
    direct = json.loads(direct_path.read_text())
    mainline = json.loads(mainline_path.read_text())
    records = mainline.get("records", ())
    record = next(row for row in records if row["task_id"] == direct["task_id"])

    tasks = load_symbolicgpt_subset_tasks(
        Path(config["data"]["root"]), splits=("test",),
    )
    task = next(task for task in tasks if task.name == direct["task_id"])
    spec = build_graph_spec(task.X_train.shape[1], **config["graph"])
    expression = parse_formula(task.expression, [f"x{i}" for i in range(task.X_train.shape[1])])
    family = compile_bootstrap_candidate_family(
        spec, expression,
        torch.tensor(task.X_train, dtype=torch.float32),
        torch.tensor(task.y_train, dtype=torch.float32),
        max_variants=4, minimum_fitted_r2=0.95,
    )
    if not family:
        raise RuntimeError("selected trajectory task has no compiled diagnostic route")
    direct_target = family[0]

    times = sorted(float(key) for key in direct["simplex_states"])
    terminal_rows = [
        row for row in direct["records"] if abs(float(row["time"]) - max(times)) < 1.0e-8
    ]
    particle = max(terminal_rows, key=lambda row: float(row["fitted_r2"]))["particle"]
    direct_states = [
        np.asarray(direct["simplex_states"][f"{time:.6f}"])[int(particle)]
        for time in times
    ]

    support_choices = np.asarray(record["support_choices"], dtype=int)
    final_weight = np.asarray(record["final_route_weights"], dtype=float)
    top_route = int(final_weight.argmax())
    mainline_target = decode_choices(spec, support_choices[top_route].tolist())
    edge_states = np.asarray(record["trajectory_edge_marginals"], dtype=float)
    edge_indices = np.linspace(0, len(edge_states) - 1, len(times)).round().astype(int)

    embeddings = np.asarray(record["support_embeddings"], dtype=float)
    embedding_xy, basis, center = _pca(embeddings)
    curve = record["curve"]
    weight_states = [np.asarray(item["route_weights"], dtype=float) for item in curve]
    weight_states.append(final_weight)
    weight_indices = np.linspace(0, len(weight_states) - 1, len(times)).round().astype(int)
    mean_states = np.asarray([weight @ embeddings for weight in weight_states])
    mean_xy = (mean_states - center) @ basis

    figure, axes = plt.subplots(
        3, len(times), figsize=(7.1, 4.25),
        gridspec_kw={"height_ratios": (0.82, 0.82, 1.0), "hspace": 0.12, "wspace": 0.10},
    )
    for column, time in enumerate(times):
        _draw_graph(axes[0, column], spec, direct_states[column], direct_target)
        axes[0, column].set_title(f"$t={time:.2f}$", fontsize=8, pad=2)
        _draw_graph(axes[1, column], spec, edge_states[edge_indices[column]], mainline_target)

        axis = axes[2, column]
        weights = weight_states[weight_indices[column]]
        axis.scatter(embedding_xy[:, 0], embedding_xy[:, 1], s=8 + 220 * weights, color=GREY, alpha=0.55, linewidths=0)
        axis.scatter(embedding_xy[top_route, 0], embedding_xy[top_route, 1], s=32, facecolor="white", edgecolor=RED, linewidth=0.8)
        upto = weight_indices[column] + 1
        axis.plot(mean_xy[:upto, 0], mean_xy[:upto, 1], color=BLUE, linewidth=0.8, alpha=0.8)
        axis.scatter(mean_xy[weight_indices[column], 0], mean_xy[weight_indices[column], 1], s=22, color=BLUE, edgecolor="white", linewidth=0.4)
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#BBBBBB"); spine.set_linewidth(0.45)

    axes[0, 0].set_ylabel("Direct Fisher FM\nsimplex", fontsize=8)
    axes[1, 0].set_ylabel("SLFM\nsimplex", fontsize=8)
    axes[2, 0].set_ylabel("SLFM semantic\nlatent", fontsize=8)
    figure.text(0.012, 0.71, "edge darkness = probability", rotation=90, fontsize=6.5, color="#555555")
    figure.suptitle(
        f"Recorded probability and semantic transport: {direct['task_id']}",
        fontsize=9.5, y=0.995,
    )
    figure.tight_layout(pad=0.8, rect=(0.03, 0.0, 1.0, 0.98))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    output.with_suffix(".sources.json").write_text(json.dumps({
        "figure": "simplex_latent_trajectory_comparison",
        "task_id": direct["task_id"],
        "selected_direct_particle": int(particle),
        "selected_mainline_route": top_route,
        "source_data": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in (config_path, direct_path, mainline_path)
        ],
        "projection": "PCA fit once to recorded SLFM support embeddings; all time points use the same basis.",
        "time_selection": "Evenly spaced recorded trajectory indices; no outcome-based time exclusion.",
    }, indent=2))


if __name__ == "__main__":
    main()
