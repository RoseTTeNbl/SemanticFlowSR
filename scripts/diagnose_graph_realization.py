#!/usr/bin/env python3
"""Oracle-only test of whether one deterministic full graph can be realized."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow import (
    GraphState,
    GraphTaskContext,
    GraphVelocity,
    GraphVelocityConfig,
    build_graph_spec,
    decode_graph,
    pack_graphs,
    probability_to_sphere,
    reward_weighted_sphere_flow_loss,
    layer_balanced_sphere_flow_loss,
    trace_coherent_sphere_flow_loss,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.data import endpoint_for_candidate, evaluate_candidate, GraphCandidate, sample_sources
from semflow_sr.graph_flow.executor import state_from_choices
from semflow_sr.sr.parser import parse_formula


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--sources", type=int, default=8)
    parser.add_argument("--num-vars", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--out", default="results/graph_flow/diagnostics/deterministic_target_realization")
    parser.add_argument("--loss", choices=("row", "layer", "trace"), default="layer")
    parser.add_argument("--field", choices=("direct", "correction"), default="direct")
    parser.add_argument("--reference-checkpoint", default="results/graph_flow/diagnostics/deterministic_target_shared_source/model.pt")
    parser.add_argument("--message-layers", type=int, default=2)
    parser.add_argument("--min-effective-ops", type=int, default=0)
    parser.add_argument("--min-expression-depth", type=int, default=0)
    parser.add_argument("--task-id", default="")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    graph_cfg = {"num_layers": 5}
    tasks = load_symbolicgpt_subset_tasks(
        Path("data/generated/symbolicgpt_mixedvars_2000_200_200"),
        splits=("train",),
        rng=random.Random(args.seed),
    )
    records = []
    for task in tasks:
        if args.task_id and not task.name.endswith(args.task_id):
            continue
        if not task.expression:
            continue
        x = torch.tensor(task.X_train, dtype=torch.float32)
        y = torch.tensor(task.y_train, dtype=torch.float32)
        if int(x.shape[1]) != args.num_vars:
            continue
        spec = build_graph_spec(int(x.shape[1]), **graph_cfg)
        try:
            expression = parse_formula(task.expression, [f"x{i}" for i in range(spec.num_vars)])
            compiled = compile_expression(spec, expression)
        except Exception:
            compiled = None
        if compiled is None:
            continue
        decoded = decode_graph(state_from_choices(spec, compiled.choices))
        candidate = evaluate_candidate(decoded, spec, x, y)
        effective_ops, expression_depth = _expression_stats(decoded.expression)
        active_layers = {int(spec.row_layer[row]) for row in decoded.active_rows if row != spec.root_row}
        if (
            candidate.fitted_r2 < 0.999
            or len(decoded.active_nodes) < 4
            or len(active_layers) < 3
            or effective_ops < args.min_effective_ops
            or expression_depth < args.min_expression_depth
        ):
            continue
        records.append((task, spec, x, y, candidate, decoded))
        if len(records) >= args.tasks:
            break
    if len(records) < args.tasks:
        raise RuntimeError(f"only found {len(records)} suitable deterministic targets")

    cfg = GraphVelocityConfig(
        hidden=64,
        probe_count=8,
        message_layers=args.message_layers,
        max_layers=8,
    )
    reference = None
    if args.field == "correction":
        reference = GraphVelocity(cfg).to(device)
        checkpoint = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=False)
        reference.load_state_dict(checkpoint["model"])
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        model = GraphVelocity(cfg).to(device)
    else:
        model = GraphVelocity(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed + 1)
    curve = []
    for step in range(args.steps):
        selected = records
        packed = []
        groups = []
        shared_generator = torch.Generator().manual_seed(rng.randrange(2**31 - 1))
        shared_sources = sample_sources(records[0][1], args.sources, shared_generator)
        for group, (_task, spec, x, y, candidate, _decoded) in enumerate(selected):
            for source in shared_sources:
                target, active = endpoint_for_candidate(spec, source, candidate, epsilon=0.1)
                packed.append((spec, x, y, source, target, active))
                groups.append(group)
        batch = pack_graphs([row[0] for row in packed], device=device)
        p0 = torch.cat([row[3] for row in packed]).to(device)
        p1 = torch.cat([row[4] for row in packed]).to(device)
        active = torch.cat([row[5] for row in packed]).to(device)
        context = GraphTaskContext.from_tasks(
            [row[1] for row in packed], [row[2] for row in packed], probe_count=cfg.probe_count,
        ).to(device)
        t = ((step % 16) + 0.5) / 16.0
        state, target_velocity = sphere_bridge(batch, p0, p1, t)
        prediction = model.forward_sphere(batch, state, context, t)
        if reference is not None:
            with torch.no_grad():
                base_prediction = reference.forward_sphere(batch, state, context, t)
            prediction = prediction + base_prediction
        if args.loss == "trace":
            loss, metrics = trace_coherent_sphere_flow_loss(
                batch, prediction, target_velocity, active,
                inactive_weight=1.0,
            )
        elif args.loss == "layer":
            loss, metrics = layer_balanced_sphere_flow_loss(
                batch, prediction, target_velocity, active, inactive_weight=1.0,
            )
        else:
            loss, metrics = reward_weighted_sphere_flow_loss(
                batch, prediction, target_velocity, active,
                torch.ones(batch.num_graphs, device=device), inactive_weight=1.0,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 20 == 0 or step + 1 == args.steps:
            curve.append({"step": step + 1, "loss": float(loss.detach()), **metrics})
            print(json.dumps(curve[-1]), flush=True)

    evaluation_model = CombinedField(reference, model) if reference is not None else model
    evaluation = _evaluate(evaluation_model, records, cfg, device, args.sources, args.seed + 99)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": cfg.__dict__}, out / "model.pt")
    (out / "summary.json").write_text(json.dumps(evaluation["summary"], indent=2))
    (out / "train_curve.json").write_text(json.dumps(curve, indent=2))
    with (out / "samples.jsonl").open("w") as handle:
        for row in evaluation["samples"]:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(evaluation["summary"], indent=2))


@torch.no_grad()
def _evaluate(model, records, cfg, device, sources_per_task, seed):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    samples = []
    hits = shuffled_hits = 0
    layer_probabilities: dict[str, list[float]] = {}
    root_probabilities = []
    for record_idx, (task, spec, x, y, candidate, target_decoded) in enumerate(records):
        sources = list(sample_sources(spec, sources_per_task, generator))
        batch = pack_graphs([spec] * sources_per_task, device=device)
        sphere = probability_to_sphere(batch, torch.cat(sources).to(device))
        context = GraphTaskContext.from_tasks([x] * sources_per_task, [y] * sources_per_task, probe_count=cfg.probe_count).to(device)
        context = model.encode_task_context(context)
        shuffled_record = records[(record_idx + 1) % len(records)]
        shuffled_context = GraphTaskContext.from_tasks(
            [shuffled_record[2]] * sources_per_task,
            [shuffled_record[3]] * sources_per_task,
            probe_count=cfg.probe_count,
        ).to(device)
        shuffled_context = model.encode_task_context(shuffled_context)
        shuffled_sphere = sphere.clone()
        time_rows = []
        for ode_step in range(8):
            sphere = sphere_rk2_step(
                batch, sphere,
                lambda state, time: model.forward_sphere(batch, state, context, time),
                ode_step / 8, 1.0 / 8,
            )
            shuffled_sphere = sphere_rk2_step(
                batch, shuffled_sphere,
                lambda state, time: model.forward_sphere(batch, state, shuffled_context, time),
                ode_step / 8, 1.0 / 8,
            )
            time_rows.append(_target_probabilities(batch, sphere_to_probability(batch, sphere), target_decoded))
        probability = sphere_to_probability(batch, sphere)
        shuffled_probability = sphere_to_probability(batch, shuffled_sphere)
        for particle in range(sources_per_task):
            begin, end = int(batch.graph_edge_ptr[particle]), int(batch.graph_edge_ptr[particle + 1])
            decoded = decode_graph(GraphState(spec, probability[begin:end].cpu()))
            result = evaluate_candidate(decoded, spec, x, y)
            hit = decoded.expression == target_decoded.expression
            hits += int(hit)
            shuffled_decoded = decode_graph(GraphState(spec, shuffled_probability[begin:end].cpu()))
            shuffled_hits += int(shuffled_decoded.expression == target_decoded.expression)
            samples.append({
                "task_id": task.name,
                "ground_truth": task.expression,
                "particle": particle,
                "expression": result.expression,
                "fitted_r2": result.fitted_r2,
                "target_expression": candidate.expression,
                "exact_target_hit": hit,
                "target_edge_flow": [row[particle] for row in time_rows],
                "first_wrong_active_edge": time_rows[-1][particle]["first_wrong_active_edge"],
            })
            final = time_rows[-1][particle]
            root_probabilities.append(final["root_probability"])
            for layer, value in final["layer_probability"].items():
                layer_probabilities.setdefault(layer, []).append(value)
    total = len(samples)
    return {"samples": samples, "summary": {
        "task_count": len(records),
        "sample_count": total,
        "exact_target_hit_rate": hits / max(total, 1),
        "shuffled_condition_target_hit_rate": shuffled_hits / max(total, 1),
        "root_target_probability_mean": sum(root_probabilities) / max(len(root_probabilities), 1),
        "layer_target_probability_mean": {
            layer: sum(values) / len(values) for layer, values in sorted(layer_probabilities.items())
        },
    }}


def _target_probabilities(batch, probability, decoded):
    rows = []
    for graph_id, spec in enumerate(batch.specs):
        edge_offset = int(batch.graph_edge_ptr[graph_id])
        layer_values: dict[str, list[float]] = {}
        root_probability = 0.0
        active_edges = []
        first_wrong = None
        for row in decoded.active_rows:
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            local = probability[edge_offset + begin:edge_offset + end]
            choice = int(decoded.choices[row])
            value = float(local[choice].cpu())
            rank = int((local > local[choice]).sum().item()) + 1
            if int(local.numel()) > 1:
                other = torch.cat([local[:choice], local[choice + 1:]])
                margin = value - float(other.max().cpu())
            else:
                margin = value
            predicted = int(local.argmax().item())
            edge_record = {
                "row": int(row),
                "layer": int(spec.row_layer[row]),
                "slot": int(spec.row_slot[row]),
                "root": bool(row == spec.root_row),
                "target_choice": choice,
                "predicted_choice": predicted,
                "probability": value,
                "rank": rank,
                "margin": margin,
            }
            active_edges.append(edge_record)
            if first_wrong is None and predicted != choice:
                first_wrong = edge_record
            if row == spec.root_row:
                root_probability = value
            else:
                layer_values.setdefault(str(int(spec.row_layer[row])), []).append(value)
        rows.append({
            "root_probability": root_probability,
            "layer_probability": {key: sum(values) / len(values) for key, values in layer_values.items()},
            "active_edges": active_edges,
            "first_wrong_active_edge": first_wrong,
        })
    return rows


class CombinedField(nn.Module):
    def __init__(self, reference, correction):
        super().__init__()
        self.reference = reference
        self.correction = correction

    def encode_task_context(self, context):
        return self.correction.encode_task_context(context)

    def forward_sphere(self, batch, sphere, context, t):
        with torch.no_grad():
            base = self.reference.forward_sphere(batch, sphere, context, t)
        return base + self.correction.forward_sphere(batch, sphere, context, t)


def _expression_stats(expression) -> tuple[int, int]:
    if expression.kind != "op":
        return 0, 0
    child_stats = [_expression_stats(child) for child in expression.children]
    return 1 + sum(item[0] for item in child_stats), 1 + max((item[1] for item in child_stats), default=0)


if __name__ == "__main__":
    main()
