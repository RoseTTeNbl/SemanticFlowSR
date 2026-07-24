#!/usr/bin/env python3
"""Compare additive sphere and Fisher-replicator route realization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from semflow_sr.graph_flow.geometry import (
    probability_to_sphere,
    project_sphere_tangent,
    replicator_sphere_velocity,
    replicator_step,
)
from semflow_sr.graph_flow.data import sample_structured_candidate_choices
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, segment_sum


def _route_log_mass(spec, probability, route, active_rows):
    terms = []
    for row in active_rows:
        choice = route[row]
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        terms.append(probability[begin + int(choice)].clamp_min(1.0e-30).log())
    return torch.stack(terms).sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    spec = build_graph_spec(2, num_layers=3, primitives=(
        "identity", "add", "mul", "square", "sin", "exp",
    ))
    batch = pack_graphs([spec])
    generator = torch.Generator().manual_seed(int(args.seed))
    candidates = sample_structured_candidate_choices(spec, 64, generator)
    decoded = [decode_choices(spec, raw.tolist()) for raw in candidates]
    selected = max(range(len(decoded)), key=lambda index: len(decoded[index].active_rows))
    route = candidates[selected].tolist()
    active_rows = tuple(decoded[selected].active_rows)
    probability = torch.zeros(spec.num_edges)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        width = end - begin
        target = int(route[row])
        competitor = (target + 1) % width
        if width == 1:
            probability[begin] = 1.0
        elif width == 2:
            probability[begin + target] = 0.40
            probability[begin + competitor] = 0.60
        else:
            probability[begin:end] = 0.10 / (width - 2)
            probability[begin + target] = 0.35
            probability[begin + competitor] = 0.55
    sphere_add = probability_to_sphere(batch, probability)
    sphere_rep = sphere_add.clone()
    # A coherent target route receives the same positive score on every active
    # decision; all other choices are neutral.  This isolates route geometry.
    score = 0.20 * torch.randn(spec.num_edges, generator=generator)
    for row in active_rows:
        choice = route[row]
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        score[begin + int(choice)] += 1.0
    initial_low = (probability < 0.02) & torch.tensor([
        not any(
            row in active_rows and edge == int(spec.row_ptr[row]) + int(route[row])
            for row in range(spec.num_rows)
        )
        for edge in range(spec.num_edges)
    ])
    rows = []
    for step in range(args.steps + 1):
        p_add = sphere_add.square(); p_rep = sphere_rep.square()
        def minimum_margin(value):
            result = []
            for row in active_rows:
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                local = value[begin:end]
                target = int(route[row])
                alternative = torch.cat([local[:target], local[target + 1:]]).max()
                result.append(local[target] - alternative)
            return float(torch.stack(result).min())

        def complete_hit(value):
            return all(
                int(value[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].argmax())
                == int(route[row])
                for row in active_rows
            )

        rows.append({
            "step": step,
            "additive_route_log_mass": float(_route_log_mass(spec, p_add, route, active_rows)),
            "replicator_route_log_mass": float(_route_log_mass(spec, p_rep, route, active_rows)),
            "additive_min_target_margin": minimum_margin(p_add),
            "replicator_min_target_margin": minimum_margin(p_rep),
            "additive_complete_hit": complete_hit(p_add),
            "replicator_complete_hit": complete_hit(p_rep),
            "additive_low_edge_l1": float((p_add[initial_low] - probability[initial_low]).abs().sum()),
            "replicator_low_edge_l1": float((p_rep[initial_low] - probability[initial_low]).abs().sum()),
        })
        if step == args.steps:
            break
        ambient = project_sphere_tangent(batch, sphere_add, score)
        replicator = replicator_sphere_velocity(batch, sphere_rep, score)
        target_speed = 1.0
        ambient = ambient * (target_speed / ambient.norm().clamp_min(1.0e-12))
        replicator = replicator * (target_speed / replicator.norm().clamp_min(1.0e-12))
        positive = (sphere_add + float(args.dt) * ambient).clamp_min(1.0e-8)
        sphere_add = positive / segment_sum(
            positive.square(), batch.edge_row, batch.num_rows,
        ).sqrt()[batch.edge_row]
        positive_rep = (sphere_rep + float(args.dt) * replicator).clamp_min(1.0e-8)
        sphere_rep = positive_rep / segment_sum(
            positive_rep.square(), batch.edge_row, batch.num_rows,
        ).sqrt()[batch.edge_row]
    result = {
        "status": "complete",
        "spec_rows": spec.num_rows,
        "active_rows": len(active_rows),
        "steps": args.steps,
        "dt": args.dt,
        "rows": rows,
        "replicator_log_mass_gain": rows[-1]["replicator_route_log_mass"] - rows[0]["replicator_route_log_mass"],
        "additive_log_mass_gain": rows[-1]["additive_route_log_mass"] - rows[0]["additive_route_log_mass"],
        "simplex_valid": bool(torch.isfinite(sphere_rep).all()),
        "additive_final_complete_hit": rows[-1]["additive_complete_hit"],
        "replicator_final_complete_hit": rows[-1]["replicator_complete_hit"],
        "additive_low_edge_l1": rows[-1]["additive_low_edge_l1"],
        "replicator_low_edge_l1": rows[-1]["replicator_low_edge_l1"],
        "theory": "q_dot=q*(score-E_q score); d log(q_a/q_b)/dt=score_a-score_b",
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
