#!/usr/bin/env python3
"""Held-out agreement gate for the fixed importance-support semantic chart."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, sample_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.geometry import sphere_bridge
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.importance_semantic_support import (
    build_importance_semantic_support,
    importance_support_state,
)
from semflow_sr.graph_flow.mainline.semantic_coordinate import task_semantic_coordinate
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, uniform_edge_prob


def _sample_choices(spec, probability, count, generator):
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    value = probability.detach().cpu()
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            value[begin:end].expand(int(count), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return choices


@torch.no_grad()
def _direct_state(spec, probability, coordinate, count, generator, device):
    choices = _sample_choices(spec, probability, count, generator)
    curve = execute_hard_choice_batch(spec, choices.to(device), coordinate.x)
    embedding = coordinate.embed(curve)
    return embedding.mean(dim=0), embedding


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.task_limit, allow_gt_bootstrap=True,
    )
    metric, _ = load_semantic_metric(args.semantic_checkpoint, device)
    metric.eval().requires_grad_(False)
    graph_cfg = cfg.get("graph", {})
    records = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
        source = sample_sources(
            spec, 1, torch.Generator().manual_seed(seed + 1009 * task_index),
        )[0]
        family = [item for item in (
            list(cache.bootstrap_family or ())
            + ([] if cache.bootstrap_candidate is None else [cache.bootstrap_candidate])
        ) if item.valid]
        proposals = [source, uniform_edge_prob(spec)]
        if family:
            endpoint, _ = endpoint_for_candidate(spec, source, family[0], epsilon=0.20)
            batch = pack_graphs([spec])
            for t in (0.35, 0.70, 0.95):
                state, _ = sphere_bridge(batch, source, endpoint, t)
                proposals.append(state.square())
        proposal = torch.stack(proposals)
        support_pair = []
        for repeat in range(2):
            support_pair.append(build_importance_semantic_support(
                spec, proposal, coordinate,
                samples_per_proposal=args.samples_per_proposal,
                generator=torch.Generator().manual_seed(
                    seed + 100_003 * task_index + 7919 * repeat,
                ),
                device=device,
            ))
        task_states = []
        for state_index, target_time in enumerate((0.10, 0.50, 0.85)):
            if family:
                target, _ = sphere_bridge(
                    pack_graphs([spec]), source, endpoint, target_time,
                )
                probability = target.square()
            else:
                probability = source
            teacher, population = _direct_state(
                spec, probability, coordinate, args.teacher_samples,
                torch.Generator().manual_seed(
                    seed + 1_000_003 * task_index + 1543 * state_index,
                ), device,
            )
            estimates, ess = [], []
            for support in support_pair:
                value, _weight, ratio = importance_support_state(
                    spec, probability.to(device), support,
                )
                estimates.append(value); ess.append(ratio)
            estimate = 0.5 * (estimates[0] + estimates[1])
            scale = population.std(dim=0).norm().clamp_min(1.0e-6)
            row = {
                "task_id": cache.task_id,
                "t": target_time,
                "relative_error": float(
                    (estimate - teacher).norm() / teacher.norm().clamp_min(1.0e-6)
                ),
                "cosine": float(torch.nn.functional.cosine_similarity(
                    estimate, teacher, dim=0,
                )),
                "support_discrepancy": float(
                    (estimates[0] - estimates[1]).norm() / scale
                ),
                "teacher_half_discrepancy": float(
                    (population[:len(population)//2].mean(0)
                     - population[len(population)//2:].mean(0)).norm() / scale
                ),
                "minimum_ess_ratio": float(torch.stack(ess).min()),
                "bank_size": len(support_pair[0].choices),
            }
            records.append(row)
            task_states.append((teacher, estimate, estimates, row))
        base_teacher, base_estimate, base_pair, _base_row = task_states[0]
        for teacher, estimate, estimates, row in task_states[1:]:
            teacher_delta = teacher - base_teacher
            estimate_delta = estimate - base_estimate
            pair_delta = [
                estimates[index] - base_pair[index] for index in range(2)
            ]
            row["delta_relative_error"] = float(
                (estimate_delta - teacher_delta).norm()
                / teacher_delta.norm().clamp_min(1.0e-6)
            )
            row["delta_cosine"] = float(torch.nn.functional.cosine_similarity(
                estimate_delta, teacher_delta, dim=0,
            ))
            row["delta_support_discrepancy"] = float(
                (pair_delta[0] - pair_delta[1]).norm()
                / teacher_delta.norm().clamp_min(1.0e-6)
            )
    def values(key):
        return torch.tensor([row[key] for row in records])
    summary = {
        "status": "complete",
        "task_count": len(caches),
        "state_count": len(records),
        "samples_per_proposal": int(args.samples_per_proposal),
        "teacher_samples": int(args.teacher_samples),
        "mean_relative_error": float(values("relative_error").mean()),
        "median_cosine": float(values("cosine").median()),
        "p10_cosine": float(values("cosine").quantile(0.1)),
        "median_support_discrepancy": float(values("support_discrepancy").median()),
        "median_teacher_half_discrepancy": float(values("teacher_half_discrepancy").median()),
        "p10_ess_ratio": float(values("minimum_ess_ratio").quantile(0.1)),
        "records": records,
    }
    delta_records = [row for row in records if "delta_cosine" in row]
    delta_cosine = torch.tensor([row["delta_cosine"] for row in delta_records])
    delta_error = torch.tensor([row["delta_relative_error"] for row in delta_records])
    delta_discrepancy = torch.tensor([
        row["delta_support_discrepancy"] for row in delta_records
    ])
    summary.update({
        "mean_delta_relative_error": float(delta_error.mean()),
        "median_delta_cosine": float(delta_cosine.median()),
        "p10_delta_cosine": float(delta_cosine.quantile(0.1)),
        "median_delta_support_discrepancy": float(delta_discrepancy.median()),
    })
    summary["gate_pass"] = (
        summary["mean_delta_relative_error"] < 0.50
        and summary["median_delta_cosine"] > 0.75
        and summary["p10_delta_cosine"] > 0.40
        and summary["median_delta_support_discrepancy"] < 0.50
        and summary["p10_ess_ratio"] > 0.02
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--semantic-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="val")
    parser.add_argument("--task-limit", type=int, default=8)
    parser.add_argument("--samples-per-proposal", type=int, default=32)
    parser.add_argument("--teacher-samples", type=int, default=256)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
