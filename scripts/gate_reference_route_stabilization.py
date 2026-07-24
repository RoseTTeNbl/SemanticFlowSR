#!/usr/bin/env python3
"""Evaluate coherent reward search and Fisher terminal commitment per sample."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import GraphState, decode_graph, decode_choices
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_population,
)
from semflow_sr.graph_flow.mainline.support_search import (
    commit_probability_to_choices,
    expression_structure_metrics,
    search_reference_support,
)
from semflow_sr.graph_flow.runner import (
    _ensure_dataset,
    _load_or_build_caches,
    _resolve_device,
)
from semflow_sr.graph_flow.spec import build_graph_spec


def _record(candidate, decoded) -> dict:
    return {
        "expression": candidate.expression,
        "fitted_expression": candidate.fitted_expression,
        "fitted_r2": float(candidate.fitted_r2),
        "raw_r2": float(candidate.raw_r2),
        "valid": bool(candidate.valid),
        "active_rows": len(decoded.active_rows),
        "structure": expression_structure_metrics(decoded.expression),
    }


def _summary(tasks: list[dict], key: str) -> dict:
    samples = [sample for task in tasks for sample in task[key]]
    task_best = [max(float(sample["fitted_r2"]) for sample in task[key]) for task in tasks]
    return {
        "task_count": len(tasks),
        "sample_count": len(samples),
        "task_success_rate": sum(value > 0.95 for value in task_best) / max(len(task_best), 1),
        "population_success_rate": sum(float(row["fitted_r2"]) > 0.95 for row in samples) / max(len(samples), 1),
        "best_r2_mean": sum(task_best) / max(len(task_best), 1),
        "mean_r2": sum(float(row["fitted_r2"]) for row in samples) / max(len(samples), 1),
        "valid_rate": sum(bool(row["valid"]) for row in samples) / max(len(samples), 1),
        "mean_active_rows": sum(int(row["active_rows"]) for row in samples) / max(len(samples), 1),
        "mean_weighted_complexity": sum(
            float(row["structure"]["weighted_complexity"]) for row in samples
        ) / max(len(samples), 1),
        "mean_protected_chain_count": sum(
            float(row["structure"]["protected_chain_count"]) for row in samples
        ) / max(len(samples), 1),
        "mean_cancellation_count": sum(
            float(row["structure"]["cancellation_count"]) for row in samples
        ) / max(len(samples), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_reference_route_stable.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task-limit", type=int, default=8)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=12)
    parser.add_argument("--search-rounds", type=int, default=3)
    parser.add_argument("--search-samples", type=int, default=64)
    parser.add_argument("--search-elites", type=int, default=8)
    parser.add_argument("--complexity-weight", type=float, default=0.002)
    parser.add_argument("--protected-chain-weight", type=float, default=0.02)
    parser.add_argument("--cancellation-weight", type=float, default=0.20)
    parser.add_argument("--commit-strength", type=float, default=1.0)
    parser.add_argument("--commit-epsilon", type=float, default=0.01)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = int(cfg.get("seed", 20260721))
    device = _resolve_device(args.device)
    model = load_reference_checkpoint(args.checkpoint, device)
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        root, splits=(args.split,), rng=random.Random(seed + 2),
    )
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "route_stable")
    )
    caches = _load_or_build_caches(
        tasks, args.split, cache_root, cfg.get("reference", {}),
        cfg.get("graph", {}), seed + 10_000,
        limit=int(args.task_limit), allow_gt_bootstrap=False,
    )
    generator = torch.Generator().manual_seed(seed + 30_000)
    rows = []
    started = time.perf_counter()
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        sources = sample_sources(spec, int(args.particles), generator)
        reference, endpoints = rollout_task_population(
            model, cache, spec, sources, device, steps=int(args.ode_steps),
        )
        bank = search_reference_support(
            spec, endpoints, cache.x, cache.y, device,
            seed=seed + 1009 * task_index,
            rounds=int(args.search_rounds), samples=int(args.search_samples),
            elites=int(args.search_elites), bank_size=max(int(args.particles), 16),
            complexity_weight=float(args.complexity_weight),
            protected_chain_weight=float(args.protected_chain_weight),
            cancellation_weight=float(args.cancellation_weight),
        )
        reference_samples = []
        committed_samples = []
        for particle, candidate in enumerate(reference):
            reference_decoded = decode_graph(GraphState(spec, endpoints[particle]))
            reference_samples.append(_record(candidate, reference_decoded))
            mode = particle % len(bank.choices)
            committed_probability = commit_probability_to_choices(
                spec, endpoints[particle], bank.choices[mode],
                strength=float(args.commit_strength), epsilon=float(args.commit_epsilon),
            )
            committed_decoded = decode_graph(GraphState(spec, committed_probability))
            committed = evaluate_candidate(
                committed_decoded, spec, cache.x, cache.y, coefficient_steps=48,
            )
            committed_samples.append(_record(committed, committed_decoded))
        rows.append({
            "task_id": str(cache.task_id),
            "reference": reference_samples,
            "committed": committed_samples,
            "support_best_r2": float(bank.rewards.max()),
            "support_size": int(len(bank.choices)),
            "evaluated_count": int(bank.evaluated_count),
        })
        print(json.dumps({
            "task": str(cache.task_id),
            "reference_best": max(item["fitted_r2"] for item in reference_samples),
            "support_best": float(bank.rewards.max()),
            "committed_best": max(item["fitted_r2"] for item in committed_samples),
        }), flush=True)

    result = {
        "status": "complete",
        "strict_success_threshold": 0.95,
        "checkpoint": str(args.checkpoint),
        "reference": _summary(rows, "reference"),
        "committed": _summary(rows, "committed"),
        "tasks": rows,
        "seconds": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result | {"tasks": f"{len(rows)} per-task records"}, indent=2))


if __name__ == "__main__":
    main()
