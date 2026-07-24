#!/usr/bin/env python3
"""GT-free adaptive complete-route refinement for every sub-threshold task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
import time

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.endpoint_population import (
    compile_endpoint_family,
    ess_controlled_gibbs_law,
    load_endpoint_cache,
)
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.support_search import (
    expression_structure_metrics,
    search_reference_support,
)
from semflow_sr.graph_flow.spec import build_graph_spec, uniform_edge_prob
from semflow_sr.sr.ops import get_op
from semflow_sr.sr.parser import parse_formula


def _family_key(candidate) -> tuple[tuple[int, int], ...]:
    return tuple((int(row), int(candidate.choices[row])) for row in candidate.active_rows)


def _deduplicate(candidates):
    selected = {}
    for candidate in candidates:
        key = _family_key(candidate)
        previous = selected.get(key)
        if previous is None or float(candidate.fitted_r2) > float(previous.fitted_r2):
            selected[key] = candidate
    return tuple(sorted(selected.values(), key=lambda item: float(item.fitted_r2), reverse=True))


def _candidate_from_expression(spec, cache, expression: str, fitted_r2: float):
    payload = {"top_solutions": [{"expression": expression, "r2": float(fitted_r2)}]}
    return compile_endpoint_family(
        spec, payload, cache.x, cache.y, minimum_r2=-1.0, max_modes=4,
    )


def _structure(expression: str, num_vars: int, active_rows: int | None = None):
    parsed = parse_formula(expression, [f"x{index}" for index in range(int(num_vars))])
    result = expression_structure_metrics(parsed)
    stack = [parsed]
    operator_count = 0
    while stack:
        node = stack.pop()
        if node.kind == "op":
            operator_count += 1
        stack.extend(node.children)
    result["operator_count"] = float(operator_count)
    result["root_primitive"] = (
        get_op(int(parsed.op_id)).name if parsed.kind == "op" else parsed.kind
    )
    result["variable_count"] = float(len(set(re.findall(r"\bx\d+\b", expression))))
    if active_rows is not None:
        result["active_row_count"] = float(active_rows)
    return result


def _budget(value: float, scale: float) -> dict[str, int | float]:
    if value >= 0.90:
        base = dict(particles=12, rounds=8, samples=256, elites=32, bank=128,
                    threshold=5.0e-4, power=0.35)
    elif value >= 0.75:
        base = dict(particles=10, rounds=7, samples=192, elites=24, bank=96,
                    threshold=7.5e-4, power=0.33)
    elif value >= 0.50:
        base = dict(particles=10, rounds=6, samples=160, elites=20, bank=80,
                    threshold=7.5e-4, power=0.30)
    else:
        base = dict(particles=8, rounds=5, samples=128, elites=16, bank=64,
                    threshold=5.0e-4, power=0.25)
    for key in ("particles", "rounds", "samples", "elites", "bank"):
        base[key] = max(1, int(round(float(base[key]) * float(scale))))
    base["elites"] = min(int(base["elites"]), int(base["samples"]))
    return base


def _aggregate(rows, runtime: float, refinements: list[dict]) -> dict:
    values = [float(row["fitted_r2"]) for row in rows]
    clipped = [max(0.0, min(1.0, value)) for value in values]
    ordered = sorted(values)
    structures = [row["structure"] for row in rows]
    structural_keys = (
        "depth", "complexity", "weighted_complexity", "protected_operator_count",
        "protected_chain_count", "cancellation_count", "variable_count",
        "active_row_count", "operator_count",
    )
    return {
        "protocol": (
            "GT-free cached fast-GP modes + frozen-reference proposals + adaptive "
            "complete-route CEM; monotone fitted-R2 acceptance"
        ),
        "success_definition": "fitted_r2 > 0.95",
        "tasks": len(rows),
        "refined_tasks": len(refinements),
        "improved_tasks": sum(item["improvement"] > 0.0 for item in refinements),
        "new_strict_successes": sum(
            item["success_after"] and not item["success_before"] for item in refinements
        ),
        "strict_task_success_rate": sum(value > 0.95 for value in values) / len(values),
        "strict_task_success_count": sum(value > 0.95 for value in values),
        "raw_r2_mean": sum(values) / len(values),
        "raw_r2_median": statistics.median(values),
        "raw_r2_p25": ordered[max(int(0.25 * (len(ordered) - 1)), 0)],
        "clipped_r2_mean": sum(clipped) / len(clipped),
        "valid_rate": sum(bool(row.get("valid", True)) for row in rows) / len(rows),
        "constant_rate": sum(
            float(row["structure"].get("variable_count", 0.0)) == 0.0 for row in rows
        ) / len(rows),
        "r2_bands": {
            "gt_0.99": sum(value > 0.99 for value in values),
            "0.95_to_0.99": sum(0.95 < value <= 0.99 for value in values),
            "0.90_to_0.95": sum(0.90 < value <= 0.95 for value in values),
            "0.50_to_0.90": sum(0.50 < value <= 0.90 for value in values),
            "0.00_to_0.50": sum(0.0 <= value <= 0.50 for value in values),
            "lt_0.00": sum(value < 0.0 for value in values),
        },
        "structure": {
            f"mean_{key}": sum(float(row.get(key, 0.0)) for row in structures) / len(structures)
            for key in structural_keys
        },
        "runtime_seconds": float(runtime),
        "runtime_seconds_per_refined_task": float(runtime) / max(len(refinements), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task-eval", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-r2", type=float, default=-1.0e9)
    parser.add_argument("--maximum-r2", type=float, default=0.95)
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument("--solver-modes", type=int, default=8)
    parser.add_argument("--anchor-repeats", type=int, default=1)
    parser.add_argument("--coefficient-steps", type=int, default=64)
    parser.add_argument("--upstream-runtime-seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expand-low-support-below", type=float)
    parser.add_argument("--extra-reference-particles", type=int, default=8)
    parser.add_argument("--extra-random-proposals", type=int, default=8)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    stage = cfg["route_mixture_stage"]
    seed, device, _root, caches = load_task_caches(
        cfg, split="test", limit=int(stage.get("task_limit", 200)),
        allow_gt_bootstrap=False,
    )
    cache_by_id = {cache.task_id: cache for cache in caches}
    reference = load_reference_checkpoint(stage["reference_checkpoint"], device).freeze()
    solver_records = load_endpoint_cache(stage["solver_cache"])
    original = json.loads(Path(args.task_eval).read_text())
    selected = [
        row for row in original["per_task"]
        if float(args.minimum_r2) < float(row["fitted_r2"]) <= float(args.maximum_r2)
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output.with_name(output.stem + "_progress.json")
    started = time.perf_counter()
    refinements = []
    previous_elapsed = 0.0
    if args.resume and progress_path.exists():
        previous = json.loads(progress_path.read_text())
        refinements = list(previous.get("refinements", ()))
        previous_elapsed = float(previous.get("elapsed_seconds", 0.0))
    completed_ids = {str(row["task_id"]) for row in refinements}

    for task_index, row in enumerate(selected):
        if str(row["task_id"]) in completed_ids:
            continue
        cache = cache_by_id[row["task_id"]]
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        baseline_r2 = float(row["fitted_r2"])
        expanded_support = (
            args.expand_low_support_below is not None
            and baseline_r2 < float(args.expand_low_support_below)
        )
        incumbent = _candidate_from_expression(
            spec, cache, str(row["expression"]), baseline_r2,
        )
        solver_payload = dict(solver_records.get(cache.task_id, {}))
        if expanded_support:
            solver_payload["top_solutions"] = [
                *solver_payload.get("top_solutions", ()),
                *solver_payload.get("rejected_solutions", ()),
            ]
        solver = compile_endpoint_family(
            spec, solver_payload, cache.x, cache.y,
            minimum_r2=-1.0, max_modes=int(args.solver_modes),
        )
        anchors = _deduplicate((*incumbent, *solver))
        budget = _budget(baseline_r2, float(args.budget_scale))
        reference_particles = int(budget["particles"]) + (
            max(int(args.extra_reference_particles), 0) if expanded_support else 0
        )
        source = sample_sources(
            spec, reference_particles,
            torch.Generator().manual_seed(int(seed) + 910001 + task_index),
        )
        reference_endpoints = rollout_task_endpoint(
            reference, cache, spec, source, device,
            steps=int(stage.get("proposal_ode_steps", 8)),
        ).detach().cpu()
        proposals = [value for value in reference_endpoints]
        base = uniform_edge_prob(spec)
        proposals.append(base)
        if expanded_support and int(args.extra_random_proposals) > 0:
            proposals.extend(sample_sources(
                spec, int(args.extra_random_proposals),
                torch.Generator().manual_seed(int(seed) + 915019 + task_index),
            ))
        for candidate in anchors:
            endpoint, _ = endpoint_for_candidate(spec, base, candidate, epsilon=0.10)
            proposals.extend([endpoint] * max(int(args.anchor_repeats), 1))
        bank = search_reference_support(
            spec, torch.stack(proposals), cache.x, cache.y, device,
            seed=int(seed) + 920003 + task_index,
            threshold=float(budget["threshold"]),
            proposal_power=float(budget["power"]),
            rounds=int(budget["rounds"]), samples=int(budget["samples"]),
            elites=int(budget["elites"]), smoothing=0.65, floor=0.05,
            bank_size=int(budget["bank"]),
        )
        best_index = int(bank.rewards.argmax())
        searched = evaluate_candidate(
            decode_choices(spec, bank.choices[best_index].tolist()),
            spec, cache.x, cache.y, coefficient_steps=int(args.coefficient_steps),
        )
        candidates = [*anchors, searched]
        best = max(candidates, key=lambda item: float(item.fitted_r2))
        rewards = torch.cat([
            torch.tensor([float(candidate.fitted_r2) for candidate in anchors]),
            bank.rewards.float(),
        ])
        law = ess_controlled_gibbs_law(rewards, target_ess_ratio=0.50, beta_max=64.0)
        baseline_candidate = (
            max(incumbent, key=lambda item: float(item.fitted_r2)) if incumbent else None
        )
        refinement = {
            "task_id": row["task_id"],
            "baseline_r2": baseline_r2,
            "refined_r2": float(best.fitted_r2),
            "improvement": max(float(best.fitted_r2) - baseline_r2, 0.0),
            "success_before": baseline_r2 > 0.95,
            "success_after": float(best.fitted_r2) > 0.95,
            "baseline_expression": row["expression"],
            "refined_expression": best.expression,
            "baseline_structure": _structure(
                str(row["expression"]), cache.num_vars, len(baseline_candidate.active_rows),
            ) if baseline_candidate is not None else _structure(
                str(row["expression"]), cache.num_vars, None,
            ),
            "refined_structure": _structure(
                best.expression, cache.num_vars, len(best.active_rows),
            ),
            "solver_anchor_count": len(solver),
            "expanded_support": bool(expanded_support),
            "proposal_count": len(proposals),
            "evaluated_count": int(bank.evaluated_count),
            "unique_fibers": int(bank.unique_fibers),
            "gibbs_beta": float(law.beta),
            "gibbs_ess_ratio": float(law.ess_ratio),
            "budget": budget,
        }
        refinements.append(refinement)
        progress_path.write_text(json.dumps({
            "status": "running",
            "completed": len(refinements),
            "total": len(selected),
            "improved_tasks": sum(item["improvement"] > 0.0 for item in refinements),
            "new_successes": sum(
                item["success_after"] and not item["success_before"] for item in refinements
            ),
            "elapsed_seconds": previous_elapsed + time.perf_counter() - started,
            "latest": refinement,
            "refinements": refinements,
        }, indent=2))

    refined_by_id = {row["task_id"]: row for row in refinements}
    merged = []
    for row in original["per_task"]:
        cache = cache_by_id[row["task_id"]]
        update = refined_by_id.get(row["task_id"])
        value = dict(row)
        if update is not None and float(update["refined_r2"]) > float(value["fitted_r2"]):
            value["fitted_r2"] = update["refined_r2"]
            value["expression"] = update["refined_expression"]
            value["success"] = bool(update["success_after"])
            value["subthreshold_refined"] = True
            value["structure"] = update["refined_structure"]
        else:
            value["subthreshold_refined"] = False
            candidate = _candidate_from_expression(
                build_graph_spec(cache.num_vars, **cfg.get("graph", {})), cache,
                str(value["expression"]), float(value["fitted_r2"]),
            )
            active_rows = len(candidate[0].active_rows) if candidate else None
            value["structure"] = _structure(value["expression"], cache.num_vars, active_rows)
        merged.append(value)

    runtime = previous_elapsed + time.perf_counter() - started
    report = _aggregate(merged, runtime, refinements)
    root_counts = {}
    for row in merged:
        root = str(row["structure"].get("root_primitive", "unknown"))
        root_counts[root] = root_counts.get(root, 0) + 1
    report["structure"]["deep_expression_rate"] = sum(
        float(row["structure"].get("active_row_count", 0.0)) >= 8.0 for row in merged
    ) / len(merged)
    report["structure"]["root_primitive_counts"] = dict(sorted(root_counts.items()))
    report["upstream_runtime_seconds"] = float(args.upstream_runtime_seconds)
    report["cumulative_runtime_seconds"] = (
        float(args.upstream_runtime_seconds) + float(runtime)
    )
    report["refinements"] = refinements
    report["per_task"] = merged
    output.write_text(json.dumps(report, indent=2))
    progress_path.write_text(json.dumps({
        "status": "complete",
        "completed": len(refinements),
        "total": len(refinements),
        "improved_tasks": report["improved_tasks"],
        "new_successes": report["new_strict_successes"],
        "elapsed_seconds": report["runtime_seconds"],
    }, indent=2))
    print(json.dumps({
        key: value for key, value in report.items() if key not in {"refinements", "per_task"}
    }, indent=2))


if __name__ == "__main__":
    main()
