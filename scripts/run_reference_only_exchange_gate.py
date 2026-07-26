#!/usr/bin/env python3
"""Run task-local exchange adaptation with a GT-free reference/CEM chart."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.on_policy_semantic_reference import (
    train_on_policy_semantic_reference,
)
from semflow_sr.graph_flow.mainline.support_search import (
    expression_structure_metrics,
)
from semflow_sr.eval.symbolic_metrics import with_skeleton_metrics
from scripts.run_semantic_task_refinement import _normalized_expression


def _enrich_structural(result: dict, cache) -> None:
    """Attach GT-comparison structural metrics to every metric block."""
    ground_truth = str(
        (getattr(cache, "diagnostics", {}) or {}).get("ground_truth", "")
        or getattr(cache, "expression", "")
        or ""
    )
    for block in ("task_metrics", "baseline_task_metrics"):
        for metric in result.get(block) or []:
            samples = metric.get("samples") or []
            scored = [item for item in samples if item.get("expression")]
            if not scored:
                continue
            best = max(scored, key=lambda item: float(item["r2"]))
            metric["best_expression"] = best["expression"]
            metric["complexity_best"] = expression_structure_metrics(
                best["expression"],
            )
            if not ground_truth:
                continue
            enriched = with_skeleton_metrics({
                "ground_truth": _normalized_expression(
                    ground_truth, cache.num_vars,
                ),
                "expression": _normalized_expression(
                    best["expression"], cache.num_vars,
                ),
            })
            metric["gt_expression"] = ground_truth
            for key in (
                "skeleton_match", "simplified_symbolic_equivalence",
                "operator_dependency_match", "structural_metric_status",
                "formula_bleu", "formula_token_accuracy",
                "formula_edit_distance",
            ):
                if key in enriched:
                    metric[key] = enriched[key]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/train/graph_exchange_deployment_gate_v1.yaml",
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--proposal-rounds", type=int)
    parser.add_argument("--proposal-samples", type=int)
    parser.add_argument("--proposal-particles", type=int)
    parser.add_argument("--proposal-ode-steps", type=int)
    parser.add_argument("--support-source")
    parser.add_argument(
        "--support-length-normalize", dest="support_length_normalize",
        action="store_true", default=None,
        help="Geometric-mean route likelihood for bank weights (must match "
        "the geometry the evaluated head was trained under).",
    )
    parser.add_argument(
        "--no-support-length-normalize", dest="support_length_normalize",
        action="store_false",
    )
    parser.add_argument("--gp-candidates", type=int)
    parser.add_argument("--gp-restarts", type=int)
    parser.add_argument("--gp-generations", type=int)
    parser.add_argument("--gp-population-size", type=int)
    parser.add_argument(
        "--disable-exchange-gates",
        action="store_true",
        help="Diagnostic only: evaluate/train the analytic exchange objective without ESS/variance/target gates.",
    )
    parser.add_argument(
        "--output", default="results/graph_flow/v2/exchange_deployment_gate/summary.json",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    stage = cfg.setdefault("on_policy_reference_stage", {})
    stage["initial_checkpoint"] = str(args.reference)
    stage["split"] = "test"
    if args.steps is not None:
        stage["steps"] = int(args.steps)
    if args.particles is not None:
        stage["validation_particles"] = int(args.particles)
    if args.proposal_rounds is not None:
        stage["proposal_rounds"] = int(args.proposal_rounds)
    if args.proposal_samples is not None:
        stage["proposal_samples"] = int(args.proposal_samples)
    if args.proposal_particles is not None:
        stage["proposal_particles"] = int(args.proposal_particles)
    if args.proposal_ode_steps is not None:
        stage["proposal_ode_steps"] = int(args.proposal_ode_steps)
    if args.support_source is not None:
        stage["support_source"] = str(args.support_source)
    if args.support_length_normalize is not None:
        stage["support_length_normalize"] = bool(args.support_length_normalize)
    if args.gp_candidates is not None:
        stage["gp_candidate_count"] = int(args.gp_candidates)
    if args.gp_restarts is not None:
        stage["gp_restarts"] = int(args.gp_restarts)
    if args.gp_generations is not None:
        stage["gp_generations"] = int(args.gp_generations)
    if args.gp_population_size is not None:
        stage["gp_population_size"] = int(args.gp_population_size)
    if args.disable_exchange_gates:
        stage["target_norm_min"] = 0.0
        stage["minimum_bank_ess_fraction"] = 0.0
        stage["minimum_bank_semantic_variance"] = 0.0
        stage["minimum_log_rate_variance"] = 0.0

    # Avoid materializing the full test cache twice for a small task-local gate.
    cfg.setdefault("data", {})["test_limit"] = int(args.task_offset) + int(args.tasks)

    _seed, _device, _root, caches = load_task_caches(
        cfg, split="test", allow_gt_bootstrap=False,
    )
    selected = caches[int(args.task_offset): int(args.task_offset) + int(args.tasks)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage["results_root"] = str(output.parent / "tasks")

    records = []
    for index, cache in enumerate(selected):
        task_cfg = deepcopy(cfg)
        task_stage = task_cfg["on_policy_reference_stage"]
        task_stage["task_ids"] = [str(cache.task_id)]
        task_stage["run_tag"] = f"task_{int(args.task_offset) + index:03d}"
        try:
            result = train_on_policy_semantic_reference(task_cfg)
            _enrich_structural(result, cache)
            records.append({"task_id": str(cache.task_id), "status": "complete", **result})
        except Exception as error:  # Keep the remaining deployment tasks auditable.
            records.append({
                "task_id": str(cache.task_id),
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            })
        output.write_text(json.dumps({"tasks": records}, indent=2))

    complete = [item for item in records if item.get("status") == "complete"]
    summary = {
        "status": "complete" if len(complete) == len(records) else "partial",
        "reference_checkpoint": str(args.reference),
        "task_count": len(records),
        "completed_task_count": len(complete),
        "baseline_best_r2_mean": (
            sum(float(item["baseline_best_r2_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "adapted_best_r2_mean": (
            sum(float(item["validation_best_r2_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "adapted_best_r2_gain": (
            sum(float(item["adapted_best_r2_gain"]) for item in complete) / len(complete)
            if complete else None
        ),
        "baseline_population_mean_r2": (
            sum(float(item["baseline_population_mean_r2"]) for item in complete) / len(complete)
            if complete else None
        ),
        "adapted_population_mean_r2": (
            sum(
                sum(float(metric["population_mean_r2"]) for metric in item["task_metrics"])
                / max(len(item["task_metrics"]), 1)
                for item in complete
            ) / len(complete)
            if complete else None
        ),
        "semantic_cosine_mean": (
            sum(float(item["semantic_mean_cosine"]) for item in complete) / len(complete)
            if complete else None
        ),
        "semantic_relative_error_mean": (
            sum(float(item["semantic_mean_relative_error"]) for item in complete) / len(complete)
            if complete else None
        ),
        "exchange_active_fraction_mean": (
            sum(float(item["exchange_active_fraction_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "bank_semantic_variance_mean": (
            sum(float(item["bank_semantic_variance_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "bank_ess_mean": (
            sum(float(item["bank_ess_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "bank_semantic_effective_rank_mean": (
            sum(float(item["bank_semantic_effective_rank_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "bank_target_span_ceiling_mean": (
            sum(float(item["bank_target_span_ceiling_mean"]) for item in complete) / len(complete)
            if complete else None
        ),
        "population_success": (
            sum(float(item["validation_population_success"]) for item in complete) / len(complete)
            if complete else None
        ),
        "valid_rate": (
            sum(float(item["validation_valid_rate"]) for item in complete) / len(complete)
            if complete else None
        ),
        "tasks": records,
    }
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
