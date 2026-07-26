#!/usr/bin/env python3
"""Search-only (no-flow) ablation arm: matched proposal budget, zero transport.

CEM is seeded from grammar-prior sources instead of reference-flow endpoints,
plus the same fast-GP budget as the deployment gate. This measures what the
observation-only search subroutines achieve without any simplex flow, so the
mainline's margin over this arm is attributable to transport + guidance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from semflow_sr.graph_flow import build_graph_spec
from semflow_sr.graph_flow.data import sample_grammar_sources
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.support_search import (
    search_analytic_endpoint_family,
    search_fast_gp_endpoint_family,
)


def _spec(cache, graph_cfg):
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/train/graph_exchange_deployment_gate_v1.yaml",
    )
    parser.add_argument("--tasks", type=int, default=16)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output",
        default=(
            "results/graph_flow/v2/ablation_gate100_gtfree/"
            "search_only/summary.json"
        ),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    stage = cfg.get("on_policy_reference_stage", {})
    graph_cfg = cfg.get("graph", {})
    cfg.setdefault("data", {})["test_limit"] = int(args.task_offset) + int(args.tasks)
    seed, device, _root, caches = load_task_caches(
        cfg, split="test", allow_gt_bootstrap=False,
    )
    selected = caches[int(args.task_offset): int(args.task_offset) + int(args.tasks)]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, cache in enumerate(selected):
        started = time.perf_counter()
        task_index = int(args.task_offset) + index
        spec = _spec(cache, graph_cfg)
        generator = torch.Generator().manual_seed(seed + 22039 + 1009 * task_index)
        # Grammar-prior states replace reference-flow endpoints: identical
        # CEM budget, no transport anywhere in the loop.
        sources = sample_grammar_sources(
            spec, int(stage.get("proposal_particles", 32)), generator,
        )
        # CEM's internal samplers expect CPU endpoint states (the trainer's
        # rollout hands them over on CPU as well).
        cem_family = search_analytic_endpoint_family(
            spec, sources.cpu(), cache.x, cache.y, device,
            seed=seed + 104729 * task_index,
            probe_count=int(stage.get("proposal_probe_count", 32)),
            bootstrap_views=int(stage.get("proposal_bootstrap_views", 12)),
            bootstrap_fraction=float(stage.get("proposal_bootstrap_fraction", 0.60)),
            robust_quantile=float(stage.get("proposal_robust_quantile", 0.25)),
            variance_weight=float(stage.get("proposal_variance_weight", 1.0)),
            minimum_robust_score=float(stage.get("proposal_minimum_score", 0.0)),
            maximum_view_variance=float(stage.get("proposal_maximum_variance", 1.0)),
            threshold=float(stage.get("proposal_threshold", 0.01)),
            proposal_power=float(stage.get("proposal_power", 0.5)),
            rounds=int(stage.get("proposal_rounds", 3)),
            samples=int(stage.get("proposal_samples", 64)),
            elites=int(stage.get("proposal_elites", 8)),
            top_k=int(stage.get("max_support_modes", 32)),
        )
        gp_family = search_fast_gp_endpoint_family(
            spec, cache.x, cache.y,
            seed=seed + 130363 * task_index,
            candidate_count=int(stage.get("gp_candidate_count", 16)),
            restarts=int(stage.get("gp_restarts", 2)),
            generations=int(stage.get("gp_generations", 3)),
            population_size=int(stage.get("gp_population_size", 96)),
            programs_per_restart=int(stage.get("gp_programs_per_restart", 24)),
        )
        candidates = list(cem_family.candidates) + list(gp_family.candidates)
        scores = [float(item.fitted_r2) for item in candidates if item.valid]
        best = max(scores, default=-1.0)
        best_item = None
        for item in candidates:
            if item.valid and float(item.fitted_r2) == best:
                best_item = item
                break
        rows.append({
            "task_id": str(cache.task_id),
            "status": "complete",
            "best_r2": best,
            "cem_best_r2": max(
                (float(item.fitted_r2) for item in cem_family.candidates if item.valid),
                default=-1.0,
            ),
            "gp_best_r2": max(
                (float(item.fitted_r2) for item in gp_family.candidates if item.valid),
                default=-1.0,
            ),
            "candidate_count": len(candidates),
            "success": bool(best > 0.95),
            "best_expression": (
                str(getattr(best_item, "expression", "")) if best_item else ""
            ),
            "eval_time_s": time.perf_counter() - started,
        })
        summary = {
            "variant": "search_only",
            "paper_name": "proposal search only (no flow)",
            "config": str(args.config),
            "tasks": rows,
            "best_r2_mean": sum(row["best_r2"] for row in rows) / len(rows),
            "best_gt_095": sum(row["success"] for row in rows),
            "cem_best_r2_mean": sum(row["cem_best_r2"] for row in rows) / len(rows),
            "gp_best_r2_mean": sum(row["gp_best_r2"] for row in rows) / len(rows),
        }
        output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        key: value for key, value in summary.items() if key != "tasks"
    }, indent=2))


if __name__ == "__main__":
    main()
