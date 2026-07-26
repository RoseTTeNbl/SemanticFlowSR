#!/usr/bin/env python3
"""Audit train-only GT anchors with optional robust analytic-CEM expansion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices, execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.semantic_metric import canonical_semantic_probe
from semflow_sr.graph_flow.mainline.support_search import (
    _bootstrap_projective_scores,
    search_analytic_endpoint_family,
)
from semflow_sr.graph_flow.spec import build_graph_spec


def _route_signature(candidate) -> dict[int, int]:
    return {
        int(row): int(candidate.choices[int(row)])
        for row in candidate.active_rows
    }


def _route_distance(left, right) -> float:
    left_signature = _route_signature(left)
    right_signature = _route_signature(right)
    rows = set(left_signature) | set(right_signature)
    if not rows:
        return 0.0
    return sum(
        left_signature.get(row) != right_signature.get(row) for row in rows
    ) / len(rows)


def _select_structurally_distinct(candidates, count: int):
    unique = {}
    for candidate in candidates:
        key = tuple(sorted(_route_signature(candidate).items()))
        unique.setdefault(key, candidate)
    values = list(unique.values())
    if len(values) <= int(count):
        return tuple(values)
    selected = [0]
    while len(selected) < int(count):
        remaining = [index for index in range(len(values)) if index not in selected]
        selected.append(max(
            remaining,
            key=lambda index: (
                min(_route_distance(values[index], values[other]) for other in selected),
                -index,
            ),
        ))
    return tuple(values[index] for index in selected)


def _projective_cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left = torch.as_tensor(left).float() - torch.as_tensor(left).float().mean()
    right = torch.as_tensor(right).float() - torch.as_tensor(right).float().mean()
    if float(left.norm()) <= 1.0e-8 or float(right.norm()) <= 1.0e-8:
        return 1.0
    return float(torch.dot(left, right).square() / (
        left.square().sum() * right.square().sum()
    ).clamp_min(1.0e-12))


def _minimum_route_distance(family) -> float:
    if len(family) < 2:
        return 0.0
    return min(
        _route_distance(family[left], family[right])
        for left in range(len(family))
        for right in range(left + 1, len(family))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--gt-count", type=int, default=4)
    parser.add_argument("--analytic-count", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--probe-count", type=int, default=100)
    parser.add_argument("--bootstrap-views", type=int, default=20)
    parser.add_argument("--bootstrap-fraction", type=float, default=0.60)
    parser.add_argument("--minimum-analytic-score", type=float, default=0.70)
    parser.add_argument("--maximum-view-variance", type=float, default=0.02)
    parser.add_argument("--semantic-duplicate-cosine", type=float, default=0.95)
    parser.add_argument("--canonical-maximum-absolute", type=float, default=10000.0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split="train", limit=args.tasks, allow_gt_bootstrap=True,
    )
    reference = load_reference_checkpoint(args.reference, device)
    rows = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        gt_family = _select_structurally_distinct(
            tuple(cache.bootstrap_family or ()), args.gt_count,
        )
        sources = sample_sources(
            spec, args.particles,
            torch.Generator().manual_seed(seed + 1009 * task_index),
        )
        endpoints = rollout_task_endpoint(
            reference, cache, spec, sources, device, steps=args.ode_steps,
        )
        analytic = search_analytic_endpoint_family(
            spec, endpoints, cache.x, cache.y, device,
            seed=seed + 7919 * task_index,
            probe_count=args.probe_count,
            bootstrap_views=args.bootstrap_views,
            bootstrap_fraction=args.bootstrap_fraction,
            minimum_robust_score=args.minimum_analytic_score,
            maximum_view_variance=args.maximum_view_variance,
            canonical_maximum_absolute=args.canonical_maximum_absolute,
            rounds=args.rounds,
            samples=args.samples,
            top_k=max(args.analytic_count * 4, args.analytic_count),
        )

        canonical_x = canonical_semantic_probe(
            spec.num_vars, args.probe_count, seed=seed + 7919 * task_index,
            device=device,
        )
        gt_curves = execute_hard_choice_batch(
            spec,
            torch.tensor([item.choices for item in gt_family], dtype=torch.long, device=device),
            canonical_x,
        ).cpu() if gt_family else torch.empty((0, args.probe_count))

        analytic_selected = []
        analytic_novelty = []
        for index, candidate in enumerate(analytic.candidates):
            curve = analytic.canonical_curves[index]
            maximum_gt_cosine = max(
                (_projective_cosine(curve, gt_curve) for gt_curve in gt_curves),
                default=0.0,
            )
            if maximum_gt_cosine >= float(args.semantic_duplicate_cosine):
                continue
            analytic_selected.append(candidate)
            analytic_novelty.append(maximum_gt_cosine)
            if len(analytic_selected) >= int(args.analytic_count):
                break

        gt_choices = torch.tensor(
            [item.choices for item in gt_family], dtype=torch.long,
        )
        if len(gt_choices):
            gt_robust, gt_variance = _bootstrap_projective_scores(
                spec, gt_choices, cache.x, cache.y, device,
                seed=seed + 104729 * task_index,
                bootstrap_views=args.bootstrap_views,
                bootstrap_fraction=args.bootstrap_fraction,
            )
        else:
            gt_robust, gt_variance = torch.empty(0), torch.empty(0)

        evaluated_analytic = [
            evaluate_candidate(
                decode_choices(spec, candidate.choices), spec, cache.x, cache.y,
            )
            for candidate in analytic_selected
        ]
        hybrid = tuple(gt_family) + tuple(evaluated_analytic)
        rows.append({
            "task_id": cache.task_id,
            "gt_available": len(tuple(cache.bootstrap_family or ())),
            "gt_selected": len(gt_family),
            "gt_minimum_route_distance": _minimum_route_distance(gt_family),
            "gt_minimum_fitted_r2": min(
                (float(item.fitted_r2) for item in gt_family), default=-1.0,
            ),
            "gt_best_robust_score": float(gt_robust.max()) if len(gt_robust) else -1.0,
            "gt_maximum_view_variance": (
                float(gt_variance.max()) if len(gt_variance) else None
            ),
            "analytic_qualified": len(analytic.candidates),
            "analytic_selected_novel": len(analytic_selected),
            "analytic_maximum_gt_cosine": analytic_novelty,
            "analytic_rejected_canonical": analytic.rejected_canonical_count,
            "hybrid_size": len(hybrid),
            "hybrid_best_fitted_r2": max(
                (float(item.fitted_r2) for item in hybrid), default=-1.0,
            ),
            "gt_expressions": [item.expression for item in gt_family],
            "analytic_expressions": [
                {"expression": item.expression, "fitted_r2": float(item.fitted_r2)}
                for item in evaluated_analytic
            ],
        })

    task_count = max(len(rows), 1)
    structural_coverage = sum(
        row["gt_selected"] >= args.gt_count for row in rows
    ) / task_count
    robust_best_rate = sum(
        row["gt_best_robust_score"] > 0.90 for row in rows
    ) / task_count
    gt_quality_rate = sum(
        row["gt_minimum_fitted_r2"] >= 0.999 for row in rows
    ) / task_count
    nonzero_route_distance_rate = sum(
        row["gt_selected"] >= 2 and row["gt_minimum_route_distance"] > 0.0
        for row in rows
    ) / task_count
    analytic_expansion_rate = sum(
        row["analytic_selected_novel"] > 0 for row in rows
    ) / task_count
    result = {
        "status": "complete",
        "task_count": len(rows),
        "gt_structural_coverage_rate": structural_coverage,
        "gt_robust_best_over_0_90_rate": robust_best_rate,
        "gt_endpoint_quality_rate": gt_quality_rate,
        "gt_nonzero_route_distance_rate": nonzero_route_distance_rate,
        "analytic_novel_expansion_rate": analytic_expansion_rate,
        "mean_hybrid_size": sum(row["hybrid_size"] for row in rows) / task_count,
        "gate": {
            "gt_structural_coverage": structural_coverage >= 0.875,
            "gt_robust_best": robust_best_rate >= 0.75,
            "gt_endpoint_quality": gt_quality_rate >= 0.95,
            "gt_route_diversity": nonzero_route_distance_rate >= 0.875,
        },
        "tasks": rows,
    }
    result["gate_pass"] = all(result["gate"].values())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
