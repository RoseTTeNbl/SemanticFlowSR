#!/usr/bin/env python3
"""Audit GT-free analytic-CEM endpoint families before reference training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)
from semflow_sr.graph_flow.mainline.support_search import search_analytic_endpoint_family
from semflow_sr.graph_flow.spec import build_graph_spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--probe-count", type=int, default=32)
    parser.add_argument("--bootstrap-views", type=int, default=20)
    parser.add_argument("--bootstrap-fraction", type=float, default=0.60)
    parser.add_argument("--minimum-robust-score", type=float, default=0.50)
    parser.add_argument("--maximum-view-variance", type=float, default=0.02)
    parser.add_argument("--canonical-maximum-absolute", type=float, default=10000.0)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.tasks, allow_gt_bootstrap=False,
    )
    reference = load_reference_checkpoint(args.reference, device)
    rows = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        sources = sample_sources(
            spec, args.particles,
            torch.Generator().manual_seed(seed + 1009 * task_index),
        )
        endpoints = rollout_task_endpoint(
            reference, cache, spec, sources, device, steps=args.ode_steps,
        )
        family = search_analytic_endpoint_family(
            spec, endpoints, cache.x, cache.y, device,
            seed=seed + 7919 * task_index,
            probe_count=args.probe_count,
            bootstrap_views=args.bootstrap_views,
            bootstrap_fraction=args.bootstrap_fraction,
            minimum_robust_score=args.minimum_robust_score,
            maximum_view_variance=args.maximum_view_variance,
            canonical_maximum_absolute=args.canonical_maximum_absolute,
            rounds=args.rounds,
            samples=args.samples,
            top_k=args.top_k,
        )
        evaluated = [
            evaluate_candidate(
                decode_choices(spec, candidate.choices), spec, cache.x, cache.y,
            )
            for candidate in family.candidates
        ]
        true_r2 = torch.tensor([item.fitted_r2 for item in evaluated])
        analytic = family.analytic_scores
        canonical = family.canonical_curves
        if len(canonical) >= 2:
            centered = canonical - canonical.mean(dim=1, keepdim=True)
            unit = centered / centered.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
            semantic_cosine = (unit @ unit.T).square()
            mask = ~torch.eye(len(canonical), dtype=torch.bool)
            minimum_pairwise = float(semantic_cosine[mask].min())
            maximum_pairwise = float(semantic_cosine[mask].max())
        else:
            minimum_pairwise = 1.0
            maximum_pairwise = 1.0
        correlation = None
        if len(analytic) >= 2 and float(analytic.std()) > 1.0e-8 and float(true_r2.std()) > 1.0e-8:
            correlation = float(torch.corrcoef(torch.stack([analytic, true_r2]))[0, 1])
        rows.append({
            "task_id": cache.task_id,
            "family_size": len(evaluated),
            "unique_fibers": family.unique_fibers,
            "evaluated_count": family.evaluated_count,
            "analytic_best": float(analytic.max()) if len(analytic) else -1.0,
            "true_best_r2": float(true_r2.max()) if len(true_r2) else -1.0,
            "true_mean_r2": float(true_r2.mean()) if len(true_r2) else -1.0,
            "analytic_true_correlation": correlation,
            "view_variance_max": (
                float(family.view_variances.max()) if len(family.view_variances) else None
            ),
            "rejected_canonical_count": family.rejected_canonical_count,
            "minimum_pairwise_semantic_cosine": minimum_pairwise,
            "maximum_pairwise_semantic_cosine": maximum_pairwise,
            "expressions": [
                {
                    "expression": item.expression,
                    "fitted_r2": float(item.fitted_r2),
                    "analytic_score": float(analytic[index]),
                    "view_variance": float(family.view_variances[index]),
                    "active_rows": len(item.active_rows),
                }
                for index, item in enumerate(evaluated)
            ],
        })
    best = torch.tensor([row["true_best_r2"] for row in rows])
    family_coverage = sum(row["family_size"] >= 4 for row in rows) / max(len(rows), 1)
    robust_best_rate = sum(row["analytic_best"] > 0.90 for row in rows) / max(len(rows), 1)
    distinguishable_rate = sum(
        row["family_size"] >= 2 and row["minimum_pairwise_semantic_cosine"] < 0.97
        for row in rows
    ) / max(len(rows), 1)
    rejected = sum(row["rejected_canonical_count"] for row in rows)
    retained = sum(row["family_size"] for row in rows)
    canonical_rejection_rate = rejected / max(rejected + retained, 1)
    result = {
        "status": "complete",
        "task_count": len(rows),
        "mean_best_r2": float(best.mean()),
        "success_rate": float((best > 0.95).float().mean()),
        "best_over_0_80_rate": float((best > 0.80).float().mean()),
        "family_coverage_rate": family_coverage,
        "robust_best_over_0_90_rate": robust_best_rate,
        "semantic_distinguishable_rate": distinguishable_rate,
        "canonical_rejection_rate": canonical_rejection_rate,
        "tasks": rows,
    }
    result["gate"] = {
        "family_coverage": family_coverage >= 0.70,
        "robust_best": robust_best_rate >= 0.50,
        "view_variance": all(
            row["view_variance_max"] is None
            or row["view_variance_max"] <= float(args.maximum_view_variance) + 1.0e-8
            for row in rows
        ),
        "canonical_rejection": canonical_rejection_rate < 0.05,
        "semantic_distinguishability": distinguishable_rate >= 0.70,
    }
    result["gate_pass"] = all(result["gate"].values())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
