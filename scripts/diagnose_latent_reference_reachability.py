#!/usr/bin/env python3
"""Diagnose whether analytic latent reference velocities are locally reachable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, sample_sources
from semflow_sr.graph_flow.geometry import sphere_bridge
from semflow_sr.graph_flow.mainline.finite_bank_lift import active_route_bank_geometry
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.importance_semantic_support import importance_support_state
from semflow_sr.graph_flow.mainline.latent_reference import (
    _task_support, analytic_latent_velocity,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs


@torch.no_grad()
def _projection_statistics(jt, target):
    gram = jt.transpose(0, 1).double() @ jt.double()
    eigenvalue, eigenvector = torch.linalg.eigh(gram)
    largest = eigenvalue.max().clamp_min(0.0)
    keep = eigenvalue > max(1.0e-6 * float(largest), 1.0e-12)
    if not bool(keep.any()):
        reachable = torch.zeros_like(target)
        condition = float("inf")
    else:
        basis = eigenvector[:, keep]
        reachable = (basis @ (basis.T @ target.double())).to(target)
        positive = eigenvalue[keep]
        condition = float(positive.max() / positive.min())
    target_norm = target.norm().clamp_min(1.0e-12)
    return {
        "reachable_fraction": float(reachable.square().sum() / target.square().sum().clamp_min(1e-12)),
        "reachable_cosine": float(torch.nn.functional.cosine_similarity(reachable, target, dim=0)),
        "effective_rank": int(keep.sum()),
        "condition_number": condition,
        "score_gradient_ratio": float((jt @ target).norm() / target_norm),
    }


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    cfg.setdefault("data", {})["train_limit"] = args.task_limit
    seed, device, _root, caches = load_task_caches(
        cfg, split="train", limit=args.task_limit, allow_gt_bootstrap=True,
    )
    stage = cfg.get("latent_reference_stage", {})
    metric, _ = load_semantic_metric(stage["semantic_checkpoint"], device)
    metric.requires_grad_(False).eval()
    graph_cfg = cfg.get("graph", {})
    records = []
    for task_index, cache in enumerate(caches):
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        family = [item for item in family if item.valid]
        if not family:
            continue
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        batch = pack_graphs([spec], device=device)
        support, target, _context = _task_support(
            cache, spec, metric, stage,
            torch.Generator().manual_seed(seed + 700001 + task_index), device,
        )
        source = sample_sources(
            spec, 1, torch.Generator().manual_seed(seed + 900001 + task_index),
        )[0]
        endpoint, _ = endpoint_for_candidate(spec, source, family[0], epsilon=0.20)
        for t in (0.1, 0.5, 0.85):
            sphere, _ = sphere_bridge(batch, source.to(device), endpoint.to(device), t)
            sphere = sphere.detach()
            current, _weight, _ess = importance_support_state(
                spec, sphere.square(), support,
            )
            velocity = analytic_latent_velocity(
                current.unsqueeze(0), target, t,
                epsilon=float(stage.get("terminal_epsilon", 0.05)),
            )[0]
            geometry = active_route_bank_geometry(
                spec,
                sphere,
                support.choices,
                support.active_rows,
                torch.arange(len(support.choices), device=device),
                support.embeddings,
                route_base_weights=support.base_weights,
            )
            record = {
                "task_id": cache.task_id,
                "t": t,
                "latent_speed": float(velocity.norm().detach()),
                **_projection_statistics(
                    geometry.jacobian_transpose.detach(), velocity.detach(),
                ),
            }
            records.append(record)
    values = lambda key: torch.tensor([row[key] for row in records], dtype=torch.float64)
    return {
        "status": "complete",
        "task_count": len({row["task_id"] for row in records}),
        "state_count": len(records),
        "median_reachable_fraction": float(values("reachable_fraction").median()),
        "p10_reachable_fraction": float(values("reachable_fraction").quantile(0.1)),
        "median_reachable_cosine": float(values("reachable_cosine").median()),
        "median_effective_rank": float(values("effective_rank").median()),
        "median_score_gradient_ratio": float(values("score_gradient_ratio").median()),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task-limit", type=int, default=4)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
