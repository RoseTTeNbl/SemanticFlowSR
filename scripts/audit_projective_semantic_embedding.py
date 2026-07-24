#!/usr/bin/env python3
"""Verify exact projective semantics and finite-dimensional JL compression."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.semantic_metric import canonicalize_function_curve
from semflow_sr.graph_flow.mainline.semantic_metric_training import _spec


def _statistics(target, prediction):
    correlation = float(torch.corrcoef(torch.stack([target, prediction]))[0, 1])
    scale = float(
        (prediction * target).sum() / prediction.square().sum().clamp_min(1.0e-12)
    )
    scaled = scale * prediction
    return {
        "correlation": correlation,
        "optimal_scale": scale,
        "scaled_rmse": float((scaled - target).square().mean().sqrt()),
        "maximum_absolute_error": float((scaled - target).abs().max()),
    }


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.task_limit, allow_gt_bootstrap=False,
    )
    generator = torch.Generator().manual_seed(seed + 24071)
    graph_cfg = cfg.get("graph", {})
    dimensions = tuple(int(value) for value in args.dimensions.split(","))
    maximum_dimension = max(dimensions)
    projection = None
    targets = []
    exact_predictions = []
    compressed = {dimension: [] for dimension in dimensions}
    task_count = 0
    pair_count = 0
    for cache in caches:
        pool = [item for item in cache.candidates if item.valid]
        if len(pool) < 2:
            continue
        count = min(len(pool), max(16, int(args.expressions_per_task)))
        selected = torch.randperm(len(pool), generator=generator)[:count]
        choices = torch.tensor([pool[int(index)].choices for index in selected])
        spec = _spec(cache, graph_cfg)
        curves = execute_hard_choice_batch(
            spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
        )
        normalized, valid = canonicalize_function_curve(curves)
        normalized = normalized / normalized.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
        projective = torch.einsum("bi,bj->bij", normalized, normalized).flatten(1)
        if projection is None:
            projection = torch.randn(
                maximum_dimension, int(projective.shape[1]), generator=generator,
                dtype=projective.dtype,
            ).to(device) / maximum_dimension ** 0.5
        pair = torch.triu_indices(count, count, offset=1, device=device)
        pair = pair[:, valid[pair[0]] & valid[pair[1]]]
        if int(pair.shape[1]) == 0:
            continue
        if int(pair.shape[1]) > int(args.pairs_per_task):
            rho = (normalized @ normalized.T).abs()
            target_matrix = (1.0 - rho.square()).clamp_min(0.0).sqrt()
            order = target_matrix[pair[0], pair[1]].argsort()
            position = torch.linspace(
                0, len(order) - 1, int(args.pairs_per_task), device=device,
            ).round().long()
            pair = pair[:, order[position]]
        target = (
            1.0 - (normalized[pair[0]] * normalized[pair[1]]).sum(dim=1).square()
        ).clamp_min(0.0).sqrt()
        exact = (
            projective[pair[0]] - projective[pair[1]]
        ).norm(dim=1) / 2.0 ** 0.5
        targets.append(target.cpu())
        exact_predictions.append(exact.cpu())
        for dimension in dimensions:
            # Prefixes of one fixed Gaussian matrix are individually normalized
            # so every requested dimension is a valid JL map.
            projected = projective @ projection[:dimension].T
            projected = projected * (maximum_dimension / dimension) ** 0.5
            distance = (
                projected[pair[0]] - projected[pair[1]]
            ).norm(dim=1) / 2.0 ** 0.5
            compressed[dimension].append(distance.cpu())
        task_count += 1
        pair_count += int(pair.shape[1])
    target = torch.cat(targets)
    exact = torch.cat(exact_predictions)
    return {
        "status": "complete",
        "split": args.split,
        "task_count": task_count,
        "pair_count": pair_count,
        "exact_projective": _statistics(target, exact),
        "random_projection": {
            str(dimension): _statistics(target, torch.cat(rows))
            for dimension, rows in compressed.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task-limit", type=int, default=32)
    parser.add_argument("--expressions-per-task", type=int, default=32)
    parser.add_argument("--pairs-per-task", type=int, default=32)
    parser.add_argument("--dimensions", default="32,64,128,256,512")
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
