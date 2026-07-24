#!/usr/bin/env python3
"""Audit whether a frozen reference exposes deep GT routes in local edge support.

This is a train/test diagnostic only.  GT families are used solely to measure
component coverage and are never passed to the velocity field or inference.
No expression execution or coefficient fitting occurs in this audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import build_graph_spec
from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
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


def _route_metrics(spec, endpoint, candidate, *, top_k, threshold):
    active = tuple(int(row) for row in candidate.active_rows)
    if not active:
        return None
    per_particle = []
    for probability in endpoint:
        selected = []
        selected_top = []
        for row in active:
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            choice = int(candidate.choices[row])
            local = probability[begin:end]
            selected.append(float(local[choice]))
            keep = min(int(top_k), int(local.numel()))
            selected_top.append(bool((local.topk(keep).indices == choice).any()))
        values = torch.tensor(selected, dtype=torch.float64)
        supported_edges = torch.tensor(selected_top) & (values >= float(threshold))
        per_particle.append({
            "strict": bool(supported_edges.all()),
            "edge_fraction": float(supported_edges.double().mean()),
            "min_probability": float(values.min()),
            "mean_probability": float(values.mean()),
            "log_probability": float(values.clamp_min(1.0e-30).log().sum()),
            "hard_match_fraction": sum(
                int(probability[
                    int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])
                ].argmax()) == int(candidate.choices[row])
                for row in active
            ) / len(active),
        })
    union = []
    for row in active:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choice = int(candidate.choices[row])
        covered = False
        for probability in endpoint:
            local = probability[begin:end]
            keep = min(int(top_k), int(local.numel()))
            covered |= (
                float(local[choice]) >= float(threshold)
                and bool((local.topk(keep).indices == choice).any())
            )
        union.append(covered)
    best = max(
        per_particle,
        key=lambda row: (row["strict"], row["edge_fraction"], row["min_probability"]),
    )
    return {
        "active_rows": len(active),
        "deep": len(active) >= 8,
        "strict_supported": any(row["strict"] for row in per_particle),
        "union_supported": all(union),
        "union_edge_fraction": sum(union) / len(union),
        **{f"best_{key}": value for key, value in best.items() if key != "strict"},
    }


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=int(args.task_limit), allow_gt_bootstrap=True,
    )
    field = load_reference_checkpoint(args.checkpoint, device)
    graph_cfg = cfg.get("graph", {})
    rows = []
    for index, cache in enumerate(caches):
        spec = _spec(cache, graph_cfg)
        source = sample_sources(
            spec, int(args.particles),
            torch.Generator().manual_seed(seed + 1009 * index),
        )
        endpoint = rollout_task_endpoint(
            field, cache, spec, source, device, steps=int(args.ode_steps),
        )
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        unique = {tuple(item.choices): item for item in family}
        variants = [
            metric for item in unique.values()
            if (metric := _route_metrics(
                spec, endpoint, item,
                top_k=int(args.top_k), threshold=float(args.threshold),
            )) is not None
        ]
        if not variants:
            rows.append({"task_id": cache.task_id, "status": "no_compiled_gt_family"})
            continue
        best = max(
            variants,
            key=lambda row: (
                row["strict_supported"], row["union_supported"],
                row["best_edge_fraction"], row["best_min_probability"],
            ),
        )
        rows.append({
            "task_id": cache.task_id,
            "status": "ok",
            "family_size": len(variants),
            **best,
        })
    valid = [row for row in rows if row.get("status") == "ok"]
    deep = [row for row in valid if row["deep"]]

    def summarize(selected):
        count = max(len(selected), 1)
        return {
            "task_count": len(selected),
            "strict_route_support_rate": sum(row["strict_supported"] for row in selected) / count,
            "cross_particle_union_support_rate": sum(row["union_supported"] for row in selected) / count,
            "mean_best_active_edge_coverage": sum(row["best_edge_fraction"] for row in selected) / count,
            "mean_union_active_edge_coverage": sum(row["union_edge_fraction"] for row in selected) / count,
            "mean_best_min_active_probability": sum(row["best_min_probability"] for row in selected) / count,
            "mean_best_active_probability": sum(row["best_mean_probability"] for row in selected) / count,
            "mean_best_route_log_probability": sum(row["best_log_probability"] for row in selected) / count,
            "mean_best_hard_match_fraction": sum(row["best_hard_match_fraction"] for row in selected) / count,
        }

    return {
        "status": "complete",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "particles": int(args.particles),
        "ode_steps": int(args.ode_steps),
        "top_k": int(args.top_k),
        "probability_threshold": float(args.threshold),
        "all_tasks": summarize(valid),
        "deep_tasks": summarize(deep),
        "compile_coverage": len(valid) / max(len(rows), 1),
        "tasks": rows,
        "gt_inference": False,
        "gt_used_for_diagnostic_only": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=32)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.01)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
