#!/usr/bin/env python3
"""Audit reference support and task conditioning before reaction training."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
from pathlib import Path

import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.endpoint_population import select_risk_seeking_support
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint, rollout_task_population
from semflow_sr.graph_flow.runner import _ensure_dataset, _load_or_build_caches, _resolve_device
from semflow_sr.graph_flow.spec import build_graph_spec
from semflow_sr.sr.ops import get_op
from semflow_sr.sr.parser import parse_formula


def _other_same_shape(caches, index):
    current = caches[index]
    for offset in range(1, len(caches) + 1):
        candidate = caches[(index + offset) % len(caches)]
        if candidate.num_vars == current.num_vars and candidate.task_id != current.task_id:
            return candidate
    return current


def _expression_stats(spec, candidate):
    expression = decode_choices(spec, candidate.choices).expression
    return {
        "expression_depth": int(expression.depth),
        "operator_count": int(sum(
            1 for node in _walk_expression(expression) if node.kind == "op"
        )),
        "top_operator": (
            get_op(int(expression.op_id)).name if expression.kind == "op" else expression.kind
        ),
    }


def _walk_expression(expression):
    yield expression
    for child in expression.children:
        yield from _walk_expression(child)


def _population_summary(candidates, spec, *, deep_active_rows=8):
    reward = torch.tensor([item.fitted_r2 for item in candidates], dtype=torch.float32)
    active = torch.tensor([len(item.active_rows) for item in candidates], dtype=torch.float32)
    successful = reward > 0.95
    expressions = Counter(item.expression for item in candidates)
    stats = [_expression_stats(spec, item) for item in candidates]
    roots = Counter(item["top_operator"] for item in stats)
    depths = torch.tensor([item["expression_depth"] for item in stats], dtype=torch.float32)
    operations = torch.tensor([item["operator_count"] for item in stats], dtype=torch.float32)
    return {
        "best_r2": float(reward.max()),
        "mean_r2": float(reward.mean()),
        "median_r2": float(reward.median()),
        "p25_r2": float(torch.quantile(reward, 0.25)),
        "success": bool(torch.any(reward > 0.95)),
        "population_success_rate": float((reward > 0.95).float().mean()),
        "valid_rate": sum(item.valid for item in candidates) / len(candidates),
        "constant_or_invalid_rate": sum(not item.valid for item in candidates) / len(candidates),
        "unique_expression_count": len({item.expression for item in candidates}),
        "top_expression_share": max(expressions.values()) / len(candidates),
        "mean_active_rows": float(active.mean()),
        "mean_expression_depth": float(depths.mean()),
        "mean_operator_count": float(operations.mean()),
        "deep_expression_rate": float((active >= int(deep_active_rows)).float().mean()),
        "successful_active_rows_mean": (
            float(active[successful].mean()) if bool(successful.any()) else 0.0
        ),
        "successful_deep_rate": (
            float((active[successful] >= int(deep_active_rows)).float().mean())
            if bool(successful.any()) else 0.0
        ),
        "root_primitive_counts": dict(sorted(roots.items())),
        "top_expressions": expressions.most_common(5),
    }


def _aggregate(rows, prefix):
    keys = (
        "best_r2", "mean_r2", "median_r2", "p25_r2", "success",
        "population_success_rate", "valid_rate", "constant_or_invalid_rate",
        "unique_expression_count", "top_expression_share", "mean_active_rows",
        "mean_expression_depth", "mean_operator_count", "deep_expression_rate",
        "successful_active_rows_mean", "successful_deep_rate",
    )
    return {
        f"{prefix}_{key}_mean": sum(float(row[prefix][key]) for row in rows) / max(len(rows), 1)
        for key in keys
    }


def _audit_split(model, caches, graph, *, particles, steps, device, seed):
    rows = []
    samples = []
    generator = torch.Generator().manual_seed(int(seed))
    for index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **graph)
        source = sample_sources(spec, particles, generator)
        correct, _ = rollout_task_population(
            model, cache, spec, source, device, steps=steps,
        )
        shuffled_cache = _other_same_shape(caches, index)
        shuffled, _ = rollout_task_population(
            model,
            shuffled_cache,
            spec,
            source,
            device,
            steps=steps,
            evaluation_cache=cache,
        )
        correct_summary = _population_summary(correct, spec)
        shuffled_summary = _population_summary(shuffled, spec)
        support = select_risk_seeking_support(correct)
        ground_truth = cache.diagnostics.get("ground_truth", "")
        gt_active_rows = None
        if ground_truth:
            try:
                parsed = parse_formula(
                    ground_truth, [f"x{i}" for i in range(cache.num_vars)],
                )
                compiled = compile_expression(spec, parsed)
                gt_active_rows = (
                    len(decode_choices(spec, compiled.choices).active_rows)
                    if compiled is not None else None
                )
            except Exception:
                gt_active_rows = None
        rows.append({
            "task_id": cache.task_id,
            "ground_truth": ground_truth,
            "gt_active_rows": gt_active_rows,
            "num_vars": cache.num_vars,
            "correct": correct_summary,
            "shuffled": shuffled_summary,
            "condition_best_r2_gap": correct_summary["best_r2"] - shuffled_summary["best_r2"],
            "condition_population_success_gap": (
                correct_summary["population_success_rate"]
                - shuffled_summary["population_success_rate"]
            ),
            "support": {
                "supported": support.supported,
                "reason": support.reason,
                "selected_indices": list(support.selected_indices),
            },
        })
        for particle, (right, wrong) in enumerate(zip(correct, shuffled)):
            right_stats = _expression_stats(spec, right)
            samples.append({
                "task_id": cache.task_id,
                "particle": particle,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "expression": right.expression,
                "fitted_r2": right.fitted_r2,
                "raw_r2": right.raw_r2,
                "valid": right.valid,
                "active_rows": len(right.active_rows),
                "deep_expression": len(right.active_rows) >= 8,
                **right_stats,
                "shuffled_expression": wrong.expression,
                "shuffled_fitted_r2": wrong.fitted_r2,
            })
    expression_counts = Counter(row["expression"] for row in samples)
    root_counts = Counter(row["top_operator"] for row in samples)
    successful_samples = [row for row in samples if row["fitted_r2"] > 0.95]
    gt_groups = {}
    for label, predicate in (
        ("gt_shallow", lambda value: value is not None and value < 8),
        ("gt_deep", lambda value: value is not None and value >= 8),
    ):
        selected = [row for row in rows if predicate(row["gt_active_rows"])]
        gt_groups[label] = {
            "task_count": len(selected),
            "success_rate": (
                sum(row["correct"]["success"] for row in selected) / len(selected)
                if selected else 0.0
            ),
            "mean_best_r2": (
                sum(row["correct"]["best_r2"] for row in selected) / len(selected)
                if selected else 0.0
            ),
        }
    aggregate = {
        "task_count": len(rows),
        "particles": particles,
        "support_task_rate": sum(row["support"]["supported"] for row in rows) / max(len(rows), 1),
        "condition_best_r2_gap_mean": sum(row["condition_best_r2_gap"] for row in rows) / max(len(rows), 1),
        "condition_population_success_gap_mean": sum(
            row["condition_population_success_gap"] for row in rows
        ) / max(len(rows), 1),
        **_aggregate(rows, "correct"),
        **_aggregate(rows, "shuffled"),
        "global_top_expression_share": (
            max(expression_counts.values()) / len(samples) if samples else 0.0
        ),
        "global_top_expressions": expression_counts.most_common(20),
        "root_primitive_counts": dict(sorted(root_counts.items())),
        "successful_sample_count": len(successful_samples),
        "successful_deep_sample_rate": (
            sum(row["deep_expression"] for row in successful_samples)
            / len(successful_samples) if successful_samples else 0.0
        ),
        "gt_complexity_groups": gt_groups,
    }
    return {"summary": aggregate, "tasks": rows, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--device")
    parser.add_argument("--train-limit", type=int, default=16)
    parser.add_argument("--test-limit", type=int, default=4)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--run-tag")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    audit_stage = cfg.setdefault("reference_audit_stage", {})
    if args.run_tag:
        audit_stage["run_tag"] = args.run_tag
    if args.checkpoint:
        audit_stage["reference_checkpoint"] = args.checkpoint
    seed = int(cfg.get("seed", 20260716))
    device = _resolve_device(cfg.get("runtime", {}).get("device", "auto"))
    checkpoint_value = audit_stage.get("reference_checkpoint")
    if not checkpoint_value:
        checkpoint_value = cfg.get("semantic_refinement_stage", {}).get(
            "reference_checkpoint"
        )
    if not checkpoint_value:
        raise ValueError("reference checkpoint is required")
    checkpoint = Path(checkpoint_value)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    graph = payload["graph"]
    model = load_reference_checkpoint(checkpoint, device)
    data_root = _ensure_dataset(cfg.get("data", {}))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(cfg.get("cache_tag"))
    all_results = {}
    for split, limit, offset in (("train", args.train_limit, 0), ("test", args.test_limit, 10000)):
        tasks = load_symbolicgpt_subset_tasks(
            data_root, splits=(split,), rng=random.Random(seed + offset),
        )
        caches = _load_or_build_caches(
            tasks,
            split,
            cache_root,
            cfg.get("reference", {}),
            graph,
            seed + offset,
            limit=limit,
            allow_gt_bootstrap=False,
        )
        all_results[split] = _audit_split(
            model,
            caches,
            graph,
            particles=args.particles,
            steps=int(cfg.get("eval", {}).get("ode_steps", 4)),
            device=device,
            seed=seed + offset + 20000,
        )
    output = Path(audit_stage.get(
        "results_root", "results/graph_flow/v2/reference_audits",
    )) / str(audit_stage.get("run_tag", checkpoint.stem))
    diagnostics = output / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    result = {
        "reference_checkpoint": str(checkpoint),
        "gt_inference": False,
        "graph": graph,
        "train": all_results["train"],
        "test": all_results["test"],
    }
    path = diagnostics / "reference_support_audit.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "out": str(path),
        "train": result["train"]["summary"],
        "test": result["test"]["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
