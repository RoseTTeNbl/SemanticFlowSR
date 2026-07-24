#!/usr/bin/env python3
"""Audit whether a supervised reference corpus contains task-specific structure.

This is intentionally read-only: it parses and compiles GT expressions, reports
depth/variable/route coverage, and measures how different the endpoint route
targets are across tasks. It does not train a model or read a checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.spec import build_graph_spec
from semflow_sr.sr.parser import parse_formula


def _route_signature(compiled):
    return tuple((int(row), int(action)) for row, action in enumerate(compiled.choices) if int(action) != 0)


def audit(root: str, graph: dict, splits: tuple[str, ...], limit: int | None) -> dict:
    rows = []
    for split in splits:
        tasks = load_symbolicgpt_subset_tasks(root, splits=(split,), limit=limit)
        for task in tasks:
            spec = build_graph_spec(int(task.X_train.shape[1]), **graph)
            try:
                parsed = parse_formula(task.expression, [f"x{i}" for i in range(spec.num_vars)])
                compiled = compile_expression(spec, parsed)
            except Exception as exc:
                rows.append({
                    "split": split,
                    "task_id": task.name,
                    "compiled": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue
            if compiled is None:
                rows.append({"split": split, "task_id": task.name, "compiled": False})
                continue
            decoded = decode_choices(spec, compiled.choices)
            rows.append({
                "split": split,
                "task_id": task.name,
                "compiled": True,
                "num_vars": int(spec.num_vars),
                "depth": int(decoded.expression.depth),
                "operator_count": int(sum(1 for node in _walk(decoded.expression) if node.kind == "op")),
                "active_rows": int(len(decoded.active_rows)),
                "route": _route_signature(compiled),
                "expression": decoded.expression.__repr__(),
            })
    valid = [row for row in rows if row.get("compiled")]
    routes = Counter(row["route"] for row in valid)
    by_split = {}
    for split in splits:
        selected = [row for row in valid if row["split"] == split]
        by_split[split] = _summary(selected)
    # Route diversity is a conservative proxy for endpoint target diversity. A
    # larger value means the FM target cannot be represented by one shared mode.
    route_distinct = len(routes)
    route_pairs = 0
    route_distance = 0.0
    for index, left in enumerate(valid):
        left_map = dict(left["route"])
        for right in valid[index + 1:]:
            right_map = dict(right["route"])
            keys = set(left_map) | set(right_map)
            if not keys:
                continue
            route_pairs += 1
            route_distance += sum(left_map.get(key) != right_map.get(key) for key in keys) / len(keys)
    return {
        "root": str(root),
        "graph": graph,
        "task_count": len(rows),
        "compiled_count": len(valid),
        "compiled_rate": len(valid) / max(len(rows), 1),
        "route_distinct_count": route_distinct,
        "route_pair_mean_distance": route_distance / max(route_pairs, 1),
        "depth_balanced_support_rate": sum(row["depth"] >= 3 for row in valid) / max(len(valid), 1),
        "deep_active_support_rate": sum(row["active_rows"] >= 8 for row in valid) / max(len(valid), 1),
        "multivariable_rate": sum(row["num_vars"] >= 2 for row in valid) / max(len(valid), 1),
        "by_split": by_split,
        "rows": rows,
    }


def _walk(expr):
    yield expr
    for child in expr.children:
        yield from _walk(child)


def _summary(rows):
    if not rows:
        return {"task_count": 0}
    depth = torch.tensor([row["depth"] for row in rows], dtype=torch.float32)
    active = torch.tensor([row["active_rows"] for row in rows], dtype=torch.float32)
    return {
        "task_count": len(rows),
        "depth_mean": float(depth.mean()),
        "depth_p25": float(torch.quantile(depth, 0.25)),
        "depth_p50": float(torch.quantile(depth, 0.50)),
        "depth_p75": float(torch.quantile(depth, 0.75)),
        "depth_ge3": float((depth >= 3).float().mean()),
        "active_mean": float(active.mean()),
        "active_ge8": float((active >= 8).float().mean()),
        "multivariable": sum(row["num_vars"] >= 2 for row in rows) / len(rows),
        "distinct_routes": len({row["route"] for row in rows}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--split", action="append", default=["train", "test"])
    args = parser.parse_args()
    graph = {"num_layers": int(args.num_layers)}
    result = audit(args.root, graph, tuple(dict.fromkeys(args.split)), args.limit)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in {"rows", "by_split"}}, indent=2))


if __name__ == "__main__":
    main()
