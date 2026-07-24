#!/usr/bin/env python3
"""Export retained formula-benchmark proposals to endpoint-cache schema.

This cache is solver-assisted test-time support. It is never used for model
training and is reported separately from solver-free evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def _normalize_expression(expression: str) -> str:
    value = str(expression).strip()
    value = re.sub(r"\bX(\d+)\b", r"x\1", value)
    for index in range(16):
        value = value.replace(f"ARG{index}", f"x{index}")
    replacements = {
        "div(": "protected_div(",
        "sqrt(": "protected_sqrt(",
        "log(": "protected_log(",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


def _safe_name(task_id: str) -> str:
    return task_id.replace("/", "__")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        default="results/clean_benchmark/external_baselines/formula_dev",
    )
    parser.add_argument(
        "--output",
        default="data/solver_cache/formula_dev_external_support",
    )
    parser.add_argument("--max-solutions", type=int, default=16)
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tasks: dict[str, list[dict]] = {}
    source_files = []
    for path in sorted(root.glob("*_formula_dev_seed0.json")):
        payload = json.loads(path.read_text())
        source_files.append(str(path))
        for task_id, row in payload.items():
            expression = _normalize_expression(row.get("expression", ""))
            if not expression or str(row.get("status", "ok")) != "ok":
                continue
            tasks.setdefault(str(task_id), []).append({
                "expression": expression,
                "r2": float(row.get("r2_affine_refit", row.get("r2", -1.0))),
                "raw_r2": float(row.get("r2_raw", row.get("r2", -1.0))),
                "source_method": str(row.get("method", path.stem.split("_")[0])),
                "runtime_sec": float(row.get("runtime_sec", 0.0)),
            })
    written = 0
    for task_id, solutions in sorted(tasks.items()):
        unique = {}
        for solution in solutions:
            key = solution["expression"]
            previous = unique.get(key)
            if previous is None or solution["r2"] > previous["r2"]:
                unique[key] = solution
        selected = sorted(
            unique.values(), key=lambda row: float(row["r2"]), reverse=True,
        )[: max(int(args.max_solutions), 1)]
        record = {
            "cache_schema": "semantic_flow_endpoint_cache_v1",
            "task_id": task_id,
            "split": "test",
            "backend": "retained_external_formula_baselines",
            "gt_inference": False,
            "solver_assisted": True,
            "top_solutions": selected,
        }
        (output / f"{_safe_name(task_id)}.json").write_text(json.dumps(record, indent=2))
        written += 1
    digest = hashlib.sha256()
    for path in source_files:
        digest.update(Path(path).read_bytes())
    index = {
        "cache_schema": "semantic_flow_endpoint_cache_index_v1",
        "backend": "retained_external_formula_baselines",
        "tasks": written,
        "source_files": source_files,
        "source_sha256": digest.hexdigest(),
        "gt_inference": False,
        "solver_assisted": True,
    }
    (output / "index.json").write_text(json.dumps(index, indent=2))
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
