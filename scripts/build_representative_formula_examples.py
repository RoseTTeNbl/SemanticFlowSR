#!/usr/bin/env python3
"""Select one strong SLFM recovery example from each formula suite."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

from semflow_sr.graph_flow.mainline.support_search import expression_structure_metrics
from semflow_sr.sr.parser import parse_formula


SUITES = ("nguyen", "jin", "constant", "livermore")
METHODS = ("PySR", "TPSR", "DSO", "GP-DEAP")


def _complexity(expression: str):
    indices = [int(value) for value in re.findall(r"\bx(\d+)\b", expression)]
    try:
        parsed = parse_formula(
            expression, [f"x{index}" for index in range(max(indices, default=0) + 1)],
        )
        metrics = expression_structure_metrics(parsed)
        return float(metrics["complexity"]), float(metrics["depth"])
    except Exception:
        return None, None


def _comparison_rows(path: Path) -> dict[str, dict]:
    with path.open(newline="") as handle:
        return {str(row["task_id"]): row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mainline", required=True)
    parser.add_argument(
        "--comparison-root",
        default="results/clean_benchmark/paper_complete_20260702/per_task",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.mainline).read_text())
    by_suite: dict[str, list[dict]] = {suite: [] for suite in SUITES}
    for row in payload.get("records", ()):
        suite = str(row["task_id"]).split("/", 1)[0]
        if suite in by_suite:
            by_suite[suite].append(row)
    output = []
    comparison_root = Path(args.comparison_root)
    for suite in SUITES:
        comparison = _comparison_rows(comparison_root / f"{suite}_per_task_comparison.csv")
        candidates = by_suite[suite]
        if not candidates:
            continue
        # Among numerically tied best tasks, retain the richer recovered route.
        best_score = max(float(row["fitted_r2"]) for row in candidates)
        tied = [row for row in candidates if float(row["fitted_r2"]) >= best_score - 1.0e-6]
        selected = max(
            tied,
            key=lambda row: (_complexity(str(row["expression"]))[0] or 0.0),
        )
        task_id = str(selected["task_id"])
        external = comparison[task_id]
        complexity, depth = _complexity(str(selected["expression"]))
        variants = []
        for example in selected.get("high_reward_support_examples", ()):
            if float(example["fitted_r2"]) > 0.95:
                example_complexity, _ = _complexity(str(example["expression"]))
                variants.append({
                    **example,
                    "complexity": example_complexity,
                })
        baselines = {}
        for method in METHODS:
            score = external.get(f"{method} r2", "")
            baselines[method] = {
                "r2": float(score) if score not in ("", None) else None,
                "expression": external.get(f"{method} expression", ""),
            }
        output.append({
            "suite": suite,
            "task_id": task_id,
            "ground_truth": external.get("ground_truth", ""),
            "ours": {
                "expression": selected["expression"],
                "fitted_r2": float(selected["fitted_r2"]),
                "complexity": complexity,
                "depth": depth,
                "support_best_r2": float(selected["support_best_r2"]),
                "high_r2_semantic_variants": variants,
            },
            "baselines": baselines,
        })
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "selection": "highest SLFM fitted R2 per suite; complexity breaks numerical ties",
        "solver_assisted": True,
        "examples": output,
    }, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
