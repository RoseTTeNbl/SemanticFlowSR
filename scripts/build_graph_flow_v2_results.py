#!/usr/bin/env python3
"""Aggregate graph-flow v2 evaluation runs into paper-facing tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _value(row: dict, key: str, default=0.0):
    evaluation = row.get("evaluation", {})
    if key in evaluation:
        return evaluation[key]
    return row.get(key, default)


def _best_r2(row: dict) -> float:
    evaluation = row.get("evaluation", {})
    for key in ("r2", "refined_best_r2", "best_r2"):
        if key in evaluation:
            return float(evaluation[key])
        if key in row:
            return float(row[key])
    samples = row.get("refined_samples", ())
    return max((float(item.get("fitted_r2", -1.0)) for item in samples), default=-1.0)


def _summary(run: Path) -> dict:
    rows = _rows(run / "per_task.jsonl")
    scores = [_best_r2(row) for row in rows]
    complexities = []
    for row in rows:
        expression = row.get("expression", {})
        structure = expression.get("structure", {}) if isinstance(expression, dict) else {}
        value = structure.get("weighted_operator_count")
        if value is not None:
            complexities.append(float(value))
    return {
        "run": run.name,
        "task_count": len(rows),
        "r2_mean": mean(scores) if scores else -1.0,
        "r2_std": pstdev(scores) if len(scores) > 1 else 0.0,
        "sr_095": mean([score > 0.95 for score in scores]) if scores else 0.0,
        "sr_0999": mean([score > 0.999 for score in scores]) if scores else 0.0,
        "complexity_mean": mean(complexities) if complexities else None,
        "off_library_rate": mean([
            float(_value(row, "off_library_rate")) for row in rows
        ]) if rows else 0.0,
        "off_library_win_rate": mean([
            float(_value(row, "off_library_win_rate")) for row in rows
        ]) if rows else 0.0,
        "flow_marginal_gain_mean": mean([
            float(_value(row, "flow_marginal_gain")) for row in rows
        ]) if rows else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/graph_flow/v2"))
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--output", type=Path, default=Path("results/graph_flow/v2/paper_results"))
    args = parser.parse_args()

    runs = [args.root / name for name in args.runs] if args.runs else [
        path for path in sorted(args.root.iterdir()) if (path / "per_task.jsonl").exists()
    ]
    summaries = [_summary(path) for path in runs]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2))
    if summaries:
        with (args.output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
