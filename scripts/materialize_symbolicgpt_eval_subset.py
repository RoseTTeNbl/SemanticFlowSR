#!/usr/bin/env python3
"""Materialize a deterministic SymbolicGPT subset for external evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.data.benchmark_manifest import (  # noqa: E402
    BenchmarkSuiteSpec,
    BenchmarkTaskSpec,
    write_benchmark_manifest,
)
from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks  # noqa: E402


def write_points(path: Path, x, y, names: list[str]) -> None:
    rows = []
    for values, target in zip(x, y):
        row = {name: float(values[i]) for i, name in enumerate(names)}
        row["target"] = float(target)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=[*names, "target"]).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--suite", default="symbolicgpt_db16")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()

    tasks = load_symbolicgpt_subset_tasks(
        args.root, splits=(args.split,), limit=args.limit,
        rng=random.Random(args.seed),
    )
    base = Path(args.out_root)
    specs = []
    benchmark_root = Path("data/benchmark_suites")
    for task in tasks:
        slug = task.name.rsplit("/", 1)[-1]
        task_root = base / args.split / slug
        train = task_root / "train.csv"
        test = task_root / "test.csv"
        write_points(train, task.X_train, task.y_train, task.variable_names)
        write_points(test, task.X_test, task.y_test, task.variable_names)
        specs.append(BenchmarkTaskSpec(
            task_id=f"{args.suite}/{args.split}/{slug}",
            suite=args.suite,
            num_vars=int(task.X_train.shape[1]),
            variable_names=list(task.variable_names),
            train_path=str(train.relative_to(benchmark_root)),
            test_path=str(test.relative_to(benchmark_root)),
            ground_truth=str(task.expression),
            domain="synthetic_symbolicgpt_depthbalanced",
            split=args.split,
            tags=["symbolicgpt_db", "small_eval", args.split],
            source=str(args.root),
            metadata={"subset_size": len(tasks), "subset_seed": args.seed},
        ))
    manifest = BenchmarkSuiteSpec(
        version="1.0", suites={args.suite: specs},
        metadata={
            "source": args.root, "split": args.split,
            "tasks": len(specs), "seed": args.seed,
            "purpose": "small external-baseline table completion",
        },
    )
    destination = Path(args.manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_benchmark_manifest(manifest, destination)
    print(json.dumps(manifest.to_dict(), indent=2))


if __name__ == "__main__":
    main()
