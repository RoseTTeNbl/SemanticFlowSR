#!/usr/bin/env python
"""Run native neural-guided GP (DSO with GP-meld enabled)."""
from __future__ import annotations

import argparse
import collections
import collections.abc
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.eval.baseline_runner import collect_tasks, run_baseline_records
from semflow_sr.eval.baselines import _result_with_affine_refit


class NativeNGGP:
    def __init__(self, *, repo_root: str, seed: int, n_samples: int, population_size: int, generations: int) -> None:
        repo_pkg = Path(repo_root).resolve() / "dso"
        sys.path.insert(0, str(repo_pkg))
        # The upstream code predates Python 3.10's collections cleanup.
        if not hasattr(collections, "Mapping"):
            collections.Mapping = collections.abc.Mapping
        self.seed = int(seed)
        self.n_samples = int(n_samples)
        self.population_size = int(population_size)
        self.generations = int(generations)

    def __call__(self, X_train, y_train, X_test, y_test) -> dict:
        from dso import DeepSymbolicOptimizer

        config = {
            "task": {
                "task_type": "regression",
                "dataset": (np.asarray(X_train), np.asarray(y_train)),
                "function_set": ["add", "sub", "mul", "div", "sin", "cos", "exp", "log"],
            },
            "experiment": {"logdir": None, "seed": self.seed},
            "training": {"n_samples": self.n_samples, "batch_size": min(500, self.n_samples), "verbose": False},
            "gp_meld": {
                "run_gp_meld": True,
                "population_size": self.population_size,
                "generations": self.generations,
                "train_n": min(50, self.population_size),
                "parallel_eval": False,
                "verbose": False,
            },
        }
        model = DeepSymbolicOptimizer(config)
        train_result = model.train()
        # Some upstream logger configurations overwrite the summary's
        # ``program`` field. The trainer owns the actual native best program.
        program = model.trainer.p_r_best
        if program is None:
            from dso.program import Program

            candidates = [candidate for candidate in Program.cache.values() if np.isfinite(candidate.r)]
            if not candidates:
                raise RuntimeError("native NGGP produced no valid program")
            program = max(candidates, key=lambda candidate: candidate.r)
        train_pred = np.nan_to_num(np.asarray(program.execute(X_train), dtype=float))
        test_pred = np.nan_to_num(np.asarray(program.execute(X_test), dtype=float))
        expression = str(program.sympy_expr)
        expression = re.sub(r"\bx(\d+)\b", lambda match: f"x{int(match.group(1)) - 1}", expression)
        return _result_with_affine_refit(y_train, train_pred, y_test, test_pred, expression)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--suite", nargs="+", default=None)
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--out", default="results/external_baselines_reduced/native")
    ap.add_argument("--tag", default="nggp_native")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tasks", "--max-tasks", type=int, default=None)
    ap.add_argument("--repo_root", default="external/deep-symbolic-optimization-pytorch")
    ap.add_argument("--n_samples", type=int, default=50000)
    ap.add_argument("--population_size", type=int, default=100)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--per_task_timeout_sec", type=float, default=300.0)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()
    tasks = collect_tasks(manifest=args.manifest, suites=args.suite, root=args.root, seed=args.seed, limit=args.max_tasks)
    runner = NativeNGGP(
        repo_root=args.repo_root, seed=args.seed, n_samples=args.n_samples,
        population_size=args.population_size, generations=args.generations,
    )
    out_dir = Path(args.out)
    results = run_baseline_records(
        tasks, runner, out_path=out_dir / f"{args.tag}_seed{args.seed}.json",
        method="NGGP-native",
        budget={
            "adapter": "native_dso_gp_meld",
            "repo_root": args.repo_root,
            "n_samples": args.n_samples,
            "population_size": args.population_size,
            "generations": args.generations,
            "per_task_timeout_sec": args.per_task_timeout_sec,
        },
        resume=not args.no_resume, timeout_sec=args.per_task_timeout_sec,
    )
    for name, item in results.items():
        print(f"{name:40s} status={item.get('status')} r2={item.get('r2')} expression={item.get('expression')}")


if __name__ == "__main__":
    main()
