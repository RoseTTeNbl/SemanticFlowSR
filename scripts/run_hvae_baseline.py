#!/usr/bin/env python
"""Run native HVAE + EDHiE latent evolutionary search."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.eval.baseline_runner import collect_tasks, run_baseline_records
from semflow_sr.eval.baselines import _result_with_affine_refit


class NativeHVAE:
    def __init__(
        self, *, repo_root: str, checkpoint_dir: str, seed: int,
        train_expressions: int, epochs: int, latent_size: int,
        population_size: int, generations: int,
    ) -> None:
        sys.path.insert(0, str(Path(repo_root).resolve()))
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.train_expressions = int(train_expressions)
        self.epochs = int(epochs)
        self.latent_size = int(latent_size)
        self.population_size = int(population_size)
        self.generations = int(generations)

    @staticmethod
    def _materialize_expression(tokens: list[str], parameters: list[float]) -> str:
        values = iter(parameters or [])
        rendered = []
        for token in tokens:
            rendered.append(str(next(values, 1.0)) if token == "C" else str(token))
        return "".join(rendered)

    @staticmethod
    def _predict(expression: str, X: np.ndarray) -> np.ndarray:
        locals_map = {f"X_{i}": sp.Symbol(f"X_{i}") for i in range(X.shape[1])}
        expr = sp.sympify(expression, locals={**locals_map, "ln": sp.log})
        variables = [locals_map[f"X_{i}"] for i in range(X.shape[1])]
        fn = sp.lambdify(variables, expr, modules=["numpy"])
        pred = np.asarray(fn(*[X[:, i] for i in range(X.shape[1])]), dtype=float)
        if pred.ndim == 0:
            pred = np.full(X.shape[0], float(pred))
        return np.nan_to_num(pred.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)

    def __call__(self, X_train, y_train, X_test, y_test) -> dict:
        from EDHiE import EDHiE
        from SRToolkit.dataset import SRDataset
        from SRToolkit.utils import SymbolLibrary

        n_vars = int(np.asarray(X_train).shape[1])
        symbols = SymbolLibrary.from_symbol_list(
            ["+", "-", "*", "/", "sin", "cos", "exp", "log", "C"],
            num_variables=n_vars,
        )
        dataset = SRDataset(
            np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float),
            [f"X_{i}" for i in range(n_vars)], "unknown", symbols,
            max_expression_length=35, max_constants=6, success_threshold=1.0e-6,
        )
        # HVAE targets an older SRToolkit name for the same public object.
        dataset.symbol_library = symbols
        checkpoint = self.checkpoint_dir / f"hvae_native_nvars{n_vars}_latent{self.latent_size}.pt"
        results = EDHiE(
            dataset,
            size_trainset=self.train_expressions,
            max_expression_length=35,
            pretrained_params=str(checkpoint) if checkpoint.exists() else None,
            latent_size=self.latent_size,
            epochs=self.epochs,
            batch_size=32,
            save_params_to_file=None if checkpoint.exists() else str(checkpoint),
            num_runs=1,
            population_size=self.population_size,
            max_generations=self.generations,
            seed=self.seed,
            verbose=False,
        )
        if not results or not results[0].get("results"):
            raise RuntimeError("native HVAE returned no evaluated expression")
        best = results[0]["results"][0]
        expression = self._materialize_expression(list(best["expr"]), list(best.get("parameters") or []))
        train_pred = self._predict(expression, np.asarray(X_train))
        test_pred = self._predict(expression, np.asarray(X_test))
        canonical = re.sub(r"\bX_(\d+)\b", lambda match: f"x{int(match.group(1))}", expression)
        result = _result_with_affine_refit(y_train, train_pred, y_test, test_pred, canonical)
        result["native_num_evaluated"] = int(results[0].get("num_evaluated", 0))
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--suite", nargs="+", default=None)
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--out", default="results/external_baselines_reduced/native")
    ap.add_argument("--tag", default="hvae_edhie_native")
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--max_tasks", "--max-tasks", type=int, default=None)
    ap.add_argument("--repo_root", default="external/HVAE")
    ap.add_argument("--checkpoint_dir", default="results/external_baselines_reduced/checkpoints/hvae")
    ap.add_argument("--train_expressions", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--latent_size", type=int, default=24)
    ap.add_argument("--population_size", type=int, default=100)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--per_task_timeout_sec", type=float, default=600.0)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()
    tasks = collect_tasks(manifest=args.manifest, suites=args.suite, root=args.root, seed=args.seed, limit=args.max_tasks)
    runner = NativeHVAE(
        repo_root=args.repo_root, checkpoint_dir=args.checkpoint_dir, seed=args.seed,
        train_expressions=args.train_expressions, epochs=args.epochs, latent_size=args.latent_size,
        population_size=args.population_size, generations=args.generations,
    )
    out_dir = Path(args.out)
    results = run_baseline_records(
        tasks, runner, out_path=out_dir / f"{args.tag}_seed{args.seed}.json",
        method="HVAE-EDHiE-native",
        budget={
            "adapter": "native_hvae_edhie",
            "repo_root": args.repo_root,
            "train_expressions": args.train_expressions,
            "epochs": args.epochs,
            "latent_size": args.latent_size,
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
