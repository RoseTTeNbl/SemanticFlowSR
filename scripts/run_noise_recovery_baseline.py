#!/usr/bin/env python
"""Noise-recovery evaluation for symbolic-regression baselines.

The protocol follows the dataset-noise experiment used by risk-seeking DSR:
independent zero-mean Gaussian noise is added to training targets only, with
standard deviation ``noise_level * RMS(y_train)``.  The test targets remain
clean, so every record measures recovery rather than fitting noisy labels.

This is an evaluation adapter, not a claim that the selected implementation is
the original DSR model.  Method provenance is recorded in every output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semflow_sr.eval.baseline_runner import collect_tasks, run_baseline_records
from semflow_sr.eval.baselines import run_deap, run_dso, run_gplearn, run_pysr


METHODS = {
    "gplearn": run_gplearn,
    "deap": run_deap,
    "dso": run_dso,
    "pysr": run_pysr,
}


def _stable_seed(y_train: np.ndarray, *, seed: int, noise_level: float) -> int:
    digest = hashlib.sha256(np.ascontiguousarray(y_train, dtype=np.float64).tobytes()).digest()
    task_seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    level_seed = int(round(float(noise_level) * 1_000_000))
    return (int(seed) + task_seed + 1_000_003 * level_seed) % (2**31 - 1)


def _noisy_baseline(base_fn, *, noise_level: float, seed: int, kwargs: dict):
    def run(X_train, y_train, X_test, y_test):
        y_train = np.asarray(y_train, dtype=float)
        rms = float(np.sqrt(np.mean(np.square(y_train))))
        sigma = float(noise_level) * rms
        rng = np.random.default_rng(_stable_seed(y_train, seed=seed, noise_level=noise_level))
        noisy_train = y_train + rng.normal(0.0, sigma, size=y_train.shape)
        result = dict(base_fn(X_train, noisy_train, X_test, y_test, **kwargs))
        score = float(result.get("r2_affine_refit", result.get("r2", 0.0)) or 0.0)
        result.update({
            "noise_protocol": "iid_gaussian_train_target_only_clean_test",
            "noise_level_rms": float(noise_level),
            "train_target_rms": rms,
            "noise_sigma": sigma,
            "recovery_proxy_r2_095": bool(score >= 0.95),
        })
        return result

    return run


def _add_symbolic_recovery(records: dict[str, dict]) -> None:
    try:
        import sympy as sp
    except ImportError:
        sp = None
    for item in records.values():
        gt = str(item.get("ground_truth", "") or "")
        pred = str(item.get("expression", "") or "")
        if sp is None or not gt or not pred:
            item["exact_symbolic_equivalence"] = None
            continue
        try:
            item["exact_symbolic_equivalence"] = bool(sp.simplify(sp.sympify(gt) - sp.sympify(pred)) == 0)
        except Exception:
            item["exact_symbolic_equivalence"] = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(METHODS), default="gplearn")
    ap.add_argument("--manifest", default="data/benchmark_suites/benchmark_manifest.json")
    ap.add_argument("--suite", nargs="+", default=["nguyen", "constant", "livermore", "jin"])
    ap.add_argument("--root", default="data/benchmark_suites")
    ap.add_argument("--out", default="results/external_baselines_reduced/noise_recovery")
    ap.add_argument("--noise_levels", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tasks", "--max-tasks", type=int, default=None)
    ap.add_argument("--per_task_timeout_sec", type=float, default=300.0)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--population_size", type=int, default=500)
    ap.add_argument("--niterations", type=int, default=50)
    ap.add_argument("--n_samples", type=int, default=50_000)
    args = ap.parse_args()

    tasks = collect_tasks(
        manifest=args.manifest, suites=args.suite, root=args.root,
        seed=int(args.seed), limit=args.max_tasks,
    )
    base_kwargs = {
        "seed": int(args.seed),
        "generations": int(args.generations),
        "population_size": int(args.population_size),
        "niterations": int(args.niterations),
        "n_samples": int(args.n_samples),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for level in args.noise_levels:
        level_text = f"{float(level):.6g}".replace("-", "m").replace(".", "p")
        out_path = out_dir / f"{args.method}_noise{level_text}_seed{args.seed}.json"
        records = run_baseline_records(
            tasks,
            _noisy_baseline(METHODS[args.method], noise_level=float(level), seed=int(args.seed), kwargs=base_kwargs),
            out_path=out_path,
            method=f"{args.method}:noise_recovery",
            budget={
                "protocol": "DSR_dataset_noise_recovery",
                "implementation": args.method,
                "attribution": "protocol_only; not the original DSR implementation",
                "noise_level_rms": float(level),
                "clean_test_targets": True,
                "generations": int(args.generations),
                "population_size": int(args.population_size),
                "niterations": int(args.niterations),
                "n_samples": int(args.n_samples),
                "max_tasks": args.max_tasks,
                "per_task_timeout_sec": args.per_task_timeout_sec,
            },
            resume=not bool(args.no_resume),
            timeout_sec=float(args.per_task_timeout_sec),
        )
        _add_symbolic_recovery(records)
        out_path.write_text(json.dumps(records, indent=2))
        successes = sum(bool(v.get("recovery_proxy_r2_095")) for v in records.values())
        print(f"noise={level:g} tasks={len(records)} recovery_proxy={successes}/{len(records)} output={out_path}")


if __name__ == "__main__":
    main()
