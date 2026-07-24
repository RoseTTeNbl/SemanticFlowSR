#!/usr/bin/env python3
"""Build PySR oracle cache for all tasks in specified splits.

Run in the `pysr` conda environment after ``export_solver_tasks.py``:

    python scripts/build_solver_cache.py --tasks-manifest data/solver_tasks/manifest.json

The cache is stored at data/solver_cache/<safe_task_id>.json.
Each entry records the top PySR solutions as expression strings; expression
compilation into GraphCandidate objects happens on-demand at training time,
so the cache is independent of the graph spec.

Usage examples:
    # Build the exported training cache
    python scripts/build_solver_cache.py --niterations 150

    # Smoke test: first 20 tasks only
    python scripts/build_solver_cache.py --max_tasks 20 --niterations 40
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path


def _r2(y_true, y_pred):
    import numpy as np
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.nan_to_num(np.asarray(y_pred, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    return max(-10.0, 1.0 - ss_res / (ss_tot + 1e-12))


def _run_pysr_task(
    task_id, X_train, y_train, X_test, y_test, num_vars, niterations,
    parallelism="serial",
):
    """Run PySR on one task, return list of {expression, r2, complexity} dicts."""
    import numpy as np
    try:
        from pysr import PySRRegressor
    except ImportError:
        raise RuntimeError("PySR not available — run in the pysr conda environment")

    variable_names = [f"x{i}" for i in range(num_vars)]
    model = PySRRegressor(
        niterations=int(niterations),
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos", "exp", "sqrt", "square"],
        progress=False,
        verbosity=0,
        random_state=0,
        deterministic=str(parallelism) == "serial",
        parallelism=str(parallelism),
    )
    model.fit(X_train, y_train, variable_names=variable_names)

    solutions = []
    seen = set()

    # Extract full Pareto front if available
    if hasattr(model, "equations_") and model.equations_ is not None:
        eqs = model.equations_
        for idx in range(len(eqs)):
            try:
                expr_str = str(eqs.iloc[idx].get("sympy_format", eqs.iloc[idx].get("equation", "")))
                if not expr_str or expr_str in seen:
                    continue
                pred = np.nan_to_num(model.predict(X_test, index=idx), nan=0.0)
                r2_val = _r2(y_test, pred)
                if r2_val > 0.3:
                    seen.add(expr_str)
                    solutions.append({
                        "expression": expr_str,
                        "r2": float(r2_val),
                        "complexity": int(eqs.iloc[idx].get("complexity", -1)),
                    })
            except Exception:
                continue

    # Fallback: best single expression
    if not solutions:
        try:
            expr_str = str(model.sympy())
            if expr_str and expr_str not in seen:
                pred = np.nan_to_num(model.predict(X_test), nan=0.0)
                r2_val = _r2(y_test, pred)
                solutions.append({
                    "expression": expr_str,
                    "r2": float(r2_val),
                    "complexity": -1,
                })
        except Exception:
            pass

    solutions.sort(key=lambda s: s["r2"], reverse=True)
    return solutions[:8]  # top-8 unique structures


def main():
    ap = argparse.ArgumentParser(description="Build PySR oracle cache")
    ap.add_argument("--tasks-manifest", default="data/solver_tasks/manifest.json")
    ap.add_argument("--out", default="data/solver_cache",
                    help="Root directory for cache files")
    ap.add_argument("--niterations", type=int, default=100,
                    help="PySR niterations per task")
    ap.add_argument("--max_tasks", type=int, default=None,
                    help="Cap on tasks processed (for smoke tests)")
    ap.add_argument("--no_resume", action="store_true",
                    help="Overwrite existing cache entries")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--parallelism", choices=("serial", "multithreading"), default="serial",
    )
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    task_manifest = json.loads(Path(a.tasks_manifest).read_text())
    tasks = list(task_manifest.get("tasks", []))
    if int(a.num_shards) <= 0 or not 0 <= int(a.shard_index) < int(a.num_shards):
        raise ValueError("require 0 <= shard-index < num-shards")
    tasks = [task for index, task in enumerate(tasks)
             if index % int(a.num_shards) == int(a.shard_index)]
    if a.max_tasks is not None:
        tasks = tasks[: int(a.max_tasks)]
    task_root = Path(a.tasks_manifest).parent
    print(f"Loaded {len(tasks)} exported tasks from {a.tasks_manifest}")

    # Determine which tasks need processing
    todo = []
    n_skipped = 0
    for task in tasks:
        task_id = str(task["task_id"])
        safe_name = task_id.replace("/", "__").replace("\\", "__")
        task_path = out_dir / f"{safe_name}.json"
        if task_path.exists() and not a.no_resume:
            n_skipped += 1
            continue
        # Keep only metadata here. Loading every task array before the first
        # solver call used gigabytes of RAM and made startup look hung.
        todo.append((task_id, task_path, task))

    print(f"Skipping {n_skipped} cached tasks. Running {len(todo)} tasks.")
    if not todo:
        print("All tasks already cached.")
        return

    # Sequential processing — PySR uses its own internal Julia parallelism
    started = time.perf_counter()
    ok_count = 0
    fail_count = 0

    for step, (task_id, task_path, task_meta) in enumerate(todo):
        t0 = time.perf_counter()
        try:
            with np.load(task_root / task_meta["file"]) as values:
                X_tr = values["X_train"]
                y_tr = values["y_train"]
                X_te = values["X_validation"]
                y_te = values["y_validation"]
            num_vars = int(task_meta["num_vars"])
            solutions = _run_pysr_task(
                task_id, X_tr, y_tr, X_te, y_te, num_vars, a.niterations,
                a.parallelism,
            )
            best_r2 = solutions[0]["r2"] if solutions else -1.0
            result = {
                "task_id": task_id,
                "num_vars": num_vars,
                "top_solutions": solutions,
                "best_r2": float(best_r2),
                "n_train": int(X_tr.shape[0]),
                "n_test": int(X_te.shape[0]),
                "data_sha256": task_meta["data_sha256"],
                "solver_role": task_meta["solver_role"],
                "selection_split": "exported_validation",
                "solver": "PySR",
                "solver_config": {
                    "niterations": int(a.niterations),
                    "seed": int(a.seed),
                    "parallelism": str(a.parallelism),
                },
            }
            temporary = task_path.with_suffix(f".json.tmp.{os.getpid()}")
            temporary.write_text(json.dumps(result, indent=2))
            temporary.replace(task_path)
            ok_count += 1
            elapsed = time.perf_counter() - t0
            print(
                f"[{step+1}/{len(todo)}] OK  {task_id}  "
                f"r2={best_r2:.4f}  n_sol={len(solutions)}  {elapsed:.1f}s",
                flush=True,
            )
        except Exception as exc:
            fail_count += 1
            print(f"[{step+1}/{len(todo)}] FAIL {task_id}  {exc}", flush=True)
            traceback.print_exc()

    total_elapsed = time.perf_counter() - started
    print(
        f"\nDone: {ok_count} ok, {fail_count} failed "
        f"({n_skipped} skipped) in {total_elapsed:.1f}s"
    )

    # Write summary index
    index = {
        "tasks_manifest": str(a.tasks_manifest),
        "total_tasks": len(tasks),
        "newly_cached": ok_count,
        "previously_cached": n_skipped,
        "failed": fail_count,
        "niterations": a.niterations,
        "parallelism": str(a.parallelism),
        "shard_index": int(a.shard_index),
        "num_shards": int(a.num_shards),
    }
    index_name = (
        "index.json" if int(a.num_shards) == 1
        else f"index.shard-{int(a.shard_index):03d}-of-{int(a.num_shards):03d}.json"
    )
    (out_dir / index_name).write_text(json.dumps(index, indent=2))
    print(f"Index written to {out_dir / index_name}")


if __name__ == "__main__":
    main()
