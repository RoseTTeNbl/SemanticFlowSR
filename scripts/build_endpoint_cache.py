#!/usr/bin/env python3
"""Build the common endpoint-cache schema without requiring Julia.

Backends:

``supervised``
    Uses train-only known expressions exported in the task manifest.  This is
    the fastest way to test whether the reaction mechanism transfers endpoint
    geometry across tasks.  Evaluation manifests never export this field.

``gplearn``
    Runs several light tree-GP restarts and stores structurally distinct
    validation-ranked expressions.  This backend is suitable for solver
    enrichment and task-time exploration and does not use GT.

``structured``
    Samples complete DAGs directly in the active probability graph and scores
    them in one vectorized hard-execution batch.  It is GT-free, has no solver
    startup cost, and every retained mode is graph-compatible by construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def _filter_graph_compatible(solutions: list[dict], num_vars: int, graph_cfg: dict) -> list[dict]:
    """Keep only expressions representable by the active probability graph."""
    from semflow_sr.graph_flow.compiler import compile_expression
    from semflow_sr.graph_flow.spec import build_graph_spec
    from semflow_sr.sr.parser import parse_formula

    spec = build_graph_spec(int(num_vars), **graph_cfg)
    variables = [f"x{index}" for index in range(int(num_vars))]
    compatible = []
    for solution in solutions:
        try:
            expression = parse_formula(str(solution["expression"]), variables)
            if compile_expression(spec, expression) is not None:
                compatible.append(solution)
        except Exception:
            continue
    return compatible


def _r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.nan_to_num(
        np.asarray(y_pred, dtype=float).reshape(-1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    residual = float(np.sum((y_true - y_pred) ** 2))
    total = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    return max(-10.0, 1.0 - residual / (total + 1.0e-12))


def _affine_fitted_r2(train_pred, y_train, validation_pred, y_validation) -> float:
    train_pred = np.nan_to_num(np.asarray(train_pred, dtype=float).reshape(-1))
    validation_pred = np.nan_to_num(
        np.asarray(validation_pred, dtype=float).reshape(-1)
    )
    design = np.stack([train_pred, np.ones_like(train_pred)], axis=1)
    try:
        coefficient = np.linalg.lstsq(
            design, np.asarray(y_train, dtype=float).reshape(-1), rcond=None,
        )[0]
    except np.linalg.LinAlgError:
        coefficient = np.asarray([1.0, 0.0])
    prediction = coefficient[0] * validation_pred + coefficient[1]
    return _r2(y_validation, prediction)


def _program_to_expression(program: str, num_vars: int) -> str:
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    local = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "sin": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "log": sp.log,
        "abs": sp.Abs,
        "neg": lambda a: -a,
        **{f"X{index}": sp.Symbol(f"x{index}") for index in range(num_vars)},
    }
    return str(parse_expr(str(program), local_dict=local, evaluate=False))


def _run_gplearn_restarts(
    X_train,
    y_train,
    X_validation,
    y_validation,
    *,
    num_vars: int,
    generations: int,
    population_size: int,
    restarts: int,
    seed: int,
) -> list[dict]:
    from gplearn.functions import make_function
    from gplearn.genetic import SymbolicRegressor

    def protected_exp(value):
        return np.exp(np.clip(value, -10.0, 10.0))

    exp_fn = make_function(function=protected_exp, name="exp", arity=1)
    functions = ("add", "sub", "mul", "div", "sin", "cos", "sqrt", "log", exp_fn)
    solutions = []
    seen = set()
    for restart in range(max(int(restarts), 1)):
        model = SymbolicRegressor(
            population_size=int(population_size),
            generations=int(generations),
            function_set=functions,
            # The active probability graph has no free inner numeric constants;
            # scale/intercept are fitted analytically at the root.  Disabling
            # ephemeral constants keeps solver programs compilable instead of
            # spending most search mass on structures the graph cannot encode.
            const_range=None,
            parsimony_coefficient=0.001,
            tournament_size=min(20, int(population_size)),
            random_state=int(seed) + restart,
            n_jobs=1,
            verbose=0,
        )
        model.fit(X_train, y_train)
        expression = _program_to_expression(str(model._program), num_vars)
        if expression in seen:
            continue
        seen.add(expression)
        score = _affine_fitted_r2(
            model.predict(X_train), y_train,
            model.predict(X_validation), y_validation,
        )
        solutions.append({
            "expression": expression,
            "r2": float(score),
            "complexity": int(getattr(model._program, "length_", -1)),
            "restart": int(restart),
        })
    solutions.sort(key=lambda item: item["r2"], reverse=True)
    return solutions[:4]


def _run_structured_graph_search(
    X_train,
    y_train,
    X_validation,
    y_validation,
    *,
    num_vars: int,
    graph_cfg: dict,
    sample_count: int,
    canonical_count: int,
    seed: int,
) -> list[dict]:
    """Vectorized GT-free search in exactly the deployable graph grammar."""
    import torch
    from semflow_sr.graph_flow.data import (
        evaluate_candidate,
        sample_canonical_basis_choices,
        sample_structured_candidate_choices,
    )
    from semflow_sr.graph_flow.executor import (
        decode_choices,
        execute_hard_choice_batch,
    )
    from semflow_sr.graph_flow.spec import build_graph_spec

    spec = build_graph_spec(int(num_vars), **graph_cfg)
    generator = torch.Generator().manual_seed(int(seed))
    groups = []
    if int(canonical_count) > 0:
        groups.append(sample_canonical_basis_choices(
            spec, int(canonical_count), generator,
        ))
    if int(sample_count) > 0:
        groups.append(sample_structured_candidate_choices(
            spec, int(sample_count), generator,
        ))
    if not groups:
        return []
    choices = torch.unique(torch.cat(groups, dim=0), dim=0)
    train_x = torch.as_tensor(X_train, dtype=torch.float32)
    train_y = torch.as_tensor(y_train, dtype=torch.float32).flatten()
    validation_x = torch.as_tensor(X_validation, dtype=torch.float32)
    validation_y = torch.as_tensor(y_validation, dtype=torch.float32).flatten()

    # Chunking bounds memory for universal graph views while keeping the legacy
    # five-layer search almost entirely vectorized.
    scores = []
    chunk_size = 512
    y_mean = train_y.mean()
    y_centered = train_y - y_mean
    validation_total = (validation_y - validation_y.mean()).square().sum().clamp_min(1e-8)
    for begin in range(0, int(choices.shape[0]), chunk_size):
        local = choices[begin:begin + chunk_size]
        train_prediction = execute_hard_choice_batch(spec, local, train_x)
        validation_prediction = execute_hard_choice_batch(spec, local, validation_x)
        finite = torch.isfinite(train_prediction).all(dim=1) & torch.isfinite(
            validation_prediction
        ).all(dim=1)
        train_prediction = torch.nan_to_num(
            train_prediction, nan=0.0, posinf=1.0e6, neginf=-1.0e6,
        ).clamp(-1.0e6, 1.0e6)
        validation_prediction = torch.nan_to_num(
            validation_prediction, nan=0.0, posinf=1.0e6, neginf=-1.0e6,
        ).clamp(-1.0e6, 1.0e6)
        mean = train_prediction.mean(dim=1, keepdim=True)
        centered = train_prediction - mean
        denominator = centered.square().sum(dim=1).clamp_min(1e-8)
        scale = (centered * y_centered[None, :]).sum(dim=1) / denominator
        bias = y_mean - scale * mean[:, 0]
        fitted = scale[:, None] * validation_prediction + bias[:, None]
        r2 = 1.0 - (
            (fitted - validation_y[None, :]).square().sum(dim=1)
            / validation_total
        )
        variable_dependent = centered.square().mean(dim=1) > 1e-8
        r2 = torch.where(finite & variable_dependent, r2, torch.full_like(r2, -10.0))
        scores.append(r2.clamp(-10.0, 1.0))
    scores = torch.cat(scores)

    solutions = []
    seen_expression = set()
    for index in torch.argsort(scores, descending=True)[: min(96, scores.numel())].tolist():
        decoded = decode_choices(spec, choices[index].tolist())
        candidate = evaluate_candidate(
            decoded,
            spec,
            torch.cat((train_x, validation_x), dim=0),
            torch.cat((train_y, validation_y), dim=0),
            coefficient_steps=4,
        )
        expression = str(candidate.expression)
        if not candidate.valid or expression in seen_expression:
            continue
        seen_expression.add(expression)
        solutions.append({
            "expression": expression,
            "r2": float(scores[index]),
            "complexity": int(len(candidate.active_rows)),
            "choices": [int(value) for value in choices[index].tolist()],
            "provenance": "structured_graph_search",
        })
        if len(solutions) >= 4:
            break
    return solutions


def _write_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(f".json.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=("supervised", "gplearn", "structured"), required=True)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=300)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--structured-samples", type=int, default=2048)
    parser.add_argument("--canonical-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--graph-config", default="configs/train/graph_solver_reaction.yaml",
        help="Filter candidates against this graph configuration; empty disables",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.tasks_manifest)
    manifest = json.loads(manifest_path.read_text())
    task_root = manifest_path.parent
    tasks = list(manifest.get("tasks", []))
    if args.max_tasks is not None:
        tasks = tasks[: int(args.max_tasks)]
    if int(args.num_shards) <= 0 or not 0 <= int(args.shard_index) < int(args.num_shards):
        raise ValueError("require 0 <= shard-index < num-shards")
    full_task_count = len(tasks)
    tasks = [
        task for index, task in enumerate(tasks)
        if index % int(args.num_shards) == int(args.shard_index)
    ]
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    graph_cfg = None
    if str(args.graph_config).strip():
        import yaml
        graph_cfg = yaml.safe_load(Path(args.graph_config).read_text()).get("graph", {})

    started = time.perf_counter()
    completed = skipped = failed = 0
    for index, task in enumerate(tasks):
        task_id = str(task["task_id"])
        safe = task_id.replace("/", "__").replace("\\", "__")
        target = output / f"{safe}.json"
        if target.exists() and not args.no_resume:
            skipped += 1
            continue
        t0 = time.perf_counter()
        try:
            if args.backend == "supervised":
                expression = str(task.get("training_expression", "")).strip()
                if task.get("solver_role") != "reaction_train" or not expression:
                    raise ValueError("supervised backend requires a train-only expression")
                solutions = [{
                    "expression": expression,
                    "r2": 1.0,
                    "complexity": -1,
                    "provenance": "train_only_known_expression",
                }]
            elif args.backend == "gplearn":
                with np.load(task_root / task["file"]) as values:
                    solutions = _run_gplearn_restarts(
                        values["X_train"], values["y_train"],
                        values["X_validation"], values["y_validation"],
                        num_vars=int(task["num_vars"]),
                        generations=int(args.generations),
                        population_size=int(args.population_size),
                        restarts=int(args.restarts),
                        seed=int(args.seed) + index * 1009,
                    )
            else:
                if graph_cfg is None:
                    raise ValueError("structured backend requires --graph-config")
                with np.load(task_root / task["file"]) as values:
                    solutions = _run_structured_graph_search(
                        values["X_train"], values["y_train"],
                        values["X_validation"], values["y_validation"],
                        num_vars=int(task["num_vars"]),
                        graph_cfg=graph_cfg,
                        sample_count=int(args.structured_samples),
                        canonical_count=int(args.canonical_samples),
                        seed=int(args.seed) + index * 1009,
                    )
            unfiltered_count = len(solutions)
            unfiltered_solutions = list(solutions)
            if graph_cfg is not None:
                solutions = _filter_graph_compatible(
                    solutions, int(task["num_vars"]), graph_cfg,
                )
            payload = {
                "cache_schema": "semantic_flow_endpoint_cache_v1",
                "task_id": task_id,
                "num_vars": int(task["num_vars"]),
                "top_solutions": solutions,
                "best_r2": float(solutions[0]["r2"] if solutions else -1.0),
                "data_sha256": task["data_sha256"],
                "solver_role": task["solver_role"],
                "selection_split": "exported_validation",
                "solver": args.backend,
                "solver_config": {
                    "generations": int(args.generations),
                    "population_size": int(args.population_size),
                    "restarts": int(args.restarts),
                    "structured_samples": int(args.structured_samples),
                    "canonical_samples": int(args.canonical_samples),
                    "seed": int(args.seed),
                },
                "unfiltered_solution_count": int(unfiltered_count),
                "rejected_solutions": [
                    solution for solution in unfiltered_solutions
                    if solution not in solutions
                ],
                "graph_compatible_solution_count": int(len(solutions)),
                "elapsed_seconds": time.perf_counter() - t0,
            }
            _write_atomic(target, payload)
            completed += 1
            print(
                f"[{index + 1}/{len(tasks)}] {task_id} "
                f"r2={payload['best_r2']:.4f} modes={len(solutions)} "
                f"elapsed={payload['elapsed_seconds']:.2f}s",
                flush=True,
            )
        except Exception as error:
            failed += 1
            print(f"[{index + 1}/{len(tasks)}] FAIL {task_id}: {error}", flush=True)

    index_payload = {
        "cache_schema": "semantic_flow_endpoint_cache_index_v1",
        "backend": args.backend,
        "tasks": len(tasks),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "elapsed_seconds": time.perf_counter() - started,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    index_payload.update({
        "full_task_count": int(full_task_count),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
    })
    index_name = (
        "index.json" if int(args.num_shards) == 1
        else f"index.shard-{int(args.shard_index):03d}-of-{int(args.num_shards):03d}.json"
    )
    (output / index_name).write_text(json.dumps(index_payload, indent=2))
    print(json.dumps(index_payload, indent=2))


if __name__ == "__main__":
    main()
