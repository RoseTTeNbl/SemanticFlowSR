"""Shared dataset loading for the active graph-flow training paths.

This module deliberately contains no algorithm dispatch.  Reference and
solver-reaction training use it to materialize the same task caches without
depending on the historical monolithic pipeline.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch


def _load_materialized_formula_tasks(data_cfg: dict, split: str):
    """Load the fixed Nguyen/Jin/Constant/Livermore formula suites.

    These suites have no train/val partition for graph-flow pretraining. They
    are accepted only as held-out evaluation tasks and retain the canonical
    ``suite/name`` IDs used by the external-baseline snapshot.
    """
    if str(split) != "test":
        raise ValueError("materialized formula suites are evaluation-only")
    from ...data.benchmark_loader import FeynmanCSVLoader, SRTask

    root = Path(data_cfg.get("materialized_root", "data/materialized"))
    seed = int(data_cfg.get("materialized_seed", 0))
    tasks = []
    for suite in data_cfg.get("materialized_suites", ()):
        loader = FeynmanCSVLoader(root / str(suite))
        for name in loader.names():
            task = loader.load(name, seed=seed)
            tasks.append(SRTask(
                name=f"{suite}/{name}",
                X_train=task.X_train,
                y_train=task.y_train,
                X_test=task.X_test,
                y_test=task.y_test,
                expression=task.expression,
                variable_names=task.variable_names,
                metadata={**task.metadata, "suite": str(suite)},
            ))
    return tasks


def load_task_caches(
    cfg: dict,
    *,
    split: str = "train",
    limit: int | None = None,
    allow_gt_bootstrap: bool = False,
):
    """Return ``(seed, device, dataset_root, caches)`` for one dataset split."""
    from ..runner import _ensure_dataset, _load_or_build_caches, _resolve_device
    from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks

    seed = int(cfg.get("seed", 20260716))
    device = _resolve_device(cfg.get("runtime", {}).get("device", "auto"))
    data_cfg = cfg.get("data", {})
    if data_cfg.get("materialized_suites"):
        dataset_root = Path(data_cfg.get("materialized_root", "data/materialized"))
        tasks = _load_materialized_formula_tasks(data_cfg, str(split))
    else:
        dataset_root = _ensure_dataset(data_cfg)
        requested_limit = (
            limit
            if limit is not None
            else data_cfg.get(
                "train_limit" if str(split) == "train" else "test_limit"
            )
        )
        # The cache builder applies the exact post-validation limit below.
        # Reading a modest prefix here prevents an 8-task diagnostic from
        # deserializing the entire 2000-task corpus first, while leaving room
        # for invalid formulas to be filtered out.
        load_limit = (
            None if requested_limit is None else max(
                int(requested_limit) * 2, int(requested_limit) + 32,
            )
        )
        tasks = load_symbolicgpt_subset_tasks(
            dataset_root,
            splits=(str(split),),
            limit=load_limit,
            rng=random.Random(seed),
        )
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "semantic_tilt_reaction_flow")
    )
    caches = _load_or_build_caches(
        tasks,
        str(split),
        cache_root,
        cfg.get("reference", {}),
        cfg.get("graph", {}),
        seed,
        limit=(
            limit
            if limit is not None
            else cfg.get("data", {}).get(
                "train_limit" if str(split) == "train" else "test_limit"
            )
        ),
        allow_gt_bootstrap=allow_gt_bootstrap,
    )
    # Evaluation adapters need noisy-train/clean-test separation. Keep the
    # held-out tensors out of the serialized training cache and attach them to
    # the in-memory cache returned for this run.
    selected_tasks = tasks if limit is None else tasks[: int(limit)]
    for cache, task in zip(caches, selected_tasks):
        cache.eval_x = torch.tensor(task.X_test, dtype=torch.float32)
        cache.eval_y = torch.tensor(task.y_test, dtype=torch.float32)
    return seed, device, dataset_root, caches


def load_training_caches(
    cfg: dict,
    *,
    allow_gt_bootstrap: bool = False,
):
    """Backward-compatible train-split loader."""
    return load_task_caches(
        cfg, split="train", allow_gt_bootstrap=allow_gt_bootstrap,
    )


__all__ = ["load_task_caches", "load_training_caches"]
