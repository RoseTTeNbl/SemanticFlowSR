"""Task loading and cache validation shared by SLFM and RLFM."""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import torch

from ...data.symbolicgpt_subset import (
    SymbolicGPTSubsetConfig,
    generate_symbolicgpt_subset,
    load_symbolicgpt_subset_tasks,
)
from ...sr.parser import parse_formula
from ..data import (
    build_task_candidate_cache,
    sample_candidate_choices,
    sample_structured_candidate_choices,
)
from ..spec import build_graph_spec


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
            rng=random.Random(data_cfg.get("seed", seed) if split == "test" else seed),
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
    for cache, task in zip(caches, tasks[:len(caches)], strict=True):
        if cache.task_id != task.name:
            raise ValueError("Cache and evaluation task identifiers differ")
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


def _load_or_build_caches(
    tasks, split, root, reference_cfg, graph_cfg, seed, limit=None, *, allow_gt_bootstrap: bool = False,
):
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    out = []
    selected = tasks if limit is None else tasks[: int(limit)]
    shared_banks = {}
    shared_count = int(reference_cfg.get("shared_bank_size", 0))
    if shared_count > 0:
        bank_seed = int(reference_cfg.get("shared_bank_seed", 0))
        sampler = str(reference_cfg.get("candidate_sampler", "uniform"))
        for num_vars in sorted({int(task.X_train.shape[1]) for task in selected}):
            spec = build_graph_spec(num_vars, **graph_cfg)
            generator = torch.Generator().manual_seed(bank_seed + num_vars * 7919)
            shared_banks[num_vars] = (
                sample_structured_candidate_choices(spec, shared_count, generator)
                if sampler == "structured" else sample_candidate_choices(spec, shared_count, generator)
            )
    for idx, task in enumerate(selected):
        task_name = str(task.name)
        task_stem = Path(task_name).name.replace(".json", "")
        task_hash = hashlib.sha256(task_name.encode("utf-8")).hexdigest()[:12]
        path = split_dir / f"{task_stem}_{task_hash}.pt"
        legacy_path = split_dir / f"task_{idx:06d}.pt"
        x = torch.tensor(task.X_train, dtype=torch.float32)
        y = torch.tensor(task.y_train, dtype=torch.float32)
        spec = build_graph_spec(int(x.shape[1]), **graph_cfg)
        def safe_load(candidate):
            if not candidate.exists():
                return None
            try:
                return torch.load(candidate, map_location="cpu", weights_only=False)
            except (EOFError, OSError, RuntimeError):
                return None

        def atomic_save(value, destination):
            temporary = destination.with_suffix(
                destination.suffix + f".{os.getpid()}.tmp"
            )
            torch.save(value, temporary)
            temporary.replace(destination)

        cache = safe_load(path)
        if cache is None and legacy_path.exists():
            legacy = safe_load(legacy_path)
            if legacy is not None and str(getattr(legacy, "task_id", "")) == task_name:
                cache = legacy
        compatible = cache is not None and (
            str(getattr(cache, "task_id", "")) == task_name
            and tuple(cache.x.shape) == tuple(x.shape)
            and tuple(cache.y.shape) == tuple(y.shape)
            and torch.allclose(cache.x, x)
            and torch.allclose(cache.y, y)
            and cache.diagnostics.get("graph_signature") == spec.graph_signature
            and cache.diagnostics.get("cache_schema") == "graph_flow_complete_dag_v3"
            and len(cache.candidates) == int(reference_cfg.get("candidate_count", 64))
            and (
                bool(cache.diagnostics.get("bootstrap_requested", False))
                == bool(allow_gt_bootstrap and task.expression)
            )
            and (
                not allow_gt_bootstrap
                or (
                    float(cache.diagnostics.get("bootstrap_min_fitted_r2", -1.0))
                    == float(reference_cfg.get("gt_min_fitted_r2", 0.999))
                )
            )
        )
        if compatible and not path.exists():
            atomic_save(cache, path)
        if not compatible:
            bootstrap_expression = None
            if allow_gt_bootstrap and task.expression:
                try:
                    bootstrap_expression = parse_formula(
                        task.expression, [f"x{i}" for i in range(int(x.shape[1]))],
                    )
                except Exception:
                    bootstrap_expression = None
            cache = build_task_candidate_cache(
                task.name, spec, x, y,
                candidate_count=int(reference_cfg.get("candidate_count", 64)),
                candidate_choices=shared_banks.get(int(x.shape[1])),
                bootstrap_expression=bootstrap_expression,
                bootstrap_family_size=int(reference_cfg.get("gt_family_size", 8)),
                bootstrap_min_fitted_r2=float(reference_cfg.get(
                    "gt_min_fitted_r2", 0.999,
                )),
                seed=int(seed) + idx * 1009,
            )
            cache.diagnostics["ground_truth"] = task.expression or ""
            cache.diagnostics["candidate_sampler"] = str(reference_cfg.get("candidate_sampler", "uniform"))
            cache.diagnostics["bootstrap_requested"] = bool(
                allow_gt_bootstrap and task.expression
            )
            atomic_save(cache, path)
        out.append(cache)
    return out


def _ensure_dataset(data_cfg: dict) -> Path:
    root = Path(data_cfg.get("root", "data/generated/symbolicgpt_mixedvars_2000_200_200"))
    if not (root / "manifest.json").exists():
        generate_symbolicgpt_subset(SymbolicGPTSubsetConfig(
            root=root,
            train_count=int(data_cfg.get("train_count", 2000)),
            val_count=int(data_cfg.get("val_count", 200)),
            test_count=int(data_cfg.get("test_count", 200)),
            num_vars=int(data_cfg.get("num_vars_max", 5)),
            num_vars_min=int(data_cfg.get("num_vars_min", 1)),
            num_vars_max=int(data_cfg.get("num_vars_max", 5)),
            num_points=int(data_cfg.get("num_points", 100)),
            max_depth=int(data_cfg.get("max_depth", 4)),
            seed=int(data_cfg.get("seed", 20260713)),
            depth_balanced=bool(data_cfg.get("depth_balanced", False)),
        ))
    return root


def _resolve_device(value) -> torch.device:
    text = str(value)
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


__all__ = ["load_task_caches", "load_training_caches"]
