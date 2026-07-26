"""Shared training and evaluation machinery for graph-flow algorithms."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from ..data.symbolicgpt_subset import (
    SymbolicGPTSubsetConfig,
    generate_symbolicgpt_subset,
    load_symbolicgpt_subset_tasks,
)
from . import (
    GraphState,
    GraphTaskContext,
    GraphVelocity,
    GraphVelocityConfig,
    build_graph_spec,
    causal_sphere_bridge,
    decode_graph,
    pack_graphs,
    probability_to_sphere,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from .baselines import (
    TaskAdaptationConfig,
    adapt_task_context,
    adapt_task_velocity,
    grouped_exponential_reward_weights,
    grouped_risk_seeking_weights,
    reward_weighted_sphere_flow_loss,
    layer_balanced_sphere_flow_loss,
    repeat_adapted_context,
    sample_complete_graph_targets,
    trace_coherent_sphere_flow_loss,
)
from .data import (
    build_task_candidate_cache,
    evaluate_candidate,
    endpoint_for_candidate,
    sample_candidate,
    sample_candidate_choices,
    sample_structured_candidate_choices,
    sample_sources,
    assign_family_to_sources,
    assign_nearest_family_to_sources,
)
from .compiler import compile_expression, compile_expression_family
from .executor import decode_choices, state_from_choices
from .spec import segment_sum
from ..sr.parser import parse_formula
from ..sr.ops import get_op


RLFM_ALGORITHM = "rlfm_complete_graph"
DIRECT_FISHER_FM_ALGORITHM = "direct_simplex_fisher_fm"


def _atomic_torch_save(payload: dict, path: Path) -> None:
    """Write a checkpoint without exposing a partially serialized file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _reference_checkpoint_payload(
    *, model, optimizer, model_cfg, cfg, objective_name: str,
    cache_cfg: dict, run_tag: str, initial_checkpoint: str,
    epoch: int | None = None, curve: list[dict] | None = None,
) -> dict:
    payload = {
        "algorithm": objective_name,
        "model": model.state_dict(),
        "model_config": model_cfg.__dict__,
        "graph": cfg.get("graph", {}),
        "reference": cache_cfg,
        "theta0_conditioning": "none",
        "gt_conditioning": "none_at_inference",
        "training_gt_warm_start": bool(
            objective_name == DIRECT_FISHER_FM_ALGORITHM
            or (
                objective_name == RLFM_ALGORITHM
                and int(cfg.get("train", {}).get("warm_start_epochs", 0)) > 0
            )
        ),
        "training_expert_replay": bool(
            objective_name == RLFM_ALGORITHM
            and cfg.get("train", {}).get("include_bootstrap_in_posterior", False)
        ),
        "state_parameterization": "sqrt_probability_product_sphere",
        "endpoint_law": (
            str(cfg.get("reference", {}).get(
                "training_endpoint_law", "complete_graph_reward_posterior",
            ))
            if objective_name in {RLFM_ALGORITHM, DIRECT_FISHER_FM_ALGORITHM}
            else "annealed_source_gibbs_path"
        ),
        "objective": cfg.get("objective", {}),
        "single_velocity_network": True,
        "run_tag": run_tag,
        "initial_checkpoint": initial_checkpoint or None,
    }
    if epoch is not None:
        payload["epoch"] = int(epoch)
        payload["optimizer"] = optimizer.state_dict()
        payload["train_curve"] = list(curve or ())
    return payload


def run_rlfm(cfg: dict, *, profile_only: bool = False) -> dict:
    """Run the isolated RLFM comparison baseline."""
    return _run(_algorithm_config(cfg, RLFM_ALGORITHM), profile_only=profile_only)


def run_direct_fisher_fm(cfg: dict, *, profile_only: bool = False) -> dict:
    """Train direct conditional Fisher flow matching on the graph simplex.

    Unlike RLFM this baseline uses the train-only GT endpoint family for every
    epoch and never changes the endpoint law with reward, semantic latent
    variables, or test-time adaptation.
    """
    return _run(
        _algorithm_config(cfg, DIRECT_FISHER_FM_ALGORITHM),
        profile_only=profile_only,
    )


def _active_route_signature(candidate) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(row), int(candidate.choices[int(row)]))
        for row in sorted(candidate.active_rows)
    )


def _select_distinct_family_modes(family, count: int):
    """Deterministically retain maximally distinct complete active routes."""
    unique = {}
    for candidate in family:
        unique.setdefault(_active_route_signature(candidate), candidate)
    candidates = list(unique.values())
    count = min(max(int(count), 1), len(candidates))
    if len(candidates) <= count:
        return tuple(candidates)

    signatures = [dict(_active_route_signature(candidate)) for candidate in candidates]

    def distance(left: int, right: int) -> float:
        rows = set(signatures[left]) | set(signatures[right])
        if not rows:
            return 0.0
        return sum(signatures[left].get(row) != signatures[right].get(row) for row in rows) / len(rows)

    selected = [0]
    while len(selected) < count:
        remaining = [index for index in range(len(candidates)) if index not in selected]
        selected.append(max(
            remaining,
            key=lambda index: (min(distance(index, other) for other in selected), -index),
        ))
    return tuple(candidates[index] for index in selected)


def _merge_reference_endpoint_families(
    anchors,
    expansions,
    *,
    maximum_modes: int,
):
    """Merge reliable anchors and train-only proposals by complete route.

    Equivalent GT fibers intentionally remain distinct: they teach different
    graph realizations of the same function.  Only identical active routes are
    duplicates.  Expansion candidates never displace an anchor.
    """
    unique = {}
    for candidate in (*tuple(anchors), *tuple(expansions)):
        unique.setdefault(_active_route_signature(candidate), candidate)
    family = tuple(unique.values())
    if len(family) <= int(maximum_modes):
        return family
    return _select_distinct_family_modes(family, int(maximum_modes))


def _augment_reference_endpoint_families(caches, cfg: dict) -> dict:
    """Attach optional train-only solver modes to GT reference families."""
    reference_cfg = cfg.get("reference", {})
    cache_values = reference_cfg.get("endpoint_expansion_caches", ())
    if isinstance(cache_values, (str, Path)):
        cache_values = [cache_values]
    paths = [Path(str(value)) for value in cache_values if str(value).strip()]
    if not paths:
        return {
            "enabled": False,
            "task_count": len(caches),
            "usable_task_count": sum(bool(cache.bootstrap_family) for cache in caches),
        }
    from .mainline.endpoint_population import compile_endpoint_family, load_endpoint_cache

    records = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"reference endpoint expansion cache not found: {path}")
        records.update(load_endpoint_cache(path))
    minimum_r2 = float(reference_cfg.get("endpoint_expansion_minimum_r2", 0.95))
    expansion_modes = int(reference_cfg.get("endpoint_expansion_max_modes", 2))
    maximum_modes = int(reference_cfg.get("endpoint_family_max_modes", 6))
    minimum_modes = max(int(reference_cfg.get("endpoint_family_min_modes", 1)), 1)
    allowed_roles = set(reference_cfg.get(
        "endpoint_expansion_roles", ("reaction_train", "reference_train"),
    ))
    graph_cfg = cfg.get("graph", {})
    compiled_tasks = 0
    expanded_tasks = 0
    usable_tasks = 0
    missing_tasks = 0
    rejected_role = 0
    family_sizes = []
    for cache in caches:
        anchors = tuple(cache.bootstrap_family or ())
        payload = records.get(str(cache.task_id))
        expansions = ()
        if payload is None:
            missing_tasks += 1
        elif str(payload.get("solver_role", "")) not in allowed_roles:
            rejected_role += 1
        else:
            spec = build_graph_spec(int(cache.num_vars), **graph_cfg)
            expansions = compile_endpoint_family(
                spec, payload, cache.x, cache.y,
                minimum_r2=minimum_r2,
                max_modes=expansion_modes,
            )
            compiled_tasks += int(bool(expansions))
        family = _merge_reference_endpoint_families(
            anchors, expansions, maximum_modes=maximum_modes,
        )
        if len(family) >= minimum_modes:
            usable_tasks += 1
        if len(family) > len(anchors):
            expanded_tasks += 1
        cache.bootstrap_family = family
        cache.bootstrap_candidate = family[0] if family else None
        cache.diagnostics.update({
            "reference_anchor_count": len(anchors),
            "reference_expansion_count": max(len(family) - len(anchors), 0),
            "reference_family_count": len(family),
            "reference_family_minimum_required": minimum_modes,
        })
        family_sizes.append(len(family))
    return {
        "enabled": True,
        "paths": [str(path) for path in paths],
        "task_count": len(caches),
        "record_count": len(records),
        "compiled_task_count": compiled_tasks,
        "expanded_task_count": expanded_tasks,
        "usable_task_count": usable_tasks,
        "usable_task_rate": usable_tasks / max(len(caches), 1),
        "missing_task_count": missing_tasks,
        "rejected_role_count": rejected_role,
        "mean_family_size": sum(family_sizes) / max(len(family_sizes), 1),
        "minimum_r2": minimum_r2,
        "minimum_modes": minimum_modes,
        "maximum_modes": maximum_modes,
    }


def _sample_complete_family_modes(
    family,
    count: int,
    generator: torch.Generator,
    *,
    reward_temperature: float | None = None,
):
    """Sample complete DAG modes from a task-level endpoint law.

    Sampling happens once per complete candidate, never independently per row.
    This preserves operator/argument/root correlation while removing the old
    permanent source-fingerprint route assignment.  Standard conditional FM on
    these sampled bridges learns the marginal velocity induced by this endpoint
    law through its conditional-expectation optimum.
    """
    family = tuple(family)
    if not family or int(count) <= 0:
        raise ValueError("family sampling requires candidates and a positive count")
    rewards = torch.tensor(
        [float(candidate.fitted_r2) for candidate in family],
        dtype=torch.float64,
    )
    if reward_temperature is None or float(reward_temperature) <= 0.0:
        probabilities = torch.full_like(rewards, 1.0 / len(family))
    else:
        logits = (rewards - rewards.max()) / float(reward_temperature)
        probabilities = torch.softmax(logits, dim=0)
    indices = torch.multinomial(
        probabilities.to(dtype=torch.float32),
        int(count),
        replacement=True,
        generator=generator,
    )
    return tuple(family[int(index)] for index in indices.tolist()), probabilities


def _assign_source_keyed_family_modes(
    family,
    sources: torch.Tensor,
    spec,
    *,
    reward_temperature: float | None = None,
):
    """Deterministically couple each source basin to one complete family mode.

    A deterministic ODE cannot realize a non-degenerate endpoint law when the
    same ``(q0, D)`` is assigned a fresh random endpoint on every presentation:
    the FM optimum is the route average at low time.  The source simplex already
    contains task-independent randomness, so use a stable source-local key to
    select a complete mode.  No route id is exposed to the public field.
    """
    family = tuple(family)
    if not family or int(sources.shape[0]) <= 0:
        raise ValueError("source-keyed family assignment requires sources and modes")
    rewards = torch.tensor(
        [float(candidate.fitted_r2) for candidate in family], dtype=torch.float64,
    )
    if reward_temperature is None or float(reward_temperature) <= 0.0:
        probabilities = torch.full_like(rewards, 1.0 / len(family))
    else:
        logits = (rewards - rewards.max()) / float(reward_temperature)
        probabilities = torch.softmax(logits, dim=0)

    # The first argument simplex is present in every graph shape and remains
    # part of q0.  Its log-ratio supplies a broad, reproducible source key.
    base_assignment = assign_family_to_sources(
        sources, 1_000_003, spec.row_ptr,
    ).to(torch.float64)
    quantile = (base_assignment + 0.5) / 1_000_003.0
    cumulative = probabilities.cumsum(dim=0)
    indices = torch.searchsorted(cumulative, quantile.clamp_max(1.0 - 1.0e-12))
    indices = indices.clamp_max(len(family) - 1)
    return tuple(family[int(index)] for index in indices.tolist()), probabilities


def _gt_structure_balanced_order(caches, rng: random.Random, graph_cfg: dict | None = None) -> list[int]:
    """Round-robin GT tasks by depth, operator signature, and variable count."""
    buckets: dict[tuple, list[int]] = {}
    for index, cache in enumerate(caches):
        family = tuple(getattr(cache, "bootstrap_family", ()))
        if not family:
            buckets.setdefault(("missing", (), int(cache.num_vars)), []).append(index)
            continue
        candidate = min(family, key=lambda item: len(item.active_rows))
        active = len(candidate.active_rows)
        depth = "shallow" if active <= 6 else ("medium" if active <= 8 else "deep")
        num_vars = getattr(cache, "num_vars", None)
        if num_vars is None:
            signature = ()
            var_bin = "unknown"
        else:
            spec = build_graph_spec(int(num_vars), **(graph_cfg or {}))
            decoded = decode_choices(spec, candidate.choices)
            signature = tuple(sorted({
                get_op(int(node.op_id)).name
                for node in _walk_expression(decoded.expression)
                if node.kind == "op"
            }))
            var_bin = "one" if int(num_vars) == 1 else ("few" if int(num_vars) <= 3 else "many")
        buckets.setdefault((depth, signature, var_bin), []).append(index)
    for values in buckets.values():
        rng.shuffle(values)
    order = []
    keys = sorted(buckets, key=lambda key: ({"deep": 0, "medium": 1, "shallow": 2, "missing": 3}[key[0]], key[1], key[2]))
    while any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key]:
                order.append(buckets[key].pop())
    return order


def _walk_expression(expression):
    yield expression
    for child in expression.children:
        yield from _walk_expression(child)


def _expression_structure_metrics(expression) -> dict[str, float]:
    protected = {
        "protected_div", "protected_log", "protected_sqrt",
        "protected_asin", "protected_acos",
    }
    nodes = list(_walk_expression(expression))
    operators = [node for node in nodes if node.kind == "op"]
    cancellations = 0
    protected_chains = 0
    weighted = 0.0
    for node in operators:
        op = get_op(int(node.op_id))
        weighted += float(op.cost)
        if (
            op.name in {"sub", "protected_div"}
            and len(node.children) == 2
            and node.children[0] == node.children[1]
        ):
            cancellations += 1
        for child in node.children:
            if child.kind == "op" and op.name in protected:
                protected_chains += int(get_op(int(child.op_id)).name in protected)
    return {
        "depth": float(expression.depth),
        "complexity": float(expression.complexity),
        "weighted_complexity": float(weighted),
        "protected_operator_count": float(sum(
            get_op(int(node.op_id)).name in protected for node in operators
        )),
        "protected_chain_count": float(protected_chains),
        "cancellation_count": float(cancellations),
    }


def _decoded_route_confidence(spec, probability: torch.Tensor, decoded) -> dict[str, float]:
    """Confidence of the one fiber actually selected by hard decoding.

    Scores over all graph rows are misleading because inactive rows are
    intentionally marginalized.  This records only the rows that construct the
    decoded expression, including the root, so population failures can be
    attributed to a weak joint route rather than diffuse unused graph mass.
    """
    value = torch.as_tensor(probability).float().cpu()
    margins = []
    selected = []
    nonroot_margins = []
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end]
        top = torch.topk(local, k=min(2, int(local.numel()))).values
        margin = float(top[0] - (top[1] if int(top.numel()) == 2 else 0.0))
        margins.append(margin)
        selected.append(float(local[int(decoded.choices[row])]))
        if row != spec.root_row:
            nonroot_margins.append(margin)
    return {
        "active_row_count": len(decoded.active_rows),
        "route_log_probability": float(sum(torch.log(torch.tensor(selected).clamp_min(1.0e-12)).tolist())),
        "route_mean_selected_probability": float(sum(selected) / max(len(selected), 1)),
        "route_min_margin": float(min(margins, default=0.0)),
        "route_mean_margin": float(sum(margins) / max(len(margins), 1)),
        "nonroot_route_min_margin": float(min(nonroot_margins, default=0.0)),
        "root_margin": float(margins[-1] if margins else 0.0),
    }


def _cyclic_source_indices(bank_size: int, count: int, offset: int) -> torch.Tensor:
    if int(bank_size) <= 0 or int(count) <= 0 or int(count) > int(bank_size):
        raise ValueError("source subset requires 0 < count <= bank_size")
    return torch.tensor([
        (int(offset) + index) % int(bank_size) for index in range(int(count))
    ], dtype=torch.long)


def evaluate_rlfm_checkpoint(cfg: dict) -> dict:
    return _run_eval_only(_algorithm_config(cfg, RLFM_ALGORITHM))


def evaluate_direct_fisher_fm_checkpoint(cfg: dict) -> dict:
    return _run_eval_only(_algorithm_config(cfg, DIRECT_FISHER_FM_ALGORITHM))


def _run(cfg: dict, *, profile_only: bool = False) -> dict:
    seed = int(cfg.get("seed", 20260713))
    random.seed(seed)
    torch.manual_seed(seed)
    runtime = cfg.get("runtime", {})
    torch.set_num_threads(int(runtime.get("torch_num_threads", 4)))
    device = _resolve_device(runtime.get("device", "auto"))
    data_root = _ensure_dataset(cfg.get("data", {}))
    run_tag = str(cfg.get("run_tag", f"initial_temp_seed{seed}"))
    out = Path(cfg.get("results_root", "results/graph_flow")) / run_tag
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    model_cfg = GraphVelocityConfig(**cfg.get("model", {}))
    objective_name = str(cfg["algorithm"])
    model = _make_model(objective_name, model_cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("train", {}).get("lr", 3.0e-4)))
    task_splits = {
        split: load_symbolicgpt_subset_tasks(data_root, splits=(split,), rng=random.Random(seed + idx))
        for idx, split in enumerate(("train", "val", "test"))
    }
    cache_tag = str(cfg.get("cache_tag", run_tag))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / cache_tag
    cache_cfg = cfg.get("reference", {})
    train_caches = _load_or_build_caches(
        task_splits["train"], "train", cache_root, cache_cfg, cfg.get("graph", {}), seed,
        limit=cfg.get("data", {}).get("train_limit"),
        allow_gt_bootstrap=(
            objective_name in {RLFM_ALGORITHM, DIRECT_FISHER_FM_ALGORITHM}
        ),
    )
    endpoint_expansion = _augment_reference_endpoint_families(train_caches, cfg)
    cache_summary = _cache_summary(train_caches)
    cache_summary["endpoint_expansion"] = endpoint_expansion
    (diagnostics / "candidate_cache_summary.json").write_text(json.dumps(cache_summary, indent=2))
    profile = _profile(model, optimizer, train_caches, model_cfg, cfg, device)
    (diagnostics / "profile.json").write_text(json.dumps(profile, indent=2))
    if profile_only or profile["step_p95_seconds"] > float(runtime.get("profile_step_p95_limit", 0.8)):
        return {"status": "profile_only" if profile_only else "profile_rejected", "profile": profile, "cache": cache_summary}

    # Profiling is a timing check, not hidden optimization. Restart from the
    # declared seed so formal training has exactly the reported updates.
    torch.manual_seed(seed)
    model = _make_model(objective_name, model_cfg, device)
    initial_checkpoint = str(cfg.get("train", {}).get("initial_checkpoint", "")).strip()
    if initial_checkpoint:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        if str(initial.get("algorithm")) != objective_name:
            raise ValueError(
                f"initial checkpoint algorithm {initial.get('algorithm')!r} does not match {objective_name!r}"
            )
        _load_graph_state_compat(model, initial["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("train", {}).get("lr", 3.0e-4)))
    on_policy_summary = None
    if (
        objective_name == RLFM_ALGORITHM
        and str(cfg.get("train", {}).get("posterior_candidate_source", "cache")) == "on_policy"
    ):
        on_policy_summary = _collect_on_policy_candidates(
            model, train_caches, model_cfg, cfg, device, seed=seed + 12_000,
        )
        (diagnostics / "on_policy_candidates.json").write_text(json.dumps(on_policy_summary, indent=2))

    curve = []
    best_relative_fisher = float("inf")
    epochs = int(cfg.get("train", {}).get("epochs", 3))
    task_batch = int(cfg.get("train", {}).get("task_batch_size", 8))
    sources_per_task = int(cfg.get("train", {}).get("sources_per_task", 4))
    rng = random.Random(seed + 400)
    started = time.perf_counter()
    global_step = 0
    for epoch in range(epochs):
        cfg.setdefault("train", {})["_current_epoch"] = int(epoch)
        warm_start_epochs = int(cfg.get("train", {}).get("warm_start_epochs", 0))
        if objective_name == RLFM_ALGORITHM and epoch == warm_start_epochs and epoch > 0:
            refine_lr = float(cfg.get("train", {}).get("refine_lr", cfg.get("train", {}).get("lr", 3.0e-4)))
            if bool(cfg.get("train", {}).get("reset_optimizer_at_refinement", False)):
                optimizer = torch.optim.AdamW(model.parameters(), lr=refine_lr)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = refine_lr
        if (
            (
                objective_name == DIRECT_FISHER_FM_ALGORITHM
                or (objective_name == RLFM_ALGORITHM and epoch < warm_start_epochs)
            )
            and str(cfg.get("train", {}).get("task_sampling", "random")) == "gt_structure_balanced"
        ):
            order = _gt_structure_balanced_order(
                train_caches, rng, cfg.get("graph", {}),
            )
        else:
            order = list(range(len(train_caches)))
            rng.shuffle(order)
        metrics = []
        model.train()
        for begin in range(0, len(order), task_batch):
            cfg.setdefault("train", {})["_current_step"] = int(global_step)
            caches = [train_caches[idx] for idx in order[begin:begin + task_batch]]
            phase = (
                "gt_warm_start"
                if (
                    objective_name == DIRECT_FISHER_FM_ALGORITHM
                    or (objective_name == RLFM_ALGORITHM and epoch < warm_start_epochs)
                )
                else "reward_posterior"
            )
            loss, batch_metrics = _training_step(
                model, optimizer, caches, model_cfg, cfg, device, rng, sources_per_task=sources_per_task,
                phase=phase,
            )
            metrics.append(batch_metrics | {"loss": float(loss)})
            global_step += 1
        row = {"epoch": epoch + 1, **_mean_dict(metrics), "elapsed_seconds": time.perf_counter() - started}
        curve.append(row)
        print(json.dumps(row), flush=True)
        (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
        checkpoint_every = max(int(cfg.get("train", {}).get("checkpoint_every", 1)), 1)
        if (epoch + 1) % checkpoint_every == 0:
            epoch_payload = _reference_checkpoint_payload(
                model=model, optimizer=optimizer, model_cfg=model_cfg, cfg=cfg,
                objective_name=objective_name, cache_cfg=cache_cfg,
                run_tag=run_tag, initial_checkpoint=initial_checkpoint,
                epoch=epoch + 1, curve=curve,
            )
            checkpoint_dir = out / "checkpoints"
            if bool(cfg.get("train", {}).get("retain_epoch_checkpoints", True)):
                _atomic_torch_save(
                    epoch_payload, checkpoint_dir / f"epoch_{epoch + 1:03d}.pt",
                )
            _atomic_torch_save(epoch_payload, checkpoint_dir / "latest.pt")
            current_relative = float(row.get("relative_fisher_loss", float("inf")))
            if current_relative < best_relative_fisher:
                best_relative_fisher = current_relative
                best_payload = dict(epoch_payload)
                best_payload["selection_metric"] = "relative_fisher_loss"
                best_payload["selection_value"] = best_relative_fisher
                _atomic_torch_save(
                    best_payload, checkpoint_dir / "best_relative_fisher.pt",
                )
        reject_after = int(cfg.get("train", {}).get("reject_after_epoch", 0))
        reject_above = float(cfg.get("train", {}).get("reject_relative_loss_above", float("inf")))
        if reject_after > 0 and epoch + 1 >= reject_after and row["relative_fisher_loss"] > reject_above:
            rejection = {
                "status": "training_rejected",
                "reason": "relative_fisher_loss_above_zero_field_gate",
                "epoch": epoch + 1,
                "relative_fisher_loss": row["relative_fisher_loss"],
                "threshold": reject_above,
            }
            (diagnostics / "training_rejected.json").write_text(json.dumps(rejection, indent=2))
            return rejection | {"out": str(out), "profile": profile}

    training_seconds = time.perf_counter() - started

    promoted_training_checkpoint = None
    best_training_path = out / "checkpoints" / "best_relative_fisher.pt"
    if (
        bool(cfg.get("train", {}).get("promote_best_checkpoint", False))
        and best_training_path.exists()
    ):
        best_training = torch.load(
            best_training_path, map_location="cpu", weights_only=False,
        )
        _load_graph_state_compat(model, best_training["model"])
        promoted_training_checkpoint = str(best_training_path)

    checkpoint = _reference_checkpoint_payload(
        model=model, optimizer=optimizer, model_cfg=model_cfg, cfg=cfg,
        objective_name=objective_name, cache_cfg=cache_cfg, run_tag=run_tag,
        initial_checkpoint=initial_checkpoint,
    )
    _atomic_torch_save(checkpoint, out / "reference_flow.pt")
    train_diagnostic = None
    train_diagnostic_tasks = int(cfg.get("eval", {}).get("train_diagnostic_tasks", 0))
    if train_diagnostic_tasks > 0:
        train_rng = random.Random(seed + 14_000)
        diagnostic_caches = train_rng.sample(
            train_caches, min(train_diagnostic_tasks, len(train_caches)),
        )
        train_eval = evaluate(
            model,
            diagnostic_caches,
            model_cfg,
            cfg,
            device,
            seed=seed + 15_000,
            progress_path=diagnostics / "train_eval_progress.json",
        )
        train_diagnostic = train_eval["summary"]
        with (diagnostics / "train_samples.jsonl").open("w") as handle:
            for row in train_eval["samples"]:
                handle.write(json.dumps(row) + "\n")
    eval_caches = _load_or_build_caches(
        task_splits["test"], "test", cache_root, cache_cfg, cfg.get("graph", {}), seed + 10_000,
        limit=cfg.get("data", {}).get("test_limit"), allow_gt_bootstrap=False,
    )
    evaluation = evaluate(
        model, eval_caches, model_cfg, cfg, device, seed=seed + 20_000,
        progress_path=diagnostics / "eval_progress.json",
    )
    summary = evaluation["summary"] | {
        "training_seconds": training_seconds,
        "promoted_training_checkpoint": promoted_training_checkpoint,
        "best_training_relative_fisher": best_relative_fisher,
        "profile": profile,
        "candidate_cache": cache_summary,
    }
    if train_diagnostic is not None:
        summary["train_diagnostic"] = train_diagnostic
    if on_policy_summary is not None:
        summary["on_policy_candidates"] = on_policy_summary
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "samples.jsonl").open("w") as handle:
        for row in evaluation["samples"]:
            handle.write(json.dumps(row) + "\n")
    return {"status": "complete", "out": str(out), "summary": summary}


def _run_eval_only(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 20260713))
    runtime = cfg.get("runtime", {})
    device = _resolve_device(runtime.get("device", "auto"))
    data_root = _ensure_dataset(cfg.get("data", {}))
    run_tag = str(cfg.get("run_tag", f"initial_temp_seed{seed}"))
    out = Path(cfg.get("results_root", "results/graph_flow")) / run_tag
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    checkpoint_override = str(cfg.get("eval", {}).get("checkpoint", "")).strip()
    checkpoint_path = Path(checkpoint_override) if checkpoint_override else out / "reference_flow.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"reference checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = GraphVelocityConfig(**checkpoint["model_config"])
    objective_name = str(checkpoint.get("algorithm", cfg["algorithm"]))
    if objective_name != str(cfg["algorithm"]):
        raise ValueError(f"checkpoint algorithm {objective_name!r} does not match entry {cfg['algorithm']!r}")
    model = _make_model(objective_name, model_cfg, device)
    _load_graph_state_compat(model, checkpoint["model"])
    tasks = load_symbolicgpt_subset_tasks(data_root, splits=("test",), rng=random.Random(seed + 2))
    cache_tag = str(cfg.get("cache_tag", run_tag))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / cache_tag
    caches = _load_or_build_caches(
        tasks, "test", cache_root, cfg.get("reference", {}), cfg.get("graph", {}), seed + 10_000,
        limit=cfg.get("data", {}).get("test_limit"), allow_gt_bootstrap=False,
    )
    evaluation = evaluate(
        model, caches, model_cfg, cfg, device, seed=seed + 20_000,
        progress_path=diagnostics / "eval_progress.json",
    )
    summary = evaluation["summary"] | {"test_candidate_cache": _cache_summary(caches)}
    profile_path = diagnostics / "profile.json"
    train_cache_path = diagnostics / "candidate_cache_summary.json"
    train_curve_path = diagnostics / "train_curve.json"
    if profile_path.exists():
        summary["profile"] = json.loads(profile_path.read_text())
    if train_cache_path.exists():
        summary["train_candidate_cache"] = json.loads(train_cache_path.read_text())
    if train_curve_path.exists():
        curve = json.loads(train_curve_path.read_text())
        summary["train_last_epoch"] = curve[-1] if curve else {}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "samples.jsonl").open("w") as handle:
        for row in evaluation["samples"]:
            handle.write(json.dumps(row) + "\n")
    return {"status": "complete", "out": str(out), "summary": summary}


def _training_step(model, optimizer, caches, model_cfg, cfg, device, rng, *, sources_per_task: int, phase: str = "reward_posterior"):
    objective_name = str(cfg["algorithm"])
    if objective_name not in {RLFM_ALGORITHM, DIRECT_FISHER_FM_ALGORITHM}:
        raise ValueError(f"unknown graph-flow objective: {objective_name}")
    if not caches:
        raise ValueError("RLFM training step requires at least one task")
    micro_size = max(1, int(cfg.get("train", {}).get("task_microbatch_size", len(caches))))
    optimizer.zero_grad(set_to_none=True)
    metric_sum: dict[str, float] = {}
    total_loss = 0.0
    total_tasks = len(caches)
    contributing_tasks = 0
    shared_t = _sample_bridge_time(rng, cfg.get("train", {}))
    for begin in range(0, total_tasks, micro_size):
        micro = caches[begin:begin + micro_size]
        loss, metrics = _rlfm_microbatch_loss(
            model, micro, model_cfg, cfg, device, rng,
            sources_per_task=sources_per_task, t=shared_t, phase=phase,
        )
        if loss is None:
            continue
        supported = int(metrics.pop("supported_task_count"))
        fraction = supported / total_tasks
        (loss * fraction).backward()
        contributing_tasks += supported
        total_loss += float(loss.detach().cpu()) * fraction
        for key, value in metrics.items():
            metric_sum[key] = metric_sum.get(key, 0.0) + float(value) * fraction
    if contributing_tasks > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("train", {}).get("grad_clip", 1.0)))
        optimizer.step()
    support_fraction = contributing_tasks / total_tasks
    if support_fraction > 0.0:
        metric_sum = {
            key: value / support_fraction for key, value in metric_sum.items()
        }
        total_loss /= support_fraction
    metric_sum["supported_task_fraction"] = support_fraction
    return total_loss, metric_sum


def _sample_bridge_time(rng: random.Random, train_cfg: dict) -> float:
    """Sample generation time with explicit source/low-time probability mass.

    Uniform continuous sampling assigns zero probability to the common source
    state.  Then target information is already visible in almost every bridge
    state and a conditional model can minimize FM loss as an unconditional
    denoiser.  A source atom teaches ``D`` and the smooth source fingerprint to
    choose a complete family basin before route evidence appears.
    """
    strata = train_cfg.get("time_strata", ())
    if strata:
        index = int(train_cfg.get("_current_step", 0)) % len(strata)
        lower, upper = (float(value) for value in strata[index])
        if not (0.0 <= lower <= upper <= 1.0):
            raise ValueError("every bridge time stratum must satisfy 0 <= lower <= upper <= 1")
        return lower if lower == upper else lower + (upper - lower) * rng.random()

    source_mass = float(train_cfg.get("source_time_mass", 0.25))
    low_mass = float(train_cfg.get("low_time_mass", 0.25))
    epoch = int(train_cfg.get("_current_epoch", 0))
    elapsed = 0
    for stage in train_cfg.get("time_curriculum", ()):
        elapsed += int(stage.get("epochs", 0))
        if epoch < elapsed:
            source_mass = float(stage.get("source_time_mass", source_mass))
            low_mass = float(stage.get("low_time_mass", low_mass))
            break
    low_max = float(train_cfg.get("low_time_max", 0.10))
    if source_mass < 0.0 or low_mass < 0.0 or source_mass + low_mass > 1.0:
        raise ValueError("source_time_mass and low_time_mass must be non-negative and sum to <= 1")
    draw = rng.random()
    if draw < source_mass:
        return 0.0
    if draw < source_mass + low_mass:
        return low_max * rng.random()
    return low_max + (1.0 - low_max) * rng.random()


def _rlfm_microbatch_loss(
    model, caches, model_cfg, cfg, device, rng, *, sources_per_task: int, t: float, phase: str,
):
    selected = []
    graph_groups = []
    rewards = []
    family_mode_counts = []
    family_endpoint_entropies = []
    sampled_family_modes = []
    posterior_mode = str(cfg.get("train", {}).get("target_mode", "complete_posterior"))
    bootstrap_count = 0
    supported_tasks = 0
    source_banks: dict[str, torch.Tensor] = {}
    source_bank_size = max(
        int(sources_per_task),
        int(cfg.get("reference", {}).get("shared_bank_size", sources_per_task)),
    )
    shared_bank_seed = int(cfg.get("reference", {}).get("shared_bank_seed", 0))
    source_bank_offset = rng.randrange(source_bank_size)
    source_indices = _cyclic_source_indices(
        source_bank_size, int(sources_per_task), source_bank_offset,
    )
    for task_group, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        bank_key = str(spec.graph_signature)
        if bank_key not in source_banks:
            digest = hashlib.sha256(bank_key.encode("utf-8")).digest()
            offset = int.from_bytes(digest[:4], "little")
            bank_generator = torch.Generator().manual_seed(
                (shared_bank_seed + offset) % (2**63 - 1),
            )
            source_banks[bank_key] = sample_sources(
                spec, source_bank_size, bank_generator,
            )
        count = int(sources_per_task)
        sources = source_banks[bank_key].index_select(0, source_indices).clone()
        generator = torch.Generator().manual_seed(rng.randrange(0, 2**31 - 1))
        bootstrap = getattr(cache, "bootstrap_candidate", None)
        bootstrap_family = tuple(getattr(cache, "bootstrap_family", ()))
        endpoint_law = str(
            cfg.get("reference", {}).get(
                "training_endpoint_law", "family_marginal",
            )
        )
        if phase == "gt_warm_start" and endpoint_law == "canonical_causal":
            if bootstrap is None:
                continue
            candidates = [bootstrap] * count
            family_mode_counts.append(1)
            family_endpoint_entropies.append(0.0)
            sampled_family_modes.append(1)
            bootstrap_count += count
        elif phase == "gt_warm_start" and bootstrap_family:
            requested_modes = max(
                1,
                int(cfg.get("reference", {}).get("training_family_modes", 2)),
            )
            mode_count = min(requested_modes, len(bootstrap_family))
            family_modes = _select_distinct_family_modes(
                bootstrap_family, mode_count,
            )
            if endpoint_law not in {"family_marginal", "source_keyed_family"}:
                raise ValueError(
                    "Stage-0 GT reference only supports a complete-family "
                    f"marginal endpoint law, got {endpoint_law!r}"
                )
            family_temperature = cfg.get("reference", {}).get(
                "family_reward_temperature", None,
            )
            if endpoint_law == "source_keyed_family":
                candidates, family_probability = _assign_source_keyed_family_modes(
                    family_modes, sources, spec,
                    reward_temperature=family_temperature,
                )
            else:
                candidates, family_probability = _sample_complete_family_modes(
                    family_modes, count, generator,
                    reward_temperature=family_temperature,
                )
            family_mode_counts.append(len(family_modes))
            family_endpoint_entropies.append(float(
                -(family_probability * family_probability.clamp_min(1.0e-12).log()).sum()
            ))
            sampled_family_modes.append(len({
                _active_route_signature(candidate) for candidate in candidates
            }))
            bootstrap_count += count
        elif phase == "gt_warm_start" and bootstrap is not None:
            candidates = [bootstrap] * count
            bootstrap_count += count
        elif phase == "gt_warm_start":
            continue
        elif posterior_mode == "complete_posterior":
            source_name = str(cfg.get("train", {}).get("posterior_candidate_source", "cache"))
            posterior_candidates = (
                list(getattr(cache, "on_policy_candidates", ()))
                if source_name == "on_policy" else list(cache.candidates)
            )
            if not posterior_candidates:
                posterior_candidates = list(cache.candidates)
            if bool(cfg.get("train", {}).get("include_bootstrap_in_posterior", False)) and bootstrap is not None:
                posterior_candidates.append(bootstrap)
            candidate_ids = sample_complete_graph_targets(
                torch.tensor([item.fitted_r2 for item in posterior_candidates]),
                count,
                generator,
                top_fraction=float(cfg.get("train", {}).get("posterior_top_fraction", 0.1)),
                temperature=float(cfg.get("train", {}).get("posterior_temperature", 0.1)),
                minimum_reward=float(cfg.get("train", {}).get("posterior_min_reward", 0.95)),
            )
            if int(candidate_ids.numel()) == 0:
                continue
            candidates = [posterior_candidates[int(idx)] for idx in candidate_ids.tolist()]
            bootstrap_count += sum(candidate is bootstrap for candidate in candidates)
        else:
            candidate_ids = torch.randint(len(cache.candidates), (count,), generator=generator)
            candidates = [cache.candidates[int(idx)] for idx in candidate_ids.tolist()]
        supported_tasks += 1
        for source, candidate in zip(sources, candidates):
            target, active = endpoint_for_candidate(
                spec, source, candidate,
                epsilon=float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1)),
            )
            selected.append((cache, spec, source, target, active, candidate))
            graph_groups.append(task_group)
            rewards.append(float(candidate.fitted_r2))
    if not selected:
        return None, {}
    batch = pack_graphs([row[1] for row in selected], device=device)
    p0 = torch.cat([row[2] for row in selected]).to(device)
    p1 = torch.cat([row[3] for row in selected]).to(device)
    active = torch.cat([row[4] for row in selected]).to(device)
    task_context = GraphTaskContext.from_tasks(
        [cache.x for cache in caches], [cache.y for cache in caches],
        probe_count=model_cfg.probe_count,
    ).to(device)
    task_context = model.encode_task_context(task_context)
    group_tensor = torch.tensor(graph_groups, device=device, dtype=torch.long)
    context = task_context.index_select(group_tensor)
    bridge_name = str(
        cfg.get("reference", {}).get("training_bridge", "simultaneous")
    )
    if bridge_name in {
        "causal_top_down", "causal_bottom_up", "causal_bidirectional",
    }:
        causal_order = {
            "causal_top_down": "top_down",
            "causal_bottom_up": "bottom_up",
            "causal_bidirectional": "bidirectional",
        }[bridge_name]
        sphere_t, target, frontier, row_progress = causal_sphere_bridge(
            batch, p0, p1, active, t, order=causal_order,
        )
        loss_active = frontier
    elif bridge_name in {"simultaneous", "fisher_geodesic"}:
        sphere_t, target = sphere_bridge(batch, p0, p1, t)
        frontier = active
        row_progress = active.to(p0.dtype) * float(t)
        loss_active = active
    else:
        raise ValueError(f"unknown reference training bridge: {bridge_name!r}")
    prediction = model.forward_sphere(batch, sphere_t, context, t)
    reward_tensor = torch.tensor(rewards, device=device, dtype=prediction.dtype)
    if phase == "gt_warm_start" or posterior_mode == "complete_posterior":
        # Reward has already changed the complete target law. Multiplying the
        # regression again would double-count it and reintroduce row averaging.
        weights = torch.ones_like(reward_tensor)
    elif str(cfg.get("train", {}).get("reward_mode", "exponential")) == "risk_seeking":
        weights = grouped_risk_seeking_weights(
            reward_tensor, group_tensor,
            top_fraction=float(cfg.get("train", {}).get("risk_top_fraction", 0.25)),
        )
    else:
        weights = grouped_exponential_reward_weights(
            reward_tensor, group_tensor,
            alpha=float(cfg.get("train", {}).get("reward_alpha", 0.0)),
            max_weight=float(cfg.get("train", {}).get("reward_weight_max", 20.0)),
        )
    active_risk = str(cfg.get("train", {}).get("active_risk", "trace"))
    if active_risk == "trace":
        loss, metrics = trace_coherent_sphere_flow_loss(
            batch, prediction, target, loss_active,
            sample_weight=weights,
            risk_temperature=float(cfg.get("train", {}).get("trace_risk_temperature", 0.1)),
            inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
        )
    elif active_risk == "layer_balanced":
        loss, metrics = layer_balanced_sphere_flow_loss(
            batch, prediction, target, loss_active,
            sample_weight=weights,
            inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
        )
    elif active_risk in {"row_mean", "mean"}:
        loss, metrics = reward_weighted_sphere_flow_loss(
            batch, prediction, target, loss_active,
            sample_weight=weights,
            inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
        )
    else:
        raise ValueError(f"unknown active_risk: {active_risk!r}")
    condition_weight = float(cfg.get("train", {}).get("condition_margin_weight", 0.0))
    condition_margin = float(cfg.get("train", {}).get("condition_margin", 0.0))
    condition_loss = prediction.sum() * 0.0
    condition_gap = 0.0
    condition_diagnostic = bool(
        cfg.get("train", {}).get("condition_diagnostic", False)
    )
    if (
        (condition_weight > 0.0 and condition_margin > 0.0) or condition_diagnostic
    ) and len(caches) > 1:
        # Use the same source/target bridges and only permute D.  This teaches
        # the existing conditional field to react to the task, without adding a
        # planner, route input, or a second network.
        shuffled_context = _shuffle_context_like(
            context, caches, graph_groups, probe_count=model_cfg.probe_count,
        )
        shuffled_prediction = model.forward_sphere(batch, sphere_t, shuffled_context, t)
        correct_graph_loss = _per_graph_bridge_loss(
            batch, prediction, target, loss_active,
            inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
        )
        shuffled_graph_loss = _per_graph_bridge_loss(
            batch, shuffled_prediction, target, loss_active,
            inactive_weight=float(cfg.get("train", {}).get("inactive_weight", 0.05)),
        )
        condition_loss = torch.relu(
            condition_margin + correct_graph_loss - shuffled_graph_loss
        ).mean()
        condition_gap = float((shuffled_graph_loss - correct_graph_loss).mean().detach().cpu())
        if condition_weight > 0.0:
            loss = loss + condition_weight * condition_loss
    metrics.update({
        "sample_reward_mean": float(reward_tensor.mean().detach().cpu()),
        "sample_reward_max": float(reward_tensor.max().detach().cpu()),
        "sample_success_rate": float((reward_tensor > 0.95).float().mean().detach().cpu()),
        "bootstrap_target_fraction": float(bootstrap_count / max(len(selected), 1)),
        "complete_posterior_target": float(posterior_mode == "complete_posterior" and phase != "gt_warm_start"),
        "supported_task_count": float(supported_tasks),
        "condition_margin_loss": float(condition_loss.detach().cpu()),
        "condition_bridge_gap": condition_gap,
        "source_bank_offset": float(source_bank_offset),
        "family_mode_count": float(
            sum(family_mode_counts) / max(len(family_mode_counts), 1)
        ),
        "family_endpoint_entropy": float(
            sum(family_endpoint_entropies) / max(len(family_endpoint_entropies), 1)
        ),
        "sampled_family_mode_count": float(
            sum(sampled_family_modes) / max(len(sampled_family_modes), 1)
        ),
        "causal_bridge": float(bridge_name.startswith("causal_")),
        "causal_bottom_up": float(bridge_name == "causal_bottom_up"),
        "causal_bidirectional": float(bridge_name == "causal_bidirectional"),
        "frontier_row_fraction": float(frontier.float().mean().detach().cpu()),
        "frontier_root_fraction": float(
            (
                (frontier & batch.row_is_root).float().sum()
                / frontier.float().sum().clamp_min(1.0)
            ).detach().cpu()
        ),
        "frontier_layer_mean": float(
            (
                batch.row_layer.to(prediction.dtype)[frontier].mean()
                if bool(frontier.any()) else prediction.new_tensor(-1.0)
            ).detach().cpu()
        ),
        "completed_route_row_fraction": float(
            (
                ((row_progress >= 1.0) & active).float().sum()
                / active.float().sum().clamp_min(1.0)
            ).detach().cpu()
        ),
    })
    low_max = float(cfg.get("train", {}).get("low_time_max", 0.10))
    time_bin = "source" if float(t) == 0.0 else ("low" if float(t) <= low_max else "mid_high")
    metrics[f"{time_bin}_relative_fisher_loss"] = metrics["relative_fisher_loss"]
    metrics[f"{time_bin}_active_loss"] = metrics["active_loss"]
    metrics[f"{time_bin}_inactive_loss"] = metrics["inactive_loss"]
    metrics.update(_depth_time_bridge_metrics(
        batch, prediction, target, active,
        supervised_active=loss_active, time_bin=time_bin,
    ))
    return loss, metrics


def _depth_time_bridge_metrics(
    batch, prediction, target, active, *, supervised_active=None, time_bin: str,
):
    """Report relative Fisher error by complete-route depth and time bin."""
    row_error = segment_sum(
        (prediction - target).square(), batch.edge_row, batch.num_rows,
    )
    row_target = segment_sum(target.square(), batch.edge_row, batch.num_rows)
    active = torch.as_tensor(active, device=row_error.device, dtype=torch.bool)
    supervised = (
        active if supervised_active is None else torch.as_tensor(
            supervised_active, device=row_error.device, dtype=torch.bool,
        )
    )
    graph_active = segment_sum(
        active.to(row_error.dtype), batch.row_graph, batch.num_graphs,
    )
    labels = {
        "shallow": graph_active <= 6,
        "medium": (graph_active > 6) & (graph_active <= 8),
        "deep": graph_active > 8,
    }
    metrics = {}
    for label, graph_mask in labels.items():
        row_mask = supervised & graph_mask[batch.row_graph]
        count = int(graph_mask.sum().item())
        metrics[f"{label}_graph_fraction"] = count / max(batch.num_graphs, 1)
        if count:
            relative = row_error[row_mask].sum() / row_target[row_mask].sum().clamp_min(1.0e-8)
            value = float(relative.detach().cpu())
            metrics[f"{label}_relative_fisher_loss"] = value
            metrics[f"{label}_{time_bin}_relative_fisher_loss"] = value
    return metrics


def _per_graph_bridge_loss(batch, prediction, target, active, *, inactive_weight: float):
    """Row-balanced complete-bridge loss retained per packed graph."""
    row_error = segment_sum(
        4.0 * (prediction - target).square(), batch.edge_row, batch.num_rows,
    )
    active = torch.as_tensor(active, device=row_error.device, dtype=torch.bool)
    active_sum = segment_sum(
        row_error * active, batch.row_graph, batch.num_graphs,
    )
    active_count = segment_sum(
        active.to(row_error.dtype), batch.row_graph, batch.num_graphs,
    )
    inactive_sum = segment_sum(
        row_error * (~active), batch.row_graph, batch.num_graphs,
    )
    inactive_count = segment_sum(
        (~active).to(row_error.dtype), batch.row_graph, batch.num_graphs,
    )
    return active_sum / active_count.clamp_min(1.0) + float(inactive_weight) * (
        inactive_sum / inactive_count.clamp_min(1.0)
    )


def _shuffle_context_like(context, caches, graph_groups, *, probe_count: int):
    """Swap task observations without changing packed graph/context shapes."""
    batch_size = len(graph_groups)
    probes = int(context.probe_x.shape[1])
    max_vars = int(context.probe_x.shape[2])
    max_points = int(context.set_x.shape[1])
    probe_x = torch.zeros_like(context.probe_x)
    probe_y = torch.zeros_like(context.probe_y)
    variable_mask = torch.zeros_like(context.variable_mask)
    set_x = torch.zeros_like(context.set_x)
    set_y = torch.zeros_like(context.set_y)
    point_mask = torch.zeros_like(context.point_mask)
    for index, group in enumerate(graph_groups):
        cache = caches[(int(group) + 1) % len(caches)]
        x = torch.as_tensor(cache.x, dtype=set_x.dtype, device=set_x.device)
        y = torch.as_tensor(cache.y, dtype=set_y.dtype, device=set_y.device).flatten()
        points = min(int(x.shape[0]), max_points)
        variables = min(int(x.shape[1]), max_vars)
        set_x[index, :points, :variables] = x[:points, :variables]
        set_y[index, :points] = y[:points]
        point_mask[index, :points] = True
        variable_mask[index, :variables] = True
        picks = torch.linspace(0, points - 1, probes, device=set_x.device).round().long()
        probe_x[index, :, :variables] = x[picks, :variables]
        probe_y[index] = y[picks]
    return GraphTaskContext(
        probe_x=probe_x,
        probe_y=probe_y,
        variable_mask=variable_mask,
        set_x=set_x,
        set_y=set_y,
        point_mask=point_mask,
    ).to(context.probe_x.device)


@torch.no_grad()
def _collect_on_policy_candidates(model, caches, model_cfg, cfg, device, *, seed: int) -> dict:
    """Collect task-conditioned complete DAGs from the current RLFM field once."""
    model.eval()
    particles = int(cfg.get("train", {}).get("on_policy_particles", 8))
    steps = int(cfg.get("train", {}).get("on_policy_ode_steps", 4))
    task_batch = int(cfg.get("train", {}).get("on_policy_task_batch_size", 8))
    generator = torch.Generator().manual_seed(int(seed))
    all_candidates = []
    for begin in range(0, len(caches), task_batch):
        chunk = caches[begin:begin + task_batch]
        specs = []
        owners = []
        sources = []
        xs = []
        ys = []
        for owner, cache in enumerate(chunk):
            spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
            local_sources = sample_sources(spec, particles, generator)
            for source in local_sources:
                specs.append(spec)
                owners.append(owner)
                sources.append(source)
                xs.append(cache.x)
                ys.append(cache.y)
        batch = pack_graphs(specs, device=device)
        sphere = probability_to_sphere(batch, torch.cat(sources).to(device))
        context = GraphTaskContext.from_tasks(xs, ys, probe_count=model_cfg.probe_count).to(device)
        context = model.encode_task_context(context)
        for step in range(steps):
            t = step / max(steps, 1)
            sphere = sphere_rk2_step(
                batch,
                sphere,
                lambda state, tt: model.forward_sphere(batch, state, context, tt),
                t,
                1.0 / max(steps, 1),
            )
        probability = sphere_to_probability(batch, sphere)
        per_task: list[list] = [[] for _ in chunk]
        seen: list[set[tuple[int, ...]]] = [set() for _ in chunk]
        for graph_id, owner in enumerate(owners):
            edge_begin = int(batch.graph_edge_ptr[graph_id])
            edge_end = int(batch.graph_edge_ptr[graph_id + 1])
            spec = specs[graph_id]
            decoded = decode_graph(GraphState(spec, probability[edge_begin:edge_end].cpu()))
            candidate = evaluate_candidate(decoded, spec, chunk[owner].x, chunk[owner].y)
            if candidate.choices not in seen[owner]:
                seen[owner].add(candidate.choices)
                per_task[owner].append(candidate)
        for cache, candidates in zip(chunk, per_task):
            cache.on_policy_candidates = tuple(candidates)
            all_candidates.extend(candidates)
    model.train()
    return {
        "task_count": len(caches),
        "particles_per_task": particles,
        "candidate_count": len(all_candidates),
        "mean_candidates_per_task": len(all_candidates) / max(len(caches), 1),
        "valid_rate": _mean(item.valid for item in all_candidates),
        "success_rate": _mean(item.fitted_r2 > 0.95 for item in all_candidates),
        "mean_fitted_r2": _mean(item.fitted_r2 for item in all_candidates),
        "mean_operation_count": _mean(item.expression.count("(") for item in all_candidates),
    }


def _make_model(objective_name, model_cfg, device):
    if objective_name in {RLFM_ALGORITHM, DIRECT_FISHER_FM_ALGORITHM}:
        return GraphVelocity(model_cfg).to(device)
    raise ValueError(f"unknown graph-flow objective: {objective_name}")


def _profile(model, optimizer, caches, model_cfg, cfg, device):
    count = min(int(cfg.get("runtime", {}).get("profile_steps", 20)), max(len(caches), 1))
    task_batch = min(int(cfg.get("train", {}).get("task_batch_size", 8)), len(caches))
    sources = int(cfg.get("train", {}).get("sources_per_task", 4))
    rng = random.Random(int(cfg.get("seed", 0)) + 99)
    times = []
    for step in range(count):
        subset = [caches[(step * task_batch + idx) % len(caches)] for idx in range(task_batch)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        phase = (
            "gt_warm_start"
            if (
                str(cfg["algorithm"]) == DIRECT_FISHER_FM_ALGORITHM
                or (
                    str(cfg["algorithm"]) == RLFM_ALGORITHM
                    and int(cfg.get("train", {}).get("warm_start_epochs", 0)) > 0
                )
            )
            else "reward_posterior"
        )
        _training_step(
            model, optimizer, subset, model_cfg, cfg, device, rng,
            sources_per_task=sources, phase=phase,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    cold_start = times[0] if times else 0.0
    warmup = min(2, max(len(times) - 1, 0))
    steady = sorted(times[warmup:])
    return {
        "steps": len(times),
        "warmup_steps_excluded": warmup,
        "cold_start_seconds": cold_start,
        "step_mean_seconds": sum(steady) / max(len(steady), 1),
        "step_p95_seconds": steady[min(int(math.ceil(0.95 * len(steady))) - 1, len(steady) - 1)],
        "device": str(device),
    }


@torch.no_grad()
def evaluate(model, caches, model_cfg, cfg, device, *, seed: int, progress_path: Path | None = None):
    model.eval()
    k = int(cfg.get("eval", {}).get("particles", 8))
    steps = int(cfg.get("eval", {}).get("ode_steps", 4))
    generator = torch.Generator().manual_seed(int(seed))
    samples = []
    learned_success = prior_success = shuffled_success = 0
    adapted_success = 0
    learned_best = []
    prior_best = []
    shuffled_best = []
    adapted_best = []
    adapted_valid = []
    adapted_unique = []
    adaptation_diagnostics = []
    adaptation_seconds = 0.0
    adaptation_proposal_seconds = 0.0
    adaptation_cfg_raw = dict(cfg.get("eval", {}).get("adaptation", {}))
    adaptation_enabled = bool(adaptation_cfg_raw.pop("enabled", False)) and str(cfg.get("algorithm")) == RLFM_ALGORITHM
    adaptation_scope = str(adaptation_cfg_raw.pop("scope", "condition_tokens"))
    if adaptation_scope not in {"condition_tokens", "velocity"}:
        raise ValueError("eval.adaptation.scope must be 'condition_tokens' or 'velocity'")
    adaptation_min_candidate_gain = float(adaptation_cfg_raw.pop("minimum_candidate_gain", 0.05))
    adaptation_min_candidate_reward = float(adaptation_cfg_raw.get("minimum_candidate_reward", -1.0))
    adaptation_proposal_particles = int(adaptation_cfg_raw.pop("proposal_particles", k))
    adaptation_skip_solved = bool(adaptation_cfg_raw.pop("skip_solved", True))
    adaptation_accept_margin = float(adaptation_cfg_raw.pop("accept_margin", 0.0))
    adaptation_cfg = TaskAdaptationConfig(**adaptation_cfg_raw) if adaptation_enabled else None
    inactive_drift_ratios = []
    adapted_inactive_drift_ratios = []
    gt_active_probabilities = []
    gt_active_matches = []
    assigned_active_probabilities = []
    assigned_active_matches = []
    reward_best_r2 = []
    reward_best_probabilities = []
    reward_best_matches = []
    gt_choice_family_hits = []
    gt_expression_family_hits = []
    condition_endpoint_fr = []
    condition_argmax_change = []
    eval_started = time.perf_counter()
    for task_idx, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        prior_rows = [evaluate_candidate(sample_candidate(spec, generator), spec, cache.x, cache.y) for _ in range(k)]
        sources = list(sample_sources(spec, k, generator))
        best_candidate = max(cache.candidates, key=lambda item: item.fitted_r2)
        best_decoded = decode_graph(state_from_choices(spec, best_candidate.choices))
        reward_best_r2.extend([best_candidate.fitted_r2] * k)
        gt_compiled = None
        gt_family_choices: set[tuple[int, ...]] = set()
        gt_family_expressions: set[str] = set()
        ground_truth = _ground_truth(cache)
        if ground_truth:
            try:
                gt_expr = parse_formula(ground_truth, [f"x{i}" for i in range(cache.num_vars)])
                gt_compiled = compile_expression(spec, gt_expr)
                gt_family_choices = {
                    item.choices for item in compile_expression_family(
                        spec, gt_expr, max_variants=8,
                    )
                }
                gt_family_expressions = {
                    decode_graph(state_from_choices(spec, item.choices)).expression
                    for item in compile_expression_family(
                        spec, gt_expr, max_variants=8,
                    )
                }
            except Exception:
                gt_compiled = None
                gt_family_choices = set()
                gt_family_expressions = set()
        gt_decoded = (
            decode_graph(state_from_choices(spec, gt_compiled.choices))
            if gt_compiled is not None else None
        )
        batch = pack_graphs([spec] * k, device=device)
        probs = torch.cat(sources).to(device)
        sphere = probability_to_sphere(batch, probs)
        correct_probability_snapshots = [probs.detach().cpu()]
        context = GraphTaskContext.from_tasks([cache.x] * k, [cache.y] * k, probe_count=model_cfg.probe_count).to(device)
        context = model.encode_task_context(context)
        trajectory = [[] for _ in range(k)]
        reward_best_trajectory = [[] for _ in range(k)]
        _record_edge_snapshot(
            trajectory, probs, batch, time_value=0.0,
            target_choices=(gt_decoded.choices if gt_decoded is not None else None),
            target_active=(gt_decoded.active_rows if gt_decoded is not None else None),
        )
        _record_edge_snapshot(
            reward_best_trajectory, probs, batch, time_value=0.0,
            target_choices=best_decoded.choices,
            target_active=best_decoded.active_rows,
        )
        for step in range(steps):
            t = step / steps
            sphere = sphere_rk2_step(
                batch, sphere, lambda state, tt: model.forward_sphere(batch, state, context, tt), t, 1.0 / steps,
            )
            probs = sphere_to_probability(batch, sphere)
            correct_probability_snapshots.append(probs.detach().cpu())
            _record_edge_snapshot(
                trajectory, probs, batch, time_value=(step + 1) / steps,
                target_choices=(gt_decoded.choices if gt_decoded is not None else None),
                target_active=(gt_decoded.active_rows if gt_decoded is not None else None),
            )
            _record_edge_snapshot(
                reward_best_trajectory, probs, batch, time_value=(step + 1) / steps,
                target_choices=best_decoded.choices,
                target_active=best_decoded.active_rows,
            )
        learned_rows = []
        for particle in range(k):
            eb, ee = int(batch.graph_edge_ptr[particle]), int(batch.graph_edge_ptr[particle + 1])
            decoded = decode_graph(GraphState(spec, probs[eb:ee].cpu()))
            final_local = probs[eb:ee].detach().cpu()
            source_local = sources[particle]
            learned_rows.append(evaluate_candidate(decoded, spec, cache.x, cache.y))
            gt_choice_family_hits.append(float(decoded.choices in gt_family_choices))
            gt_expression_family_hits.append(float(decoded.expression in gt_family_expressions))
            row_distance = _local_row_fr_distance(spec, source_local, final_local)
            active_mask = torch.zeros(spec.num_rows, dtype=torch.bool)
            active_mask[list(decoded.active_rows)] = True
            inactive_drift_ratios.append(float(
                row_distance[~active_mask].sum() / row_distance[active_mask].sum().clamp_min(1.0e-8)
            ))
            if gt_decoded is not None:
                probs_gt, matches_gt, _first_wrong = _target_edge_metrics(spec, final_local, gt_decoded)
                gt_active_probabilities.append(probs_gt)
                gt_active_matches.append(matches_gt)
            best_prob, best_match, _ = _target_edge_metrics(spec, final_local, best_decoded)
            reward_best_probabilities.append(best_prob)
            reward_best_matches.append(best_match)
        proposal_rows = []
        if adaptation_enabled and adaptation_proposal_particles > k:
            proposal_started = time.perf_counter()
            proposal_rows = _rollout_task_candidates(
                model,
                spec,
                cache.x,
                cache.y,
                count=adaptation_proposal_particles - k,
                steps=steps,
                probe_count=model_cfg.probe_count,
                device=device,
                seed=seed + task_idx * 1009 + 700_001,
            )
            adaptation_proposal_seconds += time.perf_counter() - proposal_started
        adapted_rows = learned_rows
        adapted_probability_for_metrics = probs
        proposed_adapted_rows = learned_rows
        adapted_target_trajectory = [[] for _ in range(k)]
        task_adaptation = {"skipped": 1.0}
        if adaptation_enabled:
            candidate_by_choice = {}
            for candidate in [*cache.candidates, *learned_rows, *proposal_rows]:
                current = candidate_by_choice.get(candidate.choices)
                if current is None or candidate.fitted_r2 > current.fitted_r2:
                    candidate_by_choice[candidate.choices] = candidate
            base_task_best = max(row.fitted_r2 for row in learned_rows)
            eligible_targets = [
                candidate for candidate in candidate_by_choice.values()
                if candidate.fitted_r2 >= adaptation_min_candidate_reward
            ]
            adaptation_target = min(
                eligible_targets,
                key=lambda item: (len(item.active_rows), -item.fitted_r2, item.choices),
            ) if eligible_targets else max(
                candidate_by_choice.values(), key=lambda item: item.fitted_r2,
            )
            pool_best = adaptation_target.fitted_r2
            should_adapt = (
                (not adaptation_skip_solved or base_task_best <= 0.95)
                and pool_best >= base_task_best + adaptation_min_candidate_gain
                and pool_best >= adaptation_min_candidate_reward
            )
            if should_adapt:
                adapt_started = time.perf_counter()
                adapted_model = model
                if adaptation_scope == "velocity":
                    adapted_model, adapted_single, task_adaptation = adapt_task_velocity(
                        model,
                        spec,
                        cache.x,
                        cache.y,
                        list(candidate_by_choice.values()),
                        probe_count=model_cfg.probe_count,
                        config=adaptation_cfg,
                        device=device,
                        seed=seed + task_idx * 1009,
                    )
                else:
                    adapted_single, task_adaptation = adapt_task_context(
                        model,
                        spec,
                        cache.x,
                        cache.y,
                        list(candidate_by_choice.values()),
                        probe_count=model_cfg.probe_count,
                        config=adaptation_cfg,
                        device=device,
                        seed=seed + task_idx * 1009,
                    )
                adapted_context = repeat_adapted_context(adapted_single, k)
                adapted_probability = torch.cat(sources).to(device)
                adapted_sphere = probability_to_sphere(batch, adapted_probability)
                adaptation_target_decoded = decode_graph(
                    state_from_choices(spec, adaptation_target.choices),
                )
                _record_edge_snapshot(
                    adapted_target_trajectory,
                    adapted_probability,
                    batch,
                    time_value=0.0,
                    target_choices=adaptation_target_decoded.choices,
                    target_active=adaptation_target_decoded.active_rows,
                )
                for step in range(steps):
                    t = step / steps
                    adapted_sphere = sphere_rk2_step(
                        batch,
                        adapted_sphere,
                        lambda state, tt: adapted_model.forward_sphere(batch, state, adapted_context, tt),
                        t,
                        1.0 / steps,
                    )
                    adapted_probability = sphere_to_probability(batch, adapted_sphere)
                    _record_edge_snapshot(
                        adapted_target_trajectory,
                        adapted_probability,
                        batch,
                        time_value=(step + 1) / steps,
                        target_choices=adaptation_target_decoded.choices,
                        target_active=adaptation_target_decoded.active_rows,
                    )
                proposed_rows = []
                for particle in range(k):
                    eb, ee = int(batch.graph_edge_ptr[particle]), int(batch.graph_edge_ptr[particle + 1])
                    decoded = decode_graph(GraphState(spec, adapted_probability[eb:ee].cpu()))
                    proposed_rows.append(evaluate_candidate(decoded, spec, cache.x, cache.y))
                proposed_adapted_rows = proposed_rows
                proposed_best = max(row.fitted_r2 for row in proposed_rows)
                accepted = proposed_best > base_task_best + adaptation_accept_margin
                adapted_rows = proposed_rows if accepted else learned_rows
                if accepted:
                    adapted_probability_for_metrics = adapted_probability
                task_adaptation.update({
                    "scope": adaptation_scope,
                    "attempted": 1.0,
                    "accepted": float(accepted),
                    "base_best_r2": base_task_best,
                    "proposed_best_r2": proposed_best,
                    "target_expression": adaptation_target.expression,
                    "target_fitted_r2": adaptation_target.fitted_r2,
                    "proposal_count": float(len(proposal_rows)),
                    "proposal_best_r2": max(
                        (row.fitted_r2 for row in proposal_rows), default=-1.0,
                    ),
                })
                adaptation_seconds += time.perf_counter() - adapt_started
            else:
                task_adaptation = {
                    "scope": adaptation_scope,
                    "skipped": 1.0,
                    "attempted": 0.0,
                    "accepted": 0.0,
                    "candidate_best_r2": pool_best,
                    "base_best_r2": base_task_best,
                    "proposed_best_r2": base_task_best,
                    "proposal_count": float(len(proposal_rows)),
                    "proposal_best_r2": max(
                        (row.fitted_r2 for row in proposal_rows), default=-1.0,
                    ),
                    "support_insufficient": float(pool_best < adaptation_min_candidate_reward),
                }
            adaptation_diagnostics.append(task_adaptation)
        for particle, row in enumerate(adapted_rows):
            eb = int(batch.graph_edge_ptr[particle])
            ee = int(batch.graph_edge_ptr[particle + 1])
            final_local = adapted_probability_for_metrics[eb:ee].detach().cpu()
            row_distance = _local_row_fr_distance(spec, sources[particle], final_local)
            active_mask = torch.zeros(spec.num_rows, dtype=torch.bool)
            active_mask[list(row.active_rows)] = True
            adapted_inactive_drift_ratios.append(float(
                row_distance[~active_mask].sum()
                / row_distance[active_mask].sum().clamp_min(1.0e-8)
            ))
        shuffle_cache = _same_shape_other(caches, task_idx)
        shuffled_context = GraphTaskContext.from_tasks(
            [shuffle_cache.x] * k, [shuffle_cache.y] * k, probe_count=model_cfg.probe_count,
        ).to(device)
        shuffled_context = model.encode_task_context(shuffled_context)
        shuffled = torch.cat(sources).to(device)
        shuffled_sphere = probability_to_sphere(batch, shuffled)
        shuffled_probability_snapshots = [shuffled.detach().cpu()]
        for step in range(steps):
            t = step / steps
            shuffled_sphere = sphere_rk2_step(
                batch,
                shuffled_sphere,
                lambda state, tt: model.forward_sphere(batch, state, shuffled_context, tt),
                t,
                1.0 / steps,
            )
            shuffled_probability_snapshots.append(
                sphere_to_probability(batch, shuffled_sphere).detach().cpu()
            )
        shuffled = sphere_to_probability(batch, shuffled_sphere)
        shuffled_rows = []
        for particle in range(k):
            eb, ee = int(batch.graph_edge_ptr[particle]), int(batch.graph_edge_ptr[particle + 1])
            decoded = decode_graph(GraphState(spec, shuffled[eb:ee].cpu()))
            shuffled_rows.append(evaluate_candidate(decoded, spec, cache.x, cache.y))
            local_correct = probs[eb:ee].detach().cpu()
            local_shuffled = shuffled[eb:ee].detach().cpu()
            condition_endpoint_fr.append(float(
                _local_row_fr_distance(spec, local_correct, local_shuffled).mean()
            ))
            changed = []
            for row in range(spec.num_rows):
                rb, re = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                changed.append(
                    int(torch.argmax(local_correct[rb:re]))
                    != int(torch.argmax(local_shuffled[rb:re]))
                )
            condition_argmax_change.append(_mean(changed))
        pb = max(row.fitted_r2 for row in prior_rows)
        lb = max(row.fitted_r2 for row in learned_rows)
        sb = max(row.fitted_r2 for row in shuffled_rows)
        ab = max(row.fitted_r2 for row in adapted_rows)
        prior_best.append(pb); learned_best.append(lb); shuffled_best.append(sb)
        adapted_best.append(ab)
        prior_success += pb > 0.95; learned_success += lb > 0.95; shuffled_success += sb > 0.95
        adapted_success += ab > 0.95
        adapted_valid.extend(row.valid for row in adapted_rows)
        adapted_unique.append(len({row.expression for row in adapted_rows}))
        unique = len({row.expression for row in learned_rows})
        for particle, row in enumerate(learned_rows):
            local_decoded = decode_graph(GraphState(
                spec,
                probs[
                    int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])
                ].detach().cpu(),
            ))
            samples.append({
                "task_id": cache.task_id,
                "num_vars": cache.num_vars,
                "ground_truth": _ground_truth(cache),
                "particle": particle,
                "expression": row.expression,
                "fitted_r2": row.fitted_r2,
                "raw_r2": row.raw_r2,
                "valid": row.valid,
                "active_rows": len(local_decoded.active_rows),
                "structure": _expression_structure_metrics(local_decoded.expression),
                "route_confidence": _decoded_route_confidence(
                    spec,
                    probs[
                        int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])
                    ].detach().cpu(),
                    local_decoded,
                ),
                "trajectory_edges": trajectory[particle],
                "reward_best_candidate_trajectory_edges": reward_best_trajectory[particle],
                "reward_best_candidate_expression": best_candidate.expression,
                "reward_best_candidate_fitted_r2": best_candidate.fitted_r2,
                "task_best_fitted_r2": lb,
                "task_prior_best_fitted_r2": pb,
                "task_shuffled_best_fitted_r2": sb,
                "shuffled_expression": shuffled_rows[particle].expression,
                "shuffled_fitted_r2": shuffled_rows[particle].fitted_r2,
                "gt_choice_family_hit": float(
                    tuple(decode_graph(GraphState(
                        spec,
                        probs[
                            int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])
                        ].detach().cpu(),
                    )).choices) in gt_family_choices
                ),
                "gt_expression_family_hit": float(
                    row.expression in gt_family_expressions
                ),
                "condition_trajectory_fr": [
                    float(_local_row_fr_distance(
                        spec,
                        correct[
                            int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])
                        ],
                        shuffled_state[
                            int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])
                        ],
                    ).mean())
                    for correct, shuffled_state in zip(
                        correct_probability_snapshots, shuffled_probability_snapshots,
                    )
                ],
                "adapted_expression": adapted_rows[particle].expression,
                "adapted_fitted_r2": adapted_rows[particle].fitted_r2,
                "adapted_raw_r2": adapted_rows[particle].raw_r2,
                "adapted_valid": adapted_rows[particle].valid,
                "task_adapted_best_fitted_r2": ab,
                "proposed_adapted_expression": proposed_adapted_rows[particle].expression,
                "proposed_adapted_fitted_r2": proposed_adapted_rows[particle].fitted_r2,
                "adapted_target_trajectory_edges": adapted_target_trajectory[particle],
                "adaptation": task_adaptation,
                "task_unique_expression_count": unique,
                "inactive_fr_drift_ratio": inactive_drift_ratios[-k + particle] if len(inactive_drift_ratios) >= k else 0.0,
                "adapted_inactive_fr_drift_ratio": (
                    adapted_inactive_drift_ratios[-k + particle]
                    if len(adapted_inactive_drift_ratios) >= k else 0.0
                ),
                "gt_compile_success": gt_decoded is not None,
            })
            if gt_decoded is not None:
                gt_prob, gt_match, first_wrong = _target_edge_metrics(
                    spec,
                    probs[int(batch.graph_edge_ptr[particle]):int(batch.graph_edge_ptr[particle + 1])].detach().cpu(),
                    gt_decoded,
                )
                samples[-1].update({
                    "gt_active_probability_mean": gt_prob,
                    "gt_active_argmax_match": gt_match,
                    "first_wrong_gt_row": first_wrong,
                })
        if progress_path is not None and ((task_idx + 1) % 10 == 0 or task_idx + 1 == len(caches)):
            progress_path.write_text(json.dumps({
                "completed_tasks": task_idx + 1,
                "total_tasks": len(caches),
                "learned_success": learned_success,
                "prior_success": prior_success,
                "shuffled_success": shuffled_success,
                "adapted_success": adapted_success,
                "learned_best_r2_mean": sum(learned_best) / len(learned_best),
                "adapted_best_r2_mean": sum(adapted_best) / len(adapted_best),
            }, indent=2))
    n = max(len(caches), 1)
    valid_rate = sum(row["valid"] for row in samples) / max(len(samples), 1)
    constant_rate = 1.0 - valid_rate
    start_active = []
    end_active = []
    start_root = []
    end_root = []
    start_root_entropy = []
    end_root_entropy = []
    for row in samples:
        snapshots = row["trajectory_edges"]
        if not snapshots:
            continue
        root_row = max((item["row"] for item in snapshots[-1]["rows"]), default=-1)
        for item in snapshots[0]["rows"]:
            start_active.append(item["max_prob"])
            if item["row"] == root_row:
                start_root.append(item["max_prob"])
                start_root_entropy.append(item["entropy"])
        for item in snapshots[-1]["rows"]:
            end_active.append(item["max_prob"])
            if item["row"] == root_row:
                end_root.append(item["max_prob"])
                end_root_entropy.append(item["entropy"])
    return {
        "samples": samples,
        "summary": {
            "task_count": len(caches),
            "particles": k,
            "learned_task_success_rate": learned_success / n,
            "adaptation_enabled": adaptation_enabled,
            "adaptation_scope": adaptation_scope if adaptation_enabled else "none",
            "adapted_task_success_rate": adapted_success / n,
            "prior_task_success_rate": prior_success / n,
            "shuffled_task_success_rate": shuffled_success / n,
            "learned_best_r2_mean": sum(learned_best) / n,
            "adapted_best_r2_mean": sum(adapted_best) / n,
            "adapted_minus_learned_best_r2": (sum(adapted_best) - sum(learned_best)) / n,
            "prior_best_r2_mean": sum(prior_best) / n,
            "shuffled_best_r2_mean": sum(shuffled_best) / n,
            "learned_minus_prior_best_r2": (sum(learned_best) - sum(prior_best)) / n,
            "learned_minus_shuffled_best_r2": (sum(learned_best) - sum(shuffled_best)) / n,
            "valid_rate": valid_rate,
            "adapted_valid_rate": _mean(adapted_valid),
            "adapted_mean_unique_expressions": _mean(adapted_unique),
            "adaptation_seconds": adaptation_seconds,
            "adaptation_seconds_per_task": adaptation_seconds / n,
            "adaptation_proposal_seconds": adaptation_proposal_seconds,
            "adaptation_proposal_seconds_per_task": adaptation_proposal_seconds / n,
            "adaptation_skip_rate": _mean(row.get("skipped", 1.0) for row in adaptation_diagnostics),
            "adaptation_attempt_rate": _mean(row.get("attempted", 0.0) for row in adaptation_diagnostics),
            "adaptation_accept_rate": _mean(row.get("accepted", 0.0) for row in adaptation_diagnostics),
            "adaptation_candidate_best_r2_mean": _mean(
                row.get("candidate_best_r2", -1.0) for row in adaptation_diagnostics
            ),
            "adaptation_proposal_best_r2_mean": _mean(
                row.get("proposal_best_r2", -1.0) for row in adaptation_diagnostics
            ),
            "adaptation_proposal_success_rate": _mean(
                row.get("proposal_best_r2", -1.0) > 0.95 for row in adaptation_diagnostics
            ),
            "adaptation_relative_parameter_shift_mean": _mean(
                row["relative_parameter_shift"]
                for row in adaptation_diagnostics if "relative_parameter_shift" in row
            ),
            "constant_rate": constant_rate,
            "mean_unique_expressions": sum(row["task_unique_expression_count"] for row in samples) / max(len(samples), 1),
            "active_max_prob_start_mean": _mean(start_active),
            "active_max_prob_end_mean": _mean(end_active),
            "root_max_prob_start_mean": _mean(start_root),
            "root_max_prob_end_mean": _mean(end_root),
            "root_entropy_start_mean": _mean(start_root_entropy),
            "root_entropy_end_mean": _mean(end_root_entropy),
            "eval_seconds": time.perf_counter() - eval_started,
            "inactive_fr_drift_ratio_mean": _mean(inactive_drift_ratios),
            "adapted_inactive_fr_drift_ratio_mean": _mean(adapted_inactive_drift_ratios),
            "gt_active_probability_mean": _mean(gt_active_probabilities),
            "gt_active_argmax_match_mean": _mean(gt_active_matches),
            "reward_best_candidate_active_probability_mean": _mean(reward_best_probabilities),
            "reward_best_candidate_active_argmax_match_mean": _mean(reward_best_matches),
            "reward_best_candidate_fitted_r2_mean": _mean(reward_best_r2),
            "gt_choice_family_hit_rate": _mean(gt_choice_family_hits),
            "gt_expression_family_hit_rate": _mean(gt_expression_family_hits),
            "condition_endpoint_fr_mean": _mean(condition_endpoint_fr),
            "condition_argmax_change_rate": _mean(condition_argmax_change),
        },
    }


def _record_edge_snapshot(
    storage,
    probs,
    batch,
    *,
    time_value: float,
    target_choices=None,
    target_active=None,
):
    for graph_id in range(batch.num_graphs):
        rb, re = int(batch.graph_row_ptr[graph_id]), int(batch.graph_row_ptr[graph_id + 1])
        eb, ee = int(batch.graph_edge_ptr[graph_id]), int(batch.graph_edge_ptr[graph_id + 1])
        local = probs[eb:ee]
        spec = batch.specs[graph_id]
        decoded = decode_graph(GraphState(spec, local.detach().cpu()))
        requested_rows = set(decoded.active_rows)
        graph_target_active = _graph_value(target_active, graph_id)
        graph_target_choices = _graph_value(target_choices, graph_id)
        if graph_target_active is not None:
            requested_rows.update(int(v) for v in graph_target_active)
        rows = []
        for local_row in sorted(requested_rows):
            row = rb + int(local_row)
            begin = int(batch.row_ptr[row]) - eb
            end = int(batch.row_ptr[row + 1]) - eb
            p = local[begin:end]
            top = torch.topk(p, min(2, int(p.numel())))
            item = {
                "row": int(local_row),
                "max_prob": float(top.values[0].cpu()),
                "margin": float((top.values[0] - top.values[-1]).cpu()) if int(top.values.numel()) > 1 else 1.0,
                "entropy": float((-(p * p.clamp_min(1e-12).log()).sum()).cpu()),
                "argmax": int(top.indices[0].cpu()),
            }
            if graph_target_choices is not None and graph_target_active is not None and int(local_row) in graph_target_active:
                target = int(graph_target_choices[int(local_row)])
                target_prob = p[target]
                item.update({
                    "target_choice": target,
                    "target_prob": float(target_prob.cpu()),
                    "target_rank": int((p > target_prob).sum().cpu()) + 1,
                    "target_margin": float((target_prob - p.masked_fill(
                        torch.arange(int(p.numel()), device=p.device) == target, -1.0,
                    ).max()).cpu()),
                })
            rows.append(item)
        storage[graph_id].append({"t": float(time_value), "rows": rows})


@torch.no_grad()
def _rollout_task_candidates(
    model,
    spec,
    x,
    y,
    *,
    count: int,
    steps: int,
    probe_count: int,
    device,
    seed: int,
):
    """Collect extra GT-free task-conditioned proposals without changing eval K."""
    if int(count) <= 0:
        return []
    generator = torch.Generator().manual_seed(int(seed))
    sources = list(sample_sources(spec, int(count), generator))
    batch = pack_graphs([spec] * int(count), device=device)
    sphere = probability_to_sphere(batch, torch.cat(sources).to(device))
    context = GraphTaskContext.from_tasks(
        [x] * int(count), [y] * int(count), probe_count=int(probe_count),
    ).to(device)
    context = model.encode_task_context(context)
    for step in range(int(steps)):
        t = step / int(steps)
        sphere = sphere_rk2_step(
            batch,
            sphere,
            lambda state, tt: model.forward_sphere(batch, state, context, tt),
            t,
            1.0 / int(steps),
        )
    probability = sphere_to_probability(batch, sphere)
    rows = []
    for particle in range(int(count)):
        begin = int(batch.graph_edge_ptr[particle])
        end = int(batch.graph_edge_ptr[particle + 1])
        decoded = decode_graph(GraphState(spec, probability[begin:end].cpu()))
        rows.append(evaluate_candidate(decoded, spec, x, y))
    return rows


def _graph_value(value, graph_id):
    if value is None:
        return None
    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], (list, tuple)):
        return value[graph_id]
    return value


def _local_row_fr_distance(spec, p, q):
    out = torch.zeros(spec.num_rows, dtype=torch.float32)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        affinity = (p[begin:end] * q[begin:end]).clamp_min(0.0).sqrt().sum().clamp(-1.0, 1.0)
        out[row] = (2.0 * torch.acos(affinity)).square()
    return out


def _target_edge_metrics(spec, probs, decoded):
    selected_prob = []
    matches = []
    first_wrong = -1
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        values = probs[begin:end]
        target = int(decoded.choices[row])
        selected_prob.append(float(values[target]))
        match = int(torch.argmax(values)) == target
        matches.append(match)
        if not match and first_wrong < 0:
            first_wrong = int(row)
    return _mean(selected_prob), _mean(matches), first_wrong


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
                not allow_gt_bootstrap
                or (
                    bool(cache.diagnostics.get("bootstrap_requested", False))
                    and float(cache.diagnostics.get("bootstrap_min_fitted_r2", -1.0))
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


def _cache_summary(caches):
    rows = [cache.diagnostics for cache in caches]
    return {
        "task_count": len(caches),
        "candidate_valid_rate_mean": _mean(row["candidate_valid_rate"] for row in rows),
        "candidate_constant_rate_mean": _mean(row["candidate_constant_rate"] for row in rows),
        "candidate_support_success_rate": _mean(row["candidate_success"] for row in rows),
        "candidate_best_r2_mean": _mean(row["candidate_best_r2"] for row in rows),
        "candidate_unique_expression_count_mean": _mean(row["candidate_unique_expression_count"] for row in rows),
        "candidate_r2_mean": _mean(row["candidate_r2_mean"] for row in rows),
        "bootstrap_available_rate": _mean(row.get("bootstrap_available", False) for row in rows),
        "bootstrap_fitted_r2_mean": _mean(
            row.get("bootstrap_fitted_r2", -1.0) for row in rows if row.get("bootstrap_available", False)
        ),
    }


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


def _mean(values) -> float:
    values = [float(v) for v in values]
    return sum(values) / max(len(values), 1)


def _mean_dict(rows):
    keys = sorted({key for row in rows for key in row})
    return {key: _mean(row[key] for row in rows if key in row) for key in keys}


def _same_shape_other(caches, index):
    current = caches[index]
    for offset in range(1, len(caches) + 1):
        candidate = caches[(index + offset) % len(caches)]
        if candidate.num_vars == current.num_vars:
            return candidate
    return current


def _ground_truth(cache):
    return str(cache.diagnostics.get("ground_truth", ""))


def _algorithm_config(cfg: dict, algorithm: str) -> dict:
    out = copy.deepcopy(cfg)
    declared = str(out.get("objective", {}).get("name", ""))
    aliases = {
        RLFM_ALGORITHM: {"", "rlfm", "rlfm_weighted", RLFM_ALGORITHM},
        DIRECT_FISHER_FM_ALGORITHM: {
            "direct_fisher_fm",
            "simplex_fisher_fm",
            DIRECT_FISHER_FM_ALGORITHM,
        },
    }
    if algorithm not in aliases:
        raise ValueError(f"unknown isolated baseline algorithm: {algorithm!r}")
    if declared not in aliases[algorithm]:
        raise ValueError(f"config objective {declared!r} is incompatible with {algorithm!r}")
    out["algorithm"] = algorithm
    return out


def _load_graph_state_compat(model, state_dict) -> None:
    """Load pre-inverse-trig checkpoints by preserving new embedding rows."""
    current = model.state_dict()
    merged = {}
    for key, target in current.items():
        source = state_dict.get(key)
        if source is None:
            merged[key] = target
        elif tuple(source.shape) == tuple(target.shape):
            merged[key] = source
        elif key.endswith("op_embedding.weight") and source.ndim == target.ndim == 2:
            value = target.clone()
            rows = min(int(source.shape[0]), int(target.shape[0]))
            columns = min(int(source.shape[1]), int(target.shape[1]))
            value[:rows, :columns] = source[:rows, :columns]
            merged[key] = value
        else:
            raise ValueError(
                f"checkpoint tensor {key} has shape {tuple(source.shape)}, expected {tuple(target.shape)}"
            )
    model.load_state_dict(merged)
