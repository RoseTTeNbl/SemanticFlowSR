"""Single staged pipeline for the semantic-preconditioned RLFM mainline."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import torch

from ..data import endpoint_for_candidate, sample_sources
from ..geometry import (
    probability_to_sphere,
    project_sphere_tangent,
    sphere_bridge,
    sphere_to_probability,
)
from ..model import GraphTaskContext, GraphVelocityConfig
from ..spec import build_graph_spec, pack_graphs
from .endpoint_population import (
    select_risk_seeking_support,
    systematic_source_targets,
)
from .full_reaction import (
    LEGACY_MAINLINE_ALGORITHM,
    MAINLINE_ALGORITHM as FULL_REACTION_ALGORITHM,
    FullReactionField,
    FullReactionHead,
    complete_route_residual_loss,
)
from .preconditioned_tilt import (
    MAINLINE_ALGORITHM as LEGACY_REACTION_ALGORITHM,
    CoefficientReactionField,
    FisherPreconditioner,
    PreconditionedReferenceField,
    SharedTangentBasis,
    TaskAdaptedField,
    TaskLocalRankAdapter,
    complete_bridge_residual_loss,
    centered_reward_tilt,
    expand_time_basis,
    solve_bridge_delta_coefficient,
    solve_projected_coefficient,
)
from .reference import (
    load_reference_checkpoint,
    rollout_task_population,
    sha256_file,
    train_gt_reference,
    train_rlfm_refinement,
)
from .semantic_advantage import (
    SemanticAdvantageCritic,
    advantage_to_probability_tangent,
    build_advantage_teacher_batch,
    probability_tangent_to_sphere,
)


def _task_fingerprint(context: GraphTaskContext) -> list[tuple]:
    """Stable data fingerprint used only for evaluation-time support gating."""
    rows = []
    for index in range(int(context.set_x.shape[0])):
        mask = context.point_mask[index]
        x = context.set_x[index][mask]
        y = context.set_y[index][mask]
        values = torch.cat([x.flatten(), y.flatten()]).detach().cpu()
        # Exact task tensors are reused between support probing and evaluation;
        # rounded moments avoid storing task IDs in the public field interface.
        rows.append((int(x.shape[1]) if x.ndim == 2 else 0,
                     round(float(values.sum()), 5),
                     round(float(values.square().sum()), 5),
                     int(values.numel())))
    return rows


class SupportGatedField(torch.nn.Module):
    """Apply reaction only to tasks with a real high-reward support candidate."""

    def __init__(self, field, supported_fingerprints: set[tuple]):
        super().__init__()
        self.field = field
        self.reference = field.reference
        self.critic = field.critic
        self.preconditioner = field.preconditioner
        self.active_rows = field.active_rows
        self.supported_fingerprints = set(supported_fingerprints)
        self.cfg = field.cfg

    def encode_task_context(self, context):
        return self.field.encode_task_context(context)

    def forward_sphere(self, batch, sphere, context, t):
        corrected = self.field.forward_sphere(batch, sphere, context, t)
        base = self.field.reference.forward_sphere(batch, sphere, context, t)
        supported = torch.tensor(
            [fingerprint in self.supported_fingerprints for fingerprint in _task_fingerprint(context)],
            device=sphere.device, dtype=sphere.dtype,
        )
        return base + (corrected - base) * supported[batch.edge_graph]


def run_pipeline_stage(cfg: dict, stage: str, *, profile_only: bool = False) -> dict:
    stage = str(stage)
    if stage == "reference":
        return train_gt_reference(cfg, profile_only=profile_only)
    if stage == "rlfm":
        return train_rlfm_refinement(cfg, profile_only=profile_only)
    if stage == "reaction":
        return train_reaction(cfg, profile_only=profile_only)
    if stage == "eval":
        return evaluate_reaction(cfg)
    raise ValueError(f"unknown mainline stage: {stage!r}")


def _reaction_output(cfg: dict) -> Path:
    section = cfg.get("reaction_stage", {})
    root = Path(section.get(
        "results_root", "results/graph_flow/mainline/semantic_tilt_reaction_flow",
    ))
    return root / str(section.get("run_tag", cfg.get("run_tag", "gate_16x4")))


def _reference_path(cfg: dict) -> Path:
    section = cfg.get("reaction_stage", {})
    value = str(section.get("reference_checkpoint", "")).strip()
    if not value:
        value = str(cfg.get("eval", {}).get("reference_checkpoint", "")).strip()
    if not value:
        raise ValueError("reaction/eval requires reaction_stage.reference_checkpoint")
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"reference checkpoint not found: {path}")
    return path


def _load_training_inputs(cfg: dict, *, allow_gt_bootstrap: bool = False):
    # These are shared graph-flow data utilities, not an algorithm dispatcher.
    from ..runner import _ensure_dataset, _load_or_build_caches, _resolve_device
    from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks

    seed = int(cfg.get("seed", 20260716))
    device = _resolve_device(cfg.get("runtime", {}).get("device", "auto"))
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(root, splits=("train",), rng=random.Random(seed))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "semantic_preconditioned_rlfm")
    )
    caches = _load_or_build_caches(
        tasks,
        "train",
        cache_root,
        cfg.get("reference", {}),
        cfg.get("graph", {}),
        seed,
        limit=cfg.get("data", {}).get("train_limit"),
        allow_gt_bootstrap=allow_gt_bootstrap,
    )
    return seed, device, root, caches


def _rollout_sources(reference, cache, spec, source, device, steps):
    candidates, endpoint = rollout_task_population(
        reference, cache, spec, source, device, steps=steps,
    )
    return candidates, endpoint


def _collect_reaction_support(reference, caches, cfg, device, *, seed: int):
    """Collect one fixed high-reward complete-DAG support pool per reaction stage."""
    reaction_cfg = cfg.get("reaction_stage", {})
    particles = int(reaction_cfg.get("particles", 16))
    rollout_steps = int(reaction_cfg.get("ode_steps", 4))
    epsilon = float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1))
    rng = random.Random(int(seed))
    records = []
    rows = []
    for cache in caches:
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        generator = torch.Generator().manual_seed(rng.randrange(0, 2**31 - 1))
        source = sample_sources(spec, particles, generator)
        candidates, _endpoint = _rollout_sources(
            reference, cache, spec, source, device, rollout_steps,
        )
        selection = select_risk_seeking_support(
            candidates,
            minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
            top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
            max_modes=int(reaction_cfg.get("max_modes", 4)),
        )
        row = {"task_id": cache.task_id, "supported": selection.supported,
               "best_r2": selection.best_r2, "reason": selection.reason,
               "selected_count": len(selection.selected_indices)}
        rows.append(row)
        if not selection.supported:
            continue
        selected = [candidates[index] for index in selection.selected_indices]
        assignment = systematic_source_targets(
            torch.ones(len(selected), dtype=torch.float32) / len(selected), source, spec,
        )
        pairs = []
        for particle, selected_index in enumerate(assignment.tolist()):
            target, active = endpoint_for_candidate(
                spec, source[particle], selected[int(selected_index)], epsilon=epsilon,
            )
            pairs.append({"source": source[particle], "target": target, "active": active,
                          "candidate": selected[int(selected_index)]})
        records.append({"cache": cache, "spec": spec, "pairs": pairs,
                        "best_r2": selection.best_r2})
    return records, {
        "task_count": len(caches), "supported_task_count": len(records),
        "support_task_rate": len(records) / max(len(caches), 1), "tasks": rows,
    }


def _collect_projected_populations(reference, caches, cfg, device, *, seed: int):
    """Collect only populations containing complete high-reward DAG support."""
    reaction_cfg = cfg.get("reaction_stage", {})
    particles = int(reaction_cfg.get("particles", 16))
    steps = int(reaction_cfg.get("ode_steps", 4))
    rng = random.Random(int(seed))
    records = []
    rows = []
    for cache in caches:
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        generator = torch.Generator().manual_seed(rng.randrange(0, 2**31 - 1))
        source = sample_sources(spec, particles, generator)
        candidates, endpoint = rollout_task_population(
            reference, cache, spec, source, device, steps=steps,
            coefficient_steps=int(reaction_cfg.get("collection_coefficient_steps", 4)),
        )
        reward = torch.tensor([
            max(-1.0, min(1.0, float(item.fitted_r2))) if item.valid else -1.0
            for item in candidates
        ])
        active = []
        for candidate in candidates:
            mask = torch.zeros(spec.num_rows, dtype=torch.bool)
            mask[list(candidate.active_rows)] = True
            active.append(mask)
        variance = float(reward.var(unbiased=False))
        rows.append({
            "task_id": cache.task_id,
            "reward_mean": float(reward.mean()),
            "reward_variance": variance,
            "best_r2": float(reward.max()),
            "valid_rate": sum(item.valid for item in candidates) / max(len(candidates), 1),
        })
        if variance < float(reaction_cfg.get("minimum_reward_variance", 1.0e-6)):
            continue
        support = select_risk_seeking_support(
            candidates,
            minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
            top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
            max_modes=int(reaction_cfg.get("max_modes", 4)),
        )
        rows[-1]["support_count"] = len(support.selected_indices)
        rows[-1]["support_reason"] = support.reason
        if not support.supported:
            continue
        support_candidates = [candidates[index] for index in support.selected_indices]
        support_complexity = max(len(item.active_rows) for item in support_candidates)
        rows[-1]["support_expressions"] = [item.expression for item in support_candidates]
        rows[-1]["support_active_rows_max"] = support_complexity
        records.append({
            "cache": cache, "spec": spec, "source": source,
            "endpoint": endpoint, "reward": reward,
            "active": torch.stack(active), "candidates": candidates,
            "support_indices": torch.tensor(support.selected_indices, dtype=torch.long),
            "support_complexity": support_complexity,
        })
    return records, {
        "task_count": len(caches), "usable_task_count": len(records),
        "usable_task_rate": len(records) / max(len(caches), 1), "tasks": rows,
    }


def _teacher_score(batch, sphere, teachers, device):
    probability = sphere_to_probability(batch, sphere)
    advantage = torch.cat([teacher.edge_advantage for teacher in teachers]).to(device)
    active = torch.cat([teacher.active_rows for teacher in teachers]).to(device)
    probability_tangent = advantage_to_probability_tangent(batch, probability, advantage, active)
    return probability_tangent_to_sphere(batch, sphere, probability_tangent), advantage, active


def _active_fisher_distance(spec, left, right, active_rows) -> float:
    distance = 0.0
    for row in torch.nonzero(active_rows, as_tuple=False).flatten().tolist():
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        affinity = torch.sqrt(
            left[begin:end].clamp_min(1.0e-12)
            * right[begin:end].clamp_min(1.0e-12)
        ).sum().clamp(-1.0, 1.0)
        distance += float((2.0 * torch.acos(affinity)).square())
    return distance / max(int(active_rows.sum()), 1)


def _source_key_endpoint_variation(
    spec,
    source,
    endpoint,
    candidates,
    indices,
    support_indices,
    *,
    eta: float,
    epsilon: float,
    device,
):
    """Move each source toward its nearest complete high-reward DAG atom.

    The support set contains only complete graphs above the success threshold.
    Targets are rebuilt with the current source fingerprint, so inactive rows
    never inherit another particle's noise.  This is a source-local coupling,
    not a population matching or a block-marginal projection.
    """
    indices = torch.as_tensor(indices, dtype=torch.long)
    support_indices = torch.as_tensor(support_indices, dtype=torch.long)
    if support_indices.numel() == 0:
        raise ValueError("endpoint variation requires high-reward DAG support")
    local_source = source[indices]
    base_endpoint = endpoint[indices].clone()
    selected_endpoint = base_endpoint.clone()
    active = []
    assigned_global = []
    for local, global_index in enumerate(indices.tolist()):
        options = []
        for support_index in support_indices.tolist():
            atom, row_mask = endpoint_for_candidate(
                spec,
                local_source[local],
                candidates[int(support_index)],
                epsilon=float(epsilon),
            )
            options.append((
                _active_fisher_distance(
                    spec, base_endpoint[local], atom, row_mask,
                ),
                0 if int(global_index) == int(support_index) else 1,
                int(support_index),
                atom,
                row_mask,
            ))
        _distance, _not_identity, selected_global, atom, row_mask = min(
            options, key=lambda item: (item[0], item[1], item[2]),
        )
        selected_endpoint[local] = atom
        assigned_global.append(selected_global)
        active.append(row_mask)
    local_batch = pack_graphs([spec] * len(indices), device=device)
    varied_sphere, _ = sphere_bridge(
        local_batch,
        base_endpoint.flatten().to(device),
        selected_endpoint.flatten().to(device),
        float(eta),
    )
    varied_endpoint = sphere_to_probability(local_batch, varied_sphere).reshape(
        len(indices), spec.num_edges,
    ).cpu()
    return base_endpoint, varied_endpoint, torch.stack(active), {
        "assignment_change_rate": float(
            (torch.tensor(assigned_global) != indices).float().mean()
        ),
        "support_count": int(support_indices.numel()),
        "support_fraction": float(support_indices.numel() / max(len(candidates), 1)),
    }


def _endpoint_variation_to_modes(
    spec,
    source,
    base_endpoint,
    modes,
    *,
    epsilon: float,
    eta_candidates,
    correction_budget: float,
    device,
):
    """Choose a deterministic nearest complete mode and a budgeted Fisher step."""
    if not modes:
        raise ValueError("endpoint variation requires complete-DAG modes")
    source = torch.as_tensor(source).float()
    base_endpoint = torch.as_tensor(base_endpoint).float()
    target_endpoint = []
    active_rows = []
    selected_mode = []
    for particle in range(len(source)):
        options = []
        for mode_index, mode in enumerate(modes):
            atom, active = endpoint_for_candidate(
                spec, source[particle], mode, epsilon=float(epsilon),
            )
            options.append((
                _active_fisher_distance(spec, base_endpoint[particle], atom, active),
                mode_index,
                atom,
                active,
            ))
        _distance, mode_index, atom, active = min(
            options, key=lambda item: (item[0], item[1]),
        )
        # Deform only the selected complete route. Keeping inactive rows at the
        # current reference endpoint makes the bridge target consistent with
        # the explicit zero-reaction constraint on those rows.
        atom = atom.clone()
        for row in torch.nonzero(~active, as_tuple=False).flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            atom[begin:end] = base_endpoint[particle, begin:end]
        target_endpoint.append(atom)
        active_rows.append(active)
        selected_mode.append(mode_index)
    target_endpoint = torch.stack(target_endpoint)
    active_rows = torch.stack(active_rows)
    batch = pack_graphs([spec] * len(source), device=device)
    chosen = None
    for eta in sorted((float(value) for value in eta_candidates), reverse=True):
        varied_sphere, _ = sphere_bridge(
            batch,
            base_endpoint.flatten().to(device),
            target_endpoint.flatten().to(device),
            eta,
        )
        varied = sphere_to_probability(batch, varied_sphere).reshape(
            len(source), spec.num_edges,
        ).cpu()
        distances = torch.tensor([
            _active_fisher_distance(spec, base_endpoint[index], varied[index], active_rows[index])
            for index in range(len(source))
        ])
        p95 = float(torch.quantile(distances.sqrt(), 0.95))
        if p95 <= float(correction_budget) + 1.0e-8:
            chosen = (eta, varied, distances, p95)
            break
    if chosen is None:
        eta = min(float(value) for value in eta_candidates)
        varied_sphere, _ = sphere_bridge(
            batch,
            base_endpoint.flatten().to(device),
            target_endpoint.flatten().to(device),
            eta,
        )
        varied = sphere_to_probability(batch, varied_sphere).reshape(
            len(source), spec.num_edges,
        ).cpu()
        distances = torch.tensor([
            _active_fisher_distance(spec, base_endpoint[index], varied[index], active_rows[index])
            for index in range(len(source))
        ])
        p95 = float(torch.quantile(distances.sqrt(), 0.95))
        if p95 > float(correction_budget) + 1.0e-8:
            return None, {
                "reason": "correction_budget_rejected",
                "eta": eta,
                "correction_p95": p95,
            }
        chosen = (eta, varied, distances, p95)
    eta, varied, distances, p95 = chosen
    return {
        "base_endpoint": base_endpoint,
        "varied_endpoint": varied,
        "active_rows": active_rows,
        "selected_mode": torch.tensor(selected_mode, dtype=torch.long),
        "endpoint_distance": distances.clamp_min(1.0e-6),
        "eta": eta,
    }, {
        "eta": eta,
        "correction_p95": p95,
        "mode_count": len(modes),
    }


def _collect_full_reaction_populations(reference, caches, cfg, device, *, seed: int):
    """Collect independent support/query banks for full-reaction meta training."""
    reaction_cfg = cfg.get("reaction_stage", {})
    particles = int(reaction_cfg.get("particles", 16))
    steps = int(reaction_cfg.get("ode_steps", 4))
    records = []
    rows = []
    for task_index, cache in enumerate(caches):
        task_seed = int(seed) + task_index * 1009
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        support_source = sample_sources(
            spec, particles,
            torch.Generator().manual_seed(task_seed + 1),
        )
        query_source = sample_sources(
            spec, particles,
            torch.Generator().manual_seed(task_seed + 2),
        )
        support_candidates, support_endpoint = rollout_task_population(
            reference, cache, spec, support_source, device, steps=steps,
            coefficient_steps=int(reaction_cfg.get("collection_coefficient_steps", 1)),
        )
        selection = select_risk_seeking_support(
            support_candidates,
            minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
            top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
            max_modes=int(reaction_cfg.get("max_modes", 4)),
        )
        exploration_used = False
        if not selection.supported and int(reaction_cfg.get("exploration_particles", 16)) > 0:
            extra_count = int(reaction_cfg.get("exploration_particles", 16))
            extra_source = sample_sources(
                spec, extra_count,
                torch.Generator().manual_seed(task_seed + 3),
            )
            extra_candidates, extra_endpoint = rollout_task_population(
                reference, cache, spec, extra_source, device, steps=steps,
                coefficient_steps=int(reaction_cfg.get("collection_coefficient_steps", 1)),
            )
            support_source = torch.cat([support_source, extra_source])
            support_endpoint = torch.cat([support_endpoint, extra_endpoint])
            support_candidates = [*support_candidates, *extra_candidates]
            selection = select_risk_seeking_support(
                support_candidates,
                minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
                top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
                max_modes=int(reaction_cfg.get("max_modes", 4)),
            )
            exploration_used = True
        row = {
            "task_id": cache.task_id,
            "best_r2": selection.best_r2,
            "support_count": len(selection.selected_indices),
            "support_reason": selection.reason,
            "valid_rate": sum(item.valid for item in support_candidates) / max(len(support_candidates), 1),
            "exploration_used": exploration_used,
        }
        rows.append(row)
        if not selection.supported:
            continue
        modes = [support_candidates[index] for index in selection.selected_indices]
        query_candidates, query_endpoint = rollout_task_population(
            reference, cache, spec, query_source, device, steps=steps,
            coefficient_steps=int(reaction_cfg.get("collection_coefficient_steps", 1)),
        )
        complexity = max(len(mode.active_rows) for mode in modes)
        row.update({
            "support_expressions": [mode.expression for mode in modes],
            "support_active_rows_max": complexity,
            "query_best_r2": max(item.fitted_r2 for item in query_candidates),
        })
        records.append({
            "cache": cache,
            "spec": spec,
            "modes": modes,
            "support_source": support_source,
            "support_endpoint": support_endpoint,
            "query_source": query_source,
            "query_endpoint": query_endpoint,
            "support_complexity": complexity,
        })
    return records, {
        "task_count": len(caches),
        "supported_task_count": len(records),
        "support_task_rate": len(records) / max(len(caches), 1),
        "tasks": rows,
    }


def _reaction_batch(
    reference,
    critic,
    preconditioner,
    caches,
    cfg,
    device,
    rng,
    support_records=None,
):
    reaction_cfg = cfg.get("reaction_stage", {})
    particles = int(reaction_cfg.get("particles", 16))
    rollout_steps = int(reaction_cfg.get("ode_steps", 4))
    endpoint_epsilon = float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1))
    sources_all = []
    targets_all = []
    specs_all = []
    contexts_x = []
    contexts_y = []
    active_all = []
    supported = 0
    support_failures = 0
    support_best = []
    if support_records is not None:
        for record in support_records:
            cache = record["cache"]; spec = record["spec"]
            supported += 1; support_best.append(float(record["best_r2"]))
            for pair in record["pairs"]:
                sources_all.append(pair["source"]); targets_all.append(pair["target"])
                specs_all.append(spec); contexts_x.append(cache.x); contexts_y.append(cache.y)
                active_all.append(pair["active"])
    else:
        for cache in caches:
            spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
            generator = torch.Generator().manual_seed(rng.randrange(0, 2**31 - 1))
            source = sample_sources(spec, particles, generator)
            candidates, _endpoint = _rollout_sources(
                reference, cache, spec, source, device, rollout_steps,
            )
            selection = select_risk_seeking_support(
                candidates,
                minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
                top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
                max_modes=int(reaction_cfg.get("max_modes", 4)),
            )
            support_best.append(selection.best_r2)
            if not selection.supported:
                support_failures += 1
                continue
            supported += 1
            selected = [candidates[index] for index in selection.selected_indices]
            weights = torch.ones(len(selected), dtype=torch.float32) / len(selected)
            assignment = systematic_source_targets(weights, source, spec)
            for particle, selected_index in enumerate(assignment.tolist()):
                target, active = endpoint_for_candidate(
                    spec,
                    source[particle],
                    selected[int(selected_index)],
                    epsilon=endpoint_epsilon,
                )
                sources_all.append(source[particle])
                targets_all.append(target)
                specs_all.append(spec)
                contexts_x.append(cache.x)
                contexts_y.append(cache.y)
                active_all.append(active)
    if not specs_all:
        return None, {
            "supported_task_count": 0,
            "support_failure_count": support_failures,
            "support_best_r2_mean": sum(support_best) / max(len(support_best), 1),
        }

    batch = pack_graphs(specs_all, device=device)
    p0 = torch.cat(sources_all).to(device)
    p1 = torch.cat(targets_all).to(device)
    active = torch.cat(active_all).to(device)
    context = GraphTaskContext.from_tasks(
        contexts_x,
        contexts_y,
        probe_count=critic.cfg.probe_count,
    ).to(device)
    t = rng.uniform(0.05, 0.95)
    sphere, bridge_velocity = sphere_bridge(batch, p0, p1, t)
    with torch.no_grad():
        reference_velocity = reference.forward_sphere(batch, sphere, context, t)
        probability = sphere_to_probability(batch, sphere).cpu()
        teachers = []
        for graph, (spec, x, y) in enumerate(zip(specs_all, contexts_x, contexts_y)):
            eb = int(batch.graph_edge_ptr[graph]); ee = int(batch.graph_edge_ptr[graph + 1])
            teachers.append(build_advantage_teacher_batch(
                spec,
                probability[eb:ee],
                x,
                y,
                seed=rng.randrange(0, 2**31 - 1),
                max_rows=int(reaction_cfg.get("teacher_rows", 4)),
            ))
        teacher_score, teacher_advantage, teacher_active = _teacher_score(
            batch, sphere, teachers, device,
        )

    _critic_probability, predicted_advantage = critic.forward_advantage(
        batch, sphere, context, t,
    )
    teacher_edge_mask = teacher_active[batch.edge_row]
    if bool(teacher_edge_mask.any()):
        critic_loss = (
            predicted_advantage[teacher_edge_mask] - teacher_advantage[teacher_edge_mask]
        ).square().mean()
    else:
        critic_loss = predicted_advantage.sum() * 0.0
    predicted_score = critic.forward_sphere_score(batch, sphere, context, t, teacher_active)
    predicted = preconditioner(batch, sphere, context, t, predicted_score)
    residual_target = bridge_velocity - reference_velocity
    reaction_loss, metrics = complete_bridge_residual_loss(
        batch,
        predicted,
        residual_target,
        active,
        inactive_weight=float(reaction_cfg.get("inactive_weight", 0.05)),
    )
    exact_prediction = preconditioner(batch, sphere, context, t, teacher_score)
    exact_loss, exact_metrics = complete_bridge_residual_loss(
        batch, exact_prediction, residual_target, active,
        inactive_weight=float(reaction_cfg.get("inactive_weight", 0.05)),
    )
    critic_weight = float(reaction_cfg.get("critic_weight", 1.0))
    # The deployed path is critic -> task score -> PSD geometry.  The exact-teacher
    # term separately teaches geometry and prevents a weak critic from hiding a bad
    # preconditioner during the small gate.
    total = reaction_loss + exact_loss + critic_weight * critic_loss
    metrics.update({
        "total_loss": float(total.detach().cpu()),
        "critic_loss": float(critic_loss.detach().cpu()),
        "exact_teacher_reaction_loss": exact_metrics["loss"],
        "supported_task_count": supported,
        "support_failure_count": support_failures,
        "support_best_r2_mean": sum(support_best) / max(len(support_best), 1),
        "teacher_graph_evaluations": sum(item.graph_evaluations for item in teachers),
    })
    return total, metrics


def _projected_task_meta_loss(reference, basis, record, cfg, device, *, seed: int):
    """Support/query meta-loss for one task's endpoint reward response."""
    reaction_cfg = cfg.get("reaction_stage", {})
    spec = record["spec"]
    count = int(record["source"].shape[0])
    if count < 4:
        return None, {"reason": "population_too_small"}
    split = max(2, count // 2)
    batch = pack_graphs([spec] * count, device=device)
    p0 = record["source"].flatten().to(device)
    reward = record["reward"].to(device)
    rng = random.Random(int(seed))
    draw = rng.random()
    if draw < 0.25:
        t = 0.0
    elif draw < 0.5:
        t = 0.1 * rng.random()
    else:
        t = 0.1 + 0.9 * rng.random()
    support_indices = torch.arange(split)
    query_indices = torch.arange(split, count)
    eta = float(reaction_cfg.get("endpoint_tilt_step", 0.25))
    epsilon = float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1))
    base = record["endpoint"].clone()
    varied = base.clone()
    active_rows = torch.zeros((count, spec.num_rows), dtype=torch.bool)
    support_base, support_varied, support_active, support_tilt = _source_key_endpoint_variation(
        spec, record["source"], record["endpoint"], record["candidates"],
        support_indices, record["support_indices"], eta=eta, epsilon=epsilon,
        device=device,
    )
    query_base, query_varied, query_active, query_tilt = _source_key_endpoint_variation(
        spec, record["source"], record["endpoint"], record["candidates"],
        query_indices, record["support_indices"], eta=eta, epsilon=epsilon,
        device=device,
    )
    tilt_information = support_tilt["assignment_change_rate"]
    if tilt_information < float(reaction_cfg.get("minimum_tilt_information", 0.01)):
        return None, {
            "reason": "insufficient_tilt_information",
            "tilt_information": tilt_information,
        }
    base[support_indices] = support_base; varied[support_indices] = support_varied
    base[query_indices] = query_base; varied[query_indices] = query_varied
    active_rows[support_indices] = support_active; active_rows[query_indices] = query_active
    _base_sphere, _base_velocity = sphere_bridge(batch, p0, base.flatten().to(device), t)
    varied_sphere, varied_velocity = sphere_bridge(
        batch, p0, varied.flatten().to(device), t,
    )
    context = GraphTaskContext.from_tasks(
        [record["cache"].x] * count, [record["cache"].y] * count,
        probe_count=basis.cfg.probe_count,
    ).to(device)
    with torch.no_grad():
        reference_velocity = reference.forward_sphere(
            batch, varied_sphere, context, t,
        )
    bridge_delta = project_sphere_tangent(
        batch, varied_sphere, varied_velocity - reference_velocity,
    )
    tangent_basis = basis(batch, varied_sphere, context, t)
    time_channels = int(reaction_cfg.get("coefficient_time_channels", 1))
    tangent_basis = expand_time_basis(batch, tangent_basis, t, time_channels)
    support_indices = support_indices.to(device); query_indices = query_indices.to(device)
    coefficient, solve_metrics = solve_bridge_delta_coefficient(
        batch, tangent_basis, bridge_delta, active_rows.flatten().to(device),
        ridge=float(reaction_cfg.get("coefficient_ridge", 1.0e-3)),
        inactive_weight=float(reaction_cfg.get("basis_inactive_weight", 0.05)),
        graph_indices=support_indices,
    )
    losses = []
    cosines = []
    inactive_penalties = []
    for local, graph in enumerate(query_indices.tolist()):
        graph_edges = batch.edge_graph == int(graph)
        active_edges = graph_edges & active_rows.flatten().to(device)[batch.edge_row]
        if bool(active_edges.any()):
            prediction = tangent_basis[active_edges] @ coefficient
            target = bridge_delta[active_edges]
            losses.append(4.0 * (prediction - target).square().mean())
            denom = prediction.norm() * target.norm()
            if float(denom.detach().cpu()) > 1.0e-8:
                cosines.append((prediction * target).sum() / denom)
        inactive_edges = graph_edges & (~active_rows.flatten().to(device)[batch.edge_row])
        if bool(inactive_edges.any()):
            inactive_penalties.append(
                (tangent_basis[inactive_edges] @ coefficient).square().mean()
            )
    if not losses:
        return None, {"reason": "no_query_active_edges"}
    query_loss = torch.stack(losses).mean()
    inactive_loss = (
        torch.stack(inactive_penalties).mean()
        if inactive_penalties else query_loss * 0.0
    )
    total = query_loss + float(reaction_cfg.get("basis_inactive_weight", 0.01)) * inactive_loss
    return total, {
        "loss": float(total.detach().cpu()),
        "query_loss": float(query_loss.detach().cpu()),
        "inactive_basis_loss": float(inactive_loss.detach().cpu()),
        "query_cosine": float(torch.stack(cosines).mean().detach().cpu()) if cosines else 0.0,
        "support_count": support_tilt["support_count"],
        "support_fraction": support_tilt["support_fraction"],
        "support_assignment_change_rate": support_tilt["assignment_change_rate"],
        "query_assignment_change_rate": query_tilt["assignment_change_rate"],
        "tilt_information": tilt_information,
        "coefficient_norm": solve_metrics["coefficient_norm"],
        "bridge_delta_rms": solve_metrics["bridge_delta_rms"],
        "reward_variance": float(reward.var(unbiased=False).detach().cpu()),
        "t": t,
    }


def _train_projected_reaction(cfg: dict, *, profile_only: bool = False) -> dict:
    reference_path = _reference_path(cfg)
    payload = torch.load(reference_path, map_location="cpu", weights_only=False)
    local_cfg = copy.deepcopy(cfg)
    local_cfg["graph"] = copy.deepcopy(payload.get("graph", cfg.get("graph", {})))
    seed, device, _root, caches = _load_training_inputs(local_cfg, allow_gt_bootstrap=False)
    reference = load_reference_checkpoint(reference_path, device)
    reaction_cfg = local_cfg.get("reaction_stage", {})
    basis = SharedTangentBasis(
        reference.cfg, rank=int(reaction_cfg.get("rank", 8)),
        message_layers=int(reaction_cfg.get("basis_message_layers", 5)),
        explicit_features=bool(reaction_cfg.get("basis_explicit_features", True)),
        task_conditioned=bool(reaction_cfg.get("basis_task_conditioned", True)),
        downstream_features=bool(reaction_cfg.get("basis_downstream_features", False)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        basis.parameters(), lr=float(reaction_cfg.get("lr", 3.0e-4)),
    )
    out = _reaction_output(cfg); diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(local_cfg, indent=2))
    populations, population_summary = _collect_projected_populations(
        reference, caches, local_cfg, device, seed=seed + 2500,
    )
    (diagnostics / "endpoint_population.json").write_text(
        json.dumps(population_summary, indent=2)
    )
    if not populations:
        summary = {"status": "support_rejected", **population_summary}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return {"status": "support_rejected", "out": str(out), "summary": summary}
    task_batch = int(reaction_cfg.get("task_batch_size", 4))
    profile_steps = int(reaction_cfg.get("profile_steps", 2))
    order = list(range(len(populations)))
    rng = random.Random(seed + 3101)
    complexity_order = sorted(
        order, key=lambda index: int(populations[index]["support_complexity"]),
    )
    middle = max(1, len(complexity_order) // 2)
    shallow = complexity_order[:middle]
    deep = complexity_order[middle:] or complexity_order[:middle]

    def balanced_indices(count: int):
        first = max(1, int(count) // 2)
        second = max(0, int(count) - first)
        selected = (
            rng.sample(shallow, first) if len(shallow) >= first
            else [rng.choice(shallow) for _ in range(first)]
        )
        selected.extend(
            rng.sample(deep, second) if len(deep) >= second
            else [rng.choice(deep) for _ in range(second)]
        )
        rng.shuffle(selected)
        return selected

    def run_step(indices, step_seed, *, update):
        optimizer.zero_grad(set_to_none=True)
        losses = []; rows = []
        for offset, index in enumerate(indices):
            loss, metrics = _projected_task_meta_loss(
                reference, basis, populations[index], local_cfg, device,
                seed=step_seed + offset,
            )
            if loss is not None:
                losses.append(loss); rows.append(metrics)
        if not losses:
            return None, {"usable_task_count": 0}
        total = torch.stack(losses).mean()
        if update:
            total.backward()
            torch.nn.utils.clip_grad_norm_(basis.parameters(), float(reaction_cfg.get("grad_clip", 1.0)))
            optimizer.step()
        keys = sorted({key for row in rows for key in row})
        mean = {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}
        return total, {"usable_task_count": len(rows), **mean}

    profile_times = []; profile_rows = []
    for step in range(profile_steps):
        indices = balanced_indices(min(task_batch, len(order)))
        started = time.perf_counter(); _loss, metrics = run_step(indices, seed + 40_000 + step, update=False)
        if device.type == "cuda": torch.cuda.synchronize(device)
        profile_times.append(time.perf_counter() - started); profile_rows.append(metrics)
    profile = {
        "steps": profile_steps,
        "step_mean_seconds": sum(profile_times) / max(len(profile_times), 1),
        "step_p95_seconds": sorted(profile_times)[max(0, int(0.95 * len(profile_times)) - 1)],
        "last_metrics": profile_rows[-1], "device": str(device),
    }
    (diagnostics / "profile.json").write_text(json.dumps(profile, indent=2))
    if profile_only:
        return {"status": "profile_only", "out": str(out), "profile": profile,
                "population": population_summary}
    steps = int(reaction_cfg.get("steps", 64)); curve = []; started = time.perf_counter()
    for step in range(steps):
        indices = balanced_indices(min(task_batch, len(order)))
        _loss, metrics = run_step(indices, seed + 50_000 + step * 101, update=True)
        row = {"step": step + 1, **metrics, "elapsed_seconds": time.perf_counter() - started}
        curve.append(row)
        if (step + 1) % int(reaction_cfg.get("log_every", 4)) == 0:
            print(json.dumps(row), flush=True)
            (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
    checkpoint = {
        "algorithm": LEGACY_REACTION_ALGORITHM,
        "reaction_mode": "projected_tangent_basis",
        "reference_checkpoint": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "basis": basis.state_dict(),
        "model_config": reference.cfg.__dict__,
        "graph": local_cfg["graph"],
        "reaction_config": reaction_cfg,
        "gt_inference": False,
        "theta0_conditioning": "none",
    }
    torch.save(checkpoint, out / "mainline.pt")
    summary = {
        "status": "complete", "reaction_mode": checkpoint["reaction_mode"],
        "training_seconds": time.perf_counter() - started, "steps": steps,
        "reference_sha256": checkpoint["reference_sha256"],
        "population": population_summary, "last": curve[-1] if curve else {},
        "profile": profile,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"status": "complete", "out": str(out), "summary": summary}


def _full_bridge_batch(reference, record, bank: str, cfg, device):
    reaction_cfg = cfg.get("reaction_stage", {})
    times = tuple(float(value) for value in reaction_cfg.get(
        "adaptation_times", (0.0, 0.25, 0.5, 0.75),
    ))
    source = record[f"{bank}_source"]
    endpoint = record[f"{bank}_endpoint"]
    variation, variation_metrics = _endpoint_variation_to_modes(
        record["spec"],
        source,
        endpoint,
        record["modes"],
        epsilon=float(reaction_cfg.get("target_endpoint_epsilon", 0.1)),
        eta_candidates=reaction_cfg.get("endpoint_tilt_steps", (0.25, 0.125, 0.0625)),
        correction_budget=float(reaction_cfg.get("correction_p95_budget", 0.25)),
        device=device,
    )
    if variation is None:
        return None, variation_metrics
    count = len(source)
    spec = record["spec"]
    batch = pack_graphs([spec] * (count * len(times)), device=device)
    p0 = torch.cat([source.flatten() for _ in times]).to(device)
    p1 = torch.cat([variation["varied_endpoint"].flatten() for _ in times]).to(device)
    graph_times = torch.tensor(
        [value for value in times for _ in range(count)],
        device=device,
        dtype=p0.dtype,
    )
    sphere, target_velocity = sphere_bridge(batch, p0, p1, graph_times)
    context = GraphTaskContext.from_tasks(
        [record["cache"].x] * batch.num_graphs,
        [record["cache"].y] * batch.num_graphs,
        probe_count=reference.cfg.probe_count,
    ).to(device)
    with torch.no_grad():
        reference_velocity = reference.forward_sphere(
            batch, sphere, context, graph_times,
        )
    target = project_sphere_tangent(
        batch, sphere, target_velocity - reference_velocity,
    )
    active = torch.cat([
        variation["active_rows"].flatten() for _ in times
    ]).to(device)
    endpoint_distance = torch.cat([
        variation["endpoint_distance"] for _ in times
    ]).to(device)
    return {
        "batch": batch,
        "sphere": sphere,
        "context": context,
        "t": graph_times,
        "target": target,
        "active_rows": active,
        "endpoint_distance": endpoint_distance,
        "variation": variation,
    }, variation_metrics


def _full_head_loss(
    reference, head, bridge, inactive_weight: float, inactive_ratio_limit: float = 0.02,
):
    field = FullReactionField(reference, head)
    prediction = field.reaction_sphere(
        bridge["batch"], bridge["sphere"], bridge["context"], bridge["t"],
    )
    return complete_route_residual_loss(
        bridge["batch"],
        prediction,
        bridge["target"],
        bridge["active_rows"],
        bridge["endpoint_distance"],
        inactive_weight=inactive_weight,
        inactive_ratio_limit=inactive_ratio_limit,
    )


def _train_full_reaction(cfg: dict, *, profile_only: bool = False) -> dict:
    reference_path = _reference_path(cfg)
    reference_payload = torch.load(reference_path, map_location="cpu", weights_only=False)
    local_cfg = copy.deepcopy(cfg)
    local_cfg["graph"] = copy.deepcopy(reference_payload.get("graph", cfg.get("graph", {})))
    seed, device, _root, caches = _load_training_inputs(local_cfg, allow_gt_bootstrap=False)
    torch.manual_seed(seed)
    random.seed(seed)
    reference = load_reference_checkpoint(reference_path, device)
    reaction_cfg = local_cfg.get("reaction_stage", {})
    shared_head = FullReactionHead(
        int(reference.cfg.hidden), int(reference.reference.edge_meta_dim),
        message_layers=int(reaction_cfg.get("reaction_message_layers", 2)),
    ).to(device)
    outer_optimizer = torch.optim.AdamW(
        shared_head.parameters(), lr=float(reaction_cfg.get("lr", 3.0e-4)),
    )
    out = _reaction_output(local_cfg)
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(local_cfg, indent=2))
    records, population_summary = _collect_full_reaction_populations(
        reference, caches, local_cfg, device, seed=seed + 2500,
    )
    (diagnostics / "endpoint_population.json").write_text(
        json.dumps(population_summary, indent=2)
    )
    if not records:
        summary = {"status": "support_rejected", **population_summary}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return {"status": "support_rejected", "out": str(out), "summary": summary}

    order = list(range(len(records)))
    complexity_order = sorted(order, key=lambda index: records[index]["support_complexity"])
    middle = max(1, len(complexity_order) // 2)
    shallow = complexity_order[:middle]
    deep = complexity_order[middle:] or shallow
    rng = random.Random(seed + 3101)
    task_batch = min(int(reaction_cfg.get("task_batch_size", 4)), len(records))
    inner_steps = int(reaction_cfg.get("meta_inner_steps", 1))
    inner_lr = float(reaction_cfg.get("meta_inner_lr", 1.0e-2))
    inactive_weight = float(reaction_cfg.get("inactive_weight", 0.05))
    inactive_ratio_limit = float(reaction_cfg.get("inactive_ratio_limit", 0.02))

    def choose_records():
        first = max(1, task_batch // 2)
        second = task_batch - first
        selected = (
            rng.sample(shallow, first) if len(shallow) >= first
            else [rng.choice(shallow) for _ in range(first)]
        )
        selected.extend(
            rng.sample(deep, second) if len(deep) >= second
            else [rng.choice(deep) for _ in range(second)]
        )
        rng.shuffle(selected)
        return selected

    def meta_step(indices, *, update: bool):
        outer_optimizer.zero_grad(set_to_none=True)
        accumulated = [torch.zeros_like(parameter) for parameter in shared_head.parameters()]
        rows = []
        usable = 0
        for index in indices:
            record = records[index]
            support_bridge, support_metrics = _full_bridge_batch(
                reference, record, "support", local_cfg, device,
            )
            query_bridge, query_metrics = _full_bridge_batch(
                reference, record, "query", local_cfg, device,
            )
            if support_bridge is None or query_bridge is None:
                continue
            local_head = shared_head.task_copy().to(device)
            inner_optimizer = torch.optim.SGD(local_head.parameters(), lr=inner_lr)
            support_loss = None
            for _ in range(inner_steps):
                inner_optimizer.zero_grad(set_to_none=True)
                support_loss, _support_row = _full_head_loss(
                    reference, local_head, support_bridge, inactive_weight,
                    inactive_ratio_limit,
                )
                support_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    local_head.parameters(), float(reaction_cfg.get("grad_clip", 1.0)),
                )
                inner_optimizer.step()
            query_loss, query_row = _full_head_loss(
                reference, local_head, query_bridge, inactive_weight,
                inactive_ratio_limit,
            )
            gradients = torch.autograd.grad(query_loss, tuple(local_head.parameters()))
            for accumulator, gradient in zip(accumulated, gradients):
                accumulator.add_(gradient.detach())
            rows.append({
                "support_loss": float(support_loss.detach()) if support_loss is not None else 0.0,
                "query_loss": query_row["loss"],
                "query_active_loss": query_row["active_loss"],
                "query_inactive_loss": query_row["inactive_loss"],
                "query_inactive_to_active_ratio": query_row["inactive_to_active_ratio"],
                "query_active_cosine": query_row["active_cosine"],
                "support_eta": support_metrics["eta"],
                "query_eta": query_metrics["eta"],
                "query_correction_p95": query_metrics["correction_p95"],
            })
            usable += 1
        if not usable:
            return {"usable_task_count": 0}
        if update:
            for parameter, gradient in zip(shared_head.parameters(), accumulated):
                parameter.grad = gradient / usable
            torch.nn.utils.clip_grad_norm_(
                shared_head.parameters(), float(reaction_cfg.get("grad_clip", 1.0)),
            )
            outer_optimizer.step()
        keys = sorted({key for row in rows for key in row})
        return {
            "usable_task_count": usable,
            **{key: sum(float(row[key]) for row in rows) / usable for key in keys},
        }

    profile_steps = int(reaction_cfg.get("profile_steps", 2))
    profile_times = []
    profile_rows = []
    for _ in range(profile_steps):
        started = time.perf_counter()
        profile_rows.append(meta_step(choose_records(), update=False))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile_times.append(time.perf_counter() - started)
    profile = {
        "steps": profile_steps,
        "step_mean_seconds": sum(profile_times) / max(len(profile_times), 1),
        "step_p95_seconds": sorted(profile_times)[max(0, int(0.95 * len(profile_times)) - 1)],
        "last_metrics": profile_rows[-1] if profile_rows else {},
        "device": str(device),
    }
    (diagnostics / "profile.json").write_text(json.dumps(profile, indent=2))
    if profile_only:
        return {
            "status": "profile_only", "out": str(out), "profile": profile,
            "population": population_summary,
        }
    if profile["step_p95_seconds"] > float(reaction_cfg.get("profile_step_p95_limit", 30.0)):
        return {"status": "profile_rejected", "out": str(out), "profile": profile}

    curve = []
    best_state = copy.deepcopy(shared_head.state_dict())
    best_row = None
    best_step = 0

    def is_better_checkpoint(row, current):
        if int(row.get("usable_task_count", 0)) == 0:
            return False
        if current is None:
            return True
        limit = float(reaction_cfg.get("inactive_ratio_limit", 0.02))
        row_feasible = float(row.get("query_inactive_to_active_ratio", float("inf"))) <= limit
        current_feasible = float(current.get("query_inactive_to_active_ratio", float("inf"))) <= limit
        if row_feasible != current_feasible:
            return row_feasible
        if row_feasible:
            if row["query_active_cosine"] != current["query_active_cosine"]:
                return row["query_active_cosine"] > current["query_active_cosine"]
            return row["query_active_loss"] < current["query_active_loss"]
        if row["query_inactive_to_active_ratio"] != current["query_inactive_to_active_ratio"]:
            return row["query_inactive_to_active_ratio"] < current["query_inactive_to_active_ratio"]
        return row["query_active_cosine"] > current["query_active_cosine"]

    started = time.perf_counter()
    for step in range(int(reaction_cfg.get("steps", 64))):
        metrics = meta_step(choose_records(), update=True)
        row = {"step": step + 1, **metrics, "elapsed_seconds": time.perf_counter() - started}
        curve.append(row)
        if is_better_checkpoint(row, best_row):
            best_state = copy.deepcopy(shared_head.state_dict())
            best_row = copy.deepcopy(row)
            best_step = step + 1
        if (step + 1) % int(reaction_cfg.get("log_every", 4)) == 0:
            print(json.dumps(row), flush=True)
            (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
    shared_head.load_state_dict(best_state)
    checkpoint = {
        "algorithm": FULL_REACTION_ALGORITHM,
        "reaction_mode": "full_reaction_meta",
        "reference_checkpoint": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "reaction_head": shared_head.state_dict(),
        "model_config": reference.cfg.__dict__,
        "graph": local_cfg["graph"],
        "reaction_config": reaction_cfg,
        "selected_step": best_step,
        "gt_inference": False,
        "theta0_conditioning": "none",
    }
    torch.save(checkpoint, out / "mainline.pt")
    summary = {
        "status": "complete",
        "algorithm": FULL_REACTION_ALGORITHM,
        "reaction_mode": "full_reaction_meta",
        "training_seconds": time.perf_counter() - started,
        "steps": len(curve),
        "reference_sha256": checkpoint["reference_sha256"],
        "population": population_summary,
        "last": curve[-1] if curve else {},
        "selected": best_row or {},
        "selected_step": best_step,
        "profile": profile,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"status": "complete", "out": str(out), "summary": summary}


def train_reaction(cfg: dict, *, profile_only: bool = False) -> dict:
    mode = str(cfg.get("reaction_stage", {}).get("mode", "full_reaction_meta"))
    if mode in {
        "disabled_until_reference_gate",
        "disabled_until_covariance_reaction_ready",
    }:
        raise RuntimeError(
            "reaction training is disabled until the independent-source completion-"
            "covariance B_phi @ a_D implementation is ready; the accepted conditional "
            "RLFM stage-two checkpoint remains the active reference, while "
            "full_reaction_meta is only a legacy route-teacher diagnostic"
        )
    if mode == "full_reaction_meta":
        return _train_full_reaction(cfg, profile_only=profile_only)
    if mode == "projected_tangent_basis":
        return _train_projected_reaction(cfg, profile_only=profile_only)
    reference_path = _reference_path(cfg)
    reference_payload = torch.load(reference_path, map_location="cpu", weights_only=False)
    local_cfg = copy.deepcopy(cfg)
    # A promoted regression reference may use an older graph view.  Reaction
    # must live on exactly the field's graph; future universal references carry
    # their own universal graph signature through the same checkpoint key.
    local_cfg["graph"] = copy.deepcopy(reference_payload.get("graph", cfg.get("graph", {})))
    seed, device, _data_root, caches = _load_training_inputs(local_cfg, allow_gt_bootstrap=False)
    torch.manual_seed(seed)
    random.seed(seed)
    reference = load_reference_checkpoint(reference_path, device)
    model_cfg = reference.cfg
    critic = SemanticAdvantageCritic(model_cfg).to(device)
    reaction_cfg = cfg.get("reaction_stage", {})
    preconditioner = FisherPreconditioner(
        model_cfg,
        rank=int(reaction_cfg.get("rank", 8)),
        identity=float(reaction_cfg.get("identity", 0.1)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        [*critic.parameters(), *preconditioner.parameters()],
        lr=float(reaction_cfg.get("lr", 3.0e-4)),
    )
    out = _reaction_output(cfg)
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    support_pool, support_summary = _collect_reaction_support(
        reference, caches, local_cfg, device, seed=seed + 2500,
    )
    (diagnostics / "support_pool.json").write_text(json.dumps(support_summary, indent=2))
    if not support_pool:
        summary = {"status": "support_rejected", **support_summary,
                   "reference_sha256": sha256_file(reference_path)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return {"status": "support_rejected", "out": str(out), "summary": summary}
    batch_size = int(reaction_cfg.get("task_batch_size", 4))
    profile_steps = int(reaction_cfg.get("profile_steps", 2))
    formal_steps = int(reaction_cfg.get("steps", 64))
    rng = random.Random(seed + 3101)
    order = list(range(len(support_pool)))
    profile_times = []
    profile_metrics = []
    for step in range(profile_steps):
        selected = [support_pool[order[(step * batch_size + offset) % len(order)]] for offset in range(min(batch_size, len(order)))]
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = _reaction_batch(
            reference, critic, preconditioner, [], local_cfg, device, rng,
            support_records=selected,
        )
        if loss is not None:
            loss.backward(); optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile_times.append(time.perf_counter() - started)
        profile_metrics.append(metrics)
    profile = {
        "steps": profile_steps,
        "step_mean_seconds": sum(profile_times) / max(len(profile_times), 1),
        "step_p95_seconds": sorted(profile_times)[max(0, int(0.95 * len(profile_times)) - 1)],
        "last_metrics": profile_metrics[-1] if profile_metrics else {},
        "device": str(device),
    }
    (diagnostics / "profile.json").write_text(json.dumps(profile, indent=2))
    if profile_only:
        return {"status": "profile_only", "out": str(out), "profile": profile}
    limit = float(reaction_cfg.get("profile_step_p95_limit", 30.0))
    if profile["step_p95_seconds"] > limit:
        return {"status": "profile_rejected", "out": str(out), "profile": profile}

    curve = []
    started = time.perf_counter()
    for step in range(formal_steps):
        rng.shuffle(order)
        selected = [support_pool[index] for index in order[: min(batch_size, len(order))]]
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = _reaction_batch(
            reference, critic, preconditioner, [], local_cfg, device, rng,
            support_records=selected,
        )
        if loss is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*critic.parameters(), *preconditioner.parameters()],
                float(reaction_cfg.get("grad_clip", 1.0)),
            )
            optimizer.step()
        row = {"step": step + 1, **metrics, "elapsed_seconds": time.perf_counter() - started}
        curve.append(row)
        if (step + 1) % int(reaction_cfg.get("log_every", 4)) == 0:
            print(json.dumps(row), flush=True)
            (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
    checkpoint = {
        "algorithm": LEGACY_REACTION_ALGORITHM,
        "reference_checkpoint": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "reference_stage": "conditional_rlfm",
        "critic": critic.state_dict(),
        "preconditioner": preconditioner.state_dict(),
        "model_config": model_cfg.__dict__,
        "graph": local_cfg.get("graph", {}),
        "reaction_config": reaction_cfg,
        "task_adapter": {"rank": int(cfg.get("eval", {}).get("adapter_rank", 4))},
        "gt_inference": False,
        "theta0_conditioning": "none",
    }
    torch.save(checkpoint, out / "mainline.pt")
    summary = {
        "status": "complete",
        "training_seconds": time.perf_counter() - started,
        "reference_sha256": checkpoint["reference_sha256"],
        "steps": formal_steps,
        "support_failure_rate": 1.0 - float(support_summary["support_task_rate"]),
        "support_pool": support_summary,
        "last": curve[-1] if curve else {},
        "profile": profile,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"status": "complete", "out": str(out), "summary": summary}


def load_legacy_mainline_checkpoint(path: str | Path, device):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("algorithm") not in {
        LEGACY_REACTION_ALGORITHM, LEGACY_MAINLINE_ALGORITHM,
    }:
        raise ValueError("checkpoint is not semantic_preconditioned_rlfm")
    reference_path = Path(payload["reference_checkpoint"])
    if sha256_file(reference_path) != payload["reference_sha256"]:
        raise ValueError("reference checkpoint checksum mismatch")
    config = GraphVelocityConfig(**payload["model_config"])
    reference = load_reference_checkpoint(reference_path, device)
    if payload.get("reaction_mode") == "projected_tangent_basis":
        basis = SharedTangentBasis(
            config, rank=int(payload["reaction_config"].get("rank", 8)),
            message_layers=int(payload["reaction_config"].get(
                "basis_message_layers", config.message_layers,
            )),
            explicit_features=bool(payload["reaction_config"].get(
                "basis_explicit_features", False,
            )),
            task_conditioned=bool(payload["reaction_config"].get(
                "basis_task_conditioned", False,
            )),
            downstream_features=bool(payload["reaction_config"].get(
                "basis_downstream_features", False,
            )),
        ).to(device)
        basis.load_state_dict(payload["basis"]); basis.eval()
        time_channels = int(payload["reaction_config"].get("coefficient_time_channels", 1))
        coefficient = torch.zeros(basis.rank * time_channels, device=device)
        return CoefficientReactionField(
            reference, basis, coefficient, time_channels=time_channels,
        ), payload
    critic = SemanticAdvantageCritic(config).to(device)
    critic.load_state_dict(payload["critic"]); critic.eval()
    preconditioner = FisherPreconditioner(
        config,
        rank=int(payload["reaction_config"].get("rank", 8)),
        identity=float(payload["reaction_config"].get("identity", 0.1)),
    ).to(device)
    preconditioner.load_state_dict(payload["preconditioner"]); preconditioner.eval()
    return PreconditionedReferenceField(reference, critic, preconditioner), payload


def load_mainline_checkpoint(path: str | Path, device):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("algorithm") != FULL_REACTION_ALGORITHM:
        raise ValueError(
            "checkpoint is not semantic_tilt_reaction_flow; use the explicit legacy diagnostic loader"
        )
    reference_path = Path(payload["reference_checkpoint"])
    if sha256_file(reference_path) != payload["reference_sha256"]:
        raise ValueError("reference checkpoint checksum mismatch")
    reference = load_reference_checkpoint(reference_path, device)
    head = FullReactionHead(
        int(reference.cfg.hidden), int(reference.reference.edge_meta_dim),
        message_layers=int(payload.get("reaction_config", {}).get(
            "reaction_message_layers", 2,
        )),
    ).to(device)
    head.load_state_dict(payload["reaction_head"])
    head.eval()
    return FullReactionField(reference, head), payload


def adapt_task_field(
    model, cache, spec, source, cfg, device, *, seed: int, support_candidates=None,
):
    """Fit only a zero-initialized task-local PSD adapter from real endpoint rewards."""
    adaptation = cfg.get("eval", {}).get("adaptation", {})
    particles = len(source)
    base_candidates, _base_endpoint = rollout_task_population(
        model.reference, cache, spec, source, device,
        steps=int(cfg.get("eval", {}).get("ode_steps", 4)),
    )
    candidates, _endpoint = rollout_task_population(
        model, cache, spec, source, device, steps=int(cfg.get("eval", {}).get("ode_steps", 4)),
    )
    candidate_by_choice = {item.choices: item for item in candidates}
    for item in support_candidates or ():
        current = candidate_by_choice.get(item.choices)
        if current is None or item.fitted_r2 > current.fitted_r2:
            candidate_by_choice[item.choices] = item
    support_pool = list(candidate_by_choice.values())
    selection = select_risk_seeking_support(
        support_pool,
        minimum_r2=float(adaptation.get("minimum_r2", 0.95)),
        top_fraction=float(adaptation.get("top_fraction", 0.25)),
        max_modes=int(adaptation.get("max_modes", 4)),
    )
    diagnostic = {
        "attempted": False,
        "accepted": False,
        "base_best_r2": max((item.fitted_r2 for item in base_candidates), default=-1.0),
        "support_reason": selection.reason,
    }
    if bool(adaptation.get("skip_solved", True)) and diagnostic["base_best_r2"] > 0.95:
        diagnostic["support_reason"] = "already_solved"
        return model.reference, base_candidates, diagnostic
    if not selection.supported:
        return model.reference, base_candidates, diagnostic
    selected = [support_pool[index] for index in selection.selected_indices]
    assignment = systematic_source_targets(
        torch.ones(len(selected)) / len(selected), source, spec,
    )
    targets = []
    active = []
    for particle, target_index in enumerate(assignment.tolist()):
        endpoint, row_active = endpoint_for_candidate(
            spec,
            source[particle],
            selected[int(target_index)],
            epsilon=float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1)),
        )
        targets.append(endpoint); active.append(row_active)
    ode_steps = int(cfg.get("eval", {}).get("ode_steps", 4))
    collocation = [offset / (2 * ode_steps) for offset in range(2 * ode_steps)]
    batch = pack_graphs([spec] * (particles * len(collocation)), device=device)
    p0_local = source.flatten()
    p1_local = torch.cat(targets)
    active_local = torch.cat(active)
    p0 = torch.cat([p0_local for _ in collocation]).to(device)
    p1 = torch.cat([p1_local for _ in collocation]).to(device)
    active_rows = torch.cat([active_local for _ in collocation]).to(device)
    times = torch.tensor(
        [time_value for time_value in collocation for _ in range(particles)],
        device=device, dtype=p0.dtype,
    )
    context = GraphTaskContext.from_tasks(
        [cache.x] * (particles * len(collocation)),
        [cache.y] * (particles * len(collocation)),
        probe_count=model.cfg.probe_count,
    ).to(device)
    adapter = TaskLocalRankAdapter(
        spec.num_edges,
        rank=int(adaptation.get("rank", 4)),
        identity=float(model.preconditioner.identity),
    ).to(device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(adaptation.get("lr", 1.0e-2)))
    steps = int(adaptation.get("steps", 5))
    curve = []
    for step in range(steps):
        sphere, target_velocity = sphere_bridge(batch, p0, p1, times)
        with torch.no_grad():
            base_velocity = model.forward_sphere(batch, sphere, context, times)
            task_score = model.critic.forward_sphere_score(
                batch, sphere, context, times, model.active_rows,
            )
        prediction = adapter(batch, sphere, times, task_score)
        loss, metrics = complete_bridge_residual_loss(
            batch,
            prediction,
            target_velocity - base_velocity,
            active_rows,
            inactive_weight=float(adaptation.get("inactive_weight", 0.05)),
        )
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        curve.append({"step": step + 1, **metrics})
    adapted = TaskAdaptedField(model, adapter)
    proposed, _ = rollout_task_population(
        adapted, cache, spec, source, device, steps=int(cfg.get("eval", {}).get("ode_steps", 4)),
    )
    proposed_best = max((item.fitted_r2 for item in proposed), default=-1.0)
    accepted = proposed_best > diagnostic["base_best_r2"] + float(adaptation.get("accept_margin", 0.0))
    diagnostic.update({
        "attempted": True,
        "accepted": accepted,
        "proposed_best_r2": proposed_best,
        "curve": curve,
    })
    return (adapted, proposed, diagnostic) if accepted else (model.reference, base_candidates, diagnostic)


def _evaluate_adapted(model, caches, cfg, device, *, seed: int, support_candidates=None):
    particles = int(cfg.get("eval", {}).get("particles", 16))
    generator = torch.Generator().manual_seed(int(seed))
    samples = []
    task_rows = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        # Keep task-adaptation sources identical to the ordinary evaluator: it
        # consumes ``particles`` prior samples from the same generator before
        # drawing source states.
        for _ in range(particles):
            from ..runner import sample_candidate
            sample_candidate(spec, generator)
        source = sample_sources(spec, particles, generator)
        _field, candidates, diagnostic = adapt_task_field(
            model, cache, spec, source, cfg, device, seed=seed + task_index * 1009,
            support_candidates=(support_candidates or {}).get(cache.task_id, ()),
        )
        best = max((item.fitted_r2 for item in candidates), default=-1.0)
        success = best > 0.95
        task_rows.append({
            "task_id": cache.task_id,
            "best_fitted_r2": best,
            "success": success,
            "population_success_rate": sum(item.fitted_r2 > 0.95 for item in candidates) / particles,
            "median_fitted_r2": float(torch.tensor([item.fitted_r2 for item in candidates]).median()),
            "adaptation": diagnostic,
        })
        for particle, candidate in enumerate(candidates):
            samples.append({
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "particle": particle,
                "expression": candidate.expression,
                "fitted_r2": candidate.fitted_r2,
                "raw_r2": candidate.raw_r2,
                "valid": candidate.valid,
                "adaptation_accepted": diagnostic["accepted"],
            })
    summary = {
        "task_count": len(task_rows),
        "adapted_task_success_rate": sum(row["success"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_best_r2_mean": sum(row["best_fitted_r2"] for row in task_rows) / max(len(task_rows), 1),
        "population_success_rate": sum(
            row["population_success_rate"] for row in task_rows
        ) / max(len(task_rows), 1),
        "adaptation_attempt_rate": sum(row["adaptation"]["attempted"] for row in task_rows) / max(len(task_rows), 1),
        "adaptation_accept_rate": sum(row["adaptation"]["accepted"] for row in task_rows) / max(len(task_rows), 1),
    }
    return {"summary": summary, "samples": samples, "tasks": task_rows}


@torch.no_grad()
def _fit_projected_task_delta(field, cache, spec, source, endpoint, candidates, cfg, device):
    reaction_cfg = cfg.get("reaction_stage", {})
    times = tuple(float(value) for value in reaction_cfg.get(
        "adaptation_times", (0.0, 0.25, 0.5, 0.75),
    ))
    count = len(source)
    reward_local = torch.tensor([
        max(-1.0, min(1.0, float(item.fitted_r2))) if item.valid else -1.0
        for item in candidates
    ])
    support = select_risk_seeking_support(
        candidates,
        minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
        top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
        max_modes=int(reaction_cfg.get("max_modes", 4)),
    )
    if not support.supported:
        return None, {
            "reason": support.reason,
            "support_count": 0,
            "support_best_r2": support.best_r2,
            "reward_variance": float(reward_local.var(unbiased=False)),
        }
    eta = float(reaction_cfg.get("endpoint_tilt_step", 0.25))
    epsilon = float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1))
    base_endpoint, varied_endpoint, active_local, tilt_metrics = _source_key_endpoint_variation(
        spec, source, endpoint, candidates, torch.arange(count),
        torch.tensor(support.selected_indices), eta=eta, epsilon=epsilon,
        device=device,
    )
    batch = pack_graphs([spec] * (count * len(times)), device=device)
    p0_local = source.flatten()
    p0 = torch.cat([p0_local for _ in times]).to(device)
    base_p1 = torch.cat([base_endpoint.flatten() for _ in times]).to(device)
    varied_p1 = torch.cat([varied_endpoint.flatten() for _ in times]).to(device)
    active = torch.cat([active_local.flatten() for _ in times]).to(device)
    graph_times = torch.tensor(
        [value for value in times for _ in range(count)], device=device, dtype=p0.dtype,
    )
    _base_sphere, _base_velocity = sphere_bridge(batch, p0, base_p1, graph_times)
    varied_sphere, varied_velocity = sphere_bridge(batch, p0, varied_p1, graph_times)
    context = GraphTaskContext.from_tasks(
        [cache.x] * batch.num_graphs, [cache.y] * batch.num_graphs,
        probe_count=field.cfg.probe_count,
    ).to(device)
    with torch.no_grad():
        reference_velocity = field.reference.forward_sphere(
            batch, varied_sphere, context, graph_times,
        )
    bridge_delta = project_sphere_tangent(
        batch, varied_sphere, varied_velocity - reference_velocity,
    )
    tangent_basis = field.basis(batch, varied_sphere, context, graph_times)
    time_channels = int(reaction_cfg.get("coefficient_time_channels", 1))
    tangent_basis = expand_time_basis(
        batch, tangent_basis, graph_times, time_channels,
    )
    coefficient, metrics = solve_bridge_delta_coefficient(
        batch, tangent_basis, bridge_delta, active,
        ridge=float(reaction_cfg.get("coefficient_ridge", 1.0e-3)),
        inactive_weight=float(reaction_cfg.get("basis_inactive_weight", 0.05)),
    )
    metrics.update(tilt_metrics)
    metrics["reward_variance"] = float(reward_local.var(unbiased=False))
    return coefficient, metrics


def _population_quality(candidates):
    reward = torch.tensor([float(item.fitted_r2) for item in candidates])
    clipped = reward.clamp(-1.0, 1.0)
    return {
        "best_r2": float(reward.max()),
        "mean_clipped_r2": float(clipped.mean()),
        "median_r2": float(reward.median()),
        "success": float(torch.any(reward > 0.95)),
        "population_success_rate": float((reward > 0.95).float().mean()),
        "valid_rate": sum(item.valid for item in candidates) / max(len(candidates), 1),
    }


def _quality_better(candidate, baseline, margin: float):
    if candidate["success"] > baseline["success"]:
        return True
    if candidate["success"] < baseline["success"]:
        return False
    if candidate["best_r2"] > baseline["best_r2"] + margin:
        return True
    return (
        candidate["best_r2"] >= baseline["best_r2"] - margin
        and candidate["mean_clipped_r2"] > baseline["mean_clipped_r2"] + margin
        and candidate["valid_rate"] >= baseline["valid_rate"] - 0.05
    )


def _evaluate_projected_reaction(model, payload, caches, cfg, device, *, seed: int):
    """GT-free multi-round endpoint tilt with a frozen shared tangent basis."""
    eval_cfg = cfg.get("eval", {})
    reaction_cfg = cfg.get("reaction_stage", {})
    eval_particles = int(eval_cfg.get("particles", 8))
    probe_particles = int(eval_cfg.get("support_particles", 16))
    exploration_particles = int(reaction_cfg.get("exploration_particles", 16))
    exploration_threshold = float(reaction_cfg.get("explore_when_best_below", 0.95))
    rounds = int(reaction_cfg.get("adaptation_rounds", 3))
    scales = tuple(float(value) for value in reaction_cfg.get(
        "coefficient_scales", (1.0, 0.5, 0.25),
    ))
    margin = float(reaction_cfg.get("adaptation_accept_margin", 1.0e-4))
    task_rows = []; samples = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **payload["graph"])
        task_seed = int(seed) + task_index * 1009
        eval_source = sample_sources(
            spec, eval_particles,
            torch.Generator().manual_seed(task_seed + 1),
        )
        probe_source = sample_sources(
            spec, probe_particles,
            torch.Generator().manual_seed(task_seed + 2),
        )
        time_channels = int(reaction_cfg.get("coefficient_time_channels", 1))
        coefficient = torch.zeros(model.basis.rank * time_channels, device=device)
        current = CoefficientReactionField(
            model.reference, model.basis, coefficient, time_channels=time_channels,
        )
        current_candidates, _ = rollout_task_population(
            current, cache, spec, eval_source, device,
            steps=int(eval_cfg.get("ode_steps", 4)),
        )
        base_quality = _population_quality(current_candidates)
        best_quality = dict(base_quality); best_candidates = current_candidates
        curve = []
        exploration_consumed = False
        for round_index in range(rounds):
            probe_candidates, probe_endpoint = rollout_task_population(
                current, cache, spec, probe_source, device,
                steps=int(eval_cfg.get("ode_steps", 4)),
            )
            exploration_used = False
            if (
                exploration_particles > 0
                and not exploration_consumed
                and max((item.fitted_r2 for item in probe_candidates), default=-1.0)
                < exploration_threshold
            ):
                extra_source = sample_sources(
                    spec,
                    exploration_particles,
                    torch.Generator().manual_seed(task_seed + 3 + round_index),
                )
                extra_candidates, extra_endpoint = rollout_task_population(
                    current, cache, spec, extra_source, device,
                    steps=int(eval_cfg.get("ode_steps", 4)),
                )
                probe_source = torch.cat([probe_source, extra_source], dim=0)
                probe_candidates = [*probe_candidates, *extra_candidates]
                probe_endpoint = torch.cat([probe_endpoint, extra_endpoint], dim=0)
                exploration_used = True
                exploration_consumed = True
            probe_reward = torch.tensor([float(item.fitted_r2) for item in probe_candidates]).clamp(-1.0, 1.0)
            if float(probe_reward.var(unbiased=False)) < float(
                reaction_cfg.get("minimum_reward_variance", 1.0e-6)
            ):
                curve.append({"round": round_index + 1, "accepted": False,
                              "reason": "reward_variance_collapse"})
                break
            delta, fit_metrics = _fit_projected_task_delta(
                current, cache, spec, probe_source, probe_endpoint,
                probe_candidates, cfg, device,
            )
            if delta is None:
                curve.append({
                    "round": round_index + 1,
                    "accepted": False,
                    "probe_best_r2": float(probe_reward.max()),
                    "probe_reward_variance": float(probe_reward.var(unbiased=False)),
                    "probe_particle_count": len(probe_candidates),
                    "exploration_used": exploration_used,
                    **fit_metrics,
                })
                break
            accepted = False; round_best = None
            for scale in scales:
                proposed_coefficient = coefficient + float(scale) * delta
                proposed_field = CoefficientReactionField(
                    model.reference, model.basis, proposed_coefficient,
                    time_channels=time_channels,
                )
                proposed_candidates, _ = rollout_task_population(
                    proposed_field, cache, spec, eval_source, device,
                    steps=int(eval_cfg.get("ode_steps", 4)),
                )
                quality = _population_quality(proposed_candidates)
                if round_best is None or _quality_better(quality, round_best[0], 0.0):
                    round_best = (quality, proposed_candidates, proposed_coefficient, scale)
            if round_best is not None and _quality_better(round_best[0], best_quality, margin):
                best_quality, best_candidates, coefficient, accepted_scale = round_best
                current = CoefficientReactionField(
                    model.reference, model.basis, coefficient,
                    time_channels=time_channels,
                )
                accepted = True
            else:
                accepted_scale = 0.0
            curve.append({
                "round": round_index + 1, "accepted": accepted,
                "accepted_scale": accepted_scale,
                "probe_best_r2": float(probe_reward.max()),
                "probe_reward_variance": float(probe_reward.var(unbiased=False)),
                "probe_particle_count": len(probe_candidates),
                "exploration_used": exploration_used,
                **fit_metrics, "quality": dict(best_quality),
            })
            if not accepted:
                break
        task_rows.append({
            "task_id": cache.task_id,
            "ground_truth": cache.diagnostics.get("ground_truth", ""),
            "base": base_quality, "adapted": best_quality,
            "accepted_rounds": sum(row.get("accepted", False) for row in curve),
            "coefficient_norm": float(coefficient.norm().detach().cpu()),
            "curve": curve,
        })
        for particle, item in enumerate(best_candidates):
            samples.append({
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "particle": particle, "expression": item.expression,
                "fitted_r2": item.fitted_r2, "raw_r2": item.raw_r2,
                "valid": item.valid,
            })
    summary = {
        "task_count": len(task_rows),
        "base_task_success_rate": sum(row["base"]["success"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_task_success_rate": sum(row["adapted"]["success"] for row in task_rows) / max(len(task_rows), 1),
        "base_best_r2_mean": sum(row["base"]["best_r2"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_best_r2_mean": sum(row["adapted"]["best_r2"] for row in task_rows) / max(len(task_rows), 1),
        "base_population_success_rate": sum(row["base"]["population_success_rate"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_population_success_rate": sum(row["adapted"]["population_success_rate"] for row in task_rows) / max(len(task_rows), 1),
        "task_accept_rate": sum(row["accepted_rounds"] > 0 for row in task_rows) / max(len(task_rows), 1),
        "accepted_rounds_mean": sum(row["accepted_rounds"] for row in task_rows) / max(len(task_rows), 1),
    }
    return {"summary": summary, "samples": samples, "tasks": task_rows}


def _route_metrics(spec, endpoint, modes):
    margins = []
    hits = []
    for particle in range(len(endpoint)):
        mode_margins = []
        mode_hits = []
        for mode in modes:
            local_margins = []
            hit = True
            for row in mode.active_rows:
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                probability = endpoint[particle, begin:end]
                choice = int(mode.choices[row])
                target = float(probability[choice])
                if len(probability) > 1:
                    other = torch.cat([probability[:choice], probability[choice + 1 :]])
                    margin = target - float(other.max())
                else:
                    margin = target
                local_margins.append(margin)
                hit = hit and int(probability.argmax()) == choice
            mode_margins.append(min(local_margins) if local_margins else -1.0)
            mode_hits.append(hit)
        margins.append(max(mode_margins) if mode_margins else -1.0)
        hits.append(any(mode_hits))
    return {
        "minimum_route_margin_mean": sum(margins) / max(len(margins), 1),
        "minimum_route_margin_min": min(margins) if margins else -1.0,
        "complete_route_hit_rate": sum(hits) / max(len(hits), 1),
    }


def _inactive_endpoint_drift(spec, reference_endpoint, adapted_endpoint, source, modes):
    active_distance = 0.0
    inactive_distance = 0.0
    for particle in range(len(source)):
        options = []
        for mode in modes:
            atom, active = endpoint_for_candidate(spec, source[particle], mode, epsilon=0.1)
            options.append((
                _active_fisher_distance(spec, reference_endpoint[particle], atom, active),
                active,
            ))
        _distance, active = min(options, key=lambda item: item[0])
        for row in range(spec.num_rows):
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            affinity = torch.sqrt(
                reference_endpoint[particle, begin:end].clamp_min(1.0e-12)
                * adapted_endpoint[particle, begin:end].clamp_min(1.0e-12)
            ).sum().clamp(-1.0, 1.0)
            distance = float((2.0 * torch.acos(affinity)).square())
            if bool(active[row]):
                active_distance += distance
            else:
                inactive_distance += distance
    return inactive_distance / (active_distance + 1.0e-8)


def _full_quality(candidates, route_metrics):
    quality = _population_quality(candidates)
    quality.update(route_metrics)
    return quality


def _full_quality_better(candidate, baseline, *, elite_preserved: bool):
    if not elite_preserved:
        return False
    if candidate["population_success_rate"] != baseline["population_success_rate"]:
        return candidate["population_success_rate"] > baseline["population_success_rate"]
    if candidate["success"] != baseline["success"]:
        return candidate["success"] > baseline["success"]
    if candidate["best_r2"] < baseline["best_r2"] - 1.0e-4:
        return False
    if candidate["minimum_route_margin_mean"] != baseline["minimum_route_margin_mean"]:
        return candidate["minimum_route_margin_mean"] > baseline["minimum_route_margin_mean"]
    if candidate["median_r2"] != baseline["median_r2"]:
        return candidate["median_r2"] > baseline["median_r2"]
    return candidate["mean_clipped_r2"] > baseline["mean_clipped_r2"] + 1.0e-4


def _evaluate_full_reaction(model, payload, caches, cfg, device, *, seed: int):
    eval_cfg = cfg.get("eval", {})
    reaction_cfg = cfg.get("reaction_stage", {})
    exploration_count = int(eval_cfg.get("support_particles", 16))
    adaptation_count = int(eval_cfg.get("adaptation_particles", 16))
    validation_count = int(eval_cfg.get("validation_particles", 8))
    final_count = int(eval_cfg.get("particles", 16))
    ode_steps = int(eval_cfg.get("ode_steps", 4))
    max_steps = int(eval_cfg.get("adaptation", {}).get("steps", 5))
    local_updates = int(eval_cfg.get("adaptation", {}).get("local_updates_per_round", 3))
    adaptation_lr = float(eval_cfg.get("adaptation", {}).get("lr", 1.0e-2))
    inactive_limit = float(eval_cfg.get("adaptation", {}).get("inactive_drift_limit", 0.02))
    task_rows = []
    samples = []
    for task_index, cache in enumerate(caches):
        spec = build_graph_spec(cache.num_vars, **payload["graph"])
        task_seed = int(seed) + task_index * 1009
        exploration_source = sample_sources(
            spec, exploration_count,
            torch.Generator().manual_seed(task_seed + 1),
        )
        adaptation_source = sample_sources(
            spec, adaptation_count,
            torch.Generator().manual_seed(task_seed + 2),
        )
        validation_source = sample_sources(
            spec, validation_count,
            torch.Generator().manual_seed(task_seed + 3),
        )
        final_source = sample_sources(
            spec, final_count,
            torch.Generator().manual_seed(task_seed + 4),
        )
        exploration_candidates, exploration_endpoint = rollout_task_population(
            model.reference, cache, spec, exploration_source, device, steps=ode_steps,
        )
        selection = select_risk_seeking_support(
            exploration_candidates,
            minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
            top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
            max_modes=int(reaction_cfg.get("max_modes", 4)),
        )
        exploration_used = False
        if not selection.supported and int(reaction_cfg.get("exploration_particles", 16)) > 0:
            extra_source = sample_sources(
                spec, int(reaction_cfg.get("exploration_particles", 16)),
                torch.Generator().manual_seed(task_seed + 5),
            )
            extra_candidates, extra_endpoint = rollout_task_population(
                model.reference, cache, spec, extra_source, device, steps=ode_steps,
            )
            exploration_source = torch.cat([exploration_source, extra_source])
            exploration_candidates = [*exploration_candidates, *extra_candidates]
            exploration_endpoint = torch.cat([exploration_endpoint, extra_endpoint])
            selection = select_risk_seeking_support(
                exploration_candidates,
                minimum_r2=float(reaction_cfg.get("minimum_r2", 0.95)),
                top_fraction=float(reaction_cfg.get("top_fraction", 0.25)),
                max_modes=int(reaction_cfg.get("max_modes", 4)),
            )
            exploration_used = True

        base_candidates, base_endpoint = rollout_task_population(
            model.reference, cache, spec, final_source, device, steps=ode_steps,
        )
        if not selection.supported:
            quality = _population_quality(base_candidates)
            task_rows.append({
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "supported": False,
                "support_best_r2": selection.best_r2,
                "exploration_used": exploration_used,
                "base": quality,
                "adapted": quality,
                "accepted_steps": 0,
                "curve": [{"reason": "support_failure", "accepted": False}],
            })
            final_candidates = base_candidates
        else:
            modes = [exploration_candidates[index] for index in selection.selected_indices]
            validation_base_candidates, validation_base_endpoint = rollout_task_population(
                model.reference, cache, spec, validation_source, device, steps=ode_steps,
            )
            base_route = _route_metrics(spec, validation_base_endpoint, modes)
            best_quality = _full_quality(validation_base_candidates, base_route)
            best_state = copy.deepcopy(model.reaction_head.state_dict())
            local_head = model.reaction_head.task_copy().to(device)
            curve = []
            accepted_steps = 0
            for adaptation_step in range(max_steps):
                current_field = FullReactionField(model.reference, local_head)
                _adapt_candidates, adaptation_endpoint = rollout_task_population(
                    current_field if adaptation_step > 0 else model.reference,
                    cache, spec, adaptation_source, device, steps=ode_steps,
                )
                record = {
                    "cache": cache,
                    "spec": spec,
                    "modes": modes,
                    "support_source": adaptation_source,
                    "support_endpoint": adaptation_endpoint,
                }
                bridge, bridge_metrics = _full_bridge_batch(
                    model.reference, record, "support", cfg, device,
                )
                if bridge is None:
                    curve.append({"step": adaptation_step + 1, "accepted": False, **bridge_metrics})
                    break
                fit_metrics = {}
                for _ in range(local_updates):
                    local_head.zero_grad(set_to_none=True)
                    loss, fit_metrics = _full_head_loss(
                        model.reference,
                        local_head,
                        bridge,
                        float(reaction_cfg.get("inactive_weight", 0.05)),
                        float(reaction_cfg.get("inactive_ratio_limit", 0.02)),
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        local_head.parameters(), float(reaction_cfg.get("grad_clip", 1.0)),
                    )
                    parameters = tuple(local_head.parameters())
                    previous = [parameter.detach().clone() for parameter in parameters]
                    gradients = [
                        None if parameter.grad is None else parameter.grad.detach().clone()
                        for parameter in parameters
                    ]
                    accepted_inner = False
                    best_trial = float(loss.detach())
                    for scale in eval_cfg.get("adaptation", {}).get(
                        "backtracking_scales", (1.0, 0.5, 0.1, 0.05),
                    ):
                        with torch.no_grad():
                            for parameter, old, gradient in zip(parameters, previous, gradients):
                                parameter.copy_(old if gradient is None else (
                                    old - adaptation_lr * float(scale) * gradient
                                ))
                        with torch.no_grad():
                            trial_loss, trial_metrics = _full_head_loss(
                                model.reference,
                                local_head,
                                bridge,
                                float(reaction_cfg.get("inactive_weight", 0.05)),
                                float(reaction_cfg.get("inactive_ratio_limit", 0.02)),
                            )
                        if float(trial_loss) < best_trial - 1.0e-6:
                            fit_metrics = trial_metrics
                            accepted_inner = True
                            break
                    if not accepted_inner:
                        with torch.no_grad():
                            for parameter, old in zip(parameters, previous):
                                parameter.copy_(old)
                        break
                proposed = FullReactionField(model.reference, local_head)
                validation_candidates, validation_endpoint = rollout_task_population(
                    proposed, cache, spec, validation_source, device, steps=ode_steps,
                )
                route = _route_metrics(spec, validation_endpoint, modes)
                quality = _full_quality(validation_candidates, route)
                elite_candidates, _elite_endpoint = rollout_task_population(
                    proposed, cache, spec, exploration_source, device, steps=ode_steps,
                )
                elite_best = max(item.fitted_r2 for item in elite_candidates)
                elite_preserved = elite_best >= selection.best_r2 - 1.0e-4
                inactive_ratio = _inactive_endpoint_drift(
                    spec, validation_base_endpoint, validation_endpoint,
                    validation_source, modes,
                )
                accepted = (
                    inactive_ratio <= inactive_limit
                    and _full_quality_better(
                        quality, best_quality, elite_preserved=elite_preserved,
                    )
                )
                curve.append({
                    "step": adaptation_step + 1,
                    "accepted": accepted,
                    "elite_preserved": elite_preserved,
                    "elite_best_r2": elite_best,
                    "inactive_drift_ratio": inactive_ratio,
                    **bridge_metrics,
                    **fit_metrics,
                    "quality": quality,
                })
                if not accepted:
                    local_head.load_state_dict(best_state)
                    break
                best_state = copy.deepcopy(local_head.state_dict())
                best_quality = quality
                accepted_steps += 1
                if quality["population_success_rate"] > 0.0:
                    break
            local_head.load_state_dict(best_state)
            best_field = FullReactionField(model.reference, local_head)
            final_candidates, final_endpoint = rollout_task_population(
                best_field if accepted_steps > 0 else model.reference,
                cache, spec, final_source, device, steps=ode_steps,
            )
            final_route = _route_metrics(spec, final_endpoint, modes)
            final_quality = _full_quality(final_candidates, final_route)
            base_quality = _full_quality(base_candidates, _route_metrics(spec, base_endpoint, modes))
            task_rows.append({
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "supported": True,
                "support_best_r2": selection.best_r2,
                "support_expressions": [mode.expression for mode in modes],
                "exploration_used": exploration_used,
                "base": base_quality,
                "adapted": final_quality,
                "accepted_steps": accepted_steps,
                "curve": curve,
                "support_union_best_r2": max(
                    selection.best_r2, final_quality["best_r2"],
                ),
            })
        for particle, item in enumerate(final_candidates):
            samples.append({
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "particle": particle,
                "expression": item.expression,
                "fitted_r2": item.fitted_r2,
                "raw_r2": item.raw_r2,
                "valid": item.valid,
                "population": "adapted_flow_only",
            })
        if selection.supported:
            for mode_index in selection.selected_indices:
                item = exploration_candidates[mode_index]
                samples.append({
                    "task_id": cache.task_id,
                    "ground_truth": cache.diagnostics.get("ground_truth", ""),
                    "particle": -1,
                    "expression": item.expression,
                    "fitted_r2": item.fitted_r2,
                    "raw_r2": item.raw_r2,
                    "valid": item.valid,
                    "population": "support_union",
                })
    summary = {
        "task_count": len(task_rows),
        "supported_task_rate": sum(row["supported"] for row in task_rows) / max(len(task_rows), 1),
        "base_task_success_rate": sum(row["base"]["success"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_task_success_rate": sum(row["adapted"]["success"] for row in task_rows) / max(len(task_rows), 1),
        "base_population_success_rate": sum(row["base"]["population_success_rate"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_population_success_rate": sum(row["adapted"]["population_success_rate"] for row in task_rows) / max(len(task_rows), 1),
        "base_best_r2_mean": sum(row["base"]["best_r2"] for row in task_rows) / max(len(task_rows), 1),
        "adapted_best_r2_mean": sum(row["adapted"]["best_r2"] for row in task_rows) / max(len(task_rows), 1),
        "accepted_steps_mean": sum(row["accepted_steps"] for row in task_rows) / max(len(task_rows), 1),
    }
    return {"summary": summary, "samples": samples, "tasks": task_rows}


def evaluate_reaction(cfg: dict) -> dict:
    from ..runner import _ensure_dataset, _load_or_build_caches, _resolve_device, evaluate
    from ...data.symbolicgpt_subset import load_symbolicgpt_subset_tasks

    seed = int(cfg.get("seed", 20260716))
    device = _resolve_device(cfg.get("runtime", {}).get("device", "auto"))
    checkpoint_path = Path(cfg.get("eval", {}).get("checkpoint", _reaction_output(cfg) / "mainline.pt"))
    model, payload = load_mainline_checkpoint(checkpoint_path, device)
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(root, splits=("test",), rng=random.Random(seed + 1))
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "semantic_preconditioned_rlfm")
    )
    caches = _load_or_build_caches(
        tasks, "test", cache_root, cfg.get("reference", {}), payload["graph"], seed + 10000,
        limit=cfg.get("data", {}).get("test_limit"), allow_gt_bootstrap=False,
    )
    local_cfg = copy.deepcopy(cfg)
    local_cfg["algorithm"] = payload["algorithm"]
    local_cfg["graph"] = payload["graph"]
    local_cfg.setdefault("eval", {}).setdefault("adaptation", {"enabled": False})
    out = _reaction_output(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostics").mkdir(parents=True, exist_ok=True)
    if payload.get("reaction_mode") == "full_reaction_meta":
        result = _evaluate_full_reaction(
            model, payload, caches, local_cfg, device, seed=seed + 20_000,
        )
        summary = result["summary"] | {
            "algorithm": FULL_REACTION_ALGORITHM,
            "reaction_mode": payload["reaction_mode"],
            "checkpoint": str(checkpoint_path),
            "gt_inference": False,
        }
        (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
        (out / "diagnostics" / "adaptation_tasks.json").write_text(
            json.dumps(result["tasks"], indent=2)
        )
        with (out / "samples.jsonl").open("w") as handle:
            for row in result["samples"]:
                handle.write(json.dumps(row) + "\n")
        return {"status": "complete", "out": str(out), "summary": summary}
    if payload.get("reaction_mode") == "projected_tangent_basis":
        result = _evaluate_projected_reaction(
            model, payload, caches, local_cfg, device, seed=seed + 20_000,
        )
        summary = result["summary"] | {
            "algorithm": LEGACY_REACTION_ALGORITHM,
            "reaction_mode": payload["reaction_mode"],
            "checkpoint": str(checkpoint_path), "gt_inference": False,
        }
        (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
        (out / "diagnostics" / "adaptation_tasks.json").write_text(
            json.dumps(result["tasks"], indent=2)
        )
        with (out / "samples.jsonl").open("w") as handle:
            for row in result["samples"]:
                handle.write(json.dumps(row) + "\n")
        return {"status": "complete", "out": str(out), "summary": summary}
    # A reaction head is trained only on tasks with a genuine high-R2 support
    # population.  Applying it globally would turn unsupported tasks into a
    # learned unconditional drift, which is exactly the failure mode seen in the
    # earlier reaction gate.  Probe support with the frozen reference first and
    # leave unsupported tasks on that reference unchanged.
    support_fingerprints = set()
    support_rows = []
    support_candidates = {}
    probe_particles = int(local_cfg.get("eval", {}).get("support_particles", 16))
    probe_generator = torch.Generator().manual_seed(seed + 30_000)
    for cache in caches:
        spec = build_graph_spec(cache.num_vars, **payload["graph"])
        source = sample_sources(spec, probe_particles, probe_generator)
        candidates, _ = rollout_task_population(
            model.reference, cache, spec, source, device,
            steps=int(local_cfg.get("eval", {}).get("ode_steps", 4)),
        )
        selection = select_risk_seeking_support(
            candidates,
            minimum_r2=float(local_cfg.get("reaction_stage", {}).get("minimum_r2", 0.95)),
            top_fraction=float(local_cfg.get("reaction_stage", {}).get("top_fraction", 0.25)),
            max_modes=int(local_cfg.get("reaction_stage", {}).get("max_modes", 4)),
        )
        fingerprint = _task_fingerprint(GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=model.cfg.probe_count,
        ).to(device))[0]
        if selection.supported:
            support_fingerprints.add(fingerprint)
            support_candidates[cache.task_id] = tuple(
                candidates[index] for index in selection.selected_indices
            )
        support_rows.append({"task_id": cache.task_id, "supported": selection.supported,
                             "best_r2": selection.best_r2, "reason": selection.reason})
    gated_model = SupportGatedField(model, support_fingerprints)
    (out / "diagnostics" / "reaction_support_gate.json").write_text(json.dumps({
        "supported_task_count": len(support_fingerprints),
        "task_count": len(caches), "tasks": support_rows,
    }, indent=2))
    if bool(local_cfg.get("eval", {}).get("adaptation", {}).get("enabled", False)):
        result = _evaluate_adapted(
            gated_model, caches, local_cfg, device, seed=seed + 20000,
            support_candidates=support_candidates,
        )
    else:
        result = evaluate(
            gated_model,
            caches,
            model.cfg,
            local_cfg,
            device,
            seed=seed + 20000,
            progress_path=out / "diagnostics" / "eval_progress.json",
        )
    summary = result["summary"] | {
        "algorithm": LEGACY_REACTION_ALGORITHM,
        "checkpoint": str(checkpoint_path),
        "gt_inference": False,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    if "tasks" in result:
        (out / "diagnostics" / "adaptation_tasks.json").write_text(
            json.dumps(result["tasks"], indent=2)
        )
    with (out / "samples.jsonl").open("w") as handle:
        for row in result["samples"]:
            handle.write(json.dumps(row) + "\n")
    return {"status": "complete", "out": str(out), "summary": summary}
