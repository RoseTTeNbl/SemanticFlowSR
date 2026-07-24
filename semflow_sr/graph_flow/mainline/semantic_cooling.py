"""Exact finite reward cooling and direct Fisher realization gate."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch

from .. import GraphState, GraphTaskContext, build_graph_spec, decode_graph, pack_graphs
from ..data import endpoint_for_candidate, evaluate_candidate, sample_sources
from ..geometry import probability_to_sphere, sphere_bridge, sphere_to_probability
from ..spec import segment_sum
from .data_loading import load_training_caches
from .distributional_semantics import minimum_fisher_horizontal_lift
from .endpoint_population import compile_endpoint_family, load_endpoint_cache
from .semantic_endpoint_law import (
    empirical_temperature_weights,
    maximal_diagonal_coupling,
)
from .semantic_posterior import semantic_jacobian_transpose
from .semantic_posterior_training import load_semantic_posterior


@dataclass(frozen=True)
class SemanticCoolingTeacher:
    source_weights: torch.Tensor
    target_weights: torch.Tensor
    coupling: torch.Tensor
    conditional_target: torch.Tensor
    semantic_velocity: torch.Tensor
    expected_reward_before: float
    expected_reward_after: float
    moved_mass: float


def build_semantic_cooling_teacher(
    semantic_features: torch.Tensor,
    rewards: torch.Tensor,
    *,
    beta: float,
    beta_step: float,
    base_weights: torch.Tensor | None = None,
) -> SemanticCoolingTeacher:
    """Construct exact adjacent-temperature semantic velocities.

    No expression is compressed into a ridge direction.  The complete finite
    law and every expression/reward pair remain explicit.
    """
    feature = torch.as_tensor(semantic_features)
    reward = torch.as_tensor(rewards, dtype=feature.dtype, device=feature.device).flatten()
    if feature.ndim != 2 or int(feature.shape[0]) != int(reward.numel()):
        raise ValueError("semantic cooling needs one feature and reward per expression")
    source = empirical_temperature_weights(reward, beta, base_weights=base_weights)
    target = empirical_temperature_weights(reward, beta + beta_step, base_weights=base_weights)
    coupling = maximal_diagonal_coupling(source, target)
    conditional = coupling.matrix / source[:, None].clamp_min(1.0e-12)
    target_feature = conditional @ feature
    velocity = target_feature - feature
    return SemanticCoolingTeacher(
        source_weights=source,
        target_weights=target,
        coupling=coupling.matrix,
        conditional_target=target_feature,
        semantic_velocity=velocity,
        expected_reward_before=float((source * reward).sum().item()),
        expected_reward_after=float((target * reward).sum().item()),
        moved_mass=coupling.moved_mass,
    )


def _retract(batch, sphere: torch.Tensor) -> torch.Tensor:
    positive = sphere.clamp_min(1.0e-7)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).sqrt()
    return positive / norm[batch.edge_row].clamp_min(1.0e-8)


def _spec(cache, graph_cfg):
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


def _mode_bank(cache, spec, solver_payload, stage) -> tuple:
    modes = list(cache.candidates) + list(cache.on_policy_candidates)
    if solver_payload is not None:
        modes.extend(compile_endpoint_family(
            spec, solver_payload, cache.x, cache.y,
            minimum_r2=float(stage.get("minimum_mode_r2", -1.0)),
            max_modes=int(stage.get("max_modes", 32)),
        ))
    unique = {}
    for candidate in modes:
        if candidate.valid:
            previous = unique.get(tuple(candidate.choices))
            if previous is None or candidate.fitted_r2 > previous.fitted_r2:
                unique[tuple(candidate.choices)] = candidate
    ranked = sorted(unique.values(), key=lambda value: float(value.fitted_r2), reverse=True)
    # Keep both good and poor expressions so the finite Gibbs derivative is
    # identifiable instead of collapsing to an all-oracle family.
    limit = int(stage.get("max_modes", 32))
    if len(ranked) <= limit:
        return tuple(ranked)
    high = ranked[: max(limit // 2, 1)]
    stride = max((len(ranked) - len(high)) // max(limit - len(high), 1), 1)
    spread = ranked[len(high)::stride][:limit - len(high)]
    return tuple(high + spread)


def _mode_features(anchor, cache, spec, modes, device) -> torch.Tensor:
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=anchor.cfg.probe_count,
    ).to(device)
    from ..executor import execute_hard_choice_batch
    choices = torch.tensor([mode.choices for mode in modes], dtype=torch.long, device=device)
    if spec.num_coefficients:
        coefficient = []
        for mode in modes:
            values = list(mode.coefficients[:spec.num_coefficients])
            values.extend(spec.coefficient_defaults[len(values):].tolist())
            coefficient.append(values)
        coefficient_values = torch.tensor(coefficient, dtype=torch.float32, device=device)
    else:
        coefficient_values = None
    output = execute_hard_choice_batch(
        spec, choices, context.probe_x[0, :, :spec.num_vars],
        coefficient_values=coefficient_values,
    )
    return anchor(output)


def _direct_task_gate(model, anchor, cache, spec, modes, device, stage, seed) -> dict:
    count = len(modes)
    features = _mode_features(anchor, cache, spec, modes, device)
    rewards = torch.tensor([mode.fitted_r2 for mode in modes], device=device).clamp(-1.0, 1.0)
    teacher = build_semantic_cooling_teacher(
        features, rewards,
        beta=float(stage.get("beta", 0.0)),
        beta_step=float(stage.get("beta_step", 2.0)),
    )
    source = sample_sources(spec, count, torch.Generator().manual_seed(seed))
    atom = torch.stack([
        endpoint_for_candidate(
            spec, source[index], mode,
            epsilon=float(stage.get("endpoint_epsilon", 0.10)),
        )[0]
        for index, mode in enumerate(modes)
    ])
    batch = pack_graphs([spec] * count, device=device)
    state_time = float(stage.get("state_time", 0.75))
    sphere, _ = sphere_bridge(
        batch, source.flatten(), atom.flatten(),
        torch.full((count,), state_time, device=device),
    )
    context = GraphTaskContext.from_tasks(
        [cache.x] * count, [cache.y] * count,
        probe_count=anchor.cfg.probe_count,
    ).to(device)
    steps = int(stage.get("lift_steps", 4))
    gain = float(stage.get("lift_gain", 0.25))
    diagnostics = []
    for step in range(steps):
        with torch.enable_grad():
            semantic, jacobian_t = semantic_jacobian_transpose(
                model, batch, sphere.detach().requires_grad_(True), context,
                min(1.0, state_time + step / max(steps, 1) * (1.0 - state_time)),
            )
        # The exact finite temperature law supplies the destination semantic
        # mean.  Recomputing the residual makes each small lift stay inside the
        # learned image rather than taking one uncontrolled ambient chord.
        semantic_velocity = teacher.conditional_target - semantic.detach()
        lift = minimum_fisher_horizontal_lift(
            batch, sphere, jacobian_t.detach(), semantic_velocity,
            damping=float(stage.get("lift_damping", 1.0e-4)),
            rank_rtol=float(stage.get("rank_rtol", 1.0e-4)),
        )
        target_norm = semantic_velocity.square().sum(dim=1).clamp_min(1.0e-12)
        reachability = lift.reachable_target.square().sum(dim=1) / target_norm
        sphere = _retract(batch, sphere + gain * lift.velocity / max(steps, 1))
        finite_condition = lift.condition_number[torch.isfinite(lift.condition_number)]
        diagnostics.append({
            "step": step + 1,
            "reachability_mean": float(reachability.mean().item()),
            "effective_rank_mean": float(lift.effective_rank.float().mean().item()),
            "condition_mean": float(finite_condition.mean().item()) if int(finite_condition.numel()) else float("inf"),
            "semantic_residual_norm": float(semantic_velocity.norm(dim=1).mean().item()),
            "lift_norm": float(lift.velocity.norm().item()),
        })
    adapted_prob = sphere_to_probability(batch, sphere).reshape(count, spec.num_edges).cpu()
    before = []
    after = []
    for index, mode in enumerate(modes):
        before.append(evaluate_candidate(
            decode_graph(GraphState(spec, atom[index])), spec, cache.x, cache.y,
            coefficient_steps=12,
        ))
        after.append(evaluate_candidate(
            decode_graph(GraphState(spec, adapted_prob[index])), spec, cache.x, cache.y,
            coefficient_steps=12,
        ))
    source_weight = teacher.source_weights.cpu()
    before_reward = torch.tensor([item.fitted_r2 for item in before])
    after_reward = torch.tensor([item.fitted_r2 for item in after])
    return {
        "task_id": cache.task_id,
        "mode_count": count,
        "law_expected_reward_before": teacher.expected_reward_before,
        "law_expected_reward_after": teacher.expected_reward_after,
        "law_moved_mass": teacher.moved_mass,
        "realized_weighted_r2_before": float((source_weight * before_reward).sum().item()),
        "realized_weighted_r2_after": float((source_weight * after_reward).sum().item()),
        "best_r2_before": float(before_reward.max().item()),
        "best_r2_after": float(after_reward.max().item()),
        "population_success_before": float((before_reward > 0.95).float().mean().item()),
        "population_success_after": float((after_reward > 0.95).float().mean().item()),
        "choice_change_rate": sum(
            before[index].choices != after[index].choices for index in range(count)
        ) / count,
        "steps": diagnostics,
        "samples": [{
            "source_expression": before[index].expression,
            "source_r2": float(before[index].fitted_r2),
            "adapted_expression": after[index].expression,
            "adapted_r2": float(after[index].fitted_r2),
            "source_weight": float(source_weight[index]),
        } for index in range(count)],
    }


def run_semantic_cooling_gate(cfg: dict) -> dict:
    stage = cfg.get("semantic_cooling_stage", {})
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=False)
    model, anchor, payload = load_semantic_posterior(stage["semantic_checkpoint"], device)
    if not bool(payload.get("representation_gate", {}).get("passed", False)) and not bool(
        stage.get("allow_failed_map_gate", False)
    ):
        raise ValueError(
            "semantic posterior representation gate did not pass; direct cooling is blocked"
        )
    solver_records = {}
    for path in stage.get("solver_caches", ()):
        solver_records.update(load_endpoint_cache(path))
    rows = []
    samples = []
    limit = int(stage.get("task_limit", min(8, len(caches))))
    for task_index, cache in enumerate(caches[:limit]):
        spec = _spec(cache, cfg.get("graph", {}))
        modes = _mode_bank(cache, spec, solver_records.get(cache.task_id), stage)
        if len(modes) < 2:
            rows.append({"task_id": cache.task_id, "status": "insufficient_modes", "mode_count": len(modes)})
            continue
        row = _direct_task_gate(
            model, anchor, cache, spec, modes, device, stage,
            seed + 104729 * task_index,
        )
        samples.extend(row.pop("samples"))
        rows.append(row)
    valid = [row for row in rows if "realized_weighted_r2_after" in row]
    count = max(len(valid), 1)
    summary = {
        "status": "complete" if valid else "support_rejected",
        "algorithm": "direct_endpoint_semantic_cooling",
        "task_count": len(valid),
        "mean_law_reward_gain": sum(
            row["law_expected_reward_after"] - row["law_expected_reward_before"] for row in valid
        ) / count,
        "mean_realized_r2_gain": sum(
            row["realized_weighted_r2_after"] - row["realized_weighted_r2_before"] for row in valid
        ) / count,
        "population_success_before": sum(row["population_success_before"] for row in valid) / count,
        "population_success_after": sum(row["population_success_after"] for row in valid) / count,
        "tasks": rows,
        "gt_inference": False,
    }
    out = Path(stage.get(
        "results_root", "results/graph_flow/mainline/endpoint_semantic_posterior",
    )) / str(stage.get("run_tag", cfg.get("run_tag", "semantic_cooling_gate")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "samples.json").write_text(json.dumps(samples, indent=2))
    summary["out"] = str(out)
    return summary


__all__ = [
    "SemanticCoolingTeacher",
    "build_semantic_cooling_teacher",
    "run_semantic_cooling_gate",
]
