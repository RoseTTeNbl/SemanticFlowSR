#!/usr/bin/env python3
"""Gate 1: apply the exact finite-bank semantic lift to frozen reference endpoints.

The script is a diagnostic, not an inference entrypoint.  It reports two bank
contracts separately:

* ``reference_only`` uses only candidates produced by the frozen reference;
* ``oracle_augmented`` adds train-only bootstrap families to measure the
  support ceiling of the exact lift.

No model parameter is updated and no background training process is touched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import (
    GraphState,
    build_graph_spec,
    decode_graph,
    execute_hard_choice_batch,
    pack_graphs,
    probability_to_sphere,
    sphere_to_probability,
)
from semflow_sr.graph_flow.data import evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.distributional_semantics import (
    minimum_fisher_horizontal_lift,
)
from semflow_sr.graph_flow.mainline.finite_bank_lift import (
    active_route_bank_geometry,
    finite_bank_reward_velocity,
    restrict_tangent_to_edge_support,
    route_support_compatibility,
    update_adaptive_edge_support,
)
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_population,
)
from semflow_sr.graph_flow.spec import segment_sum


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


def _retract(batch, sphere):
    positive = sphere.clamp_min(1.0e-8)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).sqrt()
    return positive / norm[batch.edge_row].clamp_min(1.0e-12)


def _semantic_features(spec, candidates, x, probe_count):
    index = torch.linspace(0, len(x) - 1, min(int(probe_count), len(x))).round().long()
    probe_x = x[index, :spec.num_vars].double()
    choices = torch.tensor([item.choices for item in candidates], dtype=torch.long)
    curve = execute_hard_choice_batch(spec, choices, probe_x)
    centered = curve - curve.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt()
    return torch.where(
        scale > 1.0e-8,
        centered / scale.clamp_min(1.0e-8),
        torch.zeros_like(centered),
    )


def _candidate_pool(cache, reference_candidates, *, oracle_augmented):
    candidates = list(reference_candidates)
    if oracle_augmented:
        candidates.extend(list(cache.bootstrap_family or ()))
        if cache.bootstrap_candidate is not None:
            candidates.append(cache.bootstrap_candidate)
    unique_choice = {}
    for candidate in candidates:
        if not candidate.valid or not math.isfinite(float(candidate.fitted_r2)):
            continue
        previous = unique_choice.get(tuple(candidate.choices))
        if previous is None or candidate.fitted_r2 > previous.fitted_r2:
            unique_choice[tuple(candidate.choices)] = candidate
    return sorted(
        unique_choice.values(), key=lambda item: float(item.fitted_r2), reverse=True,
    )


def _sample_local_candidates(spec, cache, probability, edge_support, *, count, seed):
    generator = torch.Generator().manual_seed(int(seed))
    choices = torch.zeros(int(count), spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end].double() * edge_support[begin:end].double()
        local = local / local.sum().clamp_min(1.0e-12)
        choices[:, row] = torch.multinomial(
            local, int(count), replacement=True, generator=generator,
        )
    result = []
    for raw in choices.tolist():
        candidate = evaluate_candidate(
            decode_choices(spec, raw), spec, cache.x, cache.y,
            coefficient_steps=4,
        )
        if candidate.valid and math.isfinite(float(candidate.fitted_r2)):
            result.append(candidate)
    return result


def _bank(cache, spec, candidates, *, max_modes, probe_count, edge_support=None):
    ranked = list(candidates)
    if edge_support is not None and ranked:
        route_choices = torch.tensor([item.choices for item in ranked], dtype=torch.long)
        route_active = torch.zeros(len(ranked), spec.num_rows, dtype=torch.bool)
        for index, candidate in enumerate(ranked):
            route_active[index, list(candidate.active_rows)] = True
        compatible = route_support_compatibility(
            spec, route_choices, route_active, edge_support,
        )
        ranked = [item for item, keep in zip(ranked, compatible.tolist()) if keep]
    # Preserve quality and diversity: half top reward, half spread over the
    # remaining reference population.  No row marginal is formed.
    if len(ranked) > int(max_modes):
        high_count = max(int(max_modes) // 2, 1)
        high = ranked[:high_count]
        remainder = ranked[high_count:]
        stride = max(len(remainder) // max(int(max_modes) - high_count, 1), 1)
        ranked = high + remainder[::stride][: int(max_modes) - high_count]
    if len(ranked) < 2:
        return None

    family_key = {}
    family_candidates = []
    route_family = []
    for candidate in ranked:
        key = candidate.expression
        if key not in family_key:
            family_key[key] = len(family_key)
            family_candidates.append(candidate)
        route_family.append(family_key[key])
    feature = _semantic_features(
        spec, family_candidates, cache.x, probe_count,
    )
    rewards = torch.tensor([
        max(
            float(item.fitted_r2)
            for item in ranked if item.expression == family.expression
        )
        for family in family_candidates
    ], dtype=torch.float64).clamp(-1.0, 1.0)
    route_choices = torch.tensor([item.choices for item in ranked], dtype=torch.long)
    active = torch.zeros(len(ranked), spec.num_rows, dtype=torch.bool)
    for index, candidate in enumerate(ranked):
        active[index, list(candidate.active_rows)] = True
    route_family_tensor = torch.tensor(route_family, dtype=torch.long)
    family_counts = torch.bincount(
        route_family_tensor, minlength=len(family_candidates),
    ).double()
    # A compile-time family may expose more copy-symmetry variants merely
    # because it was enumerated more thoroughly.  Equal total base mass per
    # semantic family prevents this arbitrary list multiplicity from looking
    # like model probability.
    route_base = 1.0 / family_counts[route_family_tensor].clamp_min(1.0)
    return {
        "candidates": ranked,
        "family_candidates": family_candidates,
        "route_choices": route_choices,
        "route_active": active,
        "route_family": route_family_tensor,
        "route_base": route_base,
        "features": feature,
        "rewards": rewards,
    }


def _shared_particle_archive(
    spec, cache, endpoint_population, candidate_pool, *, enter_probability,
    exit_probability, max_edges_per_row, local_samples, seed,
):
    """Collect reward-evaluated local DAGs without transferring particle state."""
    batch = pack_graphs([spec])
    archive = {tuple(item.choices): item for item in candidate_pool}
    particle_supports = []
    for particle, probability in enumerate(endpoint_population):
        sphere = probability_to_sphere(batch, probability.double())
        current_probability = sphere.square()
        support = update_adaptive_edge_support(
            spec, current_probability,
            enter_probability=float(enter_probability),
            exit_probability=float(exit_probability),
            max_edges_per_row=int(max_edges_per_row),
        )
        particle_supports.append(support.edge_mask)
        candidates = [_candidate_from_sphere(spec, sphere, cache)]
        candidates.extend(_sample_local_candidates(
            spec, cache, current_probability.float(), support.edge_mask,
            count=int(local_samples), seed=int(seed) + 15485863 * particle,
        ))
        for item in candidates:
            previous = archive.get(tuple(item.choices))
            if previous is None or item.fitted_r2 > previous.fitted_r2:
                archive[tuple(item.choices)] = item
    ranked = sorted(
        archive.values(), key=lambda item: float(item.fitted_r2), reverse=True,
    )
    return ranked, particle_supports


def _candidate_from_sphere(spec, sphere, cache):
    probability = sphere_to_probability(pack_graphs([spec]), sphere).float()
    return evaluate_candidate(
        decode_graph(GraphState(spec, probability)), spec, cache.x, cache.y,
        coefficient_steps=12,
    )


def _correct(
    spec, cache, probability, candidate_pool, *, total_budget, steps, damping,
    rank_rtol, enter_probability, exit_probability, velocity_min_probability,
    velocity_threshold, local_samples, refresh_interval, max_modes, probe_count,
    max_edges_per_row, seed,
):
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, probability.double())
    records = []
    support = None
    last_velocity = None
    bank = None
    best_discovered = _candidate_from_sphere(spec, sphere, cache)
    for step in range(int(steps)):
        refresh = support is None or step % max(int(refresh_interval), 1) == 0
        if refresh:
            current_probability = sphere.square()
            support_state = update_adaptive_edge_support(
                spec, current_probability,
                previous=None if support is None else support.edge_mask,
                enter_probability=float(enter_probability),
                exit_probability=float(exit_probability),
                velocity=last_velocity,
                velocity_threshold=float(velocity_threshold),
                velocity_min_probability=float(velocity_min_probability),
                max_edges_per_row=int(max_edges_per_row),
            )
            support = support_state
            local = [_candidate_from_sphere(spec, sphere, cache)]
            local.extend(_sample_local_candidates(
                spec, cache, current_probability.float(), support.edge_mask,
                count=int(local_samples), seed=int(seed) + 7919 * step,
            ))
            merged = {tuple(item.choices): item for item in candidate_pool}
            for item in local:
                if item.fitted_r2 > best_discovered.fitted_r2:
                    best_discovered = item
                previous = merged.get(tuple(item.choices))
                if previous is None or item.fitted_r2 > previous.fitted_r2:
                    merged[tuple(item.choices)] = item
            bank = _bank(
                cache, spec, sorted(
                    merged.values(), key=lambda item: float(item.fitted_r2), reverse=True,
                ),
                max_modes=int(max_modes), probe_count=int(probe_count),
                edge_support=support.edge_mask,
            )
            if bank is not None:
                local_best = max(
                    bank["candidates"], key=lambda item: float(item.fitted_r2),
                )
                if local_best.fitted_r2 > best_discovered.fitted_r2:
                    best_discovered = local_best
        if bank is None:
            records.append({"step": step + 1, "status": "insufficient_local_bank"})
            break
        geometry = active_route_bank_geometry(
            spec, sphere,
            bank["route_choices"], bank["route_active"], bank["route_family"],
            bank["features"], route_base_weights=bank["route_base"],
        )
        semantic_velocity = finite_bank_reward_velocity(
            geometry, bank["features"], bank["rewards"],
        )
        if float(semantic_velocity.norm()) < 1.0e-12:
            records.append({"step": step + 1, "status": "zero_semantic_velocity"})
            break
        lift = minimum_fisher_horizontal_lift(
            batch, sphere, geometry.jacobian_transpose,
            semantic_velocity.unsqueeze(0),
            damping=float(damping), rank_rtol=float(rank_rtol),
        )
        velocity = restrict_tangent_to_edge_support(
            spec, sphere, lift.velocity, support.edge_mask,
        )
        last_velocity = velocity
        norm = float(velocity.norm().clamp_min(1.0e-12))
        nonzero = velocity.abs() > 1.0e-12
        coordinate = (
            float((0.02 * sphere[nonzero] / velocity[nonzero].abs()).min().item())
            if bool(nonzero.any()) else 0.0
        )
        dt = min(float(total_budget) / max(int(steps), 1) / norm, coordinate, 0.1)
        before_weights = geometry.family_weights
        sphere = _retract(batch, sphere + dt * velocity)
        after = active_route_bank_geometry(
            spec, sphere,
            bank["route_choices"], bank["route_active"], bank["route_family"],
            bank["features"], route_base_weights=bank["route_base"],
        )
        reward_before = float((before_weights * bank["rewards"]).sum().item())
        reward_after = float((after.family_weights * bank["rewards"]).sum().item())
        target_energy = semantic_velocity.square().sum().clamp_min(1.0e-12)
        records.append({
            "step": step + 1,
            "dt": dt,
            "semantic_velocity_norm": float(semantic_velocity.norm().item()),
            "velocity_norm": norm,
            "rank": int(lift.effective_rank[0].item()),
            "condition_number": float(lift.condition_number[0].item()),
            "reachability": float((
                lift.reachable_target[0].square().sum() / target_energy
            ).item()),
            "support_edges": int(support.edge_mask.sum().item()),
            "support_rows_with_dof": sum(
                int(support.edge_mask[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].sum()) >= 2
                for row in range(spec.num_rows)
            ),
            "bank_modes": len(bank["candidates"]),
            "bank_families": len(bank["family_candidates"]),
            "support_refreshed": bool(refresh),
            "bank_expected_reward_before": reward_before,
            "bank_expected_reward_after": reward_after,
        })
    candidate = _candidate_from_sphere(spec, sphere, cache)
    if bank is None:
        return candidate, candidate, best_discovered, records
    final_geometry = active_route_bank_geometry(
        spec, sphere,
        bank["route_choices"], bank["route_active"], bank["route_family"],
        bank["features"], route_base_weights=bank["route_base"],
    )
    coherent = int(final_geometry.family_weights.argmax().item())
    coherent_candidate = bank["family_candidates"][coherent]
    return candidate, coherent_candidate, best_discovered, records


def _summarize(rows):
    count = max(len(rows), 1)
    return {
        "sample_count": len(rows),
        "hard_r2_before_mean": sum(row["r2_before"] for row in rows) / count,
        "hard_r2_after_mean": sum(row["r2_after"] for row in rows) / count,
        "hard_r2_gain_mean": sum(row["r2_after"] - row["r2_before"] for row in rows) / count,
        "hard_improved_fraction": sum(row["r2_after"] > row["r2_before"] + 1.0e-9 for row in rows) / count,
        "hard_valid_before": sum(row["valid_before"] for row in rows) / count,
        "hard_valid_after": sum(row["valid_after"] for row in rows) / count,
        "coherent_bank_r2_mean": sum(row["coherent_bank_r2"] for row in rows) / count,
        "support_best_r2_mean": sum(row["support_best_r2"] for row in rows) / count,
        "support_improved_fraction": sum(
            row["support_best_r2"] > row["r2_before"] + 1.0e-9 for row in rows
        ) / count,
        "semantic_signal_zero_fraction": sum(
            not row["steps"] or row["steps"][0].get("status") == "zero_semantic_velocity"
            for row in rows
        ) / count,
    }


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=str(args.split), limit=int(args.task_limit),
        allow_gt_bootstrap=bool(args.include_oracle_ceiling),
    )
    field = load_reference_checkpoint(args.checkpoint, device)
    graph_cfg = cfg.get("graph", {})
    all_results = {}
    modes = ["reference_only"]
    if bool(args.include_oracle_ceiling):
        modes.append("oracle_augmented")
    for mode in modes:
        task_rows = []
        flat = []
        for task_index, cache in enumerate(caches[: int(args.task_limit)]):
            spec = _spec(cache, graph_cfg)
            source = sample_sources(
                spec, int(args.particles),
                torch.Generator().manual_seed(seed + 1009 * task_index),
            )
            reference_candidates, endpoint = rollout_task_population(
                field, cache, spec, source, device,
                steps=int(args.ode_steps), coefficient_steps=12,
            )
            candidate_pool = _candidate_pool(
                cache, reference_candidates,
                oracle_augmented=mode == "oracle_augmented",
            )
            shared_archive, initial_supports = _shared_particle_archive(
                spec, cache, endpoint, candidate_pool,
                enter_probability=float(args.support_enter),
                exit_probability=float(args.support_exit),
                max_edges_per_row=int(args.max_edges_per_row),
                local_samples=int(args.local_samples),
                seed=seed + 32452843 * task_index,
            )
            rows = []
            for particle in range(len(reference_candidates)):
                archive_choices = torch.tensor(
                    [item.choices for item in shared_archive], dtype=torch.long,
                )
                archive_active = torch.zeros(
                    len(shared_archive), spec.num_rows, dtype=torch.bool,
                )
                for index, item in enumerate(shared_archive):
                    archive_active[index, list(item.active_rows)] = True
                compatible = route_support_compatibility(
                    spec, archive_choices, archive_active, initial_supports[particle],
                )
                compatible_archive = [
                    item for item, keep in zip(shared_archive, compatible.tolist()) if keep
                ]
                corrected, coherent, support_best, steps = _correct(
                    spec, cache, endpoint[particle], shared_archive,
                    total_budget=float(args.total_budget),
                    steps=int(args.correction_steps),
                    damping=float(args.damping), rank_rtol=float(args.rank_rtol),
                    enter_probability=float(args.support_enter),
                    exit_probability=float(args.support_exit),
                    velocity_min_probability=float(args.velocity_min_probability),
                    velocity_threshold=float(args.velocity_threshold),
                    local_samples=int(args.local_samples),
                    refresh_interval=int(args.refresh_interval),
                    max_modes=int(args.max_modes),
                    probe_count=int(args.probe_count),
                    max_edges_per_row=int(args.max_edges_per_row),
                    seed=seed + 104729 * task_index + 1009 * particle,
                )
                row = {
                    "task_id": cache.task_id,
                    "particle": particle,
                    "expression_before": reference_candidates[particle].expression,
                    "expression_after": corrected.expression,
                    "coherent_bank_expression": coherent.expression,
                    "r2_before": float(reference_candidates[particle].fitted_r2),
                    "r2_after": float(corrected.fitted_r2),
                    "coherent_bank_r2": float(coherent.fitted_r2),
                    "support_best_expression": support_best.expression,
                    "support_best_r2": float(support_best.fitted_r2),
                    "shared_archive_compatible_modes": len(compatible_archive),
                    "shared_archive_compatible_best_r2": max(
                        (float(item.fitted_r2) for item in compatible_archive),
                        default=float("-inf"),
                    ),
                    "valid_before": bool(reference_candidates[particle].valid),
                    "valid_after": bool(corrected.valid),
                    "steps": steps,
                }
                rows.append(row); flat.append(row)
            task_rows.append({
                "task_id": cache.task_id,
                "candidate_pool_modes": len(candidate_pool),
                "shared_archive_modes": len(shared_archive),
                "shared_archive_best_r2": max(
                    float(item.fitted_r2) for item in shared_archive
                ),
                "reference_population_best_r2": max(
                    float(item.fitted_r2) for item in reference_candidates
                ),
                "support_union_best_r2": max(
                    row["support_best_r2"] for row in rows
                ),
                **_summarize(rows),
            })
        all_results[mode] = {
            **_summarize(flat),
            "tasks": task_rows,
            "samples": flat,
        }
    return {
        "status": "complete",
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "task_limit": int(args.task_limit),
        "particles": int(args.particles),
        "ode_steps": int(args.ode_steps),
        "total_fisher_budget": float(args.total_budget),
        "correction_steps": int(args.correction_steps),
        "adaptive_support": {
            "enter_probability": float(args.support_enter),
            "exit_probability": float(args.support_exit),
            "velocity_min_probability": float(args.velocity_min_probability),
            "velocity_threshold": float(args.velocity_threshold),
            "max_edges_per_row": int(args.max_edges_per_row),
            "local_samples": int(args.local_samples),
            "refresh_interval": int(args.refresh_interval),
        },
        "banks": all_results,
        "gt_inference": False,
        "oracle_augmented_is_train_only_mechanism_ceiling": bool(
            args.include_oracle_ceiling
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--include-oracle-ceiling", action="store_true")
    parser.add_argument("--task-limit", type=int, default=4)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=4)
    parser.add_argument("--probe-count", type=int, default=8)
    parser.add_argument("--max-modes", type=int, default=12)
    parser.add_argument("--correction-steps", type=int, default=4)
    parser.add_argument("--total-budget", type=float, default=0.08)
    parser.add_argument("--damping", type=float, default=1.0e-5)
    parser.add_argument("--rank-rtol", type=float, default=1.0e-3)
    parser.add_argument("--support-enter", type=float, default=0.02)
    parser.add_argument("--support-exit", type=float, default=0.005)
    parser.add_argument("--velocity-min-probability", type=float, default=0.002)
    parser.add_argument("--velocity-threshold", type=float, default=0.01)
    parser.add_argument("--local-samples", type=int, default=12)
    parser.add_argument("--refresh-interval", type=int, default=2)
    parser.add_argument("--max-edges-per-row", type=int, default=3)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "status": result["status"],
        "reference_only": {
            key: value for key, value in result["banks"]["reference_only"].items()
            if key not in ("tasks", "samples")
        },
        **({
            "oracle_augmented": {
                key: value for key, value in result["banks"]["oracle_augmented"].items()
                if key not in ("tasks", "samples")
            }
        } if "oracle_augmented" in result["banks"] else {}),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
