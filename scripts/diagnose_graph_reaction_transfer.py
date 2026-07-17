#!/usr/bin/env python3
"""Diagnose endpoint support and same/cross-source reaction transfer."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import yaml

from semflow_sr.data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from semflow_sr.graph_flow import (
    GraphState,
    GraphTaskContext,
    build_graph_spec,
    decode_graph,
    pack_graphs,
    probability_to_sphere,
    project_sphere_tangent,
    sphere_bridge,
    sphere_rk2_step,
    sphere_to_probability,
)
from semflow_sr.graph_flow.data import endpoint_for_candidate, evaluate_candidate, sample_sources
from semflow_sr.graph_flow.mainline.pipeline import (
    _fit_projected_task_delta,
    _population_quality,
)
from semflow_sr.graph_flow.mainline.preconditioned_tilt import (
    CoefficientReactionField,
    expand_time_basis,
)
from semflow_sr.graph_flow.mainline.pipeline import load_legacy_mainline_checkpoint
from semflow_sr.graph_flow.runner import _ensure_dataset, _load_or_build_caches, _resolve_device


def _support_class(candidates, threshold: float) -> tuple[str, int]:
    count = sum(item.valid and item.fitted_r2 > float(threshold) for item in candidates)
    if count == 0:
        return "no_support", 0
    if count == 1:
        return "isolated_support", 1
    return "distributed_support", count


def _row_kind(spec, row: int) -> str:
    if int(row) == int(spec.root_row):
        return "root_operator"
    return f"argument_slot_{int(spec.row_slot[row])}"


def _target_edge_snapshot(spec, probability: torch.Tensor, target) -> dict:
    edges = []
    first_wrong = None
    ordered_rows = sorted(
        (int(row) for row in target.active_rows),
        key=lambda row: (
            0 if row == spec.root_row else 1,
            -int(spec.row_layer[row]),
            int(spec.row_slot[row]),
            row,
        ),
    )
    for row in ordered_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end]
        choice = int(target.choices[row])
        value = float(local[choice])
        rank = int((local > local[choice]).sum()) + 1
        if len(local) > 1:
            other = torch.cat([local[:choice], local[choice + 1 :]])
            margin = value - float(other.max())
        else:
            margin = value
        predicted = int(local.argmax())
        record = {
            "row": row,
            "kind": _row_kind(spec, row),
            "layer": int(spec.row_layer[row]),
            "slot": int(spec.row_slot[row]),
            "target_choice": choice,
            "predicted_choice": predicted,
            "probability": value,
            "rank": rank,
            "margin": margin,
        }
        edges.append(record)
        if first_wrong is None and predicted != choice:
            first_wrong = record
    margins = [row["margin"] for row in edges]
    return {
        "complete_active_argmax_hit": first_wrong is None,
        "minimum_active_margin": min(margins) if margins else 0.0,
        "mean_active_margin": sum(margins) / max(len(margins), 1),
        "first_wrong_edge": first_wrong,
        "active_edges": edges,
    }


@torch.no_grad()
def _rollout_with_target(model, cache, spec, source, target, device, *, steps: int):
    batch = pack_graphs([spec] * len(source), device=device)
    sphere = probability_to_sphere(batch, source.flatten().to(device))
    context = GraphTaskContext.from_tasks(
        [cache.x] * len(source), [cache.y] * len(source), probe_count=model.cfg.probe_count,
    ).to(device)
    context = model.encode_task_context(context)
    trajectory = []
    for step in range(int(steps) + 1):
        probability = sphere_to_probability(batch, sphere).reshape(len(source), spec.num_edges).cpu()
        trajectory.append({
            "t": step / max(int(steps), 1),
            "particles": [
                _target_edge_snapshot(spec, probability[index], target)
                for index in range(len(source))
            ],
        })
        if step == int(steps):
            break
        sphere = sphere_rk2_step(
            batch,
            sphere,
            lambda state, tt: model.forward_sphere(batch, state, context, tt),
            step / max(int(steps), 1),
            1.0 / max(int(steps), 1),
        )
    endpoint = sphere_to_probability(batch, sphere).reshape(len(source), spec.num_edges).cpu()
    candidates = [
        evaluate_candidate(
            decode_graph(GraphState(spec, endpoint[index])), spec, cache.x, cache.y,
        )
        for index in range(len(source))
    ]
    final = trajectory[-1]["particles"]
    return candidates, endpoint, trajectory, {
        "complete_hit_rate": sum(row["complete_active_argmax_hit"] for row in final) / len(final),
        "minimum_margin_mean": sum(row["minimum_active_margin"] for row in final) / len(final),
        "minimum_margin_min": min(row["minimum_active_margin"] for row in final),
        "first_wrong_kind_counts": _count_first_wrong(final),
    }


def _count_first_wrong(rows) -> dict:
    counts = {}
    for row in rows:
        wrong = row["first_wrong_edge"]
        key = "none" if wrong is None else wrong["kind"]
        counts[key] = counts.get(key, 0) + 1
    return counts


def _choose_scale(model, delta, cache, spec, source, target, device, steps, scales):
    options = []
    time_channels = int(delta.numel() // model.basis.rank)
    for scale in scales:
        field = CoefficientReactionField(
            model.reference,
            model.basis,
            float(scale) * delta,
            time_channels=time_channels,
        )
        candidates, endpoint, trajectory, route = _rollout_with_target(
            field, cache, spec, source, target, device, steps=steps,
        )
        quality = _population_quality(candidates)
        options.append((quality, float(scale), field, candidates, endpoint, trajectory, route))
    return max(options, key=lambda row: (
        row[0]["success"], row[0]["best_r2"], row[0]["mean_clipped_r2"], row[0]["valid_rate"],
    ))


@torch.no_grad()
def _cross_target_fit(model, coefficient, cache, spec, source, target, cfg, device):
    reaction_cfg = cfg.get("reaction_stage", {})
    times = tuple(float(value) for value in reaction_cfg.get(
        "adaptation_times", (0.0, 0.25, 0.5, 0.75),
    ))
    eta = float(reaction_cfg.get("endpoint_tilt_step", 0.25))
    epsilon = float(cfg.get("reference", {}).get("endpoint_epsilon", 0.1))
    base_candidates, base_endpoint, _trajectory, _route = _rollout_with_target(
        model, cache, spec, source, target, device,
        steps=int(cfg.get("eval", {}).get("ode_steps", 4)),
    )
    target_endpoint = []
    active = []
    for index in range(len(source)):
        atom, mask = endpoint_for_candidate(
            spec, source[index], target, epsilon=epsilon,
        )
        local_batch = pack_graphs([spec], device=device)
        varied, _ = sphere_bridge(
            local_batch,
            base_endpoint[index].to(device),
            atom.to(device),
            eta,
        )
        target_endpoint.append(sphere_to_probability(local_batch, varied).cpu())
        active.append(mask)
    target_endpoint = torch.stack(target_endpoint)
    active = torch.stack(active)
    count = len(source)
    batch = pack_graphs([spec] * (count * len(times)), device=device)
    p0 = torch.cat([source.flatten() for _ in times]).to(device)
    p1 = torch.cat([target_endpoint.flatten() for _ in times]).to(device)
    graph_times = torch.tensor(
        [value for value in times for _ in range(count)], device=device, dtype=p0.dtype,
    )
    sphere, target_velocity = sphere_bridge(batch, p0, p1, graph_times)
    context = GraphTaskContext.from_tasks(
        [cache.x] * batch.num_graphs, [cache.y] * batch.num_graphs,
        probe_count=model.cfg.probe_count,
    ).to(device)
    reference_velocity = model.reference.forward_sphere(
        batch, sphere, context, graph_times,
    )
    target_delta = project_sphere_tangent(
        batch, sphere, target_velocity - reference_velocity,
    )
    basis = model.basis(batch, sphere, context, graph_times)
    channels = int(coefficient.numel() // model.basis.rank)
    basis = expand_time_basis(batch, basis, graph_times, channels)
    prediction = basis @ coefficient.to(basis)
    active_edges = torch.cat([active.flatten() for _ in times]).to(device)[batch.edge_row]
    prediction = prediction[active_edges]
    target_delta = target_delta[active_edges]
    denominator = prediction.norm() * target_delta.norm()
    return {
        "active_cosine": float((prediction * target_delta).sum() / denominator.clamp_min(1e-8)),
        "active_rmse": float((prediction - target_delta).square().mean().sqrt()),
        "target_rms": float(target_delta.square().mean().sqrt()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--task-id", default="")
    parser.add_argument("--particles", type=int, default=32)
    parser.add_argument("--source-seed", type=int)
    parser.add_argument("--cross-source-seed", type=int)
    parser.add_argument("--support-threshold", type=float, default=0.95)
    parser.add_argument("--run-tag", default="reaction_transfer_gate")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    device = _resolve_device(cfg.get("runtime", {}).get("device", "auto"))
    model, payload = load_legacy_mainline_checkpoint(args.checkpoint, device)
    if not isinstance(model, CoefficientReactionField):
        raise TypeError("reaction transfer diagnostic requires a projected tangent-basis checkpoint")
    seed = int(cfg.get("seed", 20260716))
    data_root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        data_root, splits=(args.split,), rng=random.Random(seed + (10000 if args.split == "test" else 0)),
    )
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(cfg.get("cache_tag"))
    caches = _load_or_build_caches(
        tasks,
        args.split,
        cache_root,
        cfg.get("reference", {}),
        payload["graph"],
        seed + (10000 if args.split == "test" else 0),
        limit=int(args.tasks),
        allow_gt_bootstrap=False,
    )
    if args.task_id:
        caches = [cache for cache in caches if cache.task_id.endswith(args.task_id)]
        if not caches:
            raise ValueError(f"task id not found in selected split: {args.task_id}")
    reaction_cfg = cfg.get("reaction_stage", {})
    scales = tuple(float(value) for value in reaction_cfg.get("coefficient_scales", (1.0, 0.5, 0.25)))
    steps = int(cfg.get("eval", {}).get("ode_steps", 4))
    rng = random.Random(seed + 70001)
    rows = []
    samples = []
    for cache in caches:
        spec = build_graph_spec(cache.num_vars, **payload["graph"])
        source_seed = (
            int(args.source_seed) if args.source_seed is not None else rng.randrange(2**31)
        )
        cross_seed = (
            int(args.cross_source_seed)
            if args.cross_source_seed is not None else rng.randrange(2**31)
        )
        source = sample_sources(
            spec, int(args.particles), torch.Generator().manual_seed(source_seed),
        )
        cross_source = sample_sources(
            spec, int(args.particles), torch.Generator().manual_seed(cross_seed),
        )
        base_candidates, base_endpoint, _base_trajectory, _base_route = _rollout_with_target(
            model, cache, spec, source, decode_graph(GraphState(spec, source[0])), device, steps=steps,
        )
        support_type, support_count = _support_class(base_candidates, args.support_threshold)
        target_index = max(range(len(base_candidates)), key=lambda index: base_candidates[index].fitted_r2)
        target_candidate = base_candidates[target_index]
        target = decode_graph(GraphState(spec, base_endpoint[target_index]))
        base_candidates, base_endpoint, base_trajectory, base_route = _rollout_with_target(
            model, cache, spec, source, target, device, steps=steps,
        )
        cross_base, _cross_endpoint, cross_base_trajectory, cross_base_route = _rollout_with_target(
            model, cache, spec, cross_source, target, device, steps=steps,
        )
        delta, fit_metrics = _fit_projected_task_delta(
            model, cache, spec, source, base_endpoint, base_candidates, cfg, device,
        )
        if delta is None:
            row = {
                "task_id": cache.task_id,
                "ground_truth": cache.diagnostics.get("ground_truth", ""),
                "support_type": support_type,
                "support_count": support_count,
                "target_expression": str(target.expression),
                "target_fitted_r2": float(base_candidates[target_index].fitted_r2),
                "fit": fit_metrics,
                "base": _population_quality(base_candidates),
                "cross_base": _population_quality(cross_base),
                "base_route": base_route,
                "cross_base_route": cross_base_route,
                "skipped": True,
                "same_best_gain": 0.0,
                "cross_best_gain": 0.0,
            }
            rows.append(row)
            samples.append({
                "task_id": cache.task_id,
                "target_expression": str(target.expression),
                "base_trajectory": base_trajectory,
                "cross_base_trajectory": cross_base_trajectory,
                "skipped": True,
            })
            print(json.dumps({
                "task_id": cache.task_id,
                "support_type": support_type,
                "support_count": support_count,
                "skipped": True,
                "reason": fit_metrics.get("reason", "support_failure"),
            }))
            continue
        same = _choose_scale(model, delta, cache, spec, source, target, device, steps, scales)
        same_quality, scale, field, same_candidates, _same_endpoint, same_trajectory, same_route = same
        cross_candidates, _cross_adapted_endpoint, cross_trajectory, cross_route = _rollout_with_target(
            field, cache, spec, cross_source, target, device, steps=steps,
        )
        cross_target_fit = _cross_target_fit(
            model, scale * delta, cache, spec, cross_source, target_candidate,
            cfg, device,
        )
        row = {
            "task_id": cache.task_id,
            "ground_truth": cache.diagnostics.get("ground_truth", ""),
            "support_type": support_type,
            "support_count": support_count,
            "target_expression": base_candidates[target_index].expression,
            "target_fitted_r2": base_candidates[target_index].fitted_r2,
            "selected_scale": scale,
            "fit": fit_metrics,
            "base": _population_quality(base_candidates),
            "same_source": same_quality,
            "cross_base": _population_quality(cross_base),
            "cross_source": _population_quality(cross_candidates),
            "base_route": base_route,
            "same_source_route": same_route,
            "cross_base_route": cross_base_route,
            "cross_source_route": cross_route,
            "cross_target_fit": cross_target_fit,
            "same_best_gain": same_quality["best_r2"] - _population_quality(base_candidates)["best_r2"],
            "cross_best_gain": _population_quality(cross_candidates)["best_r2"] - _population_quality(cross_base)["best_r2"],
        }
        rows.append(row)
        samples.append({
            "task_id": cache.task_id,
            "target_expression": row["target_expression"],
            "base_trajectory": base_trajectory,
            "same_source_trajectory": same_trajectory,
            "cross_base_trajectory": cross_base_trajectory,
            "cross_source_trajectory": cross_trajectory,
        })
        print(json.dumps({key: row[key] for key in (
            "task_id", "support_type", "support_count", "target_fitted_r2",
            "selected_scale", "same_best_gain", "cross_best_gain",
        )}), flush=True)

    support_counts = {key: sum(row["support_type"] == key for row in rows) for key in (
        "no_support", "isolated_support", "distributed_support",
    )}
    adapted_rows = [row for row in rows if not row.get("skipped", False)]
    summary = {
        "task_count": len(rows),
        "particles": int(args.particles),
        "support_counts": support_counts,
        "same_best_gain_mean": sum(row["same_best_gain"] for row in rows) / max(len(rows), 1),
        "cross_best_gain_mean": sum(row["cross_best_gain"] for row in rows) / max(len(rows), 1),
        "adapted_task_count": len(adapted_rows),
        "same_complete_hit_rate_mean": sum(
            row["same_source_route"]["complete_hit_rate"] for row in adapted_rows
        ) / max(len(adapted_rows), 1),
        "cross_complete_hit_rate_mean": sum(
            row["cross_source_route"]["complete_hit_rate"] for row in adapted_rows
        ) / max(len(adapted_rows), 1),
        "gt_inference": False,
    }
    out = Path(cfg["reaction_stage"]["results_root"]) / str(args.run_tag)
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (diagnostics / "tasks.json").write_text(json.dumps(rows, indent=2))
    with (diagnostics / "trajectories.jsonl").open("w") as handle:
        for row in samples:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({"out": str(out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
