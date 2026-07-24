"""Training and validation for the endpoint-anchored semantic posterior map."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
from pathlib import Path
import random
import time

import torch

from .. import GraphTaskContext, build_graph_spec, pack_graphs
from ..data import endpoint_for_candidate, sample_sources
from ..executor import execute_hard_choice_batch
from ..geometry import sphere_bridge
from .data_loading import load_training_caches
from .semantic_posterior import (
    DenoisedSemanticMap,
    DenoisedSemanticMapConfig,
    FunctionalSemanticAnchor,
    FunctionalSemanticConfig,
    semantic_jacobian_transpose,
)
from .distributional_semantics import minimum_fisher_horizontal_lift, semantic_pushforward


@dataclass(frozen=True)
class CleanEndpointRecord:
    task_index: int
    candidate: object
    spec: object


def _records(caches, graph_cfg: dict) -> list[CleanEndpointRecord]:
    rows: list[CleanEndpointRecord] = []
    for task_index, cache in enumerate(caches):
        kwargs = {
            "num_layers": graph_cfg.get("num_layers"),
            "template": str(graph_cfg.get("template", "legacy")),
            "budget": graph_cfg.get("budget"),
            "num_coefficients": graph_cfg.get("num_coefficients"),
        }
        if graph_cfg.get("primitives"):
            kwargs["primitives"] = tuple(graph_cfg["primitives"])
        spec = build_graph_spec(cache.num_vars, **kwargs)
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        unique = {}
        for candidate in family:
            if candidate.valid:
                unique.setdefault(tuple(candidate.choices), candidate)
        rows.extend(
            CleanEndpointRecord(task_index, candidate, spec)
            for candidate in unique.values()
        )
    return rows


def _clean_feature(anchor, record, cache, context, device) -> torch.Tensor:
    choices = torch.tensor([record.candidate.choices], dtype=torch.long, device=device)
    coefficient = None
    if record.spec.num_coefficients and record.candidate.coefficients:
        values = torch.tensor(record.candidate.coefficients, dtype=torch.float32, device=device)
        if int(values.numel()) >= record.spec.num_coefficients:
            coefficient = values[:record.spec.num_coefficients].unsqueeze(0)
    curve = execute_hard_choice_batch(
        record.spec,
        choices,
        context.probe_x[0, :, :record.spec.num_vars].to(device),
        coefficient_values=coefficient,
    )
    return anchor(curve)[0]


@torch.no_grad()
def _fit_anchor_center(anchor, records, caches, device) -> dict:
    raw = []
    for record in records:
        cache = caches[record.task_index]
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=anchor.cfg.probe_count,
        ).to(device)
        choices = torch.tensor([record.candidate.choices], dtype=torch.long, device=device)
        coefficient = None
        if record.spec.num_coefficients and record.candidate.coefficients:
            values = torch.tensor(record.candidate.coefficients, dtype=torch.float32, device=device)
            if int(values.numel()) >= record.spec.num_coefficients:
                coefficient = values[:record.spec.num_coefficients].unsqueeze(0)
        curve = execute_hard_choice_batch(
            record.spec, choices,
            context.probe_x[0, :, :record.spec.num_vars],
            coefficient_values=coefficient,
        )
        raw.append(anchor.raw_features(curve)[0])
    stacked = torch.stack(raw)
    anchor.fit_center(stacked)
    centered = stacked - stacked.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered.double())
    variance = singular.square()
    participation = float(
        (variance.sum().square() / variance.square().sum().clamp_min(1.0e-12)).item()
    )
    within = []
    task_means = []
    for task_index in sorted({record.task_index for record in records}):
        index = [i for i, record in enumerate(records) if record.task_index == task_index]
        values = centered[index]
        task_means.append(values.mean(dim=0))
        if len(index) > 1:
            within.append(float(torch.pdist(values).mean().item()))
    between = (
        float(torch.pdist(torch.stack(task_means)).mean().item())
        if len(task_means) > 1 else 0.0
    )
    within_mean = sum(within) / len(within) if within else 0.0
    return {
        "raw_feature_norm": float(stacked.norm(dim=1).mean().item()),
        "centered_feature_norm": float(centered.norm(dim=1).mean().item()),
        "centered_effective_rank": participation,
        "equivalent_family_target_spread": within_mean,
        "between_task_anchor_distance": between,
        "between_within_ratio": between / max(within_mean, 1.0e-8),
    }


def _corrupted_batch(
    selected,
    caches,
    anchor,
    device,
    *,
    times: torch.Tensor,
    endpoint_epsilon: float,
    source_seed: int,
):
    specs = [record.spec for record in selected]
    batch = pack_graphs(specs, device=device)
    source_parts = []
    endpoint_parts = []
    target_parts = []
    xs = []
    ys = []
    for index, record in enumerate(selected):
        cache = caches[record.task_index]
        source = sample_sources(
            record.spec, 1,
            torch.Generator().manual_seed(int(source_seed) + 104729 * index),
        )[0]
        endpoint, _active = endpoint_for_candidate(
            record.spec, source, record.candidate, epsilon=float(endpoint_epsilon),
        )
        local_context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=anchor.cfg.probe_count,
        ).to(device)
        target_parts.append(_clean_feature(anchor, record, cache, local_context, device))
        source_parts.append(source)
        endpoint_parts.append(endpoint)
        xs.append(cache.x)
        ys.append(cache.y)
    source = torch.cat(source_parts).to(device)
    endpoint = torch.cat(endpoint_parts).to(device)
    sphere, _velocity = sphere_bridge(batch, source, endpoint, times.to(device))
    context = GraphTaskContext.from_tasks(
        xs, ys, probe_count=anchor.cfg.probe_count,
    ).to(device)
    return batch, sphere, context, torch.stack(target_parts)


def _cosine(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(prediction, target, dim=1, eps=1.0e-8)


@torch.no_grad()
def evaluate_semantic_map(
    model,
    anchor,
    records,
    caches,
    device,
    *,
    endpoint_epsilon: float,
    seed: int,
    times=(0.05, 0.25, 0.5, 0.75, 1.0),
    batch_size: int = 8,
) -> dict:
    model.eval()
    by_time = {}
    clean_predictions = []
    clean_targets = []
    task_predictions: dict[int, list[torch.Tensor]] = {}
    for time_value in times:
        rows = []
        for begin in range(0, len(records), batch_size):
            selected = records[begin:begin + batch_size]
            time_tensor = torch.full((len(selected),), float(time_value))
            batch, sphere, context, target = _corrupted_batch(
                selected, caches, anchor, device,
                times=time_tensor, endpoint_epsilon=endpoint_epsilon,
                source_seed=seed + begin + int(10_000 * float(time_value)),
            )
            prediction = model(batch, sphere, context, time_tensor.to(device))
            cosine = _cosine(prediction, target)
            error = (prediction - target).square().mean(dim=1)
            rows.extend(zip(cosine.cpu().tolist(), error.cpu().tolist()))
            if abs(float(time_value) - 1.0) < 1.0e-8:
                clean_predictions.append(prediction.cpu())
                clean_targets.append(target.cpu())
                for record, value in zip(selected, prediction.cpu()):
                    task_predictions.setdefault(record.task_index, []).append(value)
        by_time[str(time_value)] = {
            "count": len(rows),
            "cosine_mean": sum(row[0] for row in rows) / max(len(rows), 1),
            "mse_mean": sum(row[1] for row in rows) / max(len(rows), 1),
        }
    prediction = torch.cat(clean_predictions) if clean_predictions else torch.empty(0, anchor.cfg.feature_dim)
    target = torch.cat(clean_targets) if clean_targets else torch.empty_like(prediction)
    metric_correlation = _pairwise_distance_correlation(prediction, target)
    centered_target_energy = target.square().mean().clamp_min(1.0e-12)
    explained_fraction = float((
        1.0 - (prediction - target).square().mean() / centered_target_energy
    ).item()) if int(target.numel()) else 0.0
    equivalent_spread = []
    for values in task_predictions.values():
        if len(values) > 1:
            stacked = torch.stack(values)
            equivalent_spread.append(float(torch.pdist(stacked).mean().item()))
    return {
        "count": len(records),
        "by_time": by_time,
        "clean_metric_correlation": metric_correlation,
        "clean_centered_explained_fraction": explained_fraction,
        "equivalent_family_prediction_spread": (
            sum(equivalent_spread) / len(equivalent_spread) if equivalent_spread else 0.0
        ),
    }


def _pairwise_distance_correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    if int(first.shape[0]) < 3:
        return 0.0
    left = torch.pdist(first.float())
    right = torch.pdist(second.float())
    left = left - left.mean()
    right = right - right.mean()
    return float((left @ right / (left.norm() * right.norm()).clamp_min(1.0e-12)).item())


def _one_per_task(records, limit: int | None = None):
    selected = []
    seen = set()
    for record in records:
        if record.task_index in seen:
            continue
        selected.append(record)
        seen.add(record.task_index)
        if limit is not None and len(selected) >= int(limit):
            break
    return selected


def evaluate_semantic_geometry(
    model, anchor, records, caches, device, *, endpoint_epsilon: float, seed: int,
) -> dict:
    """Measure whether the learned semantic image has a stable Fisher lift."""
    rows = []
    for record_index, record in enumerate(records):
        target_context = GraphTaskContext.from_tasks(
            [caches[record.task_index].x], [caches[record.task_index].y],
            probe_count=anchor.cfg.probe_count,
        ).to(device)
        target = _clean_feature(
            anchor, record, caches[record.task_index], target_context, device,
        )
        lifts = []
        for time_value in (0.5, 0.8):
            selected = [record, record]
            times = torch.full((2,), float(time_value))
            batch, sphere, context, _ = _corrupted_batch(
                selected, caches, anchor, device,
                times=times, endpoint_epsilon=endpoint_epsilon,
                source_seed=seed + record_index * 10_000 + int(100 * time_value),
            )
            with torch.enable_grad():
                semantic, jacobian_t = semantic_jacobian_transpose(
                    model, batch, sphere.detach().requires_grad_(True), context,
                    times.to(device),
                )
            desired = target.unsqueeze(0) - semantic.detach()
            lift = minimum_fisher_horizontal_lift(
                batch, sphere, jacobian_t.detach(), desired,
                damping=1.0e-4, rank_rtol=1.0e-4,
            )
            pushed = semantic_pushforward(batch, jacobian_t.detach(), lift.velocity)
            reachability = (
                lift.reachable_target.square().sum(dim=1)
                / desired.square().sum(dim=1).clamp_min(1.0e-12)
            )
            commutation = (
                (pushed - lift.reachable_target).norm(dim=1)
                / lift.reachable_target.norm(dim=1).clamp_min(1.0e-8)
            )
            finite = lift.condition_number[torch.isfinite(lift.condition_number)]
            eb0, ee0 = int(batch.graph_edge_ptr[0]), int(batch.graph_edge_ptr[1])
            eb1, ee1 = int(batch.graph_edge_ptr[1]), int(batch.graph_edge_ptr[2])
            left, right = lift.velocity[eb0:ee0], lift.velocity[eb1:ee1]
            cross_source_cosine = float(
                ((left @ right) / (left.norm() * right.norm()).clamp_min(1.0e-12)).item()
            )
            rows.append({
                "time": time_value,
                "reachability": float(reachability.mean().item()),
                "commutation_error": float(commutation.mean().item()),
                "effective_rank": float(lift.effective_rank.float().mean().item()),
                "condition_number": float(finite.mean().item()) if int(finite.numel()) else float("inf"),
                "cross_source_lift_cosine": cross_source_cosine,
            })
            lifts.append(lift)
    if not rows:
        return {}
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in rows[0] if key != "time"
    } | {"samples": rows}


def train_semantic_posterior(cfg: dict, *, profile_only: bool = False) -> dict:
    stage = cfg.get("semantic_map_stage", {})
    seed, device, _dataset_root, caches = load_training_caches(
        cfg, allow_gt_bootstrap=True,
    )
    torch.manual_seed(seed)
    all_records = _records(caches, cfg.get("graph", {}))
    task_indices = sorted({record.task_index for record in all_records})
    split = max(1, int(round(float(stage.get("train_fraction", 0.8)) * len(task_indices))))
    train_tasks = set(task_indices[:split])
    validation_tasks = set(task_indices[split:]) or set(task_indices[-min(4, len(task_indices)):])
    train_records = [record for record in all_records if record.task_index in train_tasks]
    validation_records = [record for record in all_records if record.task_index in validation_tasks]
    anchor_cfg = FunctionalSemanticConfig(**stage.get("functional_anchor", {}))
    model_cfg = DenoisedSemanticMapConfig(
        feature_dim=anchor_cfg.feature_dim,
        probe_count=anchor_cfg.probe_count,
        **stage.get("model", {}),
    )
    anchor = FunctionalSemanticAnchor(anchor_cfg).to(device)
    model = DenoisedSemanticMap(model_cfg).to(device)
    out = Path(stage.get(
        "results_root", "results/graph_flow/mainline/endpoint_semantic_posterior",
    )) / str(stage.get("run_tag", cfg.get("run_tag", "semantic_map")))
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    if not train_records or not validation_records:
        result = {
            "status": "support_rejected",
            "reason": "insufficient_clean_endpoint_records",
            "task_count": len(task_indices),
            "train_endpoint_count": len(train_records),
            "validation_endpoint_count": len(validation_records),
        }
        (out / "summary.json").write_text(json.dumps(result, indent=2))
        return result
    anchor_diagnostics = _fit_anchor_center(anchor, train_records, caches, device)
    corpus = {
        "task_count": len(task_indices),
        "train_task_count": len(train_tasks),
        "validation_task_count": len(validation_tasks),
        "clean_endpoint_count": len(all_records),
        "train_endpoint_count": len(train_records),
        "validation_endpoint_count": len(validation_records),
        "semantic_anchor": anchor_diagnostics,
    }
    (diagnostics / "corpus.json").write_text(json.dumps(corpus, indent=2))
    if profile_only:
        return {"status": "profile_only", "out": str(out), **corpus}

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(stage.get("lr", 3.0e-4)),
        weight_decay=float(stage.get("weight_decay", 1.0e-4)),
    )
    epochs = int(stage.get("epochs", 4))
    alignment_epochs = min(int(stage.get("alignment_epochs", 0)), epochs)
    batch_size = int(stage.get("batch_size", 8))
    endpoint_epsilon = float(stage.get("endpoint_epsilon", 0.02))
    rng = random.Random(seed + 91)
    curve = []
    best = -float("inf")
    best_state = None
    started = time.perf_counter()
    for epoch in range(epochs):
        order = list(range(len(train_records)))
        rng.shuffle(order)
        losses = []
        model.train()
        for begin in range(0, len(order), batch_size):
            selected = [train_records[index] for index in order[begin:begin + batch_size]]
            # First identify the clean semantic chart. Only then ask the same
            # map to estimate its posterior under stronger Fisher corruption.
            # This changes the sampling curriculum, not the single MSE target.
            base = (
                torch.tensor([0.75, 0.85, 0.95, 1.0, 1.0])
                if epoch < alignment_epochs
                else torch.tensor([0.05, 0.25, 0.5, 0.75, 1.0])
            )
            times = base[torch.arange(len(selected)) % len(base)]
            jitter = 0.04 * (torch.rand(len(selected)) - 0.5)
            times = (times + jitter).clamp(0.02, 1.0)
            batch, sphere, context, target = _corrupted_batch(
                selected, caches, anchor, device,
                times=times, endpoint_epsilon=endpoint_epsilon,
                source_seed=seed + epoch * 1_000_003 + begin,
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch, sphere, context, times.to(device))
            loss = (prediction - target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage.get("grad_clip", 1.0)))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = evaluate_semantic_map(
            model, anchor, validation_records, caches, device,
            endpoint_epsilon=endpoint_epsilon, seed=seed + 10_000,
            batch_size=batch_size,
        )
        clean_cosine = float(validation["by_time"]["1.0"]["cosine_mean"])
        row = {
            "epoch": epoch + 1,
            "phase": "alignment" if epoch < alignment_epochs else "posterior",
            "train_loss": sum(losses) / max(len(losses), 1),
            "validation_clean_cosine": clean_cosine,
            "validation_mid_cosine": float(validation["by_time"]["0.5"]["cosine_mean"]),
            "validation_metric_correlation": float(validation["clean_metric_correlation"]),
            "validation_centered_explained_fraction": float(
                validation["clean_centered_explained_fraction"]
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
        curve.append(row)
        print(json.dumps(row), flush=True)
        (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
        payload = {
            "algorithm": "endpoint_anchored_semantic_posterior",
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "model_config": asdict(model_cfg),
            "anchor_config": asdict(anchor_cfg),
            "anchor": anchor.state_dict(),
            "graph": cfg.get("graph", {}),
            "gt_inference": False,
        }
        checkpoint_dir = out / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, checkpoint_dir / f"epoch_{epoch + 1:03d}.pt")
        torch.save(payload, checkpoint_dir / "latest.pt")
        selection = float(validation["clean_centered_explained_fraction"])
        if selection > best:
            best = selection
            best_state = copy.deepcopy(model.state_dict())
            torch.save(payload, checkpoint_dir / "best_clean_semantic.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    train_evaluation = evaluate_semantic_map(
        model, anchor, _one_per_task(train_records, max(len(validation_tasks), 4)),
        caches, device, endpoint_epsilon=endpoint_epsilon, seed=seed + 20_000,
        batch_size=batch_size,
    )
    validation = evaluate_semantic_map(
        model, anchor, validation_records, caches, device,
        endpoint_epsilon=endpoint_epsilon, seed=seed + 30_000,
        batch_size=batch_size,
    )
    geometry_records = _one_per_task(
        validation_records, int(stage.get("geometry_gate_records", 2)),
    )
    geometry = evaluate_semantic_geometry(
        model, anchor, geometry_records, caches, device,
        endpoint_epsilon=endpoint_epsilon, seed=seed + 40_000,
    )
    checkpoint = {
        "algorithm": "endpoint_anchored_semantic_posterior",
        "model": model.state_dict(),
        "model_config": asdict(model_cfg),
        "anchor_config": asdict(anchor_cfg),
        "anchor": anchor.state_dict(),
        "graph": cfg.get("graph", {}),
        "gt_inference": False,
    }
    gate_cfg = stage.get("gate", {})
    gate = {
        "clean_centered_explained_fraction": float(validation["clean_centered_explained_fraction"]),
        "clean_metric_correlation": float(validation["clean_metric_correlation"]),
        "clean_cosine": float(validation["by_time"]["1.0"]["cosine_mean"]),
        "mid_cosine": float(validation["by_time"]["0.5"]["cosine_mean"]),
        "equivalent_family_prediction_spread": float(validation["equivalent_family_prediction_spread"]),
        "lift_reachability": float(geometry.get("reachability", 0.0)),
        "lift_commutation_error": float(geometry.get("commutation_error", float("inf"))),
        "lift_condition_number": float(geometry.get("condition_number", float("inf"))),
    }
    gate["passed"] = bool(
        gate["clean_centered_explained_fraction"] >= float(gate_cfg.get("minimum_explained_fraction", 0.50))
        and gate["clean_metric_correlation"] >= float(gate_cfg.get("minimum_metric_correlation", 0.60))
        and gate["clean_cosine"] >= float(gate_cfg.get("minimum_clean_cosine", 0.70))
        and gate["mid_cosine"] >= float(gate_cfg.get("minimum_mid_cosine", 0.50))
        and gate["equivalent_family_prediction_spread"] <= float(gate_cfg.get("maximum_equivalent_spread", 0.20))
        and gate["lift_reachability"] >= float(gate_cfg.get("minimum_lift_reachability", 0.70))
        and gate["lift_commutation_error"] <= float(gate_cfg.get("maximum_commutation_error", 0.05))
        and gate["lift_condition_number"] <= float(gate_cfg.get("maximum_lift_condition", 500.0))
    )
    checkpoint["representation_gate"] = gate
    torch.save(checkpoint, out / "semantic_posterior.pt")
    summary = {
        "status": "complete",
        "algorithm": "endpoint_anchored_semantic_posterior",
        "corpus": corpus,
        "train": train_evaluation,
        "validation": validation,
        "geometry": geometry,
        "representation_gate": gate,
        "training_seconds": time.perf_counter() - started,
        "out": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_semantic_posterior(path: str | Path, device) -> tuple[DenoisedSemanticMap, FunctionalSemanticAnchor, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("algorithm") != "endpoint_anchored_semantic_posterior":
        raise ValueError("checkpoint is not an endpoint-anchored semantic posterior")
    model = DenoisedSemanticMap(DenoisedSemanticMapConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    anchor = FunctionalSemanticAnchor(FunctionalSemanticConfig(**payload["anchor_config"])).to(device)
    anchor.load_state_dict(payload["anchor"])
    model.eval(); anchor.eval()
    return model, anchor, payload


__all__ = [
    "CleanEndpointRecord",
    "evaluate_semantic_geometry",
    "evaluate_semantic_map",
    "load_semantic_posterior",
    "train_semantic_posterior",
]
