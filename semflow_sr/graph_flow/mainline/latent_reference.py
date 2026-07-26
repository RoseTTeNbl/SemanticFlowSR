"""On-policy semantic mirror reference with one simplex velocity field."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ..data import endpoint_for_candidate, evaluate_candidate, sample_sources
from ..executor import decode_choices
from ..geometry import probability_to_sphere, replicator_step
from ..model import GraphTaskContext
from ..spec import build_graph_spec, pack_graphs, segment_sum, uniform_edge_prob
from .data_loading import load_training_caches
from .importance_semantic_support import (
    build_importance_semantic_support,
    importance_support_state,
)
from .endpoint_population import ess_controlled_gibbs_law
from .latent_task_adaptation import EmpiricalLatentConditionalFlow
from .semantic_coordinate import task_semantic_coordinate
from .reference import load_reference_checkpoint, sha256_file
from .semantic_field import (
    DirectSemanticFieldConfig,
    DirectSemanticSimplexField,
    hierarchical_mirror_score,
)
from .semantic_metric_training import load_semantic_metric
from .semantic_refinement import (
    analytic_semantic_mirror_score,
    coherent_semantic_departure_score,
    support_edge_consequence_features,
    support_pushforward_velocity,
)


def analytic_latent_velocity(current, target, t, *, epsilon=0.05):
    """Straight latent interpolation, with a finite terminal denominator."""
    time = torch.as_tensor(t, dtype=current.dtype, device=current.device).flatten()
    if time.numel() == 1:
        time = time.expand(len(current))
    return (target - current) / (1.0 - time[:, None]).clamp_min(float(epsilon))


def _task_views(cache, spec, metric, field_probe_count, device):
    coordinate = task_semantic_coordinate(cache, spec, metric, device=device)
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=int(field_probe_count),
    ).to(device)
    return coordinate, context


@torch.no_grad()
def _task_support(cache, spec, metric, stage, generator, device):
    coordinate, context = _task_views(
        cache, spec, metric,
        int(stage.get("model", {}).get("probe_count", 8)), device,
    )
    base = uniform_edge_prob(spec)
    family = list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        family.append(cache.bootstrap_candidate)
    family = [item for item in family if item.valid]
    if not family:
        raise ValueError(f"task {cache.task_id} has no GT reference family")
    proposals = [base]
    for candidate in family:
        endpoint, _ = endpoint_for_candidate(
            spec, base, candidate,
            epsilon=float(stage.get("support_endpoint_epsilon", 0.05)),
        )
        proposals.append(endpoint)
    support = build_importance_semantic_support(
        spec, torch.stack(proposals), coordinate,
        samples_per_proposal=int(stage.get("support_samples_per_proposal", 16)),
        generator=generator, device=device,
        required_choices=torch.tensor(
            [item.choices for item in family], dtype=torch.long,
        ),
    )
    base_state, base_probability, _ess = importance_support_state(
        spec, base.to(device), support,
    )
    distance2 = (
        support.embeddings - coordinate.target.to(support.embeddings).unsqueeze(0)
    ).square().sum(dim=1)
    scale = distance2.median().clamp_min(1.0e-4)
    semantic_reward = -(distance2 / scale).clamp_max(20.0)
    law = ess_controlled_gibbs_law(
        semantic_reward,
        base_probability=base_probability,
        target_ess_ratio=float(stage.get("target_ess_ratio", 0.50)),
        minimum_base_ess_ratio=max(
            float(stage.get("target_ess_ratio", 0.50)), 0.50,
        ),
        beta_max=float(stage.get("beta_max", 16.0)),
    )
    target_probability = law.probability.to(support.embeddings)
    target_mean = (
        target_probability[:, None] * support.embeddings
    ).sum(dim=0, keepdim=True)
    return support, {
        "target": target_mean,
        "endpoint_probability": target_probability,
        "endpoint_embeddings": support.embeddings,
        "beta": float(law.beta),
        "ess_ratio": float(law.ess_ratio),
        "base_state": base_state,
    }, context


def _bounded_replicator_score(batch, probability, score, *, dt, max_logit_step):
    """Center a score and cap its per-row frozen-step log-odds change."""
    value = torch.as_tensor(probability)
    raw = torch.as_tensor(score, dtype=value.dtype, device=value.device)
    row_mean = segment_sum(value * raw, batch.edge_row, batch.num_rows)
    centered = raw - row_mean[batch.edge_row]
    row_max = torch.zeros(batch.num_rows, dtype=value.dtype, device=value.device)
    row_max.scatter_reduce_(
        0, batch.edge_row, centered.abs(), reduce="amax", include_self=True,
    )
    scale = (
        float(max_logit_step)
        / (float(dt) * row_max).clamp_min(1.0e-12)
    ).clamp_max(1.0)
    return centered * scale[batch.edge_row], scale


def _mirror_temperature(stage, t, semantic_cosine, ess_ratio):
    start = float(stage.get("mirror_kappa_start", 1.10))
    end = float(stage.get("mirror_kappa_end", 1.00))
    ess_floor = float(stage.get("mirror_ess_floor", 0.02))
    ess_gate = (torch.as_tensor(ess_ratio) / max(ess_floor, 1.0e-8)).clamp(0.0, 1.0)
    base = end + (start - end) * (1.0 - float(t))
    return base * (0.25 + 0.75 * ess_gate)


def _field_step_objects(
    field, batch, sphere, context, support, target, t, stage,
    *, latent_flow=None,
):
    spec = batch.specs[0]
    probability = sphere.square()
    current, _weights, ess = importance_support_state(spec, probability, support)
    target_velocity = (
        latent_flow.velocity(current.unsqueeze(0), t)
        if latent_flow is not None else
        analytic_latent_velocity(
            current.unsqueeze(0), target, t,
            epsilon=float(stage.get("terminal_epsilon", 0.05)),
        )
    )
    with torch.no_grad():
        mirror = analytic_semantic_mirror_score(
            spec, probability, support, target_velocity[0],
            minimum_probability=float(stage.get("minimum_probability", 1.0e-8)),
        )
        consequence = support_edge_consequence_features(
            spec, probability, support, target_velocity[0],
        )
        analytic_cosine = torch.nn.functional.cosine_similarity(
            mirror.induced_velocity, target_velocity[0], dim=0,
        )
        kappa = _mirror_temperature(stage, t, analytic_cosine, ess)
    score = field.forward_scores(
        batch, sphere, context, target_velocity, t,
        current_semantic=current.unsqueeze(0),
        edge_consequence=consequence,
        analytic_score=mirror.score,
    )
    analytic_score_rms = (probability * mirror.score.square()).sum().sqrt()
    residual_score_rms = (
        probability * (score - mirror.score).square()
    ).sum().sqrt()
    shaped_score, layer_gain = hierarchical_mirror_score(
        batch, probability, score, t,
        early_gain=float(stage.get("early_score_gain", 1.0)),
        lower_layer_gain=float(stage.get("lower_layer_gain", 1.0)),
    )
    row_width = (batch.row_ptr[1:] - batch.row_ptr[:-1]).to(probability.dtype)
    row_entropy = -segment_sum(
        probability * probability.clamp_min(1.0e-12).log(),
        batch.edge_row, batch.num_rows,
    )
    normalized_entropy = (
        row_entropy / row_width.clamp_min(2.0).log()
    ).mean()
    departure_end = float(stage.get("departure_end_time", 0.25))
    entropy_threshold = float(stage.get("departure_entropy_threshold", 0.80))
    minimum_route_weight = float(stage.get("departure_minimum_route_weight", 0.01))
    departure = coherent_semantic_departure_score(
        spec, probability, support, target_velocity[0],
        minimum_route_weight=minimum_route_weight,
    )
    departure_strength = torch.zeros((), dtype=sphere.dtype, device=sphere.device)
    if (
        departure_end > 0.0
        and float(t) < departure_end
        and departure.available
    ):
        time_gate = max(0.0, 1.0 - float(t) / departure_end)
        entropy_gate = (
            (normalized_entropy - entropy_threshold)
            / max(1.0 - entropy_threshold, 1.0e-6)
        ).clamp(0.0, 1.0)
        alignment_gate = departure.alignment.clamp(0.0, 1.0)
        departure_strength = (
            float(stage.get("departure_strength", 0.25))
            * time_gate * entropy_gate * alignment_gate
        )
    departure_centered = departure.score - segment_sum(
        probability * departure.score, batch.edge_row, batch.num_rows,
    )[batch.edge_row]
    shaped_score = shaped_score + departure_strength * departure_centered
    dt = 1.0 / max(int(stage.get("rollout_steps", 8)), 1)
    bounded_score, trust_scale = _bounded_replicator_score(
        batch, probability, float(stage.get("mirror_gamma", 1.0)) * kappa * shaped_score,
        dt=dt,
        max_logit_step=float(stage.get("maximum_logit_step", 0.75)),
    )
    probability_velocity = probability * bounded_score
    induced_velocity = support_pushforward_velocity(
        spec, probability, probability_velocity, support,
        minimum=float(stage.get("minimum_probability", 1.0e-8)),
    )
    return {
        "current": current,
        "target_velocity": target_velocity[0],
        "mirror": mirror,
        "consequence": consequence,
        "score": score,
        "bounded_score": bounded_score,
        "probability_velocity": probability_velocity,
        "induced_velocity": induced_velocity,
        "ess": ess,
        "analytic_cosine": analytic_cosine,
        "kappa": torch.as_tensor(kappa, device=sphere.device, dtype=sphere.dtype),
        "trust_scale": trust_scale,
        "layer_gain": layer_gain,
        "normalized_entropy": normalized_entropy,
        "departure_route_index": departure.route_index,
        "departure_available": departure.available,
        "departure_alignment": departure.alignment,
        "departure_route_weight": departure.route_weight,
        "departure_strength": departure_strength,
        "analytic_score_rms": analytic_score_rms,
        "residual_score_rms": residual_score_rms,
    }


@torch.no_grad()
def _rollout_to_step(
    field, batch, source, context, support, target, step, total_steps, stage,
    *, latent_flow=None,
):
    sphere = probability_to_sphere(batch, source.to(batch.edge_src.device))
    dt = 1.0 / max(int(total_steps), 1)
    for index in range(int(step)):
        t = float(index) * dt
        objects = _field_step_objects(
            field, batch, sphere, context, support, target, t, stage,
            latent_flow=latent_flow,
        )
        sphere = replicator_step(
            batch, sphere, objects["bounded_score"], dt,
        )
    return sphere


def _training_objective(batch, sphere, objects, support, stage):
    target = objects["target_velocity"]
    induced = objects["induced_velocity"]
    target_energy = target.square().sum().clamp_min(
        float(stage.get("minimum_semantic_speed", 0.01)) ** 2,
    )
    semantic_error = (induced - target).square().sum() / target_energy
    probability_velocity = objects["probability_velocity"]
    spec = batch.specs[0]
    active_any = support.active_rows.to(probability_velocity.device).any(dim=0)
    row_energy = segment_sum(
        probability_velocity.square(), batch.edge_row, batch.num_rows,
    )
    inactive = row_energy[~active_any].sum() / row_energy.sum().clamp_min(1.0e-8)
    kinetic = probability_velocity.square().sum()
    loss = (
        semantic_error
        + float(stage.get("inactive_weight", 0.05)) * inactive
        + float(stage.get("kinetic_weight", 1.0e-4)) * kinetic
    )
    cosine = torch.nn.functional.cosine_similarity(induced, target, dim=0)
    return loss, semantic_error, cosine, inactive, kinetic


def _row_diagnostics(batch, probability):
    entropy = -segment_sum(
        probability * probability.clamp_min(1.0e-12).log(),
        batch.edge_row, batch.num_rows,
    )
    maxima = torch.zeros(batch.num_rows, dtype=probability.dtype, device=probability.device)
    maxima.scatter_reduce_(
        0, batch.edge_row, probability, reduce="amax", include_self=True,
    )
    margins = []
    for row in range(batch.num_rows):
        begin, end = int(batch.row_ptr[row]), int(batch.row_ptr[row + 1])
        top = probability[begin:end].topk(min(2, end - begin)).values
        margins.append(top[0] - (top[1] if len(top) > 1 else 0.0))
    return float(entropy.mean()), float(maxima.mean()), float(torch.stack(margins).min())


def _family_route_diagnostics(spec, probability, cache):
    family = list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        family.append(cache.bootstrap_candidate)
    rows = []
    for candidate in family:
        if not candidate.valid:
            continue
        log_mass = torch.zeros((), dtype=probability.dtype, device=probability.device)
        margins = []
        for row in candidate.active_rows:
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            selected = begin + int(candidate.choices[row])
            log_mass = log_mass + probability[selected].clamp_min(1.0e-30).log()
            competitors = probability[begin:end].clone()
            competitors[int(candidate.choices[row])] = -1.0
            margins.append(probability[selected] - competitors.max())
        rows.append((log_mass, min(margins) if margins else torch.zeros_like(log_mass)))
    if not rows:
        return 0.0, -1.0e9
    log_values = torch.stack([row[0] for row in rows])
    best = int(log_values.argmax())
    return float(torch.logsumexp(log_values, dim=0).exp()), float(rows[best][1])


def _argmax_candidate(spec, probability, cache):
    choices = []
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices.append(int(probability[begin:end].argmax()))
    return evaluate_candidate(
        decode_choices(spec, choices), spec, cache.x, cache.y,
        coefficient_steps=12,
    )


def train_latent_pushforward_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    stage = cfg.get("latent_reference_stage", {})
    metric, _metric_payload = load_semantic_metric(stage["semantic_checkpoint"], device)
    metric.requires_grad_(False).eval()
    anchor_path = Path(stage["task_encoder_checkpoint"])
    anchor = load_reference_checkpoint(anchor_path, device).freeze()
    field_cfg = dict(stage.get("model", {}))
    field_cfg["latent_dim"] = int(metric.cfg.embedding_dim)
    field_cfg.setdefault("dynamics", "replicator")
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(**field_cfg)).to(device)
    field.backbone.load_state_dict(anchor.reference.state_dict(), strict=True)
    if bool(stage.get("freeze_reference_trunk", True)):
        field.backbone.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        field.parameters(),
        lr=float(stage.get("simplex_lr", 2e-4)),
        weight_decay=float(stage.get("weight_decay", 1e-4)),
    )
    steps = 2 if profile_only else int(stage.get("simplex_steps", 4000))
    generator = torch.Generator().manual_seed(seed + 31013)
    graph_cfg = cfg.get("graph", {})
    usable = [c for c in caches if c.bootstrap_family or c.bootstrap_candidate]
    validation_count = min(int(stage.get("validation_tasks", 8)), max(len(usable)-1, 0))
    validation_caches, train_caches = usable[-validation_count:], usable[:-validation_count]
    out = Path(stage.get("results_root", "results/graph_flow/reference")) / stage.get(
        "run_tag", "latent_pushforward",
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    support_cache = {}

    def task_objects(cache):
        if cache.task_id not in support_cache:
            spec = build_graph_spec(cache.num_vars, **graph_cfg)
            support_cache[cache.task_id] = (
                spec,
                *_task_support(
                    cache, spec, metric, stage,
                    torch.Generator().manual_seed(
                        seed + 610001 + sum(ord(ch) for ch in cache.task_id),
                    ), device,
                ),
            )
        return support_cache[cache.task_id]

    def sample(cache, local_generator, *, selected_step=None):
        spec, support, metadata, context = task_objects(cache)
        target = metadata["target"]
        batch = pack_graphs([spec], device=device)
        source = sample_sources(spec, 1, local_generator)[0]
        source_state = importance_support_state(
            spec, source.to(device), support,
        )[0]
        latent_flow = EmpiricalLatentConditionalFlow(
            source=source_state.unsqueeze(0),
            endpoint=metadata["endpoint_embeddings"],
            endpoint_probability=metadata["endpoint_probability"],
            start_time=0.0,
            neighbors=int(stage.get("latent_kernel_neighbors", 16)),
            bandwidth_floor=float(stage.get("latent_kernel_floor", 0.05)),
        )
        rollout_steps = max(int(stage.get("rollout_steps", 8)), 1)
        step = (
            int(torch.randint(rollout_steps, (), generator=local_generator))
            if selected_step is None else int(selected_step)
        )
        sphere = _rollout_to_step(
            field, batch, source, context, support, target,
            step, rollout_steps, stage, latent_flow=latent_flow,
        )
        t = float(step) / rollout_steps
        return batch, sphere, context, support, target, t, source, latent_flow

    fixed = [
        (cache, *sample(
            cache,
            torch.Generator().manual_seed(seed + 900001 + index),
            selected_step=max(1, int(stage.get("rollout_steps", 8)) // 2),
        ))
        for index, cache in enumerate(validation_caches)
    ]

    @torch.no_grad()
    def evaluate():
        errors, cosines, ess_rows, records = [], [], [], []
        rollout_steps = max(int(stage.get("rollout_steps", 8)), 1)
        dt = 1.0 / rollout_steps
        for cache, batch, _fixed_sphere, context, support, target, t, source, latent_flow in fixed:
            step = int(round(float(t) * rollout_steps))
            sphere = _rollout_to_step(
                field, batch, source, context, support, target,
                step, rollout_steps, stage, latent_flow=latent_flow,
            )
            objects = _field_step_objects(
                field, batch, sphere, context, support, target, t, stage,
                latent_flow=latent_flow,
            )
            _loss, error, cosine, inactive, kinetic = _training_objective(
                batch, sphere, objects, support, stage,
            )
            next_sphere = replicator_step(
                batch, sphere, objects["bounded_score"], dt,
            )
            next_state, _weight, _ess = importance_support_state(
                batch.specs[0], next_sphere.square(), support,
            )
            before_distance = (target[0] - objects["current"]).norm()
            after_distance = (target[0] - next_state).norm()
            errors.append(error)
            cosines.append(cosine)
            ess_rows.append(objects["ess"])
            entropy, maximum, minimum_margin = _row_diagnostics(batch, sphere.square())
            route_mass, route_margin = _family_route_diagnostics(
                batch.specs[0], sphere.square(), cache,
            )
            records.append({
                "task_id": cache.task_id,
                "t": float(t),
                "relative_error": float(error),
                "cosine": float(cosine),
                "analytic_cosine": float(objects["analytic_cosine"]),
                "induced_norm": float(objects["induced_velocity"].norm()),
                "target_norm": float(objects["target_velocity"].norm()),
                "norm_ratio": float(
                    objects["induced_velocity"].norm()
                    / objects["target_velocity"].norm().clamp_min(1.0e-8)
                ),
                "ess_ratio": float(objects["ess"]),
                "latent_distance_before": float(before_distance),
                "latent_distance_after": float(after_distance),
                "latent_progress": float(before_distance - after_distance),
                "kappa": float(objects["kappa"]),
                "trust_scale_min": float(objects["trust_scale"].min().detach()),
                "residual_to_analytic_rms": float(
                    (objects["residual_score_rms"] / objects["analytic_score_rms"].clamp_min(1.0e-8)).detach()
                ),
                "normalized_entropy": float(objects["normalized_entropy"]),
                "departure_alignment": float(objects["departure_alignment"]),
                "departure_available": bool(objects["departure_available"]),
                "departure_route_weight": float(objects["departure_route_weight"]),
                "departure_strength": float(objects["departure_strength"]),
                "layer_gain_mean": float(objects["layer_gain"].mean()),
                "inactive_ratio": float(inactive),
                "kinetic": float(kinetic),
                "row_entropy_mean": entropy,
                "row_max_probability_mean": maximum,
                "minimum_row_margin": minimum_margin,
                "gt_family_mass": route_mass,
                "gt_family_minimum_margin": route_margin,
            })
        final_records = []
        for cache, batch, _sphere, context, support, target, _t, source, latent_flow in fixed:
            endpoint = _rollout_to_step(
                field, batch, source, context, support, target,
                rollout_steps, rollout_steps, stage, latent_flow=latent_flow,
            )
            probability = endpoint.square()
            state, _weight, ess = importance_support_state(
                batch.specs[0], probability, support,
            )
            candidate = _argmax_candidate(batch.specs[0], probability.cpu(), cache)
            entropy, maximum, minimum_margin = _row_diagnostics(batch, probability)
            route_mass, route_margin = _family_route_diagnostics(
                batch.specs[0], probability, cache,
            )
            final_records.append({
                "task_id": cache.task_id,
                "fitted_r2": float(candidate.fitted_r2),
                "valid": bool(candidate.valid),
                "expression": candidate.expression,
                "active_rows": len(candidate.active_rows),
                "latent_target_cosine": float(torch.nn.functional.cosine_similarity(
                    state, target[0], dim=0,
                )),
                "latent_target_distance": float((state - target[0]).norm()),
                "ess_ratio": float(ess),
                "row_entropy_mean": entropy,
                "row_max_probability_mean": maximum,
                "minimum_row_margin": minimum_margin,
                "gt_family_mass": route_mass,
                "gt_family_minimum_margin": route_margin,
            })
        return {
            "relative_error": float(torch.stack(errors).mean()),
            "cosine": float(torch.stack(cosines).mean()),
            "minimum_ess_ratio": float(torch.stack(ess_rows).min()),
            "median_norm_ratio": float(torch.tensor([
                row["norm_ratio"] for row in records
            ]).median()),
            "records": records,
            "final_records": final_records,
            "latent_progress_fraction": float(torch.tensor([
                row["latent_progress"] > 0.0 for row in records
            ], dtype=torch.float32).mean()),
            "population_success": float(torch.tensor([
                row["fitted_r2"] > 0.95 for row in final_records
            ], dtype=torch.float32).mean()),
            "valid_rate": float(torch.tensor([
                row["valid"] for row in final_records
            ], dtype=torch.float32).mean()),
        }

    started = time.perf_counter(); curve = []; initial = evaluate()
    for step in range(steps):
        cache = train_caches[int(torch.randint(len(train_caches), (), generator=generator))]
        batch, sphere, context, support, target, t, _source, latent_flow = sample(
            cache, generator,
        )
        objects = _field_step_objects(
            field, batch, sphere, context, support, target, t, stage,
            latent_flow=latent_flow,
        )
        loss, semantic_error, semantic_cosine, inactive, kinetic = _training_objective(
            batch, sphere, objects, support, stage,
        )
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite on-policy semantic field loss")
        loss.backward()
        bad_gradient = any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in field.parameters()
        )
        if bad_gradient:
            raise RuntimeError("non-finite on-policy semantic field gradient")
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in field.parameters()):
            raise RuntimeError("non-finite on-policy semantic field parameter")
        if step == 0 or (step + 1) % int(stage.get("log_every", 50)) == 0:
            row = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "semantic_error": float(semantic_error.detach()),
                "semantic_cosine": float(semantic_cosine.detach()),
                "analytic_cosine": float(objects["analytic_cosine"]),
                "ess_ratio": float(objects["ess"]),
                "kappa": float(objects["kappa"]),
                "trust_scale_min": float(objects["trust_scale"].min().detach()),
                "residual_to_analytic_rms": float(
                    (objects["residual_score_rms"] / objects["analytic_score_rms"].clamp_min(1.0e-8)).detach()
                ),
                "normalized_entropy": float(objects["normalized_entropy"]),
                "departure_alignment": float(objects["departure_alignment"]),
                "departure_available": bool(objects["departure_available"]),
                "departure_route_weight": float(objects["departure_route_weight"]),
                "departure_strength": float(objects["departure_strength"]),
                "layer_gain_mean": float(objects["layer_gain"].mean()),
                "inactive_ratio": float(inactive.detach()),
            }
            curve.append(row); print(json.dumps(row), flush=True)
        if not profile_only and (step + 1) % int(stage.get("checkpoint_every", 250)) == 0:
            torch.save({
                "algorithm": "on_policy_semantic_mirror_reference",
                "semantic_chart": "importance_support_distributional_latent_cfm",
                "latent_target_law": "kernel_conditional_stochastic_interpolant",
                "step": step + 1,
                "field": field.state_dict(),
                "field_config": asdict(field.cfg),
                "semantic_checkpoint": stage["semantic_checkpoint"],
                "anchor_reference_sha256": sha256_file(anchor_path),
                "curve": curve,
            }, out / f"checkpoint_{step + 1:06d}.pt")
    final = evaluate()
    summary = {
        "status": "profiled" if profile_only else "complete",
        "algorithm": "on_policy_semantic_mirror_reference",
        "semantic_chart": "importance_support_distributional_latent_cfm",
        "latent_target_law": "kernel_conditional_stochastic_interpolant",
        "initial": initial,
        "final": final,
        "curve": curve,
        "seconds": time.perf_counter() - started,
    }
    summary["gate_pass"] = (
        final["relative_error"] < 0.5
        and final["cosine"] > 0.5
        and final["minimum_ess_ratio"] > 0.02
        and final["latent_progress_fraction"] >= 0.75
    )
    if not profile_only:
        torch.save({
            "algorithm": "on_policy_semantic_mirror_reference",
            "semantic_chart": "importance_support_distributional_latent_cfm",
            "latent_target_law": "kernel_conditional_stochastic_interpolant",
            "field": field.state_dict(),
            "field_config": asdict(field.cfg),
            "semantic_checkpoint": stage["semantic_checkpoint"],
            "anchor_reference_sha256": sha256_file(anchor_path),
            "summary": summary,
        }, out / "reference_flow.pt")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


__all__ = ["analytic_latent_velocity", "train_latent_pushforward_reference"]
