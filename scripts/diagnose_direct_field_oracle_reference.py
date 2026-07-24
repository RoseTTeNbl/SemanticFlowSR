#!/usr/bin/env python3
"""Controlled sufficient-condition gate for the direct semantic field.

This diagnostic deliberately places states in a train-only high-quality route
neighborhood.  It answers one narrow question: if the reference already puts
substantial mass near coherent good routes, can one shared direct simplex field
learn the requested semantic flow on unseen tasks and independent sources?
It is not a zero-shot SR evaluation and must never be reported as one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, sample_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.geometry import sphere_bridge
from semflow_sr.graph_flow.mainline.data_loading import load_training_caches
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.mainline.semantic_field import (
    DirectSemanticFieldConfig,
    DirectSemanticSimplexField,
    direct_semantic_field_loss,
)
from semflow_sr.graph_flow.mainline.semantic_field_training import (
    _candidate_pool,
    _spec,
    _stratified_bank,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
    trust_region_velocity,
)
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import pack_graphs


def _sample(cache, graph_cfg, metric, *, seed, bank_size, device, probe_count):
    generator = torch.Generator().manual_seed(int(seed))
    spec = _spec(cache, graph_cfg)
    pool = _candidate_pool(cache, spec)
    if len(pool) < 2:
        raise ValueError(f"task {cache.task_id} has no multi-expression bank")
    bank = _stratified_bank(pool, min(int(bank_size), len(pool)))
    anchor = max(bank, key=lambda item: float(item.fitted_r2))
    choices = torch.tensor([item.choices for item in bank], dtype=torch.long)
    active = torch.zeros(len(bank), spec.num_rows, dtype=torch.bool)
    for index, item in enumerate(bank):
        active[index, list(item.active_rows)] = True
    curves = execute_hard_choice_batch(
        spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
    )
    repeated_x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(
        len(bank), -1, -1,
    )
    with torch.no_grad():
        embedding = metric(repeated_x, curves)
    support = FiniteSemanticSupport(
        choices=choices.to(device), active_rows=active.to(device),
        embeddings=embedding, length_normalize=False,
    )
    source = sample_sources(spec, 1, generator)[0]
    endpoint, _ = endpoint_for_candidate(spec, source, anchor, epsilon=0.20)
    state_time = 0.15 + 0.35 * float(torch.rand((), generator=generator))
    batch = pack_graphs([spec], device=device)
    sphere, _ = sphere_bridge(
        batch, source.to(device), endpoint.to(device), state_time,
    )
    _state, route_weight = finite_support_semantic_state(
        spec, sphere.square(), support,
    )
    reward = torch.tensor(
        [item.fitted_r2 for item in bank], dtype=embedding.dtype, device=device,
    ).clamp(-1.0, 1.0)
    beta = 4.0 * float(torch.rand((), generator=generator))
    flow = semantic_reward_endpoint_flow(
        embedding, route_weight, reward, beta=beta, beta_rate=8.0,
    )
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=int(probe_count),
    ).to(device)
    return batch, sphere, context, flow.velocity.unsqueeze(0), support, {
        "task_id": cache.task_id,
        "anchor_r2": float(anchor.fitted_r2),
        "state_time": state_time,
        "semantic_speed": float(flow.velocity.norm()),
    }


@torch.no_grad()
def _evaluate(field, samples, *, step_size, trust_radius):
    rows = []
    for batch, sphere, context, target, support, metadata in samples:
        raw = field.forward_sphere(batch, sphere, context, target, metadata["state_time"])
        velocity, scale = trust_region_velocity(
            batch, sphere, raw, radius=float(trust_radius) / float(step_size),
        )
        result = direct_semantic_field_loss(
            batch, sphere, velocity, target, (support,),
            step_size=step_size, kinetic_weight=0.0, inactive_weight=0.0,
        )
        rows.append({
            **metadata,
            "relative_error": float(result.semantic_error.mean()),
            "cosine": float(torch.nn.functional.cosine_similarity(
                result.induced_velocity, result.target_velocity, dim=1,
            ).mean()),
            "induced_speed": float(result.induced_velocity.norm()),
            "trust_scale": float(scale.mean()),
        })
    error = torch.tensor([row["relative_error"] for row in rows])
    cosine = torch.tensor([row["cosine"] for row in rows])
    return {
        "mean_relative_error": float(error.mean()),
        "median_relative_error": float(error.median()),
        "mean_cosine": float(cosine.mean()),
        "median_cosine": float(cosine.median()),
        "fraction_error_below_0_5": float((error < 0.5).float().mean()),
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--semantic-checkpoint", required=True)
    parser.add_argument("--reference-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-tasks", type=int, default=16)
    parser.add_argument("--validation-tasks", type=int, default=4)
    parser.add_argument("--validation-sources", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    cfg.setdefault("data", {})["train_limit"] = int(args.train_tasks + args.validation_tasks)
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    train = caches[: args.train_tasks]
    validation = caches[args.train_tasks: args.train_tasks + args.validation_tasks]
    metric, _ = load_semantic_metric(args.semantic_checkpoint, device)
    metric.requires_grad_(False).eval()
    reference = load_reference_checkpoint(args.reference_checkpoint, device).freeze()
    stage = cfg["semantic_field_stage"]
    model_cfg = dict(stage["model"])
    model_cfg.setdefault("latent_dim", int(metric.cfg.embedding_dim))
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(**model_cfg)).to(device)
    field.backbone.load_state_dict(reference.reference.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(field.parameters(), lr=2.0e-4, weight_decay=1.0e-4)
    graph_cfg = cfg.get("graph", {})
    validation_samples = [
        _sample(
            cache, graph_cfg, metric,
            seed=seed + 100003 * task + source,
            bank_size=8, device=device, probe_count=field.cfg.probe_count,
        )
        for task, cache in enumerate(validation)
        for source in range(int(args.validation_sources))
    ]
    before = _evaluate(field, validation_samples, step_size=0.05, trust_radius=0.05)
    generator = torch.Generator().manual_seed(seed + 991)
    curve = []
    for step in range(int(args.steps)):
        task_index = int(torch.randint(len(train), (), generator=generator))
        sample = _sample(
            train[task_index], graph_cfg, metric,
            seed=seed + 1009 * step, bank_size=8, device=device,
            probe_count=field.cfg.probe_count,
        )
        batch, sphere, context, target, support, metadata = sample
        raw = field.forward_sphere(batch, sphere, context, target, metadata["state_time"])
        velocity, _ = trust_region_velocity(batch, sphere, raw, radius=1.0)
        result = direct_semantic_field_loss(
            batch, sphere, velocity, target, (support,), step_size=0.05,
            semantic_speed_floor=0.01, kinetic_weight=1.0e-3,
            inactive_weight=0.05,
        )
        optimizer.zero_grad(set_to_none=True)
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0:
            snapshot = _evaluate(
                field, validation_samples, step_size=0.05, trust_radius=0.05,
            )
            curve.append({"step": step + 1, **{
                key: value for key, value in snapshot.items() if key != "samples"
            }})
            print(json.dumps(curve[-1]), flush=True)
    after = _evaluate(field, validation_samples, step_size=0.05, trust_radius=0.05)
    result = {
        "status": "complete",
        "diagnostic": "oracle_reference_sufficient_condition",
        "train_tasks": len(train),
        "validation_tasks": len(validation),
        "validation_sources": int(args.validation_sources),
        "before": before,
        "after": after,
        "curve": curve,
        "gate_pass": (
            after["median_relative_error"] < 0.5
            and after["median_cosine"] > 0.7
            and after["mean_relative_error"] < before["mean_relative_error"]
        ),
        "interpretation": (
            "A pass establishes learnability only inside coherent high-quality "
            "reference neighborhoods; it does not establish support discovery."
        ),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in {"before", "after"}}, indent=2))


if __name__ == "__main__":
    main()
