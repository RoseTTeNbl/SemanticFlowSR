#!/usr/bin/env python3
"""Train q -> E[f(C)] from coherent complete-DAG Monte Carlo teachers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, sample_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.geometry import probability_to_sphere, sphere_bridge
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.semantic_metric import (
    canonical_semantic_probe, sorted_observation_order,
)
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.mainline.simplex_semantic_encoder import (
    SimplexSemanticEncoder, SimplexSemanticEncoderConfig,
)
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, uniform_edge_prob


def _sample_choices(spec, probability, count, generator):
    choices = torch.empty(count, spec.num_rows, dtype=torch.long)
    value = probability.detach().cpu()
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            value[begin:end].expand(count, -1), 1, replacement=True,
            generator=generator,
        ).squeeze(1)
    return choices


def _canonical_context(spec, metric, probe_count, device):
    x = canonical_semantic_probe(
        spec.num_vars, int(metric.cfg.probe_count), low=-5.0, high=5.0,
        seed=int(metric.cfg.seed), device="cpu",
    )
    y = torch.zeros(len(x))
    return x, GraphTaskContext.from_tasks([x], [y], probe_count=probe_count).to(device)


def _task_context(cache, spec, metric, probe_count, device):
    order = sorted_observation_order(
        cache.x[:, :spec.num_vars],
        max_variables=int(getattr(metric.cfg, "max_variables", 9)),
        seed=int(metric.cfg.seed),
    )
    ordered_x = cache.x.index_select(0, order)
    ordered_y = cache.y.index_select(0, order)
    x = ordered_x[:, :spec.num_vars]
    return x, GraphTaskContext.from_tasks(
        [ordered_x], [ordered_y], probe_count=probe_count,
    ).to(device)


@torch.no_grad()
def _teacher(metric, spec, probability, semantic_x, count, generator, device):
    choices = _sample_choices(spec, probability, count, generator)
    curve = execute_hard_choice_batch(spec, choices.to(device), semantic_x.to(device))
    embedding = metric(
        semantic_x.to(device).unsqueeze(0).expand(count, -1, -1), curve,
    )
    return embedding.mean(dim=0), embedding


def _state(cache, spec, generator):
    source = sample_sources(spec, 1, generator)[0]
    family = list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        family.append(cache.bootstrap_candidate)
    family = [item for item in family if item.valid]
    if family and float(torch.rand((), generator=generator)) < 0.7:
        target = family[int(torch.randint(len(family), (), generator=generator))]
        endpoint, _ = endpoint_for_candidate(spec, source, target, epsilon=0.20)
        batch = pack_graphs([spec])
        sphere, _ = sphere_bridge(batch, source, endpoint, float(torch.rand((), generator=generator)))
        return sphere.square()
    return source


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, train_caches = load_task_caches(
        cfg, split="train", limit=max(args.train_tasks * 2, args.train_tasks + 32),
        allow_gt_bootstrap=True,
    )
    _, _, _, val_caches = load_task_caches(
        cfg, split="val", limit=max(args.validation_tasks * 2, args.validation_tasks + 16),
        allow_gt_bootstrap=True,
    )
    train_caches = train_caches[:args.train_tasks]
    val_caches = val_caches[:args.validation_tasks]
    metric, _ = load_semantic_metric(args.semantic_checkpoint, device)
    metric.eval().requires_grad_(False)
    model = SimplexSemanticEncoder(SimplexSemanticEncoderConfig(
        latent_dim=int(metric.cfg.embedding_dim), hidden=args.hidden,
        probe_count=args.probe_count, message_layers=args.message_layers,
        max_layers=8,
    )).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)
    generator = torch.Generator().manual_seed(seed + 88117)
    graph_cfg = cfg.get("graph", {})
    curve = []
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    baseline_cache = {}

    @torch.no_grad()
    def baseline(cache, spec, semantic_x):
        key = cache.task_id
        if key not in baseline_cache:
            baseline_generator = torch.Generator().manual_seed(
                seed + 610001 + sum(ord(ch) for ch in key),
            )
            value, _ = _teacher(
                metric, spec, uniform_edge_prob(spec), semantic_x,
                args.baseline_samples, baseline_generator, device,
            )
            baseline_cache[key] = value
        return baseline_cache[key]

    def sample(cache, local_generator, teacher_count):
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        probability = _state(cache, spec, local_generator)
        semantic_x, context = _task_context(cache, spec, metric, args.probe_count, device)
        target, population = _teacher(
            metric, spec, probability, semantic_x, teacher_count,
            local_generator, device,
        )
        base = baseline(cache, spec, semantic_x)
        target = target - base
        population = population - base.unsqueeze(0)
        batch = pack_graphs([spec], device=device)
        sphere = probability_to_sphere(batch, probability.to(device))
        return batch, sphere, context, target, population

    fixed = []
    for index, cache in enumerate(val_caches):
        fixed.append(sample(
            cache, torch.Generator().manual_seed(seed + 990001 + index),
            args.validation_samples,
        ))

    @torch.no_grad()
    def evaluate():
        errors, cosines, noise, per_task = [], [], [], []
        for task_index, (batch, sphere, context, target, population) in enumerate(fixed):
            prediction = model(batch, sphere, context, 0.5)[0]
            error = (prediction - target).square().sum() / target.square().sum().clamp_min(1e-8)
            cosine = torch.nn.functional.cosine_similarity(prediction, target, dim=0)
            half = len(population) // 2
            discrepancy = (
                (population[:half].mean(0) - population[half:].mean(0)).norm()
                / population.std(0).norm().clamp_min(1e-6)
            )
            errors.append(error); cosines.append(cosine); noise.append(discrepancy)
            per_task.append({
                "task_id": val_caches[task_index].task_id,
                "relative_error": float(error),
                "cosine": float(cosine),
                "teacher_half_discrepancy": float(discrepancy),
                "target_norm": float(target.norm()),
                "prediction_norm": float(prediction.norm()),
            })
        error_tensor = torch.stack(errors)
        cosine_tensor = torch.stack(cosines)
        return {
            "relative_error": float(error_tensor.mean()),
            "relative_error_median": float(error_tensor.median()),
            "cosine": float(cosine_tensor.mean()),
            "cosine_median": float(cosine_tensor.median()),
            "cosine_min": float(cosine_tensor.min()),
            "cosine_fraction_above_0_5": float((cosine_tensor > 0.5).float().mean()),
            "teacher_half_discrepancy": float(torch.stack(noise).mean()),
            "per_task": per_task,
        }

    initial = evaluate()
    for step in range(args.steps):
        cache = train_caches[int(torch.randint(len(train_caches), (), generator=generator))]
        batch, sphere, context, target, _ = sample(cache, generator, args.teacher_samples)
        prediction = model(batch, sphere, context, float(torch.rand((), generator=generator)))[0]
        loss = (prediction - target).square().sum() / target.square().sum().clamp_min(1e-8)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step == 0 or (step + 1) % args.log_every == 0:
            curve.append({"step": step + 1, "loss": float(loss.detach())})
        if (step + 1) % args.checkpoint_every == 0:
            torch.save({
                "algorithm": "simplex_semantic_encoder", "step": step + 1,
                "model": model.state_dict(), "config": model.cfg.__dict__,
            "semantic_checkpoint": args.semantic_checkpoint,
            "centered_chart": "uniform_graph_semantic_baseline", "curve": curve,
            }, output.parent / f"simplex_semantic_{step + 1:06d}.pt")
    final = evaluate()
    result = {"status": "complete", "initial": initial, "final": final, "curve": curve}
    result["gate_pass"] = final["relative_error"] < 0.5 and final["cosine"] > 0.5
    torch.save({
        "algorithm": "simplex_semantic_encoder", "model": model.state_dict(),
        "config": model.cfg.__dict__, "semantic_checkpoint": args.semantic_checkpoint,
        "centered_chart": "uniform_graph_semantic_baseline",
        "summary": result,
    }, output.with_suffix(".pt"))
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--semantic-checkpoint", required=True)
    p.add_argument("--output", required=True); p.add_argument("--device", default="cuda")
    p.add_argument("--train-tasks", type=int, default=32); p.add_argument("--validation-tasks", type=int, default=8)
    p.add_argument("--steps", type=int, default=300); p.add_argument("--teacher-samples", type=int, default=32)
    p.add_argument("--validation-samples", type=int, default=128); p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--probe-count", type=int, default=8); p.add_argument("--message-layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--checkpoint-every", type=int, default=250)
    p.add_argument("--baseline-samples", type=int, default=128)
    args = p.parse_args(); run(args)


if __name__ == "__main__":
    main()
