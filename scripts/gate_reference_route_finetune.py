#!/usr/bin/env python3
"""Single-task gate for reference joint-route learnability.

This diagnostic uses a GT-free CEM route discovered from the frozen reference
population, then fine-tunes the existing conditional reference on that one
source-preserving causal bridge.  It answers only whether the current model and
bridge can increase the complete-route likelihood; it is not an evaluation
result and the fine-tuned checkpoint must not be used as a benchmark model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import endpoint_for_candidate, evaluate_candidate, sample_sources
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.geometry import causal_sphere_bridge
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.losses import complete_bridge_residual_loss
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_population,
)
from semflow_sr.graph_flow.mainline.support_search import search_reference_support
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs


def _route_log_likelihood(spec, probabilities, candidate):
    rows = []
    for probability in probabilities:
        values = []
        for row in candidate.active_rows:
            begin = int(spec.row_ptr[row])
            values.append(
                probability[begin + int(candidate.choices[row])].clamp_min(1.0e-30).log()
            )
        rows.append(torch.stack(values).sum())
    return torch.stack(rows)


def _records(candidates):
    return [
        {
            "particle": index,
            "expression": item.expression,
            "fitted_expression": item.fitted_expression,
            "fitted_r2": float(item.fitted_r2),
            "valid": bool(item.valid),
            "active_rows": len(item.active_rows),
        }
        for index, item in enumerate(candidates)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task-offset", type=int, default=3)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--support-rounds", type=int, default=2)
    parser.add_argument("--support-samples", type=int, default=64)
    parser.add_argument("--support-elites", type=int, default=8)
    parser.add_argument("--support-size", type=int, default=24)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.task_offset + 1, allow_gt_bootstrap=False,
    )
    cache = caches[args.task_offset]
    spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
    generator = torch.Generator().manual_seed(int(seed) + 104729 * args.task_offset)
    sources = sample_sources(spec, args.particles, generator)

    model = load_reference_checkpoint(args.reference, device)
    before_candidates, before_probability = rollout_task_population(
        model, cache, spec, sources, device, steps=args.ode_steps,
    )
    bank = search_reference_support(
        spec, before_probability, cache.x, cache.y, device,
        seed=int(seed) + args.task_offset,
        threshold=0.01,
        rounds=args.support_rounds,
        samples=args.support_samples,
        elites=args.support_elites,
        bank_size=args.support_size,
    )
    best_index = int(bank.rewards.argmax())
    best_choices = bank.choices[best_index].tolist()
    target = evaluate_candidate(
        decode_choices(spec, best_choices), spec, cache.x, cache.y,
    )
    before_log = _route_log_likelihood(spec, before_probability, target)

    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    batch = pack_graphs([spec] * args.particles, device=device)
    p0 = sources.flatten().to(device)
    endpoint_rows = []
    active_rows = []
    for source in sources:
        endpoint, active = endpoint_for_candidate(
            spec, source, target,
            epsilon=float(cfg.get("reference", {}).get("endpoint_epsilon", 0.20)),
        )
        endpoint_rows.append(endpoint)
        active_rows.append(active)
    p1 = torch.cat(endpoint_rows).to(device)
    active = torch.cat(active_rows).to(device)
    context = GraphTaskContext.from_tasks(
        [cache.x] * args.particles,
        [cache.y] * args.particles,
        probe_count=model.cfg.probe_count,
    ).to(device)
    history = []
    for step in range(args.steps):
        # Deterministic stratification covers the full causal bridge without
        # adding a sampling hyperparameter to this architecture gate.
        t = (float(step % 10) + 0.5) / 10.0
        sphere, bridge_velocity, frontier, _progress = causal_sphere_bridge(
            batch, p0, p1, active, t, order="top_down",
        )
        prediction = model.forward_sphere(batch, sphere, context, t)
        loss, diagnostics = complete_bridge_residual_loss(
            batch, prediction, bridge_velocity, frontier,
            inactive_weight=1.0,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0:
            history.append({"step": step + 1, **diagnostics})

    model.eval()
    after_candidates, after_probability = rollout_task_population(
        model, cache, spec, sources, device, steps=args.ode_steps,
    )
    after_log = _route_log_likelihood(spec, after_probability, target)
    result = {
        "status": "complete",
        "diagnostic_only": True,
        "task_id": cache.task_id,
        "target_expression": target.expression,
        "target_fitted_expression": target.fitted_expression,
        "target_fitted_r2": float(target.fitted_r2),
        "steps": int(args.steps),
        "before": {
            "route_log_likelihood_mean": float(before_log.mean()),
            "best_r2": max(float(item.fitted_r2) for item in before_candidates),
            "mean_r2": sum(float(item.fitted_r2) for item in before_candidates) / len(before_candidates),
            "samples": _records(before_candidates),
        },
        "after": {
            "route_log_likelihood_mean": float(after_log.mean()),
            "route_log_likelihood_gain": float((after_log - before_log).mean()),
            "route_log_likelihood_gain_min": float((after_log - before_log).min()),
            "best_r2": max(float(item.fitted_r2) for item in after_candidates),
            "mean_r2": sum(float(item.fitted_r2) for item in after_candidates) / len(after_candidates),
            "samples": _records(after_candidates),
        },
        "loss_history": history,
        "gate_pass": bool(float((after_log - before_log).mean()) > 0.1),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
