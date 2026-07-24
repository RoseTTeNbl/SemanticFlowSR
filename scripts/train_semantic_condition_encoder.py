#!/usr/bin/env python3
"""Pretrain the task-data -> canonical semantic endpoint condition."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path

import torch
from torch import nn
import yaml

from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.latent_reference import (
    SemanticConditionConfig, SemanticConditionEncoder,
)
from semflow_sr.graph_flow.mainline.semantic_metric import canonical_semantic_probe
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec


@torch.no_grad()
def _records(cfg, caches, metric, device):
    rows = []
    for cache in caches:
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        family = [item for item in family if item.valid]
        if not family:
            continue
        spec = build_graph_spec(cache.num_vars, **cfg.get("graph", {}))
        semantic_x = canonical_semantic_probe(
            spec.num_vars, int(metric.cfg.probe_count),
            low=-5.0, high=5.0, seed=int(metric.cfg.seed), device=device,
        )
        choices = torch.tensor([item.choices for item in family], dtype=torch.long, device=device)
        curve = execute_hard_choice_batch(spec, choices, semantic_x)
        target = metric(
            semantic_x.unsqueeze(0).expand(len(choices), -1, -1), curve,
        ).mean(dim=0)
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=int(cfg.get("model", {}).get("probe_count", 8)),
        ).to(device)
        rows.append({"task_id": cache.task_id, "context": context, "target": target})
    return rows


def _batch_context(rows):
    # All generated tasks have fixed point counts, but variable counts differ;
    # GraphTaskContext.from_tasks gives a padded set representation.
    return GraphTaskContext.from_tasks(
        [row["context"].set_x[0, row["context"].point_mask[0]].cpu() for row in rows],
        [row["context"].set_y[0, row["context"].point_mask[0]].cpu() for row in rows],
        probe_count=int(rows[0]["context"].probe_x.shape[1]),
    ).to(rows[0]["target"].device)


@torch.no_grad()
def _evaluate(model, rows, mean, scale):
    context = _batch_context(rows)
    target = torch.stack([row["target"] for row in rows])
    prediction = model(context) * scale + mean
    relative = (prediction - target).square().sum(dim=1) / target.square().sum(dim=1).clamp_min(1.0e-8)
    cosine = torch.nn.functional.cosine_similarity(prediction, target, dim=1)
    shuffled = model(context.index_select(torch.roll(torch.arange(len(rows), device=target.device), 1))) * scale + mean
    shuffled_cosine = torch.nn.functional.cosine_similarity(shuffled, target, dim=1)
    if len(rows) >= 3:
        corr = float(torch.corrcoef(torch.stack([
            torch.pdist(target), torch.pdist(prediction),
        ]))[0, 1])
    else:
        corr = 0.0
    return {
        "task_count": len(rows),
        "relative_error_mean": float(relative.mean()),
        "relative_error_median": float(relative.median()),
        "cosine_mean": float(cosine.mean()),
        "cosine_median": float(cosine.median()),
        "distance_correlation": corr,
        "shuffled_cosine_mean": float(shuffled_cosine.mean()),
        "condition_cosine_gap": float(cosine.mean() - shuffled_cosine.mean()),
        "per_task": [
            {"task_id": row["task_id"], "relative_error": float(relative[i]), "cosine": float(cosine[i])}
            for i, row in enumerate(rows)
        ],
    }


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    train_limit = min(
        int(cfg.setdefault("data", {}).get("train_count", 2000)),
        max(int(args.train_tasks * 2), int(args.train_tasks + 32)),
    )
    validation_limit = min(
        int(cfg["data"].get("val_count", 200)),
        max(int(args.validation_tasks * 2), int(args.validation_tasks + 16)),
    )
    seed, device, _root, train_caches = load_task_caches(
        cfg, split="train", limit=train_limit,
        allow_gt_bootstrap=True,
    )
    _, _, _, validation_caches = load_task_caches(
        cfg, split="val", limit=validation_limit,
        allow_gt_bootstrap=True,
    )
    metric, _ = load_semantic_metric(args.semantic_checkpoint, device)
    metric.eval().requires_grad_(False)
    train = _records(cfg, train_caches, metric, device)[:args.train_tasks]
    validation = _records(cfg, validation_caches, metric, device)[:args.validation_tasks]
    if len(train) < args.train_tasks or not validation:
        raise ValueError(
            f"usable GT tasks train={len(train)}/{args.train_tasks}, val={len(validation)}"
        )
    mean = torch.stack([row["target"] for row in train]).mean(dim=0, keepdim=True)
    scale = torch.stack([row["target"] for row in train]).std(dim=0, keepdim=True).clamp_min(1.0e-3)
    model = SemanticConditionEncoder(SemanticConditionConfig(
        max_variables=int(args.max_variables), hidden=int(args.hidden), task_dim=int(args.task_dim),
        layers=int(args.layers), heads=int(args.heads), dropout=float(args.dropout),
    )).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)
    generator = torch.Generator().manual_seed(seed + 77117)
    curve = []
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for step in range(args.steps):
        index = torch.randint(len(train), (min(args.batch_size, len(train)),), generator=generator)
        batch = [train[int(i)] for i in index]
        context = _batch_context(batch)
        target = torch.stack([row["target"] for row in batch])
        prediction = model(context)
        loss = ((prediction - (target - mean) / scale).square()).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step == 0 or (step + 1) % args.log_every == 0:
            curve.append({"step": step + 1, "loss": float(loss.detach())})
        if (step + 1) % args.checkpoint_every == 0:
            payload = {
                "algorithm": "semantic_condition_encoder",
                "step": step + 1,
                "model": model.state_dict(),
                "config": asdict(model.cfg),
                "target_mean": mean.cpu(), "target_scale": scale.cpu(),
                "semantic_checkpoint": args.semantic_checkpoint, "curve": curve,
            }
            torch.save(payload, output.parent / f"semantic_condition_{step + 1:06d}.pt")
    model.eval()
    train_result = _evaluate(model, train, mean, scale)
    validation_result = _evaluate(model, validation, mean, scale)
    result = {
        "status": "complete", "algorithm": "semantic_condition_encoder",
        "semantic_coordinate_law": "fixed_sobol_probe_projective_jl",
        "train": train_result, "validation": validation_result, "curve": curve,
        "gate": {
            "train_fit": train_result["relative_error_mean"] < 0.20,
            "validation_error": validation_result["relative_error_mean"] < 0.50,
            "validation_cosine": validation_result["cosine_mean"] > 0.50,
            "validation_distance": validation_result["distance_correlation"] > 0.70,
            "condition_gap": validation_result["condition_cosine_gap"] > 0.10,
        },
    }
    result["gate_pass"] = all(result["gate"].values())
    torch.save({
        "algorithm": "semantic_condition_encoder", "model": model.state_dict(),
        "config": asdict(model.cfg),
        "target_mean": mean.cpu(), "target_scale": scale.cpu(),
        "semantic_checkpoint": args.semantic_checkpoint, "curve": curve,
    }, output.with_suffix(".pt"))
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"gate_pass": result["gate_pass"], "train": {k: v for k, v in train_result.items() if k != "per_task"}, "validation": {k: v for k, v in validation_result.items() if k != "per_task"}}, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--semantic-checkpoint", required=True)
    p.add_argument("--output", required=True); p.add_argument("--device", default="cuda")
    p.add_argument("--train-tasks", type=int, default=64); p.add_argument("--validation-tasks", type=int, default=16)
    p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=256); p.add_argument("--task-dim", type=int, default=128)
    p.add_argument("--max-variables", type=int, default=9); p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--layers", type=int, default=4); p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=250)
    args = p.parse_args(); run(args)


if __name__ == "__main__":
    main()
