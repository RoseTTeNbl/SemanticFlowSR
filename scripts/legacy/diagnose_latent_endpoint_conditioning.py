#!/usr/bin/env python3
"""Gate whether the frozen task encoder predicts canonical GT semantics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
import yaml

from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_training_caches
from semflow_sr.graph_flow.mainline.reference import load_reference_checkpoint
from semflow_sr.graph_flow.mainline.semantic_metric import canonical_semantic_probe
from semflow_sr.graph_flow.mainline.semantic_metric_training import load_semantic_metric
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec


class EndpointRegressor(nn.Module):
    def __init__(self, task_dim: int, latent_dim: int, hidden: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(task_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, task_token):
        return self.network(task_token)


@torch.no_grad()
def _records(cfg, caches, metric, anchor, device):
    graph_cfg = cfg.get("graph", {})
    rows = []
    for cache in caches:
        family = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            family.append(cache.bootstrap_candidate)
        family = [item for item in family if item.valid]
        if not family:
            continue
        spec = build_graph_spec(cache.num_vars, **graph_cfg)
        semantic_x = canonical_semantic_probe(
            spec.num_vars, int(metric.cfg.probe_count),
            low=-5.0, high=5.0, seed=int(metric.cfg.seed), device=device,
        )
        choices = torch.tensor([item.choices for item in family], dtype=torch.long, device=device)
        curve = execute_hard_choice_batch(spec, choices, semantic_x)
        embedding = metric(
            semantic_x.unsqueeze(0).expand(len(choices), -1, -1), curve,
        ).mean(dim=0)
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=int(anchor.cfg.probe_count),
        ).to(device)
        token = anchor.encode_task_context(context).task_token[0]
        rows.append((cache.task_id, token.detach(), embedding.detach()))
    return rows


@torch.no_grad()
def _evaluate(model, rows, target_mean, target_scale):
    token = torch.stack([row[1] for row in rows])
    target = torch.stack([row[2] for row in rows])
    prediction = model(token) * target_scale + target_mean
    relative = (prediction - target).square().sum(dim=1) / target.square().sum(dim=1).clamp_min(1.0e-8)
    cosine = torch.nn.functional.cosine_similarity(prediction, target, dim=1)
    centered_target = target - target.mean(dim=0, keepdim=True)
    centered_prediction = prediction - prediction.mean(dim=0, keepdim=True)
    centered_cosine = torch.nn.functional.cosine_similarity(
        centered_prediction, centered_target, dim=1,
    )
    if len(rows) >= 3:
        target_distance = torch.pdist(target)
        prediction_distance = torch.pdist(prediction)
        correlation = float(torch.corrcoef(torch.stack([
            target_distance, prediction_distance,
        ]))[0, 1])
        target_matrix = torch.cdist(target, target).fill_diagonal_(torch.inf)
        prediction_matrix = torch.cdist(prediction, prediction).fill_diagonal_(torch.inf)
        target_nearest = target_matrix.argmin(dim=1)
        prediction_top3 = prediction_matrix.topk(3, largest=False).indices
        recall3 = float((prediction_top3 == target_nearest[:, None]).any(dim=1).float().mean())
    else:
        correlation = 0.0
        recall3 = 0.0
    shuffled = model(token.roll(1, dims=0)) * target_scale + target_mean
    shuffled_cosine = torch.nn.functional.cosine_similarity(shuffled, target, dim=1)
    return {
        "task_count": len(rows),
        "relative_error_mean": float(relative.mean()),
        "relative_error_median": float(relative.median()),
        "cosine_mean": float(cosine.mean()),
        "cosine_median": float(cosine.median()),
        "centered_cosine_mean": float(centered_cosine.mean()),
        "distance_correlation": correlation,
        "nearest_recall_at_3": recall3,
        "shuffled_cosine_mean": float(shuffled_cosine.mean()),
        "condition_cosine_gap": float(cosine.mean() - shuffled_cosine.mean()),
        "per_task": [
            {
                "task_id": row[0],
                "relative_error": float(relative[index]),
                "cosine": float(cosine[index]),
                "centered_cosine": float(centered_cosine[index]),
            }
            for index, row in enumerate(rows)
        ],
    }


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    requested = int(args.train_tasks + args.validation_tasks)
    # Some GT expressions are intentionally rejected by the current compiler.
    # Load deterministic slack, then take the first requested usable records.
    cfg.setdefault("data", {})["train_limit"] = min(
        int(cfg["data"].get("train_count", 2000)), max(requested * 2, requested + 32),
    )
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    metric, _ = load_semantic_metric(args.semantic_checkpoint, device)
    metric.requires_grad_(False).eval()
    anchor = load_reference_checkpoint(args.task_encoder_checkpoint, device).freeze()
    rows = _records(cfg, caches, metric, anchor, device)
    if len(rows) < args.train_tasks + args.validation_tasks:
        raise ValueError("not enough GT-bearing tasks for endpoint conditioning gate")
    rows = rows[:requested]
    train = rows[:args.train_tasks]
    validation = rows[args.train_tasks:args.train_tasks + args.validation_tasks]
    train_target = torch.stack([row[2] for row in train])
    target_mean = train_target.mean(dim=0, keepdim=True)
    target_scale = train_target.std(dim=0, keepdim=True).clamp_min(1.0e-3)
    model = EndpointRegressor(
        int(anchor.cfg.hidden), int(metric.cfg.embedding_dim), int(args.hidden),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)
    generator = torch.Generator().manual_seed(seed + 44117)
    curve = []
    model.train()
    for step in range(args.steps):
        index = torch.randint(len(train), (min(args.batch_size, len(train)),), generator=generator)
        token = torch.stack([train[int(i)][1] for i in index])
        target = torch.stack([train[int(i)][2] for i in index])
        normalized_target = (target - target_mean) / target_scale
        prediction = model(token)
        loss = (prediction - normalized_target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % args.log_every == 0:
            curve.append({"step": step + 1, "loss": float(loss.detach())})
    model.eval()
    train_result = _evaluate(model, train, target_mean, target_scale)
    validation_result = _evaluate(model, validation, target_mean, target_scale)
    result = {
        "status": "complete",
        "train_tasks": len(train),
        "validation_tasks": len(validation),
        "steps": int(args.steps),
        "semantic_coordinate_law": "fixed_sobol_probe_projective_jl",
        "train": train_result,
        "validation": validation_result,
        "curve": curve,
    }
    result["gate"] = {
        "train_fit": train_result["relative_error_mean"] < 0.10,
        "validation_error": validation_result["relative_error_mean"] < 0.50,
        "validation_centered_cosine": validation_result["centered_cosine_mean"] > 0.50,
        "validation_distance": validation_result["distance_correlation"] > 0.70,
        "condition_gap": validation_result["condition_cosine_gap"] > 0.05,
    }
    result["gate_pass"] = all(result["gate"].values())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--semantic-checkpoint", required=True)
    parser.add_argument("--task-encoder-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-tasks", type=int, default=64)
    parser.add_argument("--validation-tasks", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in {"train", "validation"}}, indent=2))
    print(json.dumps({"train": {k: v for k, v in result["train"].items() if k != "per_task"}, "validation": {k: v for k, v in result["validation"].items() if k != "per_task"}}, indent=2))


if __name__ == "__main__":
    main()
