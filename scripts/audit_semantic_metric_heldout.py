#!/usr/bin/env python3
"""Large held-out audit of the frozen affine-invariant semantic metric."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.semantic_metric import canonicalize_function_curve
from semflow_sr.graph_flow.mainline.semantic_metric_training import (
    _spec,
    load_semantic_metric,
)


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.task_limit, allow_gt_bootstrap=False,
    )
    model, _payload = load_semantic_metric(args.checkpoint, device)
    generator = torch.Generator().manual_seed(seed + 99173)
    targets = []
    predictions = []
    protected_flags = []
    all_embeddings = []
    invariance_errors = []
    retrieval_hits = []
    local_retrieval_hits = []
    local_retrieval_count = 0
    task_rows = []
    graph_cfg = cfg.get("graph", {})
    for cache in caches:
        # GT/bootstrap candidates are deliberately excluded from this audit.
        pool = [item for item in cache.candidates if item.valid]
        if len(pool) < 2:
            continue
        count = min(len(pool), max(2 * int(args.pairs_per_task), 16))
        selected = torch.randperm(len(pool), generator=generator)[:count]
        choices = torch.tensor([pool[int(index)].choices for index in selected])
        spec = _spec(cache, graph_cfg)
        curves = execute_hard_choice_batch(
            spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
        )
        normalized, valid = canonicalize_function_curve(curves)
        true_distance = (
            1.0 - (
                normalized @ normalized.transpose(0, 1) / normalized.shape[1]
            ).square()
        ).clamp_min(0.0).sqrt()
        pair = torch.triu_indices(count, count, offset=1, device=device)
        pair = pair[:, valid[pair[0]] & valid[pair[1]]]
        if pair.shape[1] == 0:
            continue
        order = true_distance[pair[0], pair[1]].argsort()
        positions = torch.linspace(
            0, max(int(order.numel()) - 1, 0),
            min(int(args.pairs_per_task), int(order.numel())), device=device,
        ).round().long()
        pair = pair[:, order[positions]]
        x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(count, -1, -1)
        embedding = model(x, curves)
        all_embeddings.append(embedding.cpu())
        # Test the mathematical invariant on the bounded canonical curve.  Raw
        # protected exp/div outputs can overflow before an affine transform,
        # which is a floating-point clipping test rather than an invariance
        # test.
        canonical_curve, canonical_valid = canonicalize_function_curve(curves)
        transformed = model(x, 3.0 * canonical_curve + 7.0)
        sign_transformed = model(x, -2.0 * canonical_curve - 4.0)
        stable_curve = canonical_valid & torch.isfinite(curves).all(dim=1) & (
            curves.abs().amax(dim=1) < 1.0e12
        )
        if bool(stable_curve.any()):
            invariance_errors.extend([
                (embedding[stable_curve] - transformed[stable_curve]).norm(dim=1).cpu(),
                (embedding[stable_curve] - sign_transformed[stable_curve]).norm(dim=1).cpu(),
            ])
        # Retrieval is evaluated against the exact correlation-distance
        # neighborhood on the same held-out candidate set.  Recall@3 is more
        # stable than exact nearest-neighbor identity when several expressions
        # are semantically tied.
        predicted_matrix = torch.cdist(embedding, embedding)
        diagonal = torch.eye(count, dtype=torch.bool, device=device)
        predicted_matrix = predicted_matrix.masked_fill(diagonal, torch.inf)
        target_matrix = true_distance.masked_fill(diagonal, torch.inf)
        predicted_nearest = predicted_matrix.argmin(dim=1)
        target_top = target_matrix.topk(min(3, count - 1), largest=False, dim=1).indices
        retrieval_hits.append(
            (target_top == predicted_nearest[:, None]).any(dim=1).float().cpu()
        )
        local = target_matrix.min(dim=1).values < 0.75
        target_top5 = target_matrix.topk(min(5, count - 1), largest=False, dim=1).indices
        if bool(local.any()):
            local_retrieval_hits.append(
                (target_top5[local] == predicted_nearest[local, None]).any(dim=1).float().cpu()
            )
            local_retrieval_count += int(local.sum())
        predicted = (embedding[pair[0]] - embedding[pair[1]]).norm(dim=1)
        target = true_distance[pair[0], pair[1]]
        targets.append(target.cpu())
        predictions.append(predicted.cpu())
        expressions = [str(pool[int(index)].expression) for index in selected]
        protected = torch.tensor([
            any(name in expression for name in (
                "protected_div", "protected_log", "protected_sqrt",
            ))
            for expression in expressions
        ], device=device)
        protected_flags.append((protected[pair[0]] | protected[pair[1]]).cpu())
        if len(target) >= 3 and target.std() > 0 and predicted.std() > 0:
            correlation = float(torch.corrcoef(torch.stack([target, predicted]))[0, 1])
        else:
            correlation = 0.0
        task_rows.append({
            "task_id": cache.task_id,
            "pair_count": int(len(target)),
            "distance_correlation": correlation,
            "rmse": float((predicted - target).square().mean().sqrt()),
        })
    target = torch.cat(targets) if targets else torch.empty(0)
    prediction = torch.cat(predictions) if predictions else torch.empty(0)
    protected = torch.cat(protected_flags) if protected_flags else torch.empty(0, dtype=torch.bool)
    correlation = (
        float(torch.corrcoef(torch.stack([target, prediction]))[0, 1])
        if len(target) >= 3 and target.std() > 0 and prediction.std() > 0 else 0.0
    )
    scale = float(
        (prediction * target).sum() / prediction.square().sum().clamp_min(1.0e-12)
    ) if len(target) else 1.0
    scaled_prediction = scale * prediction
    protected_correlation = (
        float(torch.corrcoef(torch.stack([
            target[protected], scaled_prediction[protected],
        ]))[0, 1])
        if int(protected.sum()) >= 3
        and target[protected].std() > 0 and scaled_prediction[protected].std() > 0
        else 0.0
    )
    embedding = torch.cat(all_embeddings) if all_embeddings else torch.empty(0, 1)
    if len(embedding) >= 2:
        centered = embedding - embedding.mean(dim=0, keepdim=True)
        eigenvalue = torch.linalg.eigvalsh(
            centered.transpose(0, 1) @ centered / max(len(centered) - 1, 1)
        ).clamp_min(0.0)
        effective_rank = float(
            eigenvalue.sum().square() / eigenvalue.square().sum().clamp_min(1.0e-12)
        )
    else:
        effective_rank = 0.0
    invariance = torch.cat(invariance_errors) if invariance_errors else torch.empty(0)
    retrieval = torch.cat(retrieval_hits) if retrieval_hits else torch.empty(0)
    local_retrieval = (
        torch.cat(local_retrieval_hits) if local_retrieval_hits else torch.empty(0)
    )
    bins = {}
    if len(target):
        boundaries = (0.25, 0.50, 0.75, 1.01)
        lower = 0.0
        for upper in boundaries:
            mask = (target >= lower) & (target < upper)
            bins[f"{lower:.2f}_{upper:.2f}"] = {
                "count": int(mask.sum()),
                "scaled_rmse": float(
                    (scaled_prediction[mask] - target[mask]).square().mean().sqrt()
                ) if bool(mask.any()) else None,
            }
            lower = upper
    rows = sorted(task_rows, key=lambda row: row["distance_correlation"])
    scaled_rmse = float(
        (scaled_prediction - target).square().mean().sqrt()
    ) if len(target) else float("inf")
    gate = {
        "pair_count": int(len(target)) >= 1024,
        "task_count": len(rows) >= 32,
        "distance_correlation": correlation >= 0.85,
        "scaled_rmse": scaled_rmse <= 0.20,
        "local_retrieval_recall_at_5": (
            local_retrieval_count >= 32
            and float(local_retrieval.mean()) >= 0.70
            if len(local_retrieval) else False
        ),
        "effective_rank": effective_rank >= 8.0,
        "invariance": (
            float(invariance.max()) <= 1.0e-4 if len(invariance) else False
        ),
        "protected_correlation": protected_correlation >= 0.75,
    }
    return {
        "status": "complete",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "task_count": len(rows),
        "pair_count": int(len(target)),
        "distance_correlation": correlation,
        "rmse": float((prediction - target).square().mean().sqrt()) if len(target) else float("inf"),
        "optimal_global_scale": scale,
        "scaled_rmse": scaled_rmse,
        "retrieval_recall_at_3": float(retrieval.mean()) if len(retrieval) else 0.0,
        "local_retrieval_anchor_count": local_retrieval_count,
        "local_retrieval_recall_at_5": (
            float(local_retrieval.mean()) if len(local_retrieval) else 0.0
        ),
        "embedding_effective_rank": effective_rank,
        "embedding_dim": int(model.cfg.embedding_dim),
        "invariance_error_mean": float(invariance.mean()) if len(invariance) else float("inf"),
        "invariance_error_max": float(invariance.max()) if len(invariance) else float("inf"),
        "protected_pair_count": int(protected.sum()),
        "protected_distance_correlation": protected_correlation,
        "distance_bins": bins,
        "task_correlation_median": float(torch.tensor([
            row["distance_correlation"] for row in rows
        ]).median()) if rows else 0.0,
        "task_fraction_above_0_5": sum(
            row["distance_correlation"] > 0.5 for row in rows
        ) / max(len(rows), 1),
        "tasks": rows,
        "gate": gate,
        "gate_pass": all(gate.values()),
        "gt_inference": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="test")
    parser.add_argument("--task-limit", type=int, default=200)
    parser.add_argument("--pairs-per-task", type=int, default=32)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
