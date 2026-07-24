#!/usr/bin/env python3
"""Audit the latent source law induced by the real simplex source sampler."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.semantic_metric_training import _spec, load_semantic_metric
from semflow_sr.graph_flow.mainline.semantic_metric import canonical_semantic_probe
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
)
from semflow_sr.graph_flow.mainline.support_search import _decoder_fiber_key
from semflow_sr.graph_flow.mainline.support_search import batch_affine_fitted_r2


def _pool(cache, spec):
    fibers = {}
    for item in cache.candidates:
        if not item.valid:
            continue
        key = _decoder_fiber_key(spec, item.choices)
        previous = fibers.get(key)
        if previous is None or item.fitted_r2 > previous.fitted_r2:
            fibers[key] = item
    return list(fibers.values())


def _support(spec, items, embeddings, device):
    choices = torch.tensor([item.choices for item in items], dtype=torch.long, device=device)
    active = torch.zeros(len(items), spec.num_rows, dtype=torch.bool, device=device)
    for index, item in enumerate(items):
        active[index, list(item.active_rows)] = True
    return FiniteSemanticSupport(
        choices=choices, active_rows=active, embeddings=embeddings,
        length_normalize=False,
    )


def _sample_choices(spec, probability, count, generator):
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    value = probability.cpu()
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            value[begin:end].expand(int(count), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return choices


def _fiber_ess(spec, choices):
    counts = {}
    for raw in choices.tolist():
        key = _decoder_fiber_key(spec, raw)
        counts[key] = counts.get(key, 0) + 1
    value = torch.tensor(list(counts.values()), dtype=torch.float32)
    return float(value.sum().square() / value.square().sum().clamp_min(1.0e-12))


@torch.no_grad()
def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=args.task_limit, allow_gt_bootstrap=False,
    )
    metric, _ = load_semantic_metric(args.checkpoint, device)
    generator = torch.Generator().manual_seed(seed + 17041)
    graph_cfg = cfg.get("graph", {})
    records = []
    latent_rows = []
    task_latent_rows = []
    velocity_cosines = []
    normalized_discrepancies = []
    for task_index, cache in enumerate(caches):
        spec = _spec(cache, graph_cfg)
        semantic_x = canonical_semantic_probe(
            spec.num_vars,
            int(metric.cfg.probe_count),
            low=float(args.probe_low),
            high=float(args.probe_high),
            seed=int(metric.cfg.seed),
            device=device,
        )
        source = sample_sources(spec, int(args.sources_per_task), generator).to(device)
        task_rows = []
        choice_pairs = [(
            _sample_choices(
                spec, probability, int(args.samples_per_bank), generator,
            ),
            _sample_choices(
                spec, probability, int(args.samples_per_bank), generator,
            ),
        ) for probability in source]
        combined_choices = torch.cat([
            choices for pair in choice_pairs for choices in pair
        ], dim=0)
        combined_curve = execute_hard_choice_batch(
            spec, combined_choices.to(device), semantic_x,
        )
        combined_embedding = metric(
            semantic_x.unsqueeze(0).expand(len(combined_choices), -1, -1),
            combined_curve,
        )
        bank_size = int(args.samples_per_bank)
        for source_index, (left_choices, right_choices) in enumerate(choice_pairs):
            left_reward = right_reward = None
            if bool(args.include_reward_diagnostic):
                _left_data_curve, left_reward = batch_affine_fitted_r2(
                    spec, left_choices, cache.x, cache.y, device,
                )
                _right_data_curve, right_reward = batch_affine_fitted_r2(
                    spec, right_choices, cache.x, cache.y, device,
                )
            offset = source_index * 2 * bank_size
            left_embedding = combined_embedding[offset:offset + bank_size]
            right_embedding = combined_embedding[offset + bank_size:offset + 2 * bank_size]
            left_state = left_embedding.mean(dim=0)
            right_state = right_embedding.mean(dim=0)
            mean_state = 0.5 * (left_state + right_state)
            latent_rows.append(mean_state.cpu())
            task_rows.append(mean_state.cpu())
            joined = torch.cat([left_embedding, right_embedding])
            bank_center = joined.mean(dim=0)
            bank_scale = (joined - bank_center).square().sum(dim=1).mean().sqrt().clamp_min(1.0e-6)
            discrepancy = (left_state - right_state).norm() / bank_scale
            normalized_discrepancies.append(discrepancy.cpu())
            left_ess = _fiber_ess(spec, left_choices)
            right_ess = _fiber_ess(spec, right_choices)
            left_speed = right_speed = 0.0
            if left_reward is not None and right_reward is not None:
                left_velocity = (
                    (left_reward.to(device) - left_reward.mean().to(device))[:, None]
                    * (left_embedding - left_state)
                ).mean(dim=0)
                right_velocity = (
                    (right_reward.to(device) - right_reward.mean().to(device))[:, None]
                    * (right_embedding - right_state)
                ).mean(dim=0)
                left_speed, right_speed = float(left_velocity.norm()), float(right_velocity.norm())
                if min(left_speed, right_speed) >= 0.01:
                    velocity_cosines.append(torch.nn.functional.cosine_similarity(
                        left_velocity, right_velocity, dim=0,
                    ).cpu())
            records.append({
                "task_id": cache.task_id,
                "source": source_index,
                "left_ess": float(left_ess),
                "right_ess": float(right_ess),
                "normalized_mean_discrepancy": float(discrepancy),
                "left_semantic_speed": left_speed,
                "right_semantic_speed": right_speed,
            })
        task_latent_rows.append(torch.stack(task_rows))
    latent = torch.stack(latent_rows) if latent_rows else torch.empty(0, 1)
    if len(latent) >= 2:
        centered = latent - latent.mean(dim=0, keepdim=True)
        eigenvalue = torch.linalg.eigvalsh(
            centered.T @ centered / max(len(centered) - 1, 1)
        ).clamp_min(0.0)
        effective_rank = float(
            eigenvalue.sum().square() / eigenvalue.square().sum().clamp_min(1.0e-12)
        )
        total_variance = float(centered.square().sum())
        task_variance = []
        cursor = 0
        for row in task_latent_rows:
            count = len(row)
            task_variance.append(float(centered[cursor:cursor + count].square().sum()))
            cursor += count
        maximum_task_variance_fraction = max(task_variance, default=0.0) / max(total_variance, 1.0e-12)
    else:
        effective_rank = 0.0
        maximum_task_variance_fraction = 1.0
    ess = torch.tensor([
        min(row["left_ess"], row["right_ess"]) for row in records
    ]) if records else torch.empty(0)
    discrepancy = torch.stack(normalized_discrepancies) if normalized_discrepancies else torch.empty(0)
    velocity_cosine = torch.stack(velocity_cosines) if velocity_cosines else torch.empty(0)
    gate = {
        "median_bank_ess": float(ess.median()) >= 4.0 if len(ess) else False,
        "effective_rank": effective_rank >= 4.0,
        "independent_bank_mean_discrepancy": (
            float(discrepancy.median()) <= 0.20 if len(discrepancy) else False
        ),
        "task_variance_balance": maximum_task_variance_fraction <= 0.25,
    }
    return {
        "status": "complete",
        "split": args.split,
        "task_count": len(task_latent_rows),
        "source_count": len(records),
        "designed_bank_chart": False,
        "source_estimator": "direct_complete_graph_monte_carlo",
        "semantic_coordinate_law": "fixed_sobol_probe_projective_jl",
        "samples_per_bank": int(args.samples_per_bank),
        "median_bank_ess": float(ess.median()) if len(ess) else 0.0,
        "p10_bank_ess": float(ess.quantile(0.1)) if len(ess) else 0.0,
        "latent_effective_rank": effective_rank,
        "median_independent_bank_mean_discrepancy": (
            float(discrepancy.median()) if len(discrepancy) else float("inf")
        ),
        "velocity_comparison_count": len(velocity_cosine),
        "median_independent_bank_velocity_cosine": (
            float(velocity_cosine.median()) if len(velocity_cosine) else 0.0
        ),
        "reward_velocity_diagnostic_only": True,
        "reward_diagnostic_enabled": bool(args.include_reward_diagnostic),
        "maximum_task_variance_fraction": maximum_task_variance_fraction,
        "gate": gate,
        "gate_pass": all(gate.values()),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="train")
    parser.add_argument("--task-limit", type=int, default=32)
    parser.add_argument("--sources-per-task", type=int, default=8)
    parser.add_argument("--samples-per-bank", type=int, default=128)
    parser.add_argument("--probe-low", type=float, default=-5.0)
    parser.add_argument("--probe-high", type=float, default=5.0)
    parser.add_argument("--include-reward-diagnostic", action="store_true")
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
