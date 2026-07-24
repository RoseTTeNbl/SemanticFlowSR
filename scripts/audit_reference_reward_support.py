#!/usr/bin/env python3
"""GT-free reward search inside a frozen reference's non-negligible edge support."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from semflow_sr.graph_flow import build_graph_spec, execute_hard_choice_batch
from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.data_loading import load_task_caches
from semflow_sr.graph_flow.mainline.reference import (
    load_reference_checkpoint,
    rollout_task_endpoint,
)


def _spec(cache, graph_cfg):
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


def _sample(spec, proposal, count, generator):
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            proposal[begin:end].expand(int(count), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return choices


def _batch_fitted_r2(spec, choices, x, y, device):
    if spec.num_coefficients:
        raise ValueError("fast support audit requires a coefficient-free graph")
    curve = execute_hard_choice_batch(
        spec, choices.to(device), x[:, :spec.num_vars].to(device),
    ).double()
    target = y.flatten().double().to(device)
    cut = min(max(int(round(len(target) * 0.8)), 2), len(target) - 1)
    support = curve[:, :cut]
    support_y = target[:cut]
    centered = support - support.mean(dim=1, keepdim=True)
    centered_y = support_y - support_y.mean()
    scale = (centered * centered_y).sum(dim=1) / centered.square().sum(dim=1).clamp_min(1.0e-12)
    bias = support_y.mean() - scale * support.mean(dim=1)
    prediction = scale[:, None] * curve[:, cut:] + bias[:, None]
    query_y = target[cut:]
    denominator = (query_y - query_y.mean()).square().sum().clamp_min(1.0e-12)
    r2 = 1.0 - (prediction - query_y).square().sum(dim=1) / denominator
    finite = torch.isfinite(curve).all(dim=1) & (curve.abs().amax(dim=1) < 1.0e6)
    dependent = torch.tensor([
        decode_choices(spec, raw).variable_dependent for raw in choices.tolist()
    ], dtype=torch.bool, device=device)
    return torch.where(finite & dependent, r2.clamp(-1.0, 1.0), -torch.ones_like(r2)).cpu()


def _proposal_from_endpoint(spec, probability, threshold, power):
    proposal = torch.zeros_like(probability)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end]
        support = local >= float(threshold)
        support[int(local.argmax())] = True
        weighted = torch.where(support, local.clamp_min(1.0e-12).pow(float(power)), 0.0)
        proposal[begin:end] = weighted / weighted.sum().clamp_min(1.0e-12)
    return proposal


def _cem_update(spec, proposal, elite_choices, smoothing, floor):
    updated = proposal.clone()
    active_by_row = [[] for _ in range(spec.num_rows)]
    for raw in elite_choices.tolist():
        decoded = decode_choices(spec, raw)
        for row in decoded.active_rows:
            active_by_row[int(row)].append(int(raw[row]))
    for row, selected in enumerate(active_by_row):
        if not selected:
            continue
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        allowed = proposal[begin:end] > 0
        frequency = torch.bincount(
            torch.tensor(selected), minlength=end - begin,
        ).to(proposal.dtype)
        frequency = torch.where(allowed, frequency + float(floor), 0.0)
        frequency = frequency / frequency.sum().clamp_min(1.0e-12)
        local = (1.0 - float(smoothing)) * proposal[begin:end] + float(smoothing) * frequency
        updated[begin:end] = local / local.sum().clamp_min(1.0e-12)
    return updated


def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("runtime", {})["device"] = args.device
    seed, device, _root, caches = load_task_caches(
        cfg, split=args.split, limit=int(args.task_limit), allow_gt_bootstrap=False,
    )
    field = load_reference_checkpoint(args.checkpoint, device)
    graph_cfg = cfg.get("graph", {})
    rows = []
    for task_index, cache in enumerate(caches):
        spec = _spec(cache, graph_cfg)
        source = sample_sources(
            spec, int(args.particles),
            torch.Generator().manual_seed(seed + 1009 * task_index),
        )
        endpoint = rollout_task_endpoint(
            field, cache, spec, source, device, steps=int(args.ode_steps),
        )
        task_best = -1.0
        task_best_choices = None
        initial_best = -1.0
        unique = set()
        particle_rows = []
        for particle, probability in enumerate(endpoint):
            generator = torch.Generator().manual_seed(
                seed + 1000003 * task_index + 7919 * particle,
            )
            proposal = _proposal_from_endpoint(
                spec, probability, args.threshold, args.proposal_power,
            )
            hard = torch.tensor([[
                int(probability[
                    int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])
                ].argmax()) for row in range(spec.num_rows)
            ]], dtype=torch.long)
            hard_r2 = float(_batch_fitted_r2(spec, hard, cache.x, cache.y, device)[0])
            initial_best = max(initial_best, hard_r2)
            particle_best = hard_r2
            particle_choices = hard[0]
            curve = []
            for round_index in range(int(args.rounds)):
                choices = _sample(spec, proposal, int(args.samples), generator)
                # Choice-level dedup happens before expensive graph execution.
                choices = torch.unique(choices, dim=0)
                unique.update(tuple(raw) for raw in choices.tolist())
                rewards = _batch_fitted_r2(spec, choices, cache.x, cache.y, device)
                order = rewards.argsort(descending=True)
                elite_count = max(1, min(int(args.elites), len(order)))
                elite = choices[order[:elite_count]]
                best_index = int(order[0])
                best_reward = float(rewards[best_index])
                if best_reward > particle_best:
                    particle_best = best_reward
                    particle_choices = choices[best_index].clone()
                proposal = _cem_update(
                    spec, proposal, elite,
                    smoothing=float(args.smoothing), floor=float(args.floor),
                )
                curve.append({
                    "round": round_index + 1,
                    "sample_count": len(choices),
                    "best_r2": best_reward,
                    "elite_mean_r2": float(rewards[order[:elite_count]].mean()),
                })
            if particle_best > task_best:
                task_best = particle_best
                task_best_choices = particle_choices
            decoded = decode_choices(spec, particle_choices.tolist())
            particle_rows.append({
                "particle": particle,
                "initial_r2": hard_r2,
                "best_r2": particle_best,
                "active_rows": len(decoded.active_rows),
                "depth": int(decoded.expression.depth),
                "curve": curve,
            })
        assert task_best_choices is not None
        best_decoded = decode_choices(spec, task_best_choices.tolist())
        rows.append({
            "task_id": cache.task_id,
            "initial_best_r2": initial_best,
            "support_best_r2": task_best,
            "gain": task_best - initial_best,
            "success": task_best > 0.95,
            "best_active_rows": len(best_decoded.active_rows),
            "best_depth": int(best_decoded.expression.depth),
            "unique_choices_evaluated": len(unique),
            "particles": particle_rows,
        })
    count = max(len(rows), 1)
    return {
        "status": "complete",
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "task_count": len(rows),
        "particles": int(args.particles),
        "samples_per_round": int(args.samples),
        "rounds": int(args.rounds),
        "threshold": float(args.threshold),
        "proposal_power": float(args.proposal_power),
        "initial_success_rate": sum(row["initial_best_r2"] > 0.95 for row in rows) / count,
        "support_success_rate": sum(row["success"] for row in rows) / count,
        "initial_best_r2_mean": sum(row["initial_best_r2"] for row in rows) / count,
        "support_best_r2_mean": sum(row["support_best_r2"] for row in rows) / count,
        "mean_gain": sum(row["gain"] for row in rows) / count,
        "improved_task_fraction": sum(row["gain"] > 1.0e-9 for row in rows) / count,
        "deep_best_fraction": sum(row["best_active_rows"] >= 8 for row in rows) / count,
        "mean_unique_choices_evaluated": sum(row["unique_choices_evaluated"] for row in rows) / count,
        "tasks": rows,
        "gt_inference": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=8)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--proposal-power", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--elites", type=int, default=8)
    parser.add_argument("--smoothing", type=float, default=0.6)
    parser.add_argument("--floor", type=float, default=0.05)
    args = parser.parse_args()
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
