"""Pretraining entry for the affine-invariant semantic metric encoder."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import torch

from ..executor import execute_hard_choice_batch
from .data_loading import load_training_caches
from .semantic_metric import (
    ProjectiveJLSemanticEncoder,
    ProjectiveSemanticConfig,
    ObservedSetSemanticConfig,
    ObservedSetSemanticEncoder,
    SortedProjectiveSemanticConfig,
    SortedProjectiveSemanticEncoder,
    SemanticMetricConfig,
    SemanticMetricEncoder,
    canonicalize_function_curve,
    semantic_metric_stress_loss,
)


def _pool(cache):
    candidates = list(cache.candidates)
    candidates.extend(list(cache.bootstrap_family or ()))
    if cache.bootstrap_candidate is not None:
        candidates.append(cache.bootstrap_candidate)
    unique = {tuple(item.choices): item for item in candidates if item.valid}
    return list(unique.values())


def _task_pair_loss(
    model, cache, spec, pair_count, generator, device,
    *, keep_fraction=1.0, noise_std=0.0, interpolants_per_pair=0,
    variance_weight=0.0, covariance_weight=0.0, variance_floor=0.05,
):
    pool = _pool(cache)
    if len(pool) < 2:
        return None, None
    candidate_count = min(len(pool), max(2 * int(pair_count), 16))
    selected = torch.randperm(len(pool), generator=generator)[:candidate_count]
    choices = torch.tensor([pool[int(item)].choices for item in selected], dtype=torch.long)
    candidate_curve = execute_hard_choice_batch(
        spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
    )
    if int(interpolants_per_pair) > 0:
        mix_count = min(int(pair_count), candidate_count)
        left_mix = torch.randperm(candidate_count, generator=generator)[:mix_count]
        right_mix = torch.randperm(candidate_count, generator=generator)[:mix_count]
        levels = torch.linspace(
            0.15, 0.85, int(interpolants_per_pair) + 2,
            device=candidate_curve.device,
        )[1:-1]
        mixed = [
            (1.0 - level) * candidate_curve[left_mix]
            + level * candidate_curve[right_mix]
            for level in levels
        ]
        if mixed:
            candidate_curve = torch.cat([candidate_curve, *mixed], dim=0)
            candidate_count = int(candidate_curve.shape[0])
    normalized, valid_curve = canonicalize_function_curve(candidate_curve)
    correlation = (normalized @ normalized.transpose(0, 1)) / float(normalized.shape[1])
    distance = (1.0 - correlation.square()).clamp_min(0.0).sqrt()
    pair_index = torch.triu_indices(candidate_count, candidate_count, offset=1, device=device)
    pair_valid = valid_curve[pair_index[0]] & valid_curve[pair_index[1]]
    pair_index = pair_index[:, pair_valid]
    if int(pair_index.shape[1]) == 0:
        return None, None
    order = distance[pair_index[0], pair_index[1]].argsort()
    positions = torch.linspace(
        0, max(int(order.numel()) - 1, 0),
        min(int(pair_count), int(order.numel())), device=device,
    ).round().long()
    chosen = pair_index[:, order[positions]]
    left_count = int(chosen.shape[1])
    curve = torch.cat([
        candidate_curve[chosen[0]], candidate_curve[chosen[1]],
    ], dim=0)
    x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(len(curve), -1, -1)
    point_mask = torch.rand(
        curve.shape, generator=generator,
    ) < float(keep_fraction)
    point_mask[:, 0] = True
    noisy_curve = curve.cpu() + float(noise_std) * curve.cpu().std(
        dim=1, keepdim=True, unbiased=False,
    ) * torch.randn(curve.shape, generator=generator)
    embedding = model(x, noisy_curve.to(device), point_mask.to(device))
    metric_loss = semantic_metric_stress_loss(
        embedding[:left_count], embedding[left_count:],
        curve[:left_count], curve[left_count:],
    )
    centered_embedding = embedding - embedding.mean(dim=0, keepdim=True)
    std = centered_embedding.square().mean(dim=0).add(1.0e-6).sqrt()
    variance_loss = torch.relu(float(variance_floor) - std).square().mean()
    covariance = centered_embedding.transpose(0, 1) @ centered_embedding / max(
        int(centered_embedding.shape[0]) - 1, 1,
    )
    diagonal = torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = (covariance - diagonal).square().sum() / max(
        int(covariance.shape[0]) * max(int(covariance.shape[0]) - 1, 1), 1,
    )
    objective = (
        metric_loss.loss
        + float(variance_weight) * variance_loss
        + float(covariance_weight) * covariance_loss
    )
    return objective, (
        metric_loss.target_distance.detach(),
        metric_loss.embedding_distance.detach(),
        metric_loss.valid_pair.detach(),
        variance_loss.detach(), covariance_loss.detach(),
    )


def _spec(cache, graph_cfg):
    from ..spec import build_graph_spec
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


def train_semantic_metric(cfg: dict, *, profile_only: bool = False) -> dict:
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    stage = cfg.get("semantic_metric_stage", {})
    model = SemanticMetricEncoder(SemanticMetricConfig(**stage.get("model", {}))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(stage.get("lr", 3.0e-4)),
        weight_decay=float(stage.get("weight_decay", 1.0e-4)),
    )
    steps = 2 if profile_only else int(stage.get("steps", 4000))
    task_batch = int(stage.get("task_batch_size", 4))
    pair_count = int(stage.get("pairs_per_task", 8))
    generator = torch.Generator().manual_seed(seed + 413)
    graph_cfg = cfg.get("graph", {})
    train_count = max(1, int(round(0.9 * len(caches))))
    train_caches = caches[:train_count]
    validation = caches[train_count:] or caches[-min(8, len(caches)):]
    curve = []
    durations = []
    out = Path(stage.get(
        "results_root", "results/graph_flow/mainline/semantic_metric",
    )) / str(stage.get("run_tag", "semantic_metric"))
    checkpoint_every = max(int(stage.get("checkpoint_every", 500)), 1)
    for step in range(steps):
        started = time.perf_counter()
        losses = []
        for _ in range(task_batch):
            cache = train_caches[int(torch.randint(len(train_caches), (), generator=generator))]
            objective, _diagnostic = _task_pair_loss(
                model, cache, _spec(cache, graph_cfg), pair_count, generator, device,
                keep_fraction=float(stage.get("view_keep_fraction", 0.7)),
                noise_std=float(stage.get("view_noise_std", 0.01)),
                interpolants_per_pair=int(stage.get("interpolants_per_pair", 3)),
                variance_weight=float(stage.get("variance_weight", 0.1)),
                covariance_weight=float(stage.get("covariance_weight", 0.01)),
                variance_floor=float(stage.get("variance_floor", 0.05)),
            )
            if objective is not None:
                losses.append(objective)
        if not losses:
            raise RuntimeError("semantic metric pretraining found no valid expression pairs")
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage.get("grad_clip", 1.0)))
        optimizer.step()
        duration = time.perf_counter() - started
        durations.append(duration)
        if step % max(int(stage.get("log_every", 50)), 1) == 0 or step + 1 == steps:
            record = {"step": step + 1, "loss": float(loss.detach()), "seconds": duration}
            curve.append(record)
            print(json.dumps(record), flush=True)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            out.mkdir(parents=True, exist_ok=True)
            payload = {
                "algorithm": "semantic_metric_simplex_flow",
                "model": model.state_dict(),
                "model_config": asdict(model.cfg),
                "step": step + 1,
                "curve": curve,
                "training_complete": step + 1 == steps,
                "gt_inference": False,
            }
            torch.save(payload, out / f"checkpoint_{step + 1:06d}.pt")
            torch.save(payload, out / "semantic_metric.pt")
    model.eval()
    targets = []
    predictions = []
    with torch.no_grad():
        eval_generator = torch.Generator().manual_seed(seed + 991)
        for cache in validation[: int(stage.get("validation_tasks", 32))]:
            _loss, diagnostic = _task_pair_loss(
                model, cache, _spec(cache, graph_cfg), pair_count,
                eval_generator, device,
                keep_fraction=1.0, noise_std=0.0,
            )
            if diagnostic is not None:
                target, prediction, valid, _variance, _covariance = diagnostic
                targets.append(target[valid].cpu()); predictions.append(prediction[valid].cpu())
    target = torch.cat(targets) if targets else torch.empty(0)
    prediction = torch.cat(predictions) if predictions else torch.empty(0)
    if len(target) >= 2 and target.std() > 0 and prediction.std() > 0:
        correlation = float(torch.corrcoef(torch.stack([target, prediction]))[0, 1])
        stress = float((prediction - target).square().mean().sqrt())
    else:
        correlation, stress = 0.0, float("inf")
    summary = {
        "status": "profiled" if profile_only else "complete",
        "steps": steps,
        "validation_pairs": len(target),
        "validation_distance_correlation": correlation,
        "validation_metric_rmse": stress,
        "step_p95_seconds": sorted(durations)[min(int(0.95 * len(durations)), len(durations) - 1)],
        "output": None if profile_only else str(out),
    }
    if not profile_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_semantic_metric(path: str | Path, device: torch.device | str):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("encoder_type") == "sorted_projective_jl":
        model = SortedProjectiveSemanticEncoder(
            SortedProjectiveSemanticConfig(**payload["config"]),
        ).to(device)
        model.load_state_dict(payload["model"])
        return model.eval(), payload
    if payload.get("encoder_type") == "observed_set_kme":
        model = ObservedSetSemanticEncoder(
            ObservedSetSemanticConfig(**payload["config"]),
        ).to(device)
        model.load_state_dict(payload["model"])
        return model.eval(), payload
    elif payload.get("encoder_type") == "projective_jl":
        model = ProjectiveJLSemanticEncoder(
            ProjectiveSemanticConfig(**payload["model_config"])
        )
        model.load_state_dict(payload["model"])
        return model.to(device).eval(), payload
    model = SemanticMetricEncoder(SemanticMetricConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


__all__ = ["load_semantic_metric", "train_semantic_metric"]
