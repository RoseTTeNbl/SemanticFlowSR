"""Train and evaluate the isolated hard-DAG Discrete Flow Matching branch."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import torch

from ....data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from ...data import evaluate_candidate, sample_candidate_choices
from ...executor import decode_choices
from ...model import GraphTaskContext, GraphVelocityConfig
from ...spec import build_graph_spec, pack_graphs
from .core import (
    ConvexPathScheduler,
    eq24_probability_velocity,
    posterior_denoising_cross_entropy,
    safe_tau_leap,
    sample_conditional_path,
)
from .model import DiscreteGraphDenoiser


def _load_caches(cfg: dict, split: str, *, allow_gt_bootstrap: bool):
    from ...runner import _ensure_dataset, _load_or_build_caches

    seed = int(cfg.get("seed", 20260719))
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        root, splits=(split,), rng=random.Random(seed + (0 if split == "train" else 1)),
    )
    limit = cfg.get("data", {}).get(f"{split}_limit")
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "discrete_flow")
    )
    return _load_or_build_caches(
        tasks, split, cache_root,
        cfg.get("reference", {}), cfg.get("graph", {}), seed,
        limit=limit, allow_gt_bootstrap=allow_gt_bootstrap,
    )


def _target_pair(cache, spec, generator):
    family = tuple(getattr(cache, "bootstrap_family", ()))
    if not family:
        raise ValueError(f"training task {cache.task_id} has no GT endpoint family")
    source = sample_candidate_choices(spec, 1, generator)[0]
    reward = torch.tensor([float(candidate.fitted_r2) for candidate in family])
    probability = torch.softmax(10.0 * reward, dim=0)
    chosen = int(torch.multinomial(probability, 1, generator=generator).item())
    candidate = family[chosen]
    target = source.clone()
    active = torch.zeros(spec.num_rows, dtype=torch.bool)
    for row in candidate.active_rows:
        target[int(row)] = int(candidate.choices[int(row)])
        active[int(row)] = True
    return source, target, active


def _pack_training_batch(records, graph_cfg, scheduler, generator, probe_count):
    specs = []
    current = []
    targets = []
    masks = []
    xs = []
    ys = []
    time = float(torch.rand((), generator=generator).item())
    for cache in records:
        spec = build_graph_spec(int(cache.num_vars), **graph_cfg)
        source, target, active = _target_pair(cache, spec, generator)
        path = sample_conditional_path(
            spec, source, target, time, scheduler, generator=generator,
        )
        specs.append(spec)
        current.append(path.state.values[0])
        targets.append(target)
        masks.append(active)
        xs.append(cache.x)
        ys.append(cache.y)
    batch = pack_graphs(specs)
    context = GraphTaskContext.from_tasks(xs, ys, probe_count=probe_count)
    return (
        batch,
        torch.cat(current),
        torch.cat(targets),
        torch.cat(masks),
        context,
        time,
    )


@torch.no_grad()
def rollout_discrete_task(
    model,
    cache,
    graph_cfg,
    *,
    particles: int,
    steps: int,
    scheduler,
    seed: int,
    probe_count: int,
):
    spec = build_graph_spec(int(cache.num_vars), **graph_cfg)
    generator = torch.Generator().manual_seed(seed)
    source = sample_candidate_choices(spec, particles, generator)
    batch = pack_graphs([spec] * particles)
    choices = source.flatten().to(next(model.parameters()).device)
    transition_generator = torch.Generator(device=choices.device).manual_seed(seed + 1)
    context = GraphTaskContext.from_tasks(
        [cache.x] * particles, [cache.y] * particles, probe_count=probe_count,
    ).to(choices.device)
    encoded = model.encode_task_context(context)
    for step in range(steps):
        time = step / float(steps)
        logits = model.forward_logits(batch.to(choices.device), choices, encoded, time)
        velocity = eq24_probability_velocity(
            batch.to(choices.device), choices, logits, time, scheduler,
        )
        result = safe_tau_leap(
            batch.to(choices.device), choices, velocity, 1.0 / float(steps),
            generator=transition_generator,
        )
        choices = result.choices
    candidates = []
    for particle in range(particles):
        local = choices[
            particle * spec.num_rows:(particle + 1) * spec.num_rows
        ].detach().cpu().tolist()
        candidate = evaluate_candidate(
            decode_choices(spec, local), spec, cache.x, cache.y,
            coefficient_steps=12,
        )
        candidates.append(candidate)
    return candidates


def run_discrete_flow(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 20260719))
    torch.manual_seed(seed)
    random.seed(seed)
    runtime = cfg.get("runtime", {})
    device = torch.device(
        "cuda" if str(runtime.get("device", "auto")) == "auto" and torch.cuda.is_available()
        else runtime.get("device", "cpu")
    )
    train_caches = _load_caches(cfg, "train", allow_gt_bootstrap=True)
    total_train_caches = len(train_caches)
    train_caches = [
        cache for cache in train_caches
        if tuple(getattr(cache, "bootstrap_family", ()))
    ]
    if not train_caches:
        raise ValueError("discrete Flow Matching has no compiled train endpoint family")
    eval_split = str(cfg.get("eval", {}).get("split", "test"))
    eval_caches = _load_caches(cfg, eval_split, allow_gt_bootstrap=False)
    model_cfg = GraphVelocityConfig(**cfg.get("model", {}))
    model = DiscreteGraphDenoiser(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("train", {}).get("lr", 2.0e-4)))
    scheduler = ConvexPathScheduler(str(cfg.get("discrete_flow", {}).get("scheduler", "cubic")))
    generator = torch.Generator().manual_seed(seed + 17)
    steps = int(cfg.get("train", {}).get("steps", 1000))
    task_batch = int(cfg.get("train", {}).get("task_batch_size", 8))
    inactive_weight = float(cfg.get("train", {}).get("inactive_weight", 0.05))
    curve = []
    out = Path(cfg.get("results_root", "results/graph_flow/discrete_flow")) / str(
        cfg.get("run_tag", "gate")
    )
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = max(int(cfg.get("train", {}).get("checkpoint_every", 250)), 1)
    model.train()
    for step in range(steps):
        records = [train_caches[int(torch.randint(
            len(train_caches), (), generator=generator,
        ).item())] for _ in range(task_batch)]
        batch, current, target, active, context, time = _pack_training_batch(
            records, cfg.get("graph", {}), scheduler, generator, model_cfg.probe_count,
        )
        batch = batch.to(device)
        current = current.to(device)
        target = target.to(device)
        active = active.to(device)
        context = context.to(device)
        logits = model.forward_logits(batch, current, context, time)
        row_weight = torch.where(
            active, torch.ones_like(active, dtype=torch.float32),
            torch.full_like(active, inactive_weight, dtype=torch.float32),
        )
        loss = posterior_denoising_cross_entropy(
            batch, logits, target, row_weight=row_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("train", {}).get("grad_clip", 1.0)))
        optimizer.step()
        if step % max(int(cfg.get("train", {}).get("log_every", 25)), 1) == 0:
            record = {"step": step, "loss": float(loss.detach().cpu())}
            curve.append(record)
            print(json.dumps(record), flush=True)
        if (step + 1) % checkpoint_every == 0 or step + 1 == steps:
            payload = {
                "algorithm": "semantic_image_discrete_flow",
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": model_cfg.__dict__,
                "graph": copy.deepcopy(cfg.get("graph", {})),
                "curve": copy.deepcopy(curve),
                "step": step + 1,
                "training_complete": step + 1 == steps,
                "evaluation_complete": False,
                "gt_inference": False,
            }
            torch.save(payload, checkpoint_dir / f"step_{step + 1:06d}.pt")
            torch.save(payload, checkpoint_dir / "latest.pt")
    model.eval()
    eval_cfg = cfg.get("eval", {})
    task_limit = min(int(eval_cfg.get("task_limit", 16)), len(eval_caches))
    particles = int(eval_cfg.get("particles", 16))
    rollout_steps = int(eval_cfg.get("steps", 16))
    samples = []
    for index, cache in enumerate(eval_caches[:task_limit]):
        candidates = rollout_discrete_task(
            model, cache, cfg.get("graph", {}), particles=particles,
            steps=rollout_steps, scheduler=scheduler,
            seed=seed + 100_000 + index, probe_count=model_cfg.probe_count,
        )
        valid = [candidate for candidate in candidates if candidate.valid]
        samples.append({
            "task_id": cache.task_id,
            "best_r2": max((candidate.fitted_r2 for candidate in candidates), default=-1.0),
            "population_success": sum(candidate.fitted_r2 > 0.95 for candidate in candidates) / particles,
            "valid_rate": len(valid) / particles,
            "unique_expressions": len({candidate.expression for candidate in candidates}),
            "expressions": [candidate.expression for candidate in candidates],
            "r2": [candidate.fitted_r2 for candidate in candidates],
        })
    summary = {
        "algorithm": "semantic_image_discrete_flow",
        "train_tasks": len(train_caches),
        "train_endpoint_coverage": len(train_caches) / max(total_train_caches, 1),
        "eval_tasks": len(samples),
        "best_r2_success_rate": sum(sample["best_r2"] > 0.95 for sample in samples) / max(len(samples), 1),
        "population_success": sum(sample["population_success"] for sample in samples) / max(len(samples), 1),
        "valid_rate": sum(sample["valid_rate"] for sample in samples) / max(len(samples), 1),
        "mean_unique_expressions": sum(sample["unique_expressions"] for sample in samples) / max(len(samples), 1),
        "curve": curve,
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "algorithm": summary["algorithm"],
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_cfg.__dict__,
        "graph": copy.deepcopy(cfg.get("graph", {})),
        "curve": curve,
        "step": steps,
        "training_complete": True,
        "evaluation_complete": True,
        "gt_inference": False,
    }, out / "discrete_flow.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "samples.json").write_text(json.dumps(samples, indent=2))
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    return {**summary, "out": str(out)}
