"""Train the direct semantic-conditioned simplex field."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ..data import sample_sources
from ..executor import execute_hard_choice_batch
from ..geometry import probability_to_sphere, sphere_rk2_step
from ..model import GraphTaskContext
from ..spec import build_graph_spec, pack_graphs
from .data_loading import load_training_caches
from .reference import load_reference_checkpoint
from .semantic_field import (
    DirectSemanticFieldConfig,
    DirectSemanticSimplexField,
    direct_semantic_field_loss,
)
from .semantic_metric_training import load_semantic_metric
from .semantic_refinement import (
    FiniteSemanticSupport,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
    trust_region_velocity,
)
from .support_search import _decoder_fiber_key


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


def _candidate_pool(cache, spec):
    values = list(cache.candidates) + list(cache.bootstrap_family or ())
    if cache.bootstrap_candidate is not None:
        values.append(cache.bootstrap_candidate)
    fibers = {}
    for item in values:
        if not item.valid:
            continue
        key = _decoder_fiber_key(spec, item.choices)
        previous = fibers.get(key)
        if previous is None or item.fitted_r2 > previous.fitted_r2:
            fibers[key] = item
    return list(fibers.values())


def _stratified_bank(pool, bank_size: int):
    """Cover the available reward range instead of drawing a binary/flat bank."""
    ordered = sorted(pool, key=lambda item: float(item.fitted_r2))
    if len(ordered) <= int(bank_size):
        return ordered
    index = torch.linspace(0, len(ordered) - 1, int(bank_size)).round().long()
    return [ordered[int(item)] for item in index]


@torch.no_grad()
def _reference_state(reference, cache, spec, source, state_time, steps, device):
    batch = pack_graphs([spec], device=device)
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=int(reference.cfg.probe_count),
    ).to(device)
    context = reference.encode_task_context(context)
    sphere = probability_to_sphere(batch, source.to(device))
    count = max(1, int(round(float(steps) * float(state_time))))
    dt = float(state_time) / count
    for index in range(count):
        start = index * dt
        sphere = sphere_rk2_step(
            batch, sphere,
            lambda value, t: reference.forward_sphere(batch, value, context, t),
            start, dt,
        )
    return batch, sphere


def train_semantic_field(cfg: dict, *, profile_only: bool = False) -> dict:
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    stage = cfg.get("semantic_field_stage", {})
    metric, metric_payload = load_semantic_metric(stage["semantic_checkpoint"], device)
    metric.requires_grad_(False).eval()
    reference = load_reference_checkpoint(stage["reference_checkpoint"], device).freeze()
    model_cfg = dict(stage.get("model", {}))
    model_cfg.setdefault("latent_dim", int(metric.cfg.embedding_dim))
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(**model_cfg)).to(device)
    if bool(stage.get("initialize_trunk_from_reference", True)):
        field.backbone.load_state_dict(reference.reference.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(
        field.parameters(), lr=float(stage.get("lr", 2.0e-4)),
        weight_decay=float(stage.get("weight_decay", 1.0e-4)),
    )
    generator = torch.Generator().manual_seed(seed + 4019)
    graph_cfg = cfg.get("graph", {})
    usable = [
        cache for cache in caches
        if len(_candidate_pool(cache, _spec(cache, graph_cfg))) >= 2
    ]
    if not usable:
        raise ValueError("direct semantic field has no multi-expression training banks")
    steps = 2 if profile_only else int(stage.get("steps", 6000))
    out = Path(stage.get(
        "results_root", "results/graph_flow/mainline/direct_semantic_field",
    )) / str(stage.get("run_tag", "direct_semantic_field"))
    checkpoint_every = max(int(stage.get("checkpoint_every", 500)), 1)
    # LR schedule: linear warmup then cosine decay.
    warmup_steps = max(1, int(stage.get("lr_warmup", 100)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, steps - warmup_steps),
        eta_min=float(stage.get("lr_min", 1.0e-5)),
    )
    # Best-checkpoint tracking via exponential moving average of semantic_error.
    ema_alpha = float(stage.get("ema_alpha", 0.05))
    ema_error: float | None = None
    best_ema_error = float("inf")
    best_step = 0
    curve, durations = [], []
    for step in range(steps):
        started = time.perf_counter()
        cache = usable[int(torch.randint(len(usable), (), generator=generator))]
        spec = _spec(cache, graph_cfg)
        pool = _candidate_pool(cache, spec)
        bank_size = min(int(stage.get("bank_size", 8)), len(pool))
        bank = _stratified_bank(pool, bank_size)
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
            embeddings = metric(repeated_x, curves)
        support = FiniteSemanticSupport(
            choices=choices.to(device), active_rows=active.to(device),
            embeddings=embeddings, length_normalize=False,
        )
        state_time = float(stage.get("minimum_state_time", 0.05)) + (
            float(stage.get("maximum_state_time", 0.50))
            - float(stage.get("minimum_state_time", 0.05))
        ) * float(torch.rand((), generator=generator))
        source = sample_sources(spec, 1, generator)[0]
        batch, sphere = _reference_state(
            reference, cache, spec, source, state_time,
            int(stage.get("reference_ode_steps", 8)), device,
        )
        _semantic_state, route_weight = finite_support_semantic_state(
            spec, sphere.square(), support,
        )
        rewards = torch.tensor(
            [item.fitted_r2 for item in bank], dtype=embeddings.dtype, device=device,
        ).clamp(-1.0, 1.0)
        beta_star = float(stage.get("beta_star", 8.0))
        with torch.no_grad():
            endpoint_flow = semantic_reward_endpoint_flow(
                embeddings, route_weight, rewards,
                beta=state_time * beta_star, beta_rate=beta_star,
            )
            target_velocity = endpoint_flow.velocity.unsqueeze(0)
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=int(field.cfg.probe_count),
        ).to(device)
        raw_velocity = field.forward_sphere(
            batch, sphere, context, target_velocity, state_time,
        )
        projection_step = float(stage.get("projection_step", 0.05))
        velocity, trust_scale = trust_region_velocity(
            batch, sphere, raw_velocity,
            radius=float(stage.get("trust_radius", 0.05)) / projection_step,
        )
        objective = direct_semantic_field_loss(
            batch, sphere, velocity, target_velocity, (support,),
            step_size=projection_step,
            kinetic_weight=float(stage.get("kinetic_weight", 1.0e-3)),
            inactive_weight=float(stage.get("inactive_weight", 0.05)),
            semantic_speed_floor=float(stage.get("minimum_semantic_speed", 0.01)),
        )
        if not bool(torch.isfinite(objective.loss)):
            raise RuntimeError(f"non-finite direct semantic field loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        objective.loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), float(stage.get("grad_clip", 1.0)))
        optimizer.step()
        # LR schedule: linear warmup then hand off to cosine scheduler.
        if step < warmup_steps:
            scale = (step + 1) / warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = float(stage.get("lr", 2.0e-4)) * scale
        else:
            scheduler.step()
        duration = time.perf_counter() - started
        durations.append(duration)
        curr_error = float(objective.semantic_error.mean().detach())
        ema_error = curr_error if ema_error is None else (
            (1.0 - ema_alpha) * ema_error + ema_alpha * curr_error
        )
        record = {
            "step": step + 1,
            "loss": float(objective.loss.detach()),
            "semantic_error": curr_error,
            "ema_semantic_error": ema_error,
            "semantic_cosine": float(torch.nn.functional.cosine_similarity(
                objective.induced_velocity, objective.target_velocity, dim=1,
            ).mean().detach()),
            "semantic_target_norm": float(target_velocity.norm().detach()),
            "semantic_induced_norm": float(objective.induced_velocity.norm().detach()),
            "inactive_ratio": float(objective.inactive.mean().detach()),
            "kinetic": float(objective.kinetic.mean().detach()),
            "trust_scale": float(trust_scale.mean().detach()),
            "state_time": state_time,
            "endpoint_expected_reward": float(endpoint_flow.expected_reward),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": duration,
        }
        if (step + 1) % int(stage.get("log_every", 25)) == 0 or step == 0 or profile_only:
            curve.append(record)
            print(json.dumps(record), flush=True)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            out.mkdir(parents=True, exist_ok=True)
            payload = {
                "algorithm": "direct_semantic_simplex_field",
                "field": field.state_dict(),
                "field_config": asdict(field.cfg),
                "semantic_checkpoint": str(stage["semantic_checkpoint"]),
                "reference_checkpoint": str(stage["reference_checkpoint"]),
                "semantic_model_config": metric_payload["model_config"],
                "step": step + 1,
                "curve": curve,
                "training_complete": step + 1 == steps,
                "gt_inference": False,
                "explicit_pullback": False,
                "endpoint_assignment": False,
            }
            torch.save(payload, out / f"checkpoint_{step + 1:06d}.pt")
            torch.save(payload, out / "semantic_field.pt")
            # Save best checkpoint separately when EMA error improves.
            if ema_error is not None and ema_error < best_ema_error:
                best_ema_error = ema_error
                best_step = step + 1
                payload_best = dict(payload)
                payload_best["best_step"] = best_step
                payload_best["best_ema_error"] = best_ema_error
                torch.save(payload_best, out / "semantic_field_best.pt")
    summary = {
        "status": "profiled" if profile_only else "complete",
        "steps": steps,
        "final_semantic_error": curve[-1]["semantic_error"],
        "final_semantic_cosine": curve[-1]["semantic_cosine"],
        "best_ema_error": best_ema_error,
        "best_step": best_step,
        "step_p95_seconds": sorted(durations)[
            min(int(0.95 * len(durations)), len(durations) - 1)
        ],
        "output": None if profile_only else str(out),
    }
    if not profile_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_semantic_field(path: str | Path, device: torch.device | str):
    payload = torch.load(path, map_location=device, weights_only=False)
    field = DirectSemanticSimplexField(
        DirectSemanticFieldConfig(**payload["field_config"])
    ).to(device)
    field.load_state_dict(payload["field"])
    field.eval()
    return field, payload


__all__ = ["load_semantic_field", "train_semantic_field"]
