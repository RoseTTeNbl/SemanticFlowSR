"""Pretrain the y-blind semantic-to-simplex projector on local route banks."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ..data import endpoint_for_candidate, sample_sources
from ..executor import execute_hard_choice_batch
from ..geometry import sphere_bridge
from ..model import GraphTaskContext
from ..spec import build_graph_spec, pack_graphs
from .data_loading import load_training_caches
from .semantic_metric_training import load_semantic_metric
from .reference import load_reference_checkpoint
from .support_search import _decoder_fiber_key
from .semantic_refinement import (
    FiniteSemanticSupport,
    SemanticProjectorConfig,
    SemanticSimplexProjector,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
    semantic_projection_loss,
    trust_region_velocity,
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


def train_semantic_projector(cfg: dict, *, profile_only: bool = False) -> dict:
    seed, device, _root, caches = load_training_caches(cfg, allow_gt_bootstrap=True)
    stage = cfg.get("semantic_projector_stage", {})
    metric, metric_payload = load_semantic_metric(stage["semantic_checkpoint"], device)
    metric.requires_grad_(False)
    projector_cfg = dict(stage.get("model", {}))
    projector_cfg.setdefault("latent_dim", int(metric.cfg.embedding_dim))
    projector = SemanticSimplexProjector(SemanticProjectorConfig(**projector_cfg)).to(device)
    reference = load_reference_checkpoint(stage["reference_checkpoint"], device)
    projector.backbone.load_state_dict(reference.reference.state_dict(), strict=True)
    projector.backbone.requires_grad_(False)
    projector.backbone.eval()
    optimizer = torch.optim.AdamW(
        projector.parameters(), lr=float(stage.get("lr", 2.0e-4)),
        weight_decay=float(stage.get("weight_decay", 1.0e-4)),
    )
    steps = 2 if profile_only else int(stage.get("steps", 6000))
    generator = torch.Generator().manual_seed(seed + 1613)
    graph_cfg = cfg.get("graph", {})
    out = Path(stage.get(
        "results_root", "results/graph_flow/mainline/semantic_projector",
    )) / str(stage.get("run_tag", "semantic_projector"))
    checkpoint_every = max(int(stage.get("checkpoint_every", 500)), 1)
    curve = []
    durations = []
    usable = [
        cache for cache in caches
        if len(_candidate_pool(cache, _spec(cache, graph_cfg))) >= 2
    ]
    if not usable:
        raise ValueError("semantic projector has no multi-expression training banks")
    for step in range(steps):
        started = time.perf_counter()
        cache = usable[int(torch.randint(len(usable), (), generator=generator))]
        spec = _spec(cache, graph_cfg)
        pool = _candidate_pool(cache, spec)
        bank_size = min(int(stage.get("bank_size", 8)), len(pool))
        anchors = list(cache.bootstrap_family or ())
        if cache.bootstrap_candidate is not None:
            anchors.append(cache.bootstrap_candidate)
        anchor = anchors[step % len(anchors)] if anchors else None
        remaining = [
            item for item in pool
            if anchor is None or tuple(item.choices) != tuple(anchor.choices)
        ]
        fill = max(bank_size - (1 if anchor is not None else 0), 0)
        index = torch.randperm(len(remaining), generator=generator)[:fill]
        bank = ([] if anchor is None else [anchor]) + [remaining[int(item)] for item in index]
        choices = torch.tensor([item.choices for item in bank], dtype=torch.long)
        curves = execute_hard_choice_batch(
            spec, choices.to(device), cache.x[:, :spec.num_vars].to(device),
        )
        repeated_x = cache.x[:, :spec.num_vars].to(device).unsqueeze(0).expand(len(bank), -1, -1)
        with torch.no_grad():
            embeddings = metric(repeated_x, curves)
        current_index = int(torch.randint(len(bank), (), generator=generator))
        active = torch.zeros(len(bank), spec.num_rows, dtype=torch.bool)
        for candidate_index, candidate in enumerate(bank):
            active[candidate_index, list(candidate.active_rows)] = True
        support = FiniteSemanticSupport(
            choices=choices.to(device), active_rows=active.to(device), embeddings=embeddings,
            length_normalize=False,
        )
        source = sample_sources(spec, 1, generator)[0]
        current_atom, _ = endpoint_for_candidate(
            spec, source, bank[current_index], epsilon=float(stage.get("endpoint_epsilon", 0.2)),
        )
        batch = pack_graphs([spec], device=device)
        minimum_time = float(stage.get("minimum_state_time", 0.05))
        maximum_time = float(stage.get("maximum_state_time", 0.50))
        state_time = minimum_time + (maximum_time - minimum_time) * float(
            torch.rand((), generator=generator)
        )
        sphere, _bridge_velocity = sphere_bridge(
            batch, source.to(device), current_atom.to(device), state_time,
        )
        semantic_state, route_weight = finite_support_semantic_state(
            spec, sphere.square(), support,
        )
        rewards = torch.tensor(
            [item.fitted_r2 for item in bank], dtype=embeddings.dtype, device=device,
        ).clamp(-1.0, 1.0)
        beta_star = float(stage.get("beta_star", 8.0))
        endpoint_flow = semantic_reward_endpoint_flow(
            embeddings, route_weight.detach(), rewards,
            beta=state_time * beta_star, beta_rate=beta_star,
        )
        semantic_velocity = endpoint_flow.velocity
        context = GraphTaskContext.from_tasks(
            [cache.x], [cache.y], probe_count=int(projector.cfg.probe_count),
        ).to(device)
        edge_support = torch.zeros(spec.num_edges, dtype=torch.bool)
        for candidate in bank:
            for row in candidate.active_rows:
                edge_support[int(spec.row_ptr[row]) + int(candidate.choices[row])] = True
        projection_step = float(stage.get("projection_step", 0.05))
        raw_velocity = projector.forward_sphere(
            batch, sphere, context, semantic_velocity.unsqueeze(0), state_time,
            edge_support=(edge_support,),
            semantic_supports=(support,),
        )
        velocity, trust_scale = trust_region_velocity(
            batch, sphere, raw_velocity,
            radius=float(stage.get("trust_radius", 0.05)) / projection_step,
        )
        objective = semantic_projection_loss(
            batch, sphere, velocity, semantic_velocity.unsqueeze(0), (support,),
            step_size=projection_step,
            kinetic_weight=float(stage.get("kinetic_weight", 1.0e-3)),
        )
        finite = {
            "embeddings": bool(torch.isfinite(embeddings).all()),
            "semantic_state": bool(torch.isfinite(semantic_state).all()),
            "semantic_velocity": bool(torch.isfinite(semantic_velocity).all()),
            "raw_velocity": bool(torch.isfinite(raw_velocity).all()),
            "velocity": bool(torch.isfinite(velocity).all()),
            "objective": bool(torch.isfinite(objective.loss)),
        }
        if not all(finite.values()):
            raise RuntimeError(
                f"non-finite semantic projector state at step {step + 1}: {finite}"
            )
        optimizer.zero_grad(set_to_none=True)
        objective.loss.backward()
        bad_gradients = [
            name for name, parameter in projector.named_parameters()
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
        ]
        if bad_gradients:
            raise RuntimeError(
                f"non-finite semantic projector gradients at step {step + 1}: "
                + ", ".join(bad_gradients[:12])
            )
        torch.nn.utils.clip_grad_norm_(projector.parameters(), float(stage.get("grad_clip", 1.0)))
        optimizer.step()
        duration = time.perf_counter() - started
        durations.append(duration)
        if step % max(int(stage.get("log_every", 50)), 1) == 0 or step + 1 == steps:
            record = {
                "step": step + 1,
                "loss": float(objective.loss.detach()),
                "semantic_error": float(objective.semantic_error.mean().detach()),
                "kinetic": float(objective.kinetic.mean().detach()),
                "trust_scale": float(trust_scale.mean().detach()),
                "semantic_target_norm": float(semantic_velocity.norm().detach()),
                "state_time": state_time,
                "endpoint_beta": state_time * beta_star,
                "endpoint_expected_reward": float(endpoint_flow.expected_reward),
                "seconds": duration,
            }
            curve.append(record); print(json.dumps(record), flush=True)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            out.mkdir(parents=True, exist_ok=True)
            payload = {
                "algorithm": "semantic_metric_simplex_flow",
                "projector": projector.state_dict(),
                "projector_config": asdict(projector.cfg),
                "semantic_checkpoint": str(stage["semantic_checkpoint"]),
                "reference_checkpoint": str(stage["reference_checkpoint"]),
                "semantic_model_config": metric_payload["model_config"],
                "step": step + 1,
                "curve": curve,
                "training_complete": step + 1 == steps,
                "gt_inference": False,
            }
            torch.save(payload, out / f"checkpoint_{step + 1:06d}.pt")
            torch.save(payload, out / "semantic_projector.pt")
    summary = {
        "status": "profiled" if profile_only else "complete",
        "steps": steps,
        "final_semantic_error": curve[-1]["semantic_error"],
        "step_p95_seconds": sorted(durations)[min(int(0.95 * len(durations)), len(durations) - 1)],
        "output": None if profile_only else str(out),
    }
    if not profile_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_semantic_projector(
    path: str | Path,
    device: torch.device | str,
    *,
    residual_fraction: float | None = None,
):
    payload = torch.load(path, map_location=device, weights_only=False)
    model_config = dict(payload["projector_config"])
    if residual_fraction is not None:
        model_config["residual_fraction"] = float(residual_fraction)
    model = SemanticSimplexProjector(SemanticProjectorConfig(**model_config)).to(device)
    model.load_state_dict(payload["projector"])
    model.eval()
    return model, payload


__all__ = ["load_semantic_projector", "train_semantic_projector"]
