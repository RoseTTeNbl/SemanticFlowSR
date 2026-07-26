"""On-policy semantic-consistent reference field.

This is the small reference branch used to test the intended theory.  A
finite bank of complete expressions supplies fixed semantic endpoint
embeddings and a reward-tilted endpoint law.  The model is still a single
simplex velocity field.  It is trained on states visited by that same field:

    q --v_theta--> q'       and       Phi(q') - Phi(q) ~= dt * u_sem.

There is deliberately no Jacobian inverse, endpoint route target, route id,
or second velocity field in this module.  Complete-route likelihood is used
only to evaluate the finite semantic chart Phi, so equivalent decoder fibers
remain aggregated rather than being treated as independent edge labels.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import torch

from ..data import (
    endpoint_for_candidate,
    evaluate_candidate,
    sample_grammar_sources,
)
from ..executor import GraphState, decode_choices, decode_graph, execute_hard_choice_batch
from ..geometry import (
    causal_sphere_bridge,
    probability_to_sphere,
    sphere_rk2_step,
    sphere_to_probability,
)
from ..model import GraphTaskContext, GraphVelocityConfig
from ..spec import build_graph_spec, pack_graphs, segment_sum, uniform_edge_prob
from .data_loading import load_task_caches
from .endpoint_population import ess_controlled_gibbs_law
from .endpoint_population import compile_endpoint_family, load_endpoint_cache
from .reference import (
    ConditionalReferenceField,
    load_reference_checkpoint,
    rollout_task_endpoint,
    sha256_file,
)
from .semantic_metric_training import load_semantic_metric
from .semantic_refinement import (
    coherent_semantic_departure_score,
    FiniteSemanticSupport,
    finite_support_semantic_state,
    support_edge_consequence_features,
)
from .support_search import (
    _decoder_fiber_key,
    batch_affine_fitted_r2,
    expand_support_by_semantic_composition,
    search_fast_gp_endpoint_family,
    search_analytic_endpoint_family,
    semantic_diversity_select,
)


def _spec(cache, graph_cfg: dict):
    kwargs = {
        "num_layers": graph_cfg.get("num_layers"),
        "template": str(graph_cfg.get("template", "legacy")),
        "budget": graph_cfg.get("budget"),
        "num_coefficients": graph_cfg.get("num_coefficients"),
    }
    if graph_cfg.get("primitives"):
        kwargs["primitives"] = tuple(graph_cfg["primitives"])
    return build_graph_spec(cache.num_vars, **kwargs)


def _pool(
    cache, spec, minimum_r2: float, max_modes: int,
    *, extra_candidates=(), include_bootstrap: bool = True,
    include_cached: bool = True,
):
    """Build a deterministic complete-route bank and merge decoder fibers."""
    values = (list(cache.candidates) if include_cached else []) + list(extra_candidates)
    if include_bootstrap:
        values.extend(cache.bootstrap_family or ())
    if include_bootstrap and cache.bootstrap_candidate is not None:
        values.append(cache.bootstrap_candidate)
    fibers = {}
    for item in values:
        if not item.valid or float(item.fitted_r2) < float(minimum_r2):
            continue
        key = _decoder_fiber_key(spec, item.choices)
        previous = fibers.get(key)
        if previous is None or float(item.fitted_r2) > float(previous.fitted_r2):
            fibers[key] = item
    ordered = sorted(fibers.values(), key=lambda item: float(item.fitted_r2))
    count = max(int(max_modes), 1)
    if len(ordered) <= count:
        return ordered
    # The semantic chart must contain a quality gradient. Keeping only the top
    # family makes all embeddings equivalent and annihilates the latent flow.
    indices = torch.linspace(0, len(ordered) - 1, count).round().long().unique()
    return [ordered[int(index)] for index in indices]


@torch.no_grad()
def _candidate_embeddings(cache, spec, candidates, semantic_encoder, device):
    choices = torch.tensor([item.choices for item in candidates], dtype=torch.long, device=device)
    x = cache.x[:, : spec.num_vars].to(device).unsqueeze(0).expand(len(candidates), -1, -1)
    curves = execute_hard_choice_batch(spec, choices, x[0])
    if semantic_encoder is None:
        # A deterministic affine-invariant fallback.  The promoted run uses
        # the held-out metric encoder, but this keeps the reference branch
        # runnable for an isolated geometry audit.
        centered = curves - curves.mean(dim=1, keepdim=True)
        scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
        return (centered / scale).cpu()
    mask = torch.ones(curves.shape, dtype=torch.bool, device=device)
    return semantic_encoder(x, curves, mask).detach().cpu()


@torch.no_grad()
def _analytic_target_embedding(cache, spec, semantic_encoder, device):
    """Embed the observed target in exactly the candidate semantic chart."""
    values = cache.y.to(device).flatten().unsqueeze(0)
    if semantic_encoder is None:
        centered = values - values.mean(dim=1, keepdim=True)
        scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
        return (centered / scale)[0].cpu()
    x = cache.x[:, : spec.num_vars].to(device).unsqueeze(0)
    mask = torch.ones(values.shape, dtype=torch.bool, device=device)
    return semantic_encoder(x, values, mask)[0].detach().cpu()


def _sample_mc_semantic_support(
    cache, spec, probability, semantic_encoder, device, *, samples: int,
    generator: torch.Generator,
) -> FiniteSemanticSupport:
    """Sample a local hard-route chart whose current weights are exactly uniform.

    The stored log base measure cancels each sampled route's current likelihood.
    Re-evaluating the same chart at a nearby state therefore gives the local
    importance ratio p_new(C) / p_current(C), which keeps the finite-step
    exchange objective differentiable without assigning semantics to a soft DAG.
    """
    value = torch.as_tensor(probability, dtype=torch.float32).flatten().cpu()
    count = max(int(samples), 1)
    choices = torch.empty((count, spec.num_rows), dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end].clamp_min(1.0e-12)
        local = local / local.sum()
        choices[:, row] = torch.multinomial(
            local.expand(count, -1), 1, replacement=True, generator=generator,
        ).squeeze(1)
    active = torch.zeros((count, spec.num_rows), dtype=torch.bool)
    for index, raw in enumerate(choices.tolist()):
        decoded = decode_choices(spec, raw)
        if decoded.active_rows:
            active[index, torch.as_tensor(decoded.active_rows, dtype=torch.long)] = True
    x = cache.x[:, : spec.num_vars].to(device)
    curves = execute_hard_choice_batch(spec, choices.to(device), x)
    if semantic_encoder is None:
        centered = curves - curves.mean(dim=1, keepdim=True)
        scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
        embeddings = centered / scale
    else:
        mask = torch.ones(curves.shape, dtype=torch.bool, device=device)
        embeddings = semantic_encoder(
            x.unsqueeze(0).expand(count, -1, -1), curves, mask,
        )
    row_begin = spec.row_ptr[:-1].long()
    selected = row_begin.unsqueeze(0) + choices
    selected_probability = value[selected].clamp_min(1.0e-30)
    log_mass = torch.where(
        active, selected_probability.log(), torch.zeros_like(selected_probability),
    ).sum(dim=1)
    length_normalize = False
    return FiniteSemanticSupport(
        choices=choices,
        active_rows=active,
        embeddings=embeddings.detach().cpu(),
        base_weights=None,
        length_normalize=length_normalize,
        base_log_weights=(-log_mass).detach(),
    )


def _mc_supports_for_packed_state(
    batch, sphere, caches, semantic_encoder, device, *, samples: int,
    generator: torch.Generator,
):
    probability = sphere_to_probability(batch, sphere).detach().cpu()
    supports = []
    for graph, cache in enumerate(caches):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        supports.append(_sample_mc_semantic_support(
            cache, batch.specs[graph], probability[begin:end], semantic_encoder, device,
            samples=int(samples), generator=generator,
        ))
    return supports


def _support_for_task(
    cache, spec, semantic_encoder, device, stage, *, solver_payload=None,
    proposal_candidates=(), gp_candidates=(), gp_diagnostics=None,
    support_source=None,
):
    support_source = str(
        support_source or stage.get("support_source", "bootstrap")
    )
    solver_family = ()
    if solver_payload is not None:
        solver_family = compile_endpoint_family(
            spec, solver_payload, cache.x, cache.y,
            minimum_r2=float(stage.get("minimum_target_r2", 0.80)),
            max_modes=int(stage.get("solver_max_modes", 4)),
        )
    use_semantic_diversity = bool(stage.get("semantic_diversity_bank", False))
    preselection_modes = int(stage.get(
        "semantic_preselection_modes",
        max(int(stage.get("max_support_modes", 8)) * 4, 32),
    ))
    candidates = _pool(
        cache, spec,
        float(stage.get("minimum_chart_r2", -1.0)),
        preselection_modes if use_semantic_diversity else int(stage.get("max_support_modes", 8)),
        extra_candidates=(
            tuple(solver_family) + tuple(proposal_candidates) + tuple(gp_candidates)
        ),
        include_bootstrap=(support_source in {"bootstrap", "bootstrap_gp"}),
        include_cached=(support_source not in {
            "reference_cem", "reference_cem_gp", "bootstrap_gp",
        }),
    )
    if (
        not candidates
        or (
            str(stage.get("target_mode", "endpoint_law")) == "endpoint_law"
            and max(float(item.fitted_r2) for item in candidates)
            < float(stage.get("minimum_target_r2", 0.80))
        )
    ):
        return None, None
    initial_support_best = max(float(item.fitted_r2) for item in candidates)
    expansion = None
    if bool(stage.get("semantic_support_expansion", False)):
        expansion = expand_support_by_semantic_composition(
            spec, candidates, cache.x, cache.y, device,
            seed_count=int(stage.get("composition_seed_count", 6)),
            variants_per_expression=int(stage.get("composition_variants", 2)),
            maximum_generated=int(stage.get("composition_maximum_generated", 512)),
            keep_generated=int(stage.get("composition_keep_generated", 32)),
        )
        candidates = list(expansion.candidates)
        # Preserve a quality gradient for the semantic endpoint law instead of
        # retaining only near-duplicate winners.
        candidates.sort(key=lambda item: float(item.fitted_r2))
        count = max(int(stage.get("max_support_modes", 8)), 1)
        if len(candidates) > count:
            indices = torch.linspace(0, len(candidates) - 1, count).round().long().unique()
            candidates = [candidates[int(index)] for index in indices]
    analytic_target = _analytic_target_embedding(
        cache, spec, semantic_encoder, device,
    )
    embeddings = _candidate_embeddings(cache, spec, candidates, semantic_encoder, device)
    preselection_count = len(candidates)
    if use_semantic_diversity:
        selected = semantic_diversity_select(
            embeddings,
            count=int(stage.get("max_support_modes", 32)),
            cosine_threshold=float(stage.get("semantic_diversity_cosine_threshold", 0.95)),
            anchor=analytic_target,
        )
        candidates = [candidates[int(index)] for index in selected.tolist()]
        embeddings = embeddings[selected]
    if not candidates:
        return None, None
    choices = torch.tensor([item.choices for item in candidates], dtype=torch.long)
    _reward_curves, diagnostic_r2 = batch_affine_fitted_r2(
        spec, choices, cache.x, cache.y, device,
    )
    reward = diagnostic_r2.detach().cpu().double()
    initial_support_best = float(reward.max())
    law = ess_controlled_gibbs_law(
        reward,
        target_ess_ratio=float(stage.get("target_ess_ratio", 0.60)),
        beta_max=float(stage.get("beta_max", 32.0)),
    )
    active = torch.zeros((len(candidates), spec.num_rows), dtype=torch.bool)
    for route_index, item in enumerate(candidates):
        if item.active_rows:
            active[route_index, torch.as_tensor(item.active_rows, dtype=torch.long)] = True
    length_normalize = bool(stage.get("support_length_normalize", False))
    support = FiniteSemanticSupport(
        choices=choices,
        active_rows=active,
        embeddings=embeddings,
        # Phi is the pushforward of the current simplex law. Reward belongs to
        # the endpoint target law below, not to the chart's reference measure.
        base_weights=torch.ones(len(candidates), dtype=torch.float32) / len(candidates),
        length_normalize=length_normalize,
    )
    target = (law.probability.float().unsqueeze(1) * embeddings).sum(dim=0)
    gp_keys = {
        _decoder_fiber_key(spec, item.choices) for item in gp_candidates
    }
    proposal_keys = {
        _decoder_fiber_key(spec, item.choices) for item in proposal_candidates
    }
    selected_keys = [_decoder_fiber_key(spec, item.choices) for item in candidates]
    source_counts = {
        "gp": sum(key in gp_keys for key in selected_keys),
        "reference_cem": sum(key in proposal_keys and key not in gp_keys for key in selected_keys),
        "other": sum(key not in gp_keys and key not in proposal_keys for key in selected_keys),
    }
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centered.float()) if len(centered) > 1 else torch.zeros(1)
    energy = singular.square()
    normalized_energy = energy / energy.sum().clamp_min(1.0e-12)
    semantic_effective_rank = float(
        torch.exp(-(normalized_energy * normalized_energy.clamp_min(1.0e-12).log()).sum())
    )
    direction = analytic_target.float() - embeddings.mean(dim=0).float()
    if float(direction.norm()) > 1.0e-8 and bool((singular > 1.0e-6).any()):
        _u, _s, vh = torch.linalg.svd(centered.float(), full_matrices=False)
        rank = int((_s > 1.0e-6 * _s.max().clamp_min(1.0e-12)).sum())
        basis = vh[:rank].transpose(0, 1)
        projection = basis @ (basis.transpose(0, 1) @ direction)
        target_span_ceiling = float(projection.norm() / direction.norm())
    else:
        target_span_ceiling = 0.0
    uniform_probability = uniform_edge_prob(spec)
    local_mean, local_weight = finite_support_semantic_state(
        spec, uniform_probability, support,
    )
    local_centered = embeddings.float() - local_mean.float().unsqueeze(0)
    local_matrix = local_weight.float().sqrt().unsqueeze(1) * local_centered
    local_singular = (
        torch.linalg.svdvals(local_matrix)
        if len(local_matrix) > 1 else torch.zeros(1)
    )
    local_energy = local_singular.square()
    local_energy_probability = local_energy / local_energy.sum().clamp_min(1.0e-12)
    local_effective_rank = float(torch.exp(-(
        local_energy_probability
        * local_energy_probability.clamp_min(1.0e-12).log()
    ).sum()))
    local_direction = analytic_target.float() - local_mean.float()
    if float(local_direction.norm()) > 1.0e-8 and bool((local_singular > 1.0e-6).any()):
        _u, local_values, local_vh = torch.linalg.svd(local_matrix, full_matrices=False)
        cutoff = float(stage.get("weighted_span_relative_cutoff", 1.0e-3))
        local_rank = int((
            local_values > cutoff * local_values.max().clamp_min(1.0e-12)
        ).sum())
        local_basis = local_vh[:local_rank].transpose(0, 1)
        local_projection = local_basis @ (
            local_basis.transpose(0, 1) @ local_direction
        )
        weighted_target_span_ceiling = float(
            local_projection.norm() / local_direction.norm()
        )
    else:
        weighted_target_span_ceiling = 0.0
    return support, {
        "candidates": candidates,
        "target": target,
        "analytic_target": analytic_target,
        "target_embeddings": embeddings,
        "target_probability": law.probability.float(),
        "reward": reward.float(),
        "candidate_r2": diagnostic_r2.detach().cpu().float(),
        "ess_ratio": float(law.ess_ratio),
        "semantic_dispersion": float(
            (embeddings - embeddings.mean(dim=0, keepdim=True)).square().mean().sqrt()
        ),
        "semantic_effective_rank": semantic_effective_rank,
        "target_span_ceiling": target_span_ceiling,
        "weighted_target_span_ceiling": weighted_target_span_ceiling,
        "weighted_semantic_effective_rank": local_effective_rank,
        "uniform_bank_ess": float(local_weight.square().sum().clamp_min(1.0e-12).reciprocal()),
        "support_length_normalize": length_normalize,
        "bank_preselection_count": int(preselection_count),
        "bank_selected_count": len(candidates),
        "bank_source_counts": source_counts,
        "gp_diagnostics": dict(gp_diagnostics or {}),
        "bridge_candidates": tuple(
            item for item in (cache.bootstrap_family or ())
            if item.valid and float(item.fitted_r2) >= float(
                stage.get("bridge_minimum_r2", 0.90)
            )
        ),
        "initial_support_best_r2": float(initial_support_best),
        "expanded_support_best_r2": float(
            expansion.expanded_best_r2 if expansion is not None else initial_support_best
        ),
        "support_expansion_generated": int(
            expansion.generated_count if expansion is not None else 0
        ),
        "support_expansion_evaluated": int(
            expansion.evaluated_count if expansion is not None else 0
        ),
        "support_expansion_improving_fibers": int(
            expansion.improving_fibers if expansion is not None else 0
        ),
    }


def _context(cache, model, device):
    return GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=int(model.cfg.probe_count),
    ).to(device)


def _packed_support_features(
    batch, sphere, supports, targets, t: float,
    *, departure_until: float = 0.25, departure_gain: float = 8.0,
    semantic_step: float = 0.125,
):
    probability = sphere_to_probability(batch, sphere)
    packed = []
    for graph, (support, target) in enumerate(zip(supports, targets)):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        local_probability = probability[begin:end]
        phi = finite_support_semantic_state(
            batch.specs[graph], local_probability, support,
        )[0]
        semantic_velocity = (
            target.to(phi) - phi
        ) / max(1.0 - float(t), 0.05)
        local = support_edge_consequence_features(
            batch.specs[graph], local_probability, support, semantic_velocity,
            include_mirror_score=True,
        )
        departure = coherent_semantic_departure_score(
            batch.specs[graph], local_probability, support, semantic_velocity,
        )
        enabled = float(t) < float(departure_until) and departure.available
        departure_score = torch.zeros_like(local_probability)
        if enabled:
            # This is a finite source-warming operation, deliberately kept
            # outside the later local latent-flow matching interval.
            departure_score = float(departure_gain) * departure.score
        packed.append(torch.cat([local, departure_score.unsqueeze(1)], dim=1))
    return torch.cat(packed, dim=0)


def _semantic_target_norms(batch, sphere, supports, targets, t: float) -> torch.Tensor:
    probability = sphere_to_probability(batch, sphere)
    norms = []
    for graph, (support, target) in enumerate(zip(supports, targets)):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        phi = finite_support_semantic_state(
            batch.specs[graph], probability[begin:end], support,
        )[0]
        velocity = (target.to(phi) - phi) / max(1.0 - float(t), 0.05)
        norms.append(velocity.norm())
    return torch.stack(norms)


def _analytic_bank_gate_stats(
    batch, sphere, supports, targets, t: float, *, minimum_ess_fraction: float,
    minimum_semantic_variance: float, target_norm_min: float,
):
    probability = sphere_to_probability(batch, sphere).detach()
    target_norms, ess_values, semantic_variances, masks = [], [], [], []
    for graph, (support, target) in enumerate(zip(supports, targets)):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        phi, weight = finite_support_semantic_state(
            batch.specs[graph], probability[begin:end].float(), support,
        )
        embedding = support.embeddings.to(phi)
        centered = embedding - phi.unsqueeze(0)
        target_velocity = (target.to(phi) - phi) / max(1.0 - float(t), 0.05)
        ess = weight.square().sum().clamp_min(1.0e-12).reciprocal()
        # Use the covariance trace, not the per-coordinate mean. Semantic
        # embeddings are approximately unit-normalized, so the coordinate
        # mean is bounded by 1 / latent_dim and makes a dimension-independent
        # threshold impossible to satisfy (for r=128, 0.01 was unreachable).
        semantic_variance = (
            weight[:, None] * centered.square()
        ).sum()
        minimum_ess = float(minimum_ess_fraction) * len(weight)
        enabled = bool(
            float(target_velocity.norm()) >= float(target_norm_min)
            and float(ess) >= minimum_ess
            and float(semantic_variance) >= float(minimum_semantic_variance)
        )
        target_norms.append(target_velocity.norm())
        ess_values.append(ess)
        semantic_variances.append(semantic_variance)
        masks.append(enabled)
    return (
        torch.stack(target_norms),
        torch.stack(ess_values),
        torch.stack(semantic_variances),
        torch.tensor(masks, dtype=torch.bool, device=sphere.device),
    )


def _batched_analytic_exchange_objective(
    batch, supports, targets, sphere, velocity, *, remaining_time: float,
    inactive_weight: float, exchange_mask: torch.Tensor,
    route_log_rate_clip: float, minimum_log_rate_variance: float,
):
    """Exact Theorem-6 pushforward for the finite bank semantic chart."""
    probability = sphere_to_probability(batch, sphere).float()
    probability_velocity = (2.0 * sphere.float() * velocity.float())
    losses, cosines, errors, target_norms, log_rate_variances = [], [], [], [], []
    final_mask = exchange_mask.clone()
    for graph, (support, target) in enumerate(zip(supports, targets)):
        begin = int(batch.graph_edge_ptr[graph])
        end = int(batch.graph_edge_ptr[graph + 1])
        spec = batch.specs[graph]
        local_probability = probability[begin:end]
        local_velocity = probability_velocity[begin:end]
        phi, weight = finite_support_semantic_state(
            spec, local_probability, support,
        )
        embedding = support.embeddings.to(phi)
        centered = embedding - phi.unsqueeze(0)
        choices = support.choices.to(local_probability.device)
        active = support.active_rows.to(local_probability.device)
        row_begin = spec.row_ptr[:-1].to(local_probability.device).long()
        selected = row_begin.unsqueeze(0) + choices
        route_log_rate = torch.where(
            active,
            local_velocity[selected] / local_probability[selected].clamp_min(1.0e-8),
            torch.zeros_like(local_probability[selected]),
        ).sum(dim=1)
        if bool(support.length_normalize):
            route_log_rate = route_log_rate / active.sum(dim=1).to(
                route_log_rate.dtype
            ).clamp_min(1.0)
        route_log_rate = route_log_rate.clamp(
            -float(route_log_rate_clip), float(route_log_rate_clip),
        )
        mean_rate = (weight * route_log_rate).sum()
        centered_rate = route_log_rate - mean_rate
        log_rate_variance = (weight * centered_rate.square()).sum()
        induced = (
            weight[:, None] * centered * centered_rate[:, None]
        ).sum(dim=0)
        target_velocity = (
            target.to(phi) - phi
        ) / max(float(remaining_time), 0.05)
        cosine = torch.nn.functional.cosine_similarity(
            induced.unsqueeze(0), target_velocity.unsqueeze(0), dim=1, eps=1.0e-8,
        )[0]
        error = (
            (induced - target_velocity).norm()
            / target_velocity.norm().clamp_min(1.0e-8)
        )
        enabled = bool(exchange_mask[graph]) and bool(
            float(log_rate_variance.detach()) >= float(minimum_log_rate_variance)
        )
        final_mask[graph] = enabled
        if enabled:
            scale = target_velocity.square().mean().sqrt().detach().clamp_min(0.05)
            local_loss = (induced - target_velocity).square().mean() / scale.square()
            if float(inactive_weight) > 0.0:
                active_union = support.active_rows.any(dim=0).to(velocity.device)
                local_row = spec.edge_row.to(velocity.device)
                inactive_edge = ~active_union[local_row]
                if bool(inactive_edge.any()):
                    local_loss = local_loss + float(inactive_weight) * velocity[
                        begin:end
                    ][inactive_edge].square().mean()
            losses.append(local_loss)
        cosines.append(cosine)
        errors.append(error)
        target_norms.append(target_velocity.norm())
        log_rate_variances.append(log_rate_variance)
    return (
        torch.stack(losses).mean() if losses else velocity.square().sum() * 0.0,
        torch.stack(cosines),
        torch.stack(errors),
        torch.stack(target_norms),
        torch.stack(log_rate_variances),
        final_mask.float().mean(),
        final_mask,
    )


def _masked_bridge_objective(
    batch, prediction, target, active_rows, graph_mask, *, inactive_weight: float,
):
    """Bridge stabilizer evaluated only on graphs sampled from bridge states."""
    selected_graph = torch.as_tensor(
        graph_mask, dtype=torch.bool, device=prediction.device,
    )
    if not bool(selected_graph.any()):
        return prediction.square().sum() * 0.0
    row_selected = selected_graph[batch.row_graph]
    active = torch.as_tensor(active_rows, dtype=torch.bool, device=prediction.device)
    row_error = segment_sum(
        4.0 * (prediction - target).square(), batch.edge_row, batch.num_rows,
    )
    active_mask = row_selected & active
    inactive_mask = row_selected & (~active)
    active_sum = segment_sum(
        row_error * active_mask, batch.row_graph, batch.num_graphs,
    )
    active_count = segment_sum(
        active_mask.to(row_error.dtype), batch.row_graph, batch.num_graphs,
    ).clamp_min(1.0)
    inactive_sum = segment_sum(
        row_error * inactive_mask, batch.row_graph, batch.num_graphs,
    )
    inactive_count = segment_sum(
        inactive_mask.to(row_error.dtype), batch.row_graph, batch.num_graphs,
    ).clamp_min(1.0)
    per_graph = active_sum / active_count + float(inactive_weight) * inactive_sum / inactive_count
    return per_graph[selected_graph].mean()


def _deterministic_bridge_candidate(family, *, task_id: str, step: int, block: int):
    """Keep each task's endpoint assignment fixed over a training block."""
    if not family:
        return None
    block_index = int(step) // max(int(block), 1)
    key = sum((index + 1) * ord(char) for index, char in enumerate(str(task_id)))
    return family[(key + block_index) % len(family)]


@torch.no_grad()
def _roll_to_time(
    model, batch, context, sphere, target_time: float, steps: int,
    *, supports=None, targets=None,
    departure_until: float = 0.25, departure_gain: float = 8.0,
    semantic_step: float = 0.125,
    residual_cap: float | None = None,
    target_norm_min: float = 0.0,
):
    if target_time <= 0.0:
        return sphere
    count = max(1, int(round(float(steps) * float(target_time))))
    dt = float(target_time) / count
    state = sphere
    for index in range(count):
        def velocity_fn(value, tt):
            features = None
            if supports is not None and targets is not None:
                features = _packed_support_features(
                    batch, value, supports, targets, float(tt),
                    departure_until=departure_until,
                    departure_gain=departure_gain,
                    semantic_step=semantic_step,
                )
                target_norm = _semantic_target_norms(
                    batch, value, supports, targets, float(tt),
                )
                correction_mask = target_norm >= float(target_norm_min)
            else:
                correction_mask = None
            return model.forward_sphere(
                batch, value, context, tt, correction_features=features,
                residual_cap=residual_cap,
                correction_graph_mask=correction_mask,
            )
        state = sphere_rk2_step(
            batch, state, velocity_fn,
            index * dt, dt,
        )
    return state


def _finite_semantic_velocity(
    batch, support, state, next_state, dt, target, remaining_time,
):
    q = sphere_to_probability(batch, state)
    q_next = sphere_to_probability(batch, next_state)
    phi = finite_support_semantic_state(batch.specs[0], q, support)[0]
    phi_next = finite_support_semantic_state(batch.specs[0], q_next, support)[0]
    induced = (phi_next - phi) / float(dt)
    target_velocity = (target - phi) / max(float(remaining_time), 0.05)
    return phi, induced, target_velocity


def _batched_semantic_objective(
    batch,
    supports,
    targets,
    state,
    next_state,
    velocity,
    *,
    dt: float,
    remaining_time: float,
    inactive_weight: float,
    exchange_mask: torch.Tensor | None = None,
):
    """Evaluate independent finite charts after one packed field update."""
    probability = sphere_to_probability(batch, state)
    next_probability = sphere_to_probability(batch, next_state)
    losses = []
    cosines = []
    errors = []
    target_norms = []
    for graph, (support, target) in enumerate(zip(supports, targets)):
        edge_begin = int(batch.graph_edge_ptr[graph])
        edge_end = int(batch.graph_edge_ptr[graph + 1])
        local_probability = probability[edge_begin:edge_end]
        local_next = next_probability[edge_begin:edge_end]
        phi = finite_support_semantic_state(
            batch.specs[graph], local_probability, support,
        )[0]
        phi_next = finite_support_semantic_state(
            batch.specs[graph], local_next, support,
        )[0]
        induced = (phi_next - phi) / float(dt)
        target_velocity = (
            target.to(induced) - phi
        ) / max(float(remaining_time), 0.05)
        scale = target_velocity.square().mean().sqrt().detach().clamp_min(0.05)
        local_loss = (induced - target_velocity).square().mean() / scale.square()
        if float(inactive_weight) > 0.0:
            active_union = support.active_rows.any(dim=0).to(velocity.device)
            local_row = batch.specs[graph].edge_row.to(velocity.device)
            inactive_edge = ~active_union[local_row]
            if bool(inactive_edge.any()):
                local_loss = local_loss + float(inactive_weight) * velocity[
                    edge_begin:edge_end
                ][inactive_edge].square().mean()
        enabled = exchange_mask is None or bool(exchange_mask[graph])
        if enabled:
            losses.append(local_loss)
        cosines.append(torch.nn.functional.cosine_similarity(
            induced, target_velocity, dim=0, eps=1.0e-8,
        ))
        errors.append(
            (induced - target_velocity).norm()
            / target_velocity.norm().clamp_min(1.0e-8)
        )
        target_norms.append(target_velocity.norm())
    return (
        (
            torch.stack(losses).mean()
            if losses else velocity.square().sum() * 0.0
        ),
        torch.stack(cosines),
        torch.stack(errors),
        torch.stack(target_norms),
        torch.tensor(
            1.0 if exchange_mask is None else float(exchange_mask.float().mean()),
            device=velocity.device,
        ),
    )


@torch.no_grad()
def _task_eval(
    model, cache, spec, support, device, particles, ode_steps,
    *, target=None, target_probability=None,
    support_best_r2: float | None = None,
    initial_support_best_r2: float | None = None,
    support_expansion_generated: int = 0,
    support_expansion_improving_fibers: int = 0,
    departure_until: float = 0.25, departure_gain: float = 8.0,
    semantic_step: float = 0.125,
    residual_cap: float | None = None,
    target_norm_min: float = 0.0,
    phi_estimator: str = "bank",
    mc_samples: int = 8,
    semantic_encoder=None,
):
    generator = torch.Generator().manual_seed(17041 + int(cache.num_vars) * 997)
    source = sample_grammar_sources(spec, int(particles), generator)
    batch = pack_graphs([spec] * len(source), device=device)
    sphere = probability_to_sphere(batch, source.flatten().to(device))

    def _state_diagnostics(current_sphere, previous_states):
        """Per-t evaluation curve: latent tracking + bank/state statistics."""
        probability = sphere_to_probability(batch, current_sphere)
        states = []
        ess = []
        dominant = []
        row_entropy = []
        for index in range(len(source)):
            begin = index * spec.num_edges
            end = begin + spec.num_edges
            local = probability[begin:end]
            state, weight = finite_support_semantic_state(spec, local, support)
            states.append(state.detach().float().cpu())
            ess.append(float(1.0 / weight.square().sum().clamp_min(1.0e-30)))
            dominant.append(float(weight.max()))
            entropies = []
            for row in range(spec.num_rows):
                row_begin = int(spec.row_ptr[row])
                row_end = int(spec.row_ptr[row + 1])
                mass = local[row_begin:row_end].clamp_min(1.0e-12)
                entropies.append(float(-(mass * mass.log()).sum()))
            row_entropy.append(sum(entropies) / max(len(entropies), 1))
        record = {
            "bank_ess_mean": sum(ess) / len(ess),
            "dominant_fiber_mass_mean": sum(dominant) / len(dominant),
            "dominant_fiber_mass_over_half_fraction": (
                sum(value > 0.5 for value in dominant) / len(dominant)
            ),
            "row_entropy_mean": sum(row_entropy) / len(row_entropy),
        }
        if target is not None:
            distances = []
            cosines = []
            for index, state in enumerate(states):
                goal = torch.as_tensor(particle_targets[index]).float().flatten()
                distances.append(float((goal - state).norm()))
                if previous_states is not None:
                    motion = state - previous_states[index]
                    direction = goal - previous_states[index]
                    cosines.append(float(
                        (motion * direction).sum()
                        / (motion.norm() * direction.norm()).clamp_min(1.0e-8)
                    ))
            record["latent_target_distance_mean"] = sum(distances) / len(distances)
            if cosines:
                record["latent_step_cosine_mean"] = sum(cosines) / len(cosines)
        return record, states
    context = GraphTaskContext.from_tasks(
        [cache.x] * len(source), [cache.y] * len(source),
        probe_count=int(model.cfg.probe_count),
    ).to(device)
    if target is not None and target_probability is not None:
        selected = torch.multinomial(
            torch.as_tensor(target_probability, dtype=torch.float32),
            len(source), replacement=True, generator=generator,
        )
        particle_targets = [target[int(index)] for index in selected.tolist()]
    elif target is not None and torch.as_tensor(target).ndim == 2:
        particle_targets = [target[index % len(target)] for index in range(len(source))]
    else:
        particle_targets = [target] * len(source)
    initial_record, previous_states = _state_diagnostics(sphere, None)
    trajectory = [{"t": 0.0, **initial_record}]
    for index in range(int(ode_steps)):
        step_supports = [support] * len(source)
        if phi_estimator == "mc":
            step_supports = _mc_supports_for_packed_state(
                batch, sphere, [cache] * len(source), semantic_encoder, device,
                samples=int(mc_samples), generator=generator,
            )
        def velocity_fn(value, tt):
            features = None
            if target is not None:
                features = _packed_support_features(
                    batch, value, step_supports,
                    particle_targets, float(tt),
                    departure_until=departure_until,
                    departure_gain=departure_gain,
                    semantic_step=semantic_step,
                )
                target_norm = _semantic_target_norms(
                    batch, value, step_supports, particle_targets, float(tt),
                )
                correction_mask = target_norm >= float(target_norm_min)
            else:
                correction_mask = None
            return model.forward_sphere(
                batch, value, context, tt, correction_features=features,
                residual_cap=residual_cap,
                correction_graph_mask=correction_mask,
            )
        sphere = sphere_rk2_step(
            batch, sphere, velocity_fn,
            index / max(int(ode_steps), 1), 1.0 / max(int(ode_steps), 1),
        )
        step_record, previous_states = _state_diagnostics(sphere, previous_states)
        trajectory.append({
            "t": (index + 1) / max(int(ode_steps), 1), **step_record,
        })
    probability = sphere_to_probability(batch, sphere).reshape(len(source), spec.num_edges).cpu()
    candidates = [
        evaluate_candidate(
            decode_graph(GraphState(spec, probability[index])), spec,
            cache.x, cache.y, coefficient_steps=8,
        ) for index in range(len(source))
    ]
    support_fibers = {
        tuple(int(value) for value in row)
        for row in support.choices.detach().cpu().tolist()
    }
    r2 = [float(item.fitted_r2) for item in candidates]
    return {
        "task_id": str(cache.task_id),
        "trajectory": trajectory,
        "population_mean_r2": float(sum(r2) / max(len(r2), 1)),
        "best_r2": float(max(r2, default=0.0)),
        "success": bool(any(value > 0.95 for value in r2)),
        "population_success": float(sum(value > 0.95 for value in r2) / max(len(r2), 1)),
        "valid_rate": float(sum(bool(item.valid) for item in candidates) / max(len(candidates), 1)),
        "support_best_r2": None if support_best_r2 is None else float(support_best_r2),
        "initial_support_best_r2": (
            None if initial_support_best_r2 is None else float(initial_support_best_r2)
        ),
        "support_improved_beyond_initial": bool(
            support_best_r2 is not None
            and initial_support_best_r2 is not None
            and float(support_best_r2) > float(initial_support_best_r2) + 1.0e-6
        ),
        "support_expansion_generated": int(support_expansion_generated),
        "support_expansion_improving_fibers": int(support_expansion_improving_fibers),
        "support_success": bool(
            support_best_r2 is not None and float(support_best_r2) > 0.95
        ),
        "off_library_rate": (
            sum(
                tuple(item.choices) not in support_fibers for item in candidates
            ) / max(len(candidates), 1)
        ),
        "off_library_win": bool(
            support_best_r2 is not None and any(
                tuple(item.choices) not in support_fibers
                and float(item.fitted_r2) > float(support_best_r2)
                for item in candidates
            )
        ),
        "samples": [
            {
                "r2": float(item.fitted_r2),
                "valid": bool(item.valid),
                "expression": item.expression,
                "off_library": bool(tuple(item.choices) not in support_fibers),
            }
            for item in candidates
        ],
    }


def _write_checkpoint(
    model, optimizer, out, step, cfg, semantic_checkpoint, curve,
):
    payload = {
        "algorithm": "on_policy_semantic_reference",
        "reference_role": "on_policy_semantic_reference",
        "model_config": asdict(model.cfg),
        "reference": model.reference.state_dict(),
        "corrections": [head.state_dict() for head in model.corrections],
        "correction_types": [getattr(head, "correction_type", "edge_mlp") for head in model.corrections],
        "correction_gains": [float(getattr(head, "output_gain", 1.0)) for head in model.corrections],
        "reference_reachability_gate": bool(model.use_reachability_gate),
        "semantic_checkpoint": str(semantic_checkpoint or ""),
        "gt_inference": False,
        "step": int(step),
        "optimizer": optimizer.state_dict(),
        "stage_curve": list(curve),
        "config": cfg,
    }
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_dir / f"checkpoint_{int(step):06d}.pt")
    torch.save(payload, out / "reference_flow.pt")


def train_on_policy_semantic_reference(cfg: dict, *, profile_only: bool = False) -> dict:
    stage = cfg.get("on_policy_reference_stage", {})
    seed = int(cfg.get("seed", 20260724))
    random.seed(seed)
    torch.manual_seed(seed)
    data_cfg = cfg.setdefault("data", {})
    requested_limit = data_cfg.get(
        "test_limit" if str(stage.get("split", "train")) != "train" else "train_limit"
    )
    support_source = str(stage.get("support_source", "bootstrap"))
    target_mode = str(stage.get("target_mode", "endpoint_law"))
    if target_mode not in {"endpoint_law", "analytic_target"}:
        raise ValueError(f"unknown on-policy semantic target_mode: {target_mode!r}")
    phi_estimator = str(stage.get("phi_estimator", "bank"))
    if phi_estimator not in {"bank", "mc"}:
        raise ValueError(f"unknown on-policy phi_estimator: {phi_estimator!r}")
    mc_samples = int(stage.get("mc_phi_samples", 8))
    exchange_estimator = str(stage.get("exchange_estimator", "finite_difference"))
    if exchange_estimator not in {"finite_difference", "analytic_bank"}:
        raise ValueError(f"unknown exchange_estimator: {exchange_estimator!r}")
    train_mode = str(stage.get("train_mode", "correction_head"))
    if train_mode == "full_field" and bool(stage.get("require_support_conditioning", True)):
        raise ValueError(
            "analytic exchange requires train_mode=correction_head so finite-support "
            "features enter the velocity field; full_field discards those features"
        )
    split = str(stage.get("split", "train"))
    seed, device, _root, caches = load_task_caches(
        cfg, split=split,
        allow_gt_bootstrap=(support_source in {"bootstrap", "bootstrap_gp"}),
    )
    if requested_limit is not None:
        caches = caches[: int(requested_limit)]
    requested_task_ids = {str(item) for item in stage.get("task_ids", ())}
    if requested_task_ids:
        caches = [cache for cache in caches if str(cache.task_id) in requested_task_ids]
    if not caches:
        raise RuntimeError("on-policy reference found no training caches")
    graph_cfg = cfg.get("graph", {})
    semantic_checkpoint = stage.get("semantic_checkpoint")
    semantic_encoder = None
    if semantic_checkpoint and Path(str(semantic_checkpoint)).exists():
        semantic_encoder, _ = load_semantic_metric(semantic_checkpoint, device)
        semantic_encoder.eval()
    resume_checkpoint = str(stage.get("resume_checkpoint", "")).strip()
    resume_payload = None
    initial = str(stage.get("initial_checkpoint", stage.get("task_encoder_checkpoint", ""))).strip()
    if resume_checkpoint:
        if not Path(resume_checkpoint).exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_checkpoint}")
        resume_payload = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        model = load_reference_checkpoint(resume_checkpoint, device)
        if train_mode != "correction_head":
            raise ValueError("on-policy resume currently requires train_mode=correction_head")
        if not model.corrections:
            raise ValueError("resume checkpoint has no correction head")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.corrections[-1].parameters():
            parameter.requires_grad_(True)
    elif initial and Path(initial).exists():
        model = load_reference_checkpoint(initial, device)
        if train_mode == "correction_head":
            requested_kind = str(stage.get("correction_kind", "graph_message"))
            existing = model.corrections[-1] if len(model.corrections) else None
            if (
                existing is not None
                and str(getattr(existing, "correction_type", "")) == requested_kind
            ):
                # A promoted stage-1 checkpoint already ends with a head of
                # the requested kind. Reuse it: stacking a second mirror head
                # would double the analytic velocity and corrupt both
                # evaluation and task-local finetuning.
                correction = existing
            else:
                correction = model.add_correction(
                    kind=requested_kind,
                    message_layers=int(stage.get("correction_message_layers", 2)),
                ).to(device)
                correction.output_gain = float(stage.get("correction_gain", 8.0))
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for parameter in correction.parameters():
                parameter.requires_grad_(True)
        elif train_mode == "full_field":
            for parameter in model.parameters():
                parameter.requires_grad_(True)
        else:
            raise ValueError(f"unknown on-policy reference train_mode: {train_mode!r}")
    else:
        model = ConditionalReferenceField(GraphVelocityConfig(**cfg.get("model", {}))).to(device)
    model.train()
    solver_records = {}
    solver_cache_path = str(stage.get("solver_cache", "")).strip()
    if solver_cache_path:
        solver_records = load_endpoint_cache(solver_cache_path)
    out = Path(stage.get("results_root", "results/graph_flow/reference")) / str(
        stage.get("run_tag", "on_policy_semantic_reference")
    )
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_load_audit = {
        "checkpoint_path": initial or None,
        "checkpoint_sha256": (
            sha256_file(initial) if initial and Path(initial).exists() else None
        ),
        "weight_source": getattr(model, "checkpoint_weight_source", "random_init"),
        "loaded_key_count": int(getattr(model, "checkpoint_loaded_key_count", 0)),
    }
    (out / "checkpoint_load_audit.json").write_text(json.dumps(
        checkpoint_load_audit, indent=2,
    ))
    bank_progress_path = out / "bank_build_progress.json"
    # Validation charts must never contain GT-derived fibers: a bank holding
    # the ground-truth route lets the flow "discover" the answer it was
    # handed, so every reported gate would be an oracle score. Training banks
    # may keep GT bootstrap (train-time supervision); held-out banks are
    # built from observation-only sources (reference rollouts / CEM / GP).
    validation_support_source = str(stage.get(
        "validation_support_source", "reference_cem_gp",
    ))
    if (
        validation_support_source in {"bootstrap", "bootstrap_gp"}
        and not bool(stage.get("allow_gt_validation", False))
    ):
        raise ValueError(
            "validation_support_source must be observation-only "
            "(reference_cem / reference_cem_gp); GT bootstrap fibers in a "
            "held-out chart make the gate an oracle measurement. Set "
            "allow_gt_validation: true only for mechanism diagnostics."
        )
    if bool(stage.get("evaluate_all_tasks", False)):
        validation_cache_ids = {str(cache.task_id) for cache in caches}
    else:
        designated = max(
            1, min(int(stage.get("validation_tasks", 4)), max(len(caches) // 4, 1)),
        )
        validation_cache_ids = {
            str(cache.task_id) for cache in caches[-designated:]
        }
    train_records = []
    heldout_records = []
    proposal_generator = torch.Generator().manual_seed(seed + 22039)
    for cache_index, cache in enumerate(caches):
        is_validation = str(cache.task_id) in validation_cache_ids
        task_support_source = (
            validation_support_source if is_validation else support_source
        )
        spec = _spec(cache, graph_cfg)
        proposal_candidates = ()
        gp_candidates = ()
        gp_diagnostics = {}
        if task_support_source in {"reference_cem", "reference_cem_gp"}:
            proposal_sources = sample_grammar_sources(
                spec, int(stage.get("proposal_particles", 32)), proposal_generator,
            )
            proposal_endpoints = rollout_task_endpoint(
                model, cache, spec, proposal_sources, device,
                steps=int(stage.get("proposal_ode_steps", 16)),
            )
            proposal_family = search_analytic_endpoint_family(
                spec, proposal_endpoints, cache.x, cache.y, device,
                seed=seed + 104729 * cache_index,
                probe_count=int(stage.get("proposal_probe_count", 32)),
                bootstrap_views=int(stage.get("proposal_bootstrap_views", 12)),
                bootstrap_fraction=float(stage.get("proposal_bootstrap_fraction", 0.60)),
                robust_quantile=float(stage.get("proposal_robust_quantile", 0.25)),
                variance_weight=float(stage.get("proposal_variance_weight", 1.0)),
                minimum_robust_score=float(stage.get("proposal_minimum_score", 0.0)),
                maximum_view_variance=float(stage.get("proposal_maximum_variance", 1.0)),
                threshold=float(stage.get("proposal_threshold", 0.01)),
                proposal_power=float(stage.get("proposal_power", 0.5)),
                rounds=int(stage.get("proposal_rounds", 3)),
                samples=int(stage.get("proposal_samples", 64)),
                elites=int(stage.get("proposal_elites", 8)),
                top_k=int(stage.get("max_support_modes", 16)),
            )
            proposal_candidates = proposal_family.candidates
        if task_support_source in {"reference_cem_gp", "bootstrap_gp"}:
            gp_family = search_fast_gp_endpoint_family(
                spec, cache.x, cache.y,
                seed=seed + 130363 * cache_index,
                candidate_count=int(stage.get("gp_candidate_count", 16)),
                restarts=int(stage.get("gp_restarts", 2)),
                generations=int(stage.get("gp_generations", 3)),
                population_size=int(stage.get("gp_population_size", 96)),
                programs_per_restart=int(stage.get("gp_programs_per_restart", 24)),
            )
            gp_candidates = gp_family.candidates
            gp_diagnostics = {
                "discovered_programs": int(gp_family.discovered_programs),
                "compatible_programs": int(gp_family.compatible_programs),
                "unique_fibers": int(gp_family.unique_fibers),
                "retained_candidates": len(gp_family.candidates),
            }
        support, metadata = _support_for_task(
            cache, spec, semantic_encoder, device, stage,
            solver_payload=solver_records.get(str(cache.task_id)),
            proposal_candidates=proposal_candidates,
            gp_candidates=gp_candidates,
            gp_diagnostics=gp_diagnostics,
            support_source=task_support_source,
        )
        if support is not None:
            if is_validation:
                # GT bridge endpoints must not leak into held-out records
                # even as unused metadata.
                metadata["bridge_candidates"] = ()
                heldout_records.append((cache, spec, support, metadata))
            else:
                train_records.append((cache, spec, support, metadata))
        bank_progress_path.write_text(json.dumps({
            "processed_tasks": cache_index + 1,
            "input_tasks": len(caches),
            "usable_banks": len(train_records) + len(heldout_records),
            "usable_validation_banks": len(heldout_records),
            "latest_task_id": str(cache.task_id),
            "latest_gp_diagnostics": gp_diagnostics,
        }, indent=2))
    records = train_records + heldout_records
    if not records:
        raise RuntimeError("no task has a usable high-quality complete-route support bank")
    if not heldout_records:
        raise RuntimeError(
            "no designated validation task produced a usable observation-only "
            "support bank; the gate cannot be measured"
        )
    if not bool(stage.get("evaluate_all_tasks", False)) and not train_records:
        # Single-task adaptation runs (deployment gate) train on the same
        # observation-only bank they are measured on.
        train_records = heldout_records
    baseline_task_metrics = []
    if bool(stage.get("evaluate_baseline", False)) and initial and Path(initial).exists():
        baseline_model = load_reference_checkpoint(initial, device).eval()
        baseline_task_metrics = [
            _task_eval(
                baseline_model, cache, spec, support, device,
                int(stage.get("validation_particles", 8)),
                int(stage.get("validation_ode_steps", 8)),
                target=None,
                support_best_r2=float(metadata["candidate_r2"].max()),
                phi_estimator="bank",
            )
            for cache, spec, support, metadata in heldout_records
        ]
        del baseline_model
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(stage.get("lr", 1.0e-4)),
        weight_decay=float(stage.get("weight_decay", 1.0e-5)),
    )
    if resume_payload is not None and resume_payload.get("optimizer"):
        optimizer.load_state_dict(resume_payload["optimizer"])
    steps = 2 if profile_only else int(stage.get("steps", 4000))
    rollout_steps = int(stage.get("rollout_steps", 8))
    dt = float(stage.get("semantic_step", 1.0 / max(rollout_steps, 1)))
    warm = float(stage.get("minimum_state_time", 0.05))
    max_t = float(stage.get("maximum_state_time", 0.90))
    checkpoint_every = max(int(stage.get("checkpoint_every", 250)), 1)
    log_every = max(int(stage.get("log_every", 50)), 1)
    generator = torch.Generator().manual_seed(seed + 9107)
    task_batch_size = max(int(stage.get("task_batch_size", 4)), 1)
    departure_until = float(stage.get("coherent_departure_until", 0.25))
    departure_gain = float(stage.get("coherent_departure_gain", 8.0))
    residual_cap = stage.get("residual_cap", None)
    residual_cap = None if residual_cap is None else float(residual_cap)
    target_norm_min = float(stage.get("target_norm_min", 0.0))
    start_step = int(resume_payload.get("step", 0)) if resume_payload is not None else 0
    if resume_payload is not None and start_step >= steps and not profile_only:
        raise ValueError(
            f"resume checkpoint is already at step {start_step}, requested total steps={steps}"
        )
    curve = list(resume_payload.get("stage_curve", ())) if resume_payload is not None else []
    durations = []
    if steps > 0 and not train_records:
        raise ValueError("evaluation-only on-policy reference requires steps=0")
    # Silent-failure gates.  The probe fires once at the first step whose
    # exchange mask is non-empty and asserts that the finite-support features
    # actually influence the emitted velocity ("computed but unused" class).
    # The watchdog aborts a run whose exchange objective never activates.
    support_probe_pending = (
        train_mode == "correction_head" and exchange_estimator == "analytic_bank"
    )
    exchange_inactivity_limit = int(stage.get("exchange_inactivity_limit", 50))
    steps_without_exchange = 0
    for step in range(start_step, steps):
        started = time.perf_counter()
        indices = torch.randint(
            len(train_records), (task_batch_size,), generator=generator,
        ).tolist()
        selected = [train_records[int(index)] for index in indices]
        caches_step = [item[0] for item in selected]
        specs_step = [item[1] for item in selected]
        supports_step = [item[2] for item in selected]
        metadata_step = [item[3] for item in selected]
        batch = pack_graphs(specs_step, device=device)
        sources = [
            sample_grammar_sources(spec, 1, generator)[0]
            for spec in specs_step
        ]
        sphere0 = probability_to_sphere(
            batch, torch.cat(sources, dim=0).to(device),
        )
        target_time = warm + (max_t - warm) * float(torch.rand((), generator=generator))
        context = GraphTaskContext.from_tasks(
            [cache.x for cache in caches_step],
            [cache.y for cache in caches_step],
            probe_count=int(model.cfg.probe_count),
        ).to(device)
        targets_step = []
        for item in metadata_step:
            if target_mode == "analytic_target":
                targets_step.append(item["analytic_target"])
            else:
                index = int(torch.multinomial(
                    item["target_probability"], 1, replacement=True,
                    generator=generator,
                ))
                targets_step.append(item["target_embeddings"][index])
        on_policy_state = _roll_to_time(
            model, batch, context, sphere0, target_time, rollout_steps,
            supports=(None if phi_estimator == "mc" else supports_step),
            targets=(None if phi_estimator == "mc" else targets_step),
            departure_until=departure_until, departure_gain=departure_gain,
            semantic_step=dt,
            residual_cap=residual_cap,
            target_norm_min=target_norm_min,
        )
        bridge_targets = []
        bridge_active = []
        bridge_available = []
        endpoint_epsilon = float(stage.get("bridge_endpoint_epsilon", 0.20))
        bridge_assignment_block = int(stage.get("bridge_assignment_block_steps", 200))
        for cache, spec, source, metadata in zip(
            caches_step, specs_step, sources, metadata_step,
        ):
            family = metadata.get("bridge_candidates", ())
            candidate = _deterministic_bridge_candidate(
                family, task_id=str(cache.task_id), step=step,
                block=bridge_assignment_block,
            )
            if candidate is not None:
                endpoint, active = endpoint_for_candidate(
                    spec, source, candidate, epsilon=endpoint_epsilon,
                )
                bridge_available.append(True)
            else:
                endpoint = source.clone()
                active = torch.zeros(spec.num_rows, dtype=torch.bool)
                bridge_available.append(False)
            bridge_targets.append(endpoint)
            bridge_active.append(active)
        bridge_state, bridge_velocity, _frontier, _row_progress = causal_sphere_bridge(
            batch,
            torch.cat(sources).to(device),
            torch.cat(bridge_targets).to(device),
            torch.cat(bridge_active).to(device),
            target_time,
            order="top_down",
        )
        on_policy_fraction = float(stage.get("on_policy_fraction", 1.0))
        on_policy_graph = (
            torch.rand(len(selected), generator=generator) < on_policy_fraction
        ).to(device)
        on_policy_graph = on_policy_graph | (~torch.tensor(
            bridge_available, dtype=torch.bool, device=device,
        ))
        state = torch.where(
            on_policy_graph[batch.edge_graph], on_policy_state, bridge_state,
        )
        # The visited state is a replay point, not an unrolled differentiable
        # trajectory.  This keeps the update stable while matching deployment.
        state = state.detach()
        bridge_velocity = bridge_velocity.detach()
        bridge_active_tensor = torch.cat(bridge_active).to(device)
        objective_supports = supports_step
        if phi_estimator == "mc":
            objective_supports = _mc_supports_for_packed_state(
                batch, state, caches_step, semantic_encoder, device,
                samples=mc_samples, generator=generator,
            )
        correction_features = _packed_support_features(
            batch, state, objective_supports, targets_step, target_time,
            departure_until=departure_until, departure_gain=departure_gain,
            semantic_step=dt,
        ).detach()
        bank_ess = torch.zeros(len(objective_supports), device=device)
        bank_semantic_variance = torch.zeros(len(objective_supports), device=device)
        if exchange_estimator == "analytic_bank":
            (
                target_norm_before, bank_ess, bank_semantic_variance, exchange_mask,
            ) = _analytic_bank_gate_stats(
                batch, state, objective_supports, targets_step, target_time,
                minimum_ess_fraction=float(stage.get("minimum_bank_ess_fraction", 0.25)),
                minimum_semantic_variance=float(
                    stage.get("minimum_bank_semantic_variance", 0.01)
                ),
                target_norm_min=target_norm_min,
            )
        else:
            target_norm_before = _semantic_target_norms(
                batch, state, objective_supports, targets_step, target_time,
            )
            exchange_mask = target_norm_before >= target_norm_min
        # Exchange supervision is deliberately restricted to states visited by
        # the deployed field. Bridge graphs retain the stable Fisher target.
        exchange_mask = exchange_mask & on_policy_graph
        velocity = model.forward_sphere(
            batch, state, context, target_time,
            correction_features=correction_features,
            residual_cap=residual_cap,
            correction_graph_mask=exchange_mask,
        )
        if support_probe_pending and bool(exchange_mask.any()):
            with torch.no_grad():
                blanked_velocity = model.forward_sphere(
                    batch, state, context, target_time,
                    correction_features=torch.zeros_like(correction_features),
                    residual_cap=residual_cap,
                    correction_graph_mask=exchange_mask,
                )
                probe_delta = float(
                    (velocity.detach() - blanked_velocity).abs().max()
                )
            if probe_delta <= 1.0e-12:
                raise RuntimeError(
                    "support-conditioning gate failed: correction_features do "
                    "not influence the velocity field on exchange-active "
                    "graphs; refusing to train against an unreachable target"
                )
            support_probe_pending = False
        inactive_weight = float(stage.get("inactive_weight", 0.02))
        route_log_rate_variance = torch.zeros(len(objective_supports), device=device)
        if exchange_estimator == "analytic_bank":
            (
                loss, batch_cosine, batch_error, batch_target_norm,
                route_log_rate_variance, exchange_active_fraction,
                final_exchange_mask,
            ) = _batched_analytic_exchange_objective(
                batch, objective_supports, targets_step, state, velocity,
                remaining_time=1.0 - target_time,
                inactive_weight=inactive_weight,
                exchange_mask=exchange_mask,
                route_log_rate_clip=float(stage.get("route_log_rate_clip", 10.0)),
                minimum_log_rate_variance=float(
                    stage.get("minimum_log_rate_variance", 1.0e-6)
                ),
            )
        else:
            next_state = (state + float(dt) * velocity).clamp_min(1.0e-8)
            row_norm = segment_sum(
                next_state.square(), batch.edge_row, batch.num_rows,
            ).clamp_min(1.0e-12).sqrt()
            norm = next_state / row_norm[batch.edge_row]
            (
                loss, batch_cosine, batch_error, batch_target_norm,
                exchange_active_fraction,
            ) = _batched_semantic_objective(
                batch, objective_supports, targets_step, state, norm, velocity,
                dt=dt, remaining_time=1.0 - target_time,
                inactive_weight=inactive_weight, exchange_mask=exchange_mask,
            )
            final_exchange_mask = exchange_mask
        exchange_loss = loss
        bridge_loss = _masked_bridge_objective(
            batch, velocity, bridge_velocity, bridge_active_tensor,
            ~on_policy_graph, inactive_weight=float(stage.get("bridge_inactive_weight", 1.0)),
        )
        exchange_start = int(stage.get("exchange_weight_start_step", 0))
        exchange_ramp = max(int(stage.get("exchange_weight_ramp_steps", 1)), 1)
        exchange_weight = float(stage.get("exchange_weight_max", 1.0)) * min(
            max((step - exchange_start + 1) / exchange_ramp, 0.0), 1.0,
        )
        if float(exchange_active_fraction) <= 0.0:
            exchange_weight = 0.0
        if not bool((~on_policy_graph).any()):
            exchange_weight = 1.0 if float(exchange_active_fraction) > 0.0 else 0.0
        # Stage 1 is pure exchange training.  In correction_head mode the
        # trunk is frozen and correction_graph_mask zeroes the head on bridge
        # graphs, so bridge_loss carries no gradient to any trainable
        # parameter: it is a reported stability diagnostic, and the mixture
        # weight below only scales the effective exchange step size during
        # the ramp.  Keep this in mind before reusing the mixture in a
        # full-field variant.
        loss = (1.0 - exchange_weight) * bridge_loss + exchange_weight * exchange_loss
        if float(exchange_active_fraction) > 0.0:
            steps_without_exchange = 0
        elif exchange_estimator == "analytic_bank":
            steps_without_exchange += 1
            if 0 < exchange_inactivity_limit <= steps_without_exchange:
                raise RuntimeError(
                    f"exchange objective inactive for {steps_without_exchange} "
                    "consecutive steps; the run would silently optimize "
                    "nothing (check bank ESS / target norms / gating limits)"
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage.get("grad_clip", 1.0)))
        optimizer.step()
        with torch.no_grad():
            duration = time.perf_counter() - started
            durations.append(duration)
            record = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "exchange_loss": float(exchange_loss.detach()),
                "bridge_loss": float(bridge_loss.detach()),
                "exchange_weight": float(exchange_weight),
                "on_policy_fraction": float(on_policy_graph.float().mean()),
                "semantic_cosine": float(batch_cosine.mean()),
                "semantic_cosine_active": (
                    float(batch_cosine[final_exchange_mask].mean())
                    if bool(final_exchange_mask.any()) else None
                ),
                "semantic_cosine_p25": float(torch.quantile(batch_cosine, 0.25)),
                "semantic_error": float(batch_error.mean()),
                "semantic_error_active": (
                    float(batch_error[final_exchange_mask].mean())
                    if bool(final_exchange_mask.any()) else None
                ),
                "target_norm": float(batch_target_norm.mean()),
                "target_norm_p25": float(torch.quantile(batch_target_norm, 0.25)),
                "target_norm_frac_above_0_01": float(
                    (batch_target_norm >= 0.01).float().mean()
                ),
                "exchange_active_fraction": float(exchange_active_fraction),
                "bank_ess_mean": float(bank_ess.mean()),
                "bank_semantic_variance_mean": float(bank_semantic_variance.mean()),
                "route_log_rate_variance_mean": float(route_log_rate_variance.mean()),
                "semantic_cosine_strong_target": (
                    float(batch_cosine[batch_target_norm >= 0.01].mean())
                    if bool((batch_target_norm >= 0.01).any())
                    else None
                ),
                "ess_ratio": float(sum(item["ess_ratio"] for item in metadata_step) / len(metadata_step)),
                "task_batch_size": len(selected),
                "seconds": duration,
            }
        if step % log_every == 0 or step + 1 == steps:
            curve.append(record)
            print(json.dumps(record), flush=True)
        if not profile_only and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            _write_checkpoint(
                model, optimizer, out, step + 1, cfg, semantic_checkpoint, curve,
            )
            (out / "stage_curve.json").write_text(json.dumps(curve, indent=2))
    if not profile_only and steps == 0:
        _write_checkpoint(
            model, optimizer, out, 0, cfg, semantic_checkpoint, curve,
        )
    model.eval()
    validation_records = heldout_records
    task_metrics = [
        _task_eval(
            model, cache, spec, support, device,
            int(stage.get("validation_particles", 8)),
            int(stage.get("validation_ode_steps", 8)),
            target=(
                _metadata["analytic_target"]
                if target_mode == "analytic_target"
                else _metadata["target_embeddings"]
            ),
            target_probability=(
                None
                if target_mode == "analytic_target"
                else _metadata["target_probability"]
            ),
            support_best_r2=float(_metadata["candidate_r2"].max()),
            initial_support_best_r2=float(_metadata["initial_support_best_r2"]),
            support_expansion_generated=int(_metadata["support_expansion_generated"]),
            support_expansion_improving_fibers=int(
                _metadata["support_expansion_improving_fibers"]
            ),
            departure_until=departure_until, departure_gain=departure_gain,
            semantic_step=1.0 / max(int(stage.get("validation_ode_steps", 8)), 1),
            residual_cap=residual_cap,
            target_norm_min=target_norm_min,
            phi_estimator=phi_estimator,
            mc_samples=mc_samples,
            semantic_encoder=semantic_encoder,
        ) for cache, spec, support, _metadata in validation_records
    ]
    task_success_rate = float(
        sum(item["success"] for item in task_metrics) / max(len(task_metrics), 1)
    )
    population_success = float(
        sum(item["population_success"] for item in task_metrics) / max(len(task_metrics), 1)
    )
    valid_rate = float(
        sum(item["valid_rate"] for item in task_metrics) / max(len(task_metrics), 1)
    )
    supported_metrics = [item for item in task_metrics if item["support_success"]]
    supported_realization_rate = float(
        sum(item["success"] for item in supported_metrics)
        / max(len(supported_metrics), 1)
    )
    validation_best_r2_mean = float(
        sum(item["best_r2"] for item in task_metrics) / max(len(task_metrics), 1)
    )
    validation_population_mean_r2 = float(
        sum(item["population_mean_r2"] for item in task_metrics)
        / max(len(task_metrics), 1)
    )
    baseline_best_r2_mean = (
        float(sum(item["best_r2"] for item in baseline_task_metrics) / len(baseline_task_metrics))
        if baseline_task_metrics else None
    )
    baseline_population_mean_r2 = (
        float(
            sum(item["population_mean_r2"] for item in baseline_task_metrics)
            / len(baseline_task_metrics)
        ) if baseline_task_metrics else None
    )
    baseline_valid_rate = (
        float(sum(item["valid_rate"] for item in baseline_task_metrics) / len(baseline_task_metrics))
        if baseline_task_metrics else None
    )
    adapted_best_r2_gain = (
        validation_best_r2_mean - baseline_best_r2_mean
        if baseline_best_r2_mean is not None else None
    )
    adapted_population_mean_r2_gain = (
        validation_population_mean_r2 - baseline_population_mean_r2
        if baseline_population_mean_r2 is not None else None
    )
    relative_gate_passed = bool(
        not baseline_task_metrics
        or (
            adapted_best_r2_gain >= float(stage.get("gate_best_r2_gain", 0.0))
            and adapted_population_mean_r2_gain
            >= float(stage.get("gate_population_mean_r2_gain", 0.0))
            and valid_rate >= baseline_valid_rate - float(
                stage.get("gate_valid_rate_drop_tolerance", 0.02)
            )
        )
    )
    gate_passed = bool(
        task_success_rate >= float(stage.get("gate_task_success", 0.50))
        and population_success >= float(stage.get("gate_population_success", 0.10))
        and valid_rate >= float(stage.get("gate_valid_rate", 0.95))
        and relative_gate_passed
    )
    summary = {
        "status": "profiled" if profile_only else "complete",
        "algorithm": "on_policy_semantic_reference",
        "target_mode": target_mode,
        "phi_estimator": phi_estimator,
        "mc_phi_samples": mc_samples,
        "exchange_estimator": exchange_estimator,
        "train_mode": train_mode,
        "support_length_normalize": bool(stage.get("support_length_normalize", False)),
        "residual_cap": residual_cap,
        "target_norm_min": target_norm_min,
        "steps": steps,
        "checkpoint_load_audit": checkpoint_load_audit,
        "task_count": len(records),
        "training_task_count": len(train_records),
        "heldout_task_count": len(heldout_records),
        "semantic_mean_cosine": float(sum(item["semantic_cosine"] for item in curve) / max(len(curve), 1)),
        "semantic_mean_cosine_active": float(
            sum(
                item["semantic_cosine_active"] for item in curve
                if item.get("semantic_cosine_active") is not None
            ) / max(sum(
                item.get("semantic_cosine_active") is not None for item in curve
            ), 1)
        ),
        "semantic_mean_relative_error": float(sum(item["semantic_error"] for item in curve) / max(len(curve), 1)),
        "semantic_mean_relative_error_active": float(
            sum(
                item["semantic_error_active"] for item in curve
                if item.get("semantic_error_active") is not None
            ) / max(sum(
                item.get("semantic_error_active") is not None for item in curve
            ), 1)
        ),
        "exchange_active_fraction_mean": float(
            sum(item["exchange_active_fraction"] for item in curve) / max(len(curve), 1)
        ),
        "bank_semantic_variance_mean": float(
            sum(item["bank_semantic_variance_mean"] for item in curve) / max(len(curve), 1)
        ),
        "bank_ess_mean": float(
            sum(item["bank_ess_mean"] for item in curve) / max(len(curve), 1)
        ),
        "bank_semantic_effective_rank_mean": float(
            sum(float(item[3]["semantic_effective_rank"]) for item in records)
            / max(len(records), 1)
        ),
        "bank_target_span_ceiling_mean": float(
            sum(float(item[3]["target_span_ceiling"]) for item in records)
            / max(len(records), 1)
        ),
        "bank_weighted_target_span_ceiling_mean": float(
            sum(float(item[3]["weighted_target_span_ceiling"]) for item in records)
            / max(len(records), 1)
        ),
        "bank_weighted_semantic_effective_rank_mean": float(
            sum(float(item[3]["weighted_semantic_effective_rank"]) for item in records)
            / max(len(records), 1)
        ),
        "bank_uniform_ess_mean": float(
            sum(float(item[3]["uniform_bank_ess"]) for item in records)
            / max(len(records), 1)
        ),
        "bank_source_counts": {
            source: int(sum(item[3]["bank_source_counts"][source] for item in records))
            for source in ("gp", "reference_cem", "other")
        },
        "gp_diagnostics": [item[3]["gp_diagnostics"] for item in records],
        "validation_task_success_rate": task_success_rate,
        "validation_population_success": population_success,
        "validation_best_r2_mean": validation_best_r2_mean,
        "validation_population_mean_r2": validation_population_mean_r2,
        "validation_valid_rate": valid_rate,
        "validation_supported_task_count": len(supported_metrics),
        "validation_supported_realization_rate": supported_realization_rate,
        "baseline_task_metrics": baseline_task_metrics,
        "baseline_best_r2_mean": baseline_best_r2_mean,
        "baseline_population_mean_r2": baseline_population_mean_r2,
        "baseline_valid_rate": baseline_valid_rate,
        "adapted_best_r2_gain": adapted_best_r2_gain,
        "adapted_population_mean_r2_gain": adapted_population_mean_r2_gain,
        "relative_gate_passed": relative_gate_passed,
        "validation_support_improvement_rate": float(
            sum(item["support_improved_beyond_initial"] for item in task_metrics)
            / max(len(task_metrics), 1)
        ),
        "validation_support_improved_task_count": int(
            sum(item["support_improved_beyond_initial"] for item in task_metrics)
        ),
        "validation_initial_support_success_rate": float(
            sum(
                item["initial_support_best_r2"] is not None
                and float(item["initial_support_best_r2"]) > 0.95
                for item in task_metrics
            ) / max(len(task_metrics), 1)
        ),
        "validation_support_upgraded_to_success_count": int(
            sum(
                item["initial_support_best_r2"] is not None
                and float(item["initial_support_best_r2"]) <= 0.95
                and item["support_best_r2"] is not None
                and float(item["support_best_r2"]) > 0.95
                for item in task_metrics
            )
        ),
        "gate_passed": gate_passed,
        "task_metrics": task_metrics,
        "stage_curve": curve,
        "step_p95_seconds": sorted(durations)[min(int(0.95 * len(durations)), len(durations) - 1)] if durations else 0.0,
        "checkpoint": None if profile_only else str(out / "reference_flow.pt"),
        "support_source": str(stage.get("support_source", "bootstrap")),
        "validation_support_source": validation_support_source,
        "validation_task_ids": [
            str(item[0].task_id) for item in heldout_records
        ],
        "train_support_gt_bootstrap": support_source in {"bootstrap", "bootstrap_gp"},
        # A gate is oracle-tainted whenever GT-derived fibers can enter the
        # held-out charts; training banks may keep GT bootstrap.
        "validation_gt_free": validation_support_source not in {"bootstrap", "bootstrap_gp"},
        "gt_inference": validation_support_source in {"bootstrap", "bootstrap_gp"},
        "latent_target_law": (
            "observed_target_projective_embedding"
            if target_mode == "analytic_target"
            else "independent_gibbs_endpoint_samples"
        ),
    }
    if not profile_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


__all__ = ["train_on_policy_semantic_reference"]
