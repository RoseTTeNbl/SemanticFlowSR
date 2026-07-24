"""Training, decoding, and finite task refinement for latent RLFM."""
from __future__ import annotations

import copy
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import median

import torch

from ....data.symbolicgpt_subset import load_symbolicgpt_subset_tasks
from ...data import evaluate_candidate
from ...executor import decode_choices, execute_hard_choice_batch
from ...mainline.endpoint_population import compile_endpoint_family, load_endpoint_cache
from ...mainline.semantic_endpoint_law import SemanticEndpointBank
from ...mainline.semantic_posterior import FunctionalSemanticAnchor, FunctionalSemanticConfig
from ...model import GraphTaskContext
from ...spec import build_graph_spec
from .core import (
    LatentEndpointBank,
    gibbs_inverse_cdf_indices,
    linear_cfm_state,
    midpoint_rollout,
    nearest_bank_indices,
    sample_empirical_cfm_pairs,
    velocity_matching_loss,
)
from .model import LatentVelocityConfig, LatentVelocityField


ALGORITHM = "latent_rlfm_euclidean_cfm_v1"
CHECKPOINT_SCHEMA = "latent_rlfm_checkpoint_v2"
SUMMARY_SCHEMA = "latent_rlfm_summary_v1"


def _device(value) -> torch.device:
    text = str(value)
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


def _load_caches(cfg: dict, split: str, *, allow_gt_bootstrap: bool):
    from ...runner import _ensure_dataset, _load_or_build_caches

    seed = int(cfg.get("seed", 20260719))
    root = _ensure_dataset(cfg.get("data", {}))
    tasks = load_symbolicgpt_subset_tasks(
        root,
        splits=(split,),
        rng=random.Random(seed + (0 if split == "train" else 1)),
    )
    limit = cfg.get("data", {}).get(f"{split}_limit")
    cache_root = Path(cfg.get("cache_root", "data/cache/graph_flow")) / str(
        cfg.get("cache_tag", "latent_rlfm")
    )
    return _load_or_build_caches(
        tasks,
        split,
        cache_root,
        cfg.get("reference", {}),
        cfg.get("graph", {}),
        seed,
        limit=limit,
        allow_gt_bootstrap=allow_gt_bootstrap,
    )


def _spec(cache, graph_cfg: dict):
    return build_graph_spec(int(cache.num_vars), **graph_cfg)


def load_solver_records(paths) -> dict[str, list[tuple[str, dict]]]:
    records: dict[str, list[tuple[str, dict]]] = {}
    for value in paths or ():
        path = Path(value)
        for task_id, payload in load_endpoint_cache(path).items():
            records.setdefault(str(task_id), []).append((str(path), payload))
    return records


def _rank_and_limit(records, limit: int):
    ordered = sorted(
        records,
        key=lambda item: (-float(item[0].fitted_r2), tuple(item[0].choices), item[1]),
    )
    limit = max(int(limit), 2)
    if len(ordered) <= limit:
        return ordered
    high_count = max(limit // 2, 1)
    high = ordered[:high_count]
    remainder = ordered[high_count:]
    needed = limit - high_count
    pick = torch.linspace(0, len(remainder) - 1, needed).round().long().tolist()
    return high + [remainder[index] for index in pick]


def collect_candidate_records(
    cache,
    spec,
    solver_payloads,
    bank_cfg: dict,
    *,
    allowed_solver_roles: tuple[str, ...],
):
    """Collect deterministic endpoint records, falling back to TaskCandidateCache."""
    minimum_modes = max(int(bank_cfg.get("minimum_modes", 2)), 2)
    maximum_modes = max(int(bank_cfg.get("maximum_modes", 32)), minimum_modes)
    records: list[tuple[object, str]] = []
    rejected_solver_records = 0
    for path, payload in solver_payloads or ():
        role = str(payload.get("solver_role", ""))
        if (
            payload.get("cache_schema") != "semantic_flow_endpoint_cache_v1"
            or str(payload.get("task_id", "")) != str(cache.task_id)
            or int(payload.get("num_vars", -1)) != int(cache.num_vars)
            or role not in allowed_solver_roles
        ):
            rejected_solver_records += 1
            continue
        family = compile_endpoint_family(
            spec,
            payload,
            cache.x,
            cache.y,
            minimum_r2=float(bank_cfg.get("minimum_solver_r2", -1.0)),
            max_modes=int(bank_cfg.get("maximum_solver_modes", maximum_modes)),
        )
        solver = str(payload.get("solver", "unknown"))
        records.extend((candidate, f"solver:{solver}:{Path(path).name}") for candidate in family)

    solver_count = len(records)
    if solver_count < minimum_modes or bool(bank_cfg.get("always_include_cache_candidates", False)):
        records.extend(
            (candidate, "task_candidate_cache")
            for candidate in tuple(getattr(cache, "candidates", ()))
            if bool(candidate.valid)
        )
        if bool(bank_cfg.get("include_on_policy_candidates", False)):
            records.extend(
                (candidate, "on_policy_cache")
                for candidate in tuple(getattr(cache, "on_policy_candidates", ()))
                if bool(candidate.valid)
            )
    if bool(bank_cfg.get("include_train_bootstrap", False)):
        records.extend(
            (candidate, "train_only_bootstrap")
            for candidate in tuple(getattr(cache, "bootstrap_family", ()))
            if bool(candidate.valid)
        )

    unique = {}
    for candidate, provenance in records:
        if not bool(candidate.valid) or not torch.isfinite(torch.tensor(candidate.fitted_r2)):
            continue
        key = tuple(int(value) for value in candidate.choices)
        previous = unique.get(key)
        if previous is None or float(candidate.fitted_r2) > float(previous[0].fitted_r2):
            unique[key] = (candidate, provenance)
    selected = _rank_and_limit(list(unique.values()), maximum_modes)
    selected_provenance = Counter(item[1] for item in selected)
    diagnostics = {
        "solver_mode_count": solver_count,
        "rejected_solver_record_count": rejected_solver_records,
        "mode_count": len(selected),
        "provenance_counts": dict(sorted(selected_provenance.items())),
        "train_bootstrap_mode_count": int(selected_provenance.get("train_only_bootstrap", 0)),
    }
    if len(selected) < minimum_modes:
        return (), (), {**diagnostics, "status": "insufficient_modes"}
    return (
        tuple(item[0] for item in selected),
        tuple(item[1] for item in selected),
        {**diagnostics, "status": "supported"},
    )


def _clean_curves(anchor, cache, spec, candidates, device) -> torch.Tensor:
    context = GraphTaskContext.from_tasks(
        [cache.x], [cache.y], probe_count=anchor.cfg.probe_count,
    ).to(device)
    choices = torch.tensor(
        [candidate.choices for candidate in candidates], dtype=torch.long, device=device,
    )
    coefficient_values = None
    if spec.num_coefficients:
        coefficient = []
        for candidate in candidates:
            values = list(candidate.coefficients[:spec.num_coefficients])
            values.extend(spec.coefficient_defaults[len(values):].tolist())
            coefficient.append(values)
        coefficient_values = torch.tensor(coefficient, dtype=torch.float32, device=device)
    curves = execute_hard_choice_batch(
        spec,
        choices,
        context.probe_x[0, :, :spec.num_vars],
        coefficient_values=coefficient_values,
    )
    if not bool(torch.isfinite(curves).all()):
        raise ValueError(f"task {cache.task_id} produced non-finite clean endpoint curves")
    return curves


def build_latent_banks(
    caches,
    solver_records,
    graph_cfg: dict,
    bank_cfg: dict,
    anchor: FunctionalSemanticAnchor,
    device,
    *,
    fit_anchor_center: bool,
    allowed_solver_roles: tuple[str, ...],
):
    staged = []
    support = []
    for cache in caches:
        spec = _spec(cache, graph_cfg)
        candidates, provenance, diagnostic = collect_candidate_records(
            cache,
            spec,
            solver_records.get(str(cache.task_id), ()),
            bank_cfg,
            allowed_solver_roles=allowed_solver_roles,
        )
        support.append({"task_id": str(cache.task_id), **diagnostic})
        if len(candidates) < 2:
            continue
        curves = _clean_curves(anchor, cache, spec, candidates, device)
        raw = anchor.raw_features(curves).detach()
        staged.append((cache, spec, candidates, provenance, raw))
    if fit_anchor_center:
        if not staged:
            raise ValueError("latent RLFM has no supported clean endpoint bank")
        anchor.fit_center(torch.cat([item[4] for item in staged], dim=0))
    banks = []
    for cache, spec, candidates, provenance, raw in staged:
        feature = raw
        if bool(anchor.mean_is_fitted):
            feature = feature - anchor.feature_mean.to(feature)
        banks.append(LatentEndpointBank(
            task_id=str(cache.task_id),
            cache=cache,
            spec=spec,
            candidates=candidates,
            features=feature.detach().cpu(),
            rewards=torch.tensor([candidate.fitted_r2 for candidate in candidates]),
            provenance=provenance,
        ))
    return banks, support


def _training_step(model, optimizer, banks, cfg, device, generator):
    task_batch = min(int(cfg.get("task_batch_size", 8)), len(banks))
    samples_per_task = int(cfg.get("samples_per_task", 4))
    selected = [
        banks[int(torch.randint(len(banks), (), generator=generator).item())]
        for _ in range(task_batch)
    ]
    sources = []
    targets = []
    transport_keys = []
    for bank in selected:
        pair = sample_empirical_cfm_pairs(
            bank,
            samples_per_task,
            beta=float(cfg.get("target_beta", 1.0)),
            generator=generator,
            device=device,
        )
        sources.append(pair.source)
        targets.append(pair.target)
        transport_keys.append(pair.transport_key)
    source = torch.cat(sources)
    target = torch.cat(targets)
    transport_key = torch.cat(transport_keys)
    context = GraphTaskContext.from_tasks(
        [bank.cache.x for bank in selected],
        [bank.cache.y for bank in selected],
        probe_count=model.cfg.probe_count,
    ).to(device)
    task_token = model.encode_task(context).repeat_interleave(samples_per_task, dim=0)
    time_value = torch.rand(int(source.shape[0]), generator=generator).to(device)
    state, target_velocity = linear_cfm_state(source, target, time_value)
    prediction = model.forward_with_token(
        state, task_token, time_value, transport_key=transport_key,
    )
    loss = velocity_matching_loss(prediction, target_velocity)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(cfg.get("grad_clip", 1.0)),
    )
    optimizer.step()
    return float(loss.detach().cpu()), float(torch.as_tensor(gradient_norm).detach().cpu())


def _evaluate_indices(bank: LatentEndpointBank, indices: torch.Tensor, coefficient_steps: int):
    evaluated = {}
    for index in sorted(set(int(value) for value in indices.detach().cpu().tolist())):
        candidate = bank.candidates[index]
        evaluated[index] = evaluate_candidate(
            decode_choices(bank.spec, candidate.choices),
            bank.spec,
            bank.cache.x,
            bank.cache.y,
            coefficient_steps=int(coefficient_steps),
            coefficient_initializers=(candidate.coefficients or None),
        )
    return [evaluated[int(index)] for index in indices.detach().cpu().tolist()]


def refine_task_token(
    model,
    bank: LatentEndpointBank,
    task_token: torch.Tensor,
    sampled_indices: torch.Tensor,
    sampled_rewards: torch.Tensor,
    cfg: dict,
    *,
    generator: torch.Generator,
    device,
    rollout_source_indices: torch.Tensor | None = None,
):
    task_token = task_token.detach()
    unique_reward = {}
    for index, reward in zip(
        sampled_indices.detach().cpu().tolist(), sampled_rewards.detach().cpu().tolist(),
    ):
        unique_reward[int(index)] = max(float(reward), unique_reward.get(int(index), -float("inf")))
    indices = sorted(unique_reward)
    rewards = torch.tensor([unique_reward[index] for index in indices], dtype=torch.float32)
    if len(indices) < 2 or float(rewards.std(unbiased=False)) < float(
        cfg.get("minimum_reward_std", 1.0e-4)
    ):
        return task_token.detach(), {"attempted": False, "reason": "insufficient_sampled_reward_support"}
    features = bank.features[indices]
    if rollout_source_indices is None:
        source_features = bank.features
    else:
        source_features = bank.features[
            torch.as_tensor(rollout_source_indices).detach().cpu().long()
        ]
    if int(source_features.shape[0]) == 0:
        return task_token, {"attempted": False, "reason": "empty_rollout_source_support"}
    provenance = tuple(bank.provenance[index] for index in indices)
    law = SemanticEndpointBank.from_tensors(
        features, rewards, provenance=provenance,
    ).tilt(float(cfg.get("beta", 4.0)), empirical_base=True)
    delta = torch.nn.Parameter(torch.zeros_like(task_token.detach()))
    optimizer = torch.optim.Adam([delta], lr=float(cfg.get("lr", 0.02)))
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    gradients = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in model.parameters()
    ]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    pair_count = max(int(cfg.get("pairs", 16)), len(indices))
    losses = []
    try:
        for _ in range(int(cfg.get("steps", 4))):
            source_index = torch.randint(
                int(source_features.shape[0]), (pair_count,), generator=generator,
            )
            transport_key = torch.rand(pair_count, generator=generator)
            target_index = gibbs_inverse_cdf_indices(law.weights.cpu(), transport_key)
            source = source_features[source_index].to(device)
            target = features[target_index].to(device)
            time_value = torch.rand(pair_count, generator=generator).to(device)
            state, target_velocity = linear_cfm_state(source, target, time_value)
            token = (task_token + delta).expand(pair_count, -1)
            prediction = model.forward_with_token(
                state,
                token,
                time_value,
                transport_key=transport_key.to(device),
            )
            loss = velocity_matching_loss(prediction, target_velocity)
            loss = loss + float(cfg.get("l2", 1.0e-3)) * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    finally:
        for parameter, value, gradient in zip(
            model.parameters(), requires_grad, gradients,
        ):
            parameter.requires_grad_(value)
            parameter.grad = gradient
    return (task_token + delta.detach()), {
        "attempted": True,
        "support_count": len(indices),
        "source_support_count": int(source_features.shape[0]),
        "sampled_reward_mean": float(rewards.mean()),
        "sampled_reward_best": float(rewards.max()),
        "tilt_ess_ratio": float(law.ess_ratio),
        "token_shift_norm": float(delta.detach().norm().cpu()),
        "loss_first": losses[0] if losses else 0.0,
        "loss_last": losses[-1] if losses else 0.0,
    }


@torch.no_grad()
def _rollout_bank(
    model,
    bank,
    task_token,
    source_indices,
    transport_key,
    *,
    steps: int,
    device,
):
    source = bank.features[source_indices].to(device)
    endpoint = midpoint_rollout(
        model,
        source,
        task_token,
        steps=int(steps),
        transport_key=transport_key.to(device),
    )
    decoded = nearest_bank_indices(endpoint, bank.features.to(device))
    return endpoint, decoded


def _population_statistics(values) -> dict[str, float]:
    population = [float(value) for value in values]
    if not population:
        raise ValueError("reward population cannot be empty")
    payload = {
        "mean": sum(population) / len(population),
        "median": float(median(population)),
    }


def evaluate_banks(model, banks, cfg, device, *, seed: int):
    model.eval()
    particles = int(cfg.get("particles", 16))
    if particles <= 0:
        raise ValueError("latent RLFM evaluation requires at least one particle")
    steps = int(cfg.get("ode_steps", 8))
    coefficient_steps = int(cfg.get("coefficient_steps", 12))
    adaptation_cfg = dict(cfg.get("adaptation", {}))
    adaptation_enabled = bool(adaptation_cfg.get("enabled", True))
    task_rows = []
    sample_rows = []
    selected_banks = list(banks[: int(cfg.get("task_limit", len(banks)))])
    if not selected_banks:
        raise ValueError("latent RLFM evaluation has no supported endpoint bank")
    uniform_population = []
    flow_population = []
    adapted_population = []
    for task_index, bank in enumerate(selected_banks):
        generator = torch.Generator().manual_seed(int(seed) + task_index * 104729)
        source_indices = torch.randint(bank.count, (particles,), generator=generator)
        transport_key = torch.rand(particles, generator=generator)
        context = GraphTaskContext.from_tasks(
            [bank.cache.x], [bank.cache.y], probe_count=model.cfg.probe_count,
        ).to(device)
        task_token = model.encode_task(context).detach()
        _endpoint, decoded = _rollout_bank(
            model,
            bank,
            task_token,
            source_indices,
            transport_key,
            steps=steps,
            device=device,
        )
        base_candidates = _evaluate_indices(bank, decoded, coefficient_steps)
        base_rewards = torch.tensor([candidate.fitted_r2 for candidate in base_candidates])
        prior_candidates = _evaluate_indices(bank, source_indices, coefficient_steps)
        adapted_token = task_token
        adaptation = {"attempted": False, "reason": "disabled"}
        proposed_candidates = base_candidates
        if adaptation_enabled:
            with torch.enable_grad():
                adapted_token, adaptation = refine_task_token(
                    model,
                    bank,
                    task_token,
                    decoded,
                    base_rewards,
                    adaptation_cfg,
                    generator=torch.Generator().manual_seed(int(seed) + task_index * 104729 + 17),
                    device=device,
                    rollout_source_indices=source_indices,
                )
            _adapted_endpoint, adapted_indices = _rollout_bank(
                model,
                bank,
                adapted_token,
                source_indices,
                transport_key,
                steps=steps,
                device=device,
            )
            proposed_candidates = _evaluate_indices(bank, adapted_indices, coefficient_steps)
        base_best = max(candidate.fitted_r2 for candidate in base_candidates)
        proposed_best = max(candidate.fitted_r2 for candidate in proposed_candidates)
        accepted = bool(
            adaptation.get("attempted", False)
            and proposed_best > base_best + float(adaptation_cfg.get("accept_margin", 0.0))
        )
        final_candidates = proposed_candidates if accepted else base_candidates
        final_best = max(candidate.fitted_r2 for candidate in final_candidates)
        prior_best = max(candidate.fitted_r2 for candidate in prior_candidates)
        prior_rewards = [candidate.fitted_r2 for candidate in prior_candidates]
        base_population = [candidate.fitted_r2 for candidate in base_candidates]
        final_population = [candidate.fitted_r2 for candidate in final_candidates]
        prior_stats = _population_statistics(prior_rewards)
        base_stats = _population_statistics(base_population)
        final_stats = _population_statistics(final_population)
        uniform_population.extend(prior_rewards)
        flow_population.extend(base_population)
        adapted_population.extend(final_population)
        adaptation.update({
            "accepted": accepted,
            "base_best_r2": base_best,
            "proposed_best_r2": proposed_best,
        })
        task_rows.append({
            "task_id": bank.task_id,
            "bank_size": bank.count,
            "bank_best_r2": float(bank.rewards.max()),
            "prior_best_r2": prior_best,
            "base_best_r2": base_best,
            "adapted_best_r2": final_best,
            "uniform_prior_population_r2_mean": prior_stats["mean"],
            "uniform_prior_population_r2_median": prior_stats["median"],
            "flow_population_r2_mean": base_stats["mean"],
            "flow_population_r2_median": base_stats["median"],
            "adapted_flow_population_r2_mean": final_stats["mean"],
            "adapted_flow_population_r2_median": final_stats["median"],
            "flow_vs_uniform_population_r2_mean_delta": base_stats["mean"] - prior_stats["mean"],
            "flow_vs_uniform_population_r2_median_delta": base_stats["median"] - prior_stats["median"],
            "flow_vs_uniform_best_r2_delta": base_best - prior_best,
            "adapted_flow_vs_uniform_population_r2_mean_delta": final_stats["mean"] - prior_stats["mean"],
            "adapted_flow_vs_uniform_population_r2_median_delta": final_stats["median"] - prior_stats["median"],
            "adapted_flow_vs_uniform_best_r2_delta": final_best - prior_best,
            "base_success": base_best > float(cfg.get("success_r2", 0.95)),
            "adapted_success": final_best > float(cfg.get("success_r2", 0.95)),
            "base_valid_rate": sum(candidate.valid for candidate in base_candidates) / particles,
            "adapted_valid_rate": sum(candidate.valid for candidate in final_candidates) / particles,
            "base_unique_expressions": len({candidate.expression for candidate in base_candidates}),
            "adapted_unique_expressions": len({candidate.expression for candidate in final_candidates}),
            "adaptation": adaptation,
        })
        for particle, (prior, base, final) in enumerate(zip(
            prior_candidates, base_candidates, final_candidates,
        )):
            sample_rows.append({
                "schema": "latent_rlfm_sample_v1",
                "task_id": bank.task_id,
                "particle": particle,
                "expression": final.expression,
                "fitted_r2": final.fitted_r2,
                "r2": final.fitted_r2,
                "raw_r2": final.raw_r2,
                "valid": final.valid,
                "base_expression": base.expression,
                "base_fitted_r2": base.fitted_r2,
                "uniform_prior_expression": prior.expression,
                "uniform_prior_fitted_r2": prior.fitted_r2,
                "source_index": int(source_indices[particle]),
                "transport_key": float(transport_key[particle]),
                "adaptation_accepted": accepted,
                "ground_truth": "",
            })
    count = len(task_rows)
    uniform_stats = _population_statistics(uniform_population)
    flow_stats = _population_statistics(flow_population)
    adapted_stats = _population_statistics(adapted_population)
    summary = {
        "task_count": len(task_rows),
        "prior_best_r2_mean": sum(row["prior_best_r2"] for row in task_rows) / count,
        "base_best_r2_mean": sum(row["base_best_r2"] for row in task_rows) / count,
        "adapted_best_r2_mean": sum(row["adapted_best_r2"] for row in task_rows) / count,
        "uniform_prior_population_r2_mean": uniform_stats["mean"],
        "uniform_prior_population_r2_median": uniform_stats["median"],
        "flow_population_r2_mean": flow_stats["mean"],
        "flow_population_r2_median": flow_stats["median"],
        "adapted_flow_population_r2_mean": adapted_stats["mean"],
        "adapted_flow_population_r2_median": adapted_stats["median"],
        "flow_vs_uniform_population_r2_mean_delta": flow_stats["mean"] - uniform_stats["mean"],
        "flow_vs_uniform_population_r2_median_delta": flow_stats["median"] - uniform_stats["median"],
        "flow_vs_uniform_best_r2_delta_mean": sum(
            row["flow_vs_uniform_best_r2_delta"] for row in task_rows
        ) / count,
        "adapted_flow_vs_uniform_population_r2_mean_delta": adapted_stats["mean"] - uniform_stats["mean"],
        "adapted_flow_vs_uniform_population_r2_median_delta": adapted_stats["median"] - uniform_stats["median"],
        "adapted_flow_vs_uniform_best_r2_delta_mean": sum(
            row["adapted_flow_vs_uniform_best_r2_delta"] for row in task_rows
        ) / count,
        "base_task_success_rate": sum(row["base_success"] for row in task_rows) / count,
        "adapted_task_success_rate": sum(row["adapted_success"] for row in task_rows) / count,
        "adaptation_attempt_rate": sum(bool(row["adaptation"].get("attempted")) for row in task_rows) / count,
        "adaptation_accept_rate": sum(bool(row["adaptation"].get("accepted")) for row in task_rows) / count,
        "base_valid_rate": sum(row["base_valid_rate"] for row in task_rows) / count,
        "adapted_valid_rate": sum(row["adapted_valid_rate"] for row in task_rows) / count,
        "mean_bank_size": sum(row["bank_size"] for row in task_rows) / count,
        "tasks": task_rows,
    }
    return summary, sample_rows


def _endpoint_manifest(banks) -> list[dict]:
    return [
        {
            "task_id": bank.task_id,
            "candidate_count": bank.count,
            "candidates": [
                {
                    "choices": list(candidate.choices),
                    "fitted_r2": float(reward),
                    "provenance": provenance,
                }
                for candidate, reward, provenance in zip(
                    bank.candidates, bank.rewards.tolist(), bank.provenance,
                )
            ],
        }
        for bank in banks
    ]


def _checkpoint(model, anchor, cfg, bank_cfg, support, banks, *, optimizer=None, step=None, curve=None):
    provenance_counts = Counter(
        provenance for bank in banks for provenance in bank.provenance
    )
    bootstrap_count = int(provenance_counts.get("train_only_bootstrap", 0))
    return {
        "schema": CHECKPOINT_SCHEMA,
        "algorithm": ALGORITHM,
        "model": model.state_dict(),
        "model_config": model.config_dict(),
        "anchor": anchor.state_dict(),
        "anchor_config": anchor.config_dict(),
        "graph": copy.deepcopy(cfg.get("graph", {})),
        "bank": copy.deepcopy(bank_cfg),
        "source_law": "uniform_empirical_task_endpoint_bank",
        "target_law": "independent_empirical_gibbs_inverse_cdf_task_endpoint_bank",
        "auxiliary_uniform_source_key": True,
        "auxiliary_source_key_independent_of_reward_and_task": True,
        "nearest_bank_decode_uses_latent_only": True,
        "training_support": copy.deepcopy(support),
        "training_endpoint_manifest": _endpoint_manifest(banks),
        "training_endpoint_provenance_counts": dict(sorted(provenance_counts.items())),
        "gt_endpoint_supervision": bootstrap_count > 0,
        "gt_endpoint_supervision_mode_count": bootstrap_count,
        "gt_inference": False,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if step is not None:
        payload["step"] = int(step)
    if curve is not None:
        payload["curve"] = copy.deepcopy(curve)
    return payload


def load_checkpoint(path: str | Path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA or payload.get("algorithm") != ALGORITHM:
        raise ValueError("checkpoint is not an isolated latent RLFM checkpoint")
    model = LatentVelocityField(LatentVelocityConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    anchor = FunctionalSemanticAnchor(FunctionalSemanticConfig(**payload["anchor_config"])).to(device)
    anchor.load_state_dict(payload["anchor"])
    model.eval(); anchor.eval()
    return model, anchor, payload


def run_latent_rlfm(cfg: dict, *, profile_only: bool = False) -> dict:
    seed = int(cfg.get("seed", 20260719))
    random.seed(seed)
    torch.manual_seed(seed)
    runtime = cfg.get("runtime", {})
    torch.set_num_threads(int(runtime.get("torch_num_threads", 4)))
    device = _device(runtime.get("device", "auto"))
    stage = cfg.get("latent_rlfm", {})
    bank_cfg = dict(stage.get("bank", {}))
    out = Path(cfg.get(
        "results_root", "results/graph_flow/baselines/latent_rlfm",
    )) / str(cfg.get("run_tag", "gate"))
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))

    train_caches = _load_caches(
        cfg,
        "train",
        allow_gt_bootstrap=bool(bank_cfg.get("include_train_bootstrap", False)),
    )
    solver_records = load_solver_records(bank_cfg.get("solver_caches", ()))
    anchor = FunctionalSemanticAnchor(
        FunctionalSemanticConfig(**stage.get("functional_anchor", {}))
    ).to(device)
    train_banks, support = build_latent_banks(
        train_caches,
        solver_records,
        cfg.get("graph", {}),
        bank_cfg,
        anchor,
        device,
        fit_anchor_center=True,
        allowed_solver_roles=("reaction_train",),
    )
    support_summary = {
        "cache_task_count": len(train_caches),
        "supported_task_count": len(train_banks),
        "support_rate": len(train_banks) / max(len(train_caches), 1),
        "tasks": support,
    }
    provenance_counts = Counter(
        provenance for bank in train_banks for provenance in bank.provenance
    )
    support_summary["selected_provenance_counts"] = dict(sorted(provenance_counts.items()))
    support_summary["gt_endpoint_supervision"] = bool(
        provenance_counts.get("train_only_bootstrap", 0)
    )
    support_summary["gt_endpoint_supervision_mode_count"] = int(
        provenance_counts.get("train_only_bootstrap", 0)
    )
    (diagnostics / "endpoint_support.json").write_text(json.dumps(support_summary, indent=2))
    if not train_banks:
        raise ValueError("latent RLFM has no supported training endpoint bank")
    if profile_only:
        return {"status": "profile_only", "out": str(out), "support": support_summary}

    model_cfg = LatentVelocityConfig(
        latent_dim=anchor.cfg.feature_dim,
        probe_count=anchor.cfg.probe_count,
        **stage.get("model", {}),
    )
    model = LatentVelocityField(model_cfg).to(device)
    train_cfg = stage.get("train", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
    )
    generator = torch.Generator().manual_seed(seed + 17)
    curve = []
    started = time.perf_counter()
    model.train()
    checkpoint_every = max(int(train_cfg.get("checkpoint_every", 250)), 1)
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for step in range(int(train_cfg.get("steps", 1000))):
        loss, gradient_norm = _training_step(
            model, optimizer, train_banks, train_cfg, device, generator,
        )
        if step % max(int(train_cfg.get("log_every", 25)), 1) == 0:
            row = {
                "step": step,
                "loss": loss,
                "gradient_norm": gradient_norm,
                "elapsed_seconds": time.perf_counter() - started,
            }
            curve.append(row)
            print(json.dumps(row), flush=True)
            (diagnostics / "train_curve.json").write_text(json.dumps(curve, indent=2))
        if (step + 1) % checkpoint_every == 0 or step + 1 == int(train_cfg.get("steps", 1000)):
            payload = _checkpoint(
                model, anchor, cfg, bank_cfg, support_summary, train_banks,
                optimizer=optimizer, step=step + 1, curve=curve,
            )
            torch.save(payload, checkpoint_dir / f"step_{step + 1:06d}.pt")
            torch.save(payload, checkpoint_dir / "latest.pt")

    checkpoint = _checkpoint(
        model, anchor, cfg, bank_cfg, support_summary, train_banks,
        optimizer=optimizer, step=int(train_cfg.get("steps", 1000)), curve=curve,
    )
    torch.save(checkpoint, out / "latent_rlfm.pt")
    evaluation = _evaluate_from_config(model, anchor, checkpoint, cfg, device, seed=seed + 100_000)
    summary = {
        "schema": SUMMARY_SCHEMA,
        "status": "complete",
        "algorithm": ALGORITHM,
        "out": str(out),
        "training_seconds": time.perf_counter() - started,
        "training_support": support_summary,
        "evaluation": evaluation[0],
        "gt_endpoint_supervision": support_summary["gt_endpoint_supervision"],
        "gt_endpoint_supervision_mode_count": support_summary[
            "gt_endpoint_supervision_mode_count"
        ],
        "gt_inference": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "samples.jsonl").open("w") as handle:
        for row in evaluation[1]:
            handle.write(json.dumps(row) + "\n")
    return summary


def _evaluate_from_config(model, anchor, payload, cfg, device, *, seed: int):
    eval_cfg = cfg.get("latent_rlfm", {}).get("eval", {})
    split = str(eval_cfg.get("split", "test"))
    checkpoint_graph = payload.get("graph", {})
    if cfg.get("graph", {}) != checkpoint_graph:
        raise ValueError(
            "evaluation graph configuration must exactly match the latent RLFM checkpoint"
        )
    eval_caches = _load_caches(cfg, split, allow_gt_bootstrap=False)
    eval_solver = load_solver_records(eval_cfg.get("solver_caches", ()))
    eval_bank_cfg = dict(payload.get("bank", {}))
    eval_bank_cfg.update(eval_cfg.get("bank", {}))
    eval_bank_cfg["include_train_bootstrap"] = False
    banks, support = build_latent_banks(
        eval_caches,
        eval_solver,
        payload.get("graph", cfg.get("graph", {})),
        eval_bank_cfg,
        anchor,
        device,
        fit_anchor_center=False,
        allowed_solver_roles=("test_time_adaptation",),
    )
    if not banks:
        raise ValueError("latent RLFM evaluation has no supported endpoint bank")
    summary, samples = evaluate_banks(model, banks, eval_cfg, device, seed=seed)
    summary["endpoint_support"] = {
        "cache_task_count": len(eval_caches),
        "supported_task_count": len(banks),
        "support_rate": len(banks) / max(len(eval_caches), 1),
        "tasks": support,
        "solver_caches": [str(value) for value in eval_cfg.get("solver_caches", ())],
        "test_time_solver_mode_count": sum(
            int(row.get("solver_mode_count", 0)) for row in support
        ),
        "gt_inference": False,
    }
    return summary, samples


def evaluate_latent_rlfm_checkpoint(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 20260719))
    device = _device(cfg.get("runtime", {}).get("device", "auto"))
    out = Path(cfg.get(
        "results_root", "results/graph_flow/baselines/latent_rlfm",
    )) / str(cfg.get("run_tag", "gate"))
    checkpoint_path = Path(
        cfg.get("latent_rlfm", {}).get("eval", {}).get("checkpoint", out / "latent_rlfm.pt")
    )
    model, anchor, payload = load_checkpoint(checkpoint_path, device)
    evaluation, samples = _evaluate_from_config(
        model, anchor, payload, cfg, device, seed=seed + 100_000,
    )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "status": "complete",
        "algorithm": ALGORITHM,
        "out": str(out),
        "evaluation": evaluation,
        "gt_endpoint_supervision": bool(payload.get("gt_endpoint_supervision", False)),
        "gt_endpoint_supervision_mode_count": int(
            payload.get("gt_endpoint_supervision_mode_count", 0)
        ),
        "gt_inference": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "eval_samples.jsonl").open("w") as handle:
        for row in samples:
            handle.write(json.dumps(row) + "\n")
    return summary


__all__ = [
    "ALGORITHM",
    "build_latent_banks",
    "collect_candidate_records",
    "evaluate_latent_rlfm_checkpoint",
    "load_checkpoint",
    "load_solver_records",
    "refine_task_token",
    "run_latent_rlfm",
]
