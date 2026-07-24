#!/usr/bin/env python3
"""Measure whether semantic straight-line targets are realizable by graph states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.data import (
    endpoint_for_candidate,
    evaluate_candidate,
    sample_candidate_choices,
    sample_sources,
)
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.geometry import sphere_bridge, sphere_to_probability
from semflow_sr.graph_flow.mainline.distributional_semantics import (
    DistributionalSemanticConfig,
    DistributionalSemanticEncoder,
    minimum_fisher_horizontal_lift,
)
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs
from semflow_sr.sr.ast import eval_expr
from semflow_sr.sr.parser import parse_formula


FORMULAS = (
    "x0**2",
    "exp(x0)",
    "x0 + x1**2",
    "sin(x0) + x1**2",
)


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    denom = first.norm() * second.norm()
    return float((first @ second / denom.clamp_min(1.0e-12)).item())


def _pairwise_mean_cosine(values: list[torch.Tensor]) -> float:
    if len(values) < 2:
        return 1.0
    scores = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            scores.append(_cosine(values[left], values[right]))
    return float(sum(scores) / len(scores))


def _choice_log_probability(spec, probability, choices):
    result = torch.zeros(len(choices), dtype=probability.dtype)
    for row in range(spec.num_rows):
        begin = int(spec.row_ptr[row])
        result += probability[begin + choices[:, row]].clamp_min(1.0e-12).log()
    return result


def _mixture_completion_bank(spec, proposals, count_per_component, seed):
    generator = torch.Generator().manual_seed(seed)
    choices = torch.cat([
        sample_candidate_choices(
            spec, count_per_component, generator, prior=proposal.cpu(),
        )
        for proposal in proposals
    ], dim=0)
    component_log_probability = torch.stack([
        _choice_log_probability(spec, proposal.cpu(), choices)
        for proposal in proposals
    ], dim=1)
    proposal_log_probability = torch.logsumexp(
        component_log_probability - torch.log(torch.tensor(float(len(proposals)))),
        dim=1,
    )
    return choices, proposal_log_probability


def diagnose(seed: int = 20260719) -> dict:
    torch.manual_seed(seed)
    spec = build_graph_spec(
        2,
        num_layers=2,
        primitives=("identity", "add", "mul", "square", "exp", "sin"),
    )
    batch = pack_graphs([spec])
    x0 = torch.linspace(-1.2, 1.2, 64)
    x1 = torch.linspace(0.9, -0.7, 64)
    x = torch.stack([x0, x1], dim=1)
    source = sample_sources(spec, 1, torch.Generator().manual_seed(seed))[0]
    encoder = DistributionalSemanticEncoder(DistributionalSemanticConfig(
        sample_count=32,
        feature_dim=16,
        probe_count=8,
        affine_invariant=True,
        sign_invariant=True,
        sample_seed=seed,
        lift_damping=1.0e-6,
        rank_rtol=1.0e-2,
    ))
    task_results = []
    for task_index, formula in enumerate(FORMULAS):
        expression = parse_formula(formula, ["x0", "x1"])
        compiled = compile_expression(spec, expression)
        if compiled is None:
            task_results.append({"formula": formula, "status": "compile_failed"})
            continue
        decoded = decode_choices(spec, compiled.choices)
        y = eval_expr(expression, x)
        candidate = evaluate_candidate(
            decoded, spec, x, y,
            coefficient_steps=12,
            coefficient_initializers=compiled.coefficient_initializers,
        )
        endpoint, _active = endpoint_for_candidate(
            spec, source, candidate, epsilon=0.10,
        )
        context = GraphTaskContext.from_tasks([x], [y], probe_count=8)
        source_sphere, _ = sphere_bridge(batch, source, source, 0.0)
        source_semantic = encoder(
            batch, source_sphere, context, sample_count=256,
            seed=seed + 10_000 + task_index,
        ).embedding[0]
        endpoint_choices = torch.tensor([candidate.choices], dtype=torch.long)
        endpoint_semantic = encoder.estimate_choices(
            batch,
            sphere_bridge(batch, endpoint, endpoint, 0.0)[0],
            context,
            [endpoint_choices],
        ).embedding[0]
        semantic_target = endpoint_semantic - source_semantic
        proposal_probabilities = []
        for proposal_time in (0.0, 0.25, 0.5, 0.75, 0.9):
            proposal_sphere, _ = sphere_bridge(batch, source, endpoint, proposal_time)
            proposal_probabilities.append(
                sphere_to_probability(batch, proposal_sphere).detach().cpu()
            )
        time_records = []
        for time in (0.0, 0.25, 0.5, 0.75, 0.9):
            sphere, _bridge_velocity = sphere_bridge(batch, source, endpoint, time)
            sample_records = []
            for sample_count in (8, 16, 32, 64):
                lifts = []
                reachability = []
                commutation = []
                ranks = []
                conditions = []
                ess_values = []
                for repeat in range(3):
                    bank_choices, bank_log_probability = _mixture_completion_bank(
                        spec,
                        proposal_probabilities,
                        sample_count,
                        seed + task_index * 1000 + sample_count * 31 + repeat,
                    )
                    estimate, importance_ess = encoder.estimate_importance_bank(
                        batch,
                        sphere,
                        context,
                        [bank_choices],
                        [bank_log_probability],
                    )
                    lifted = minimum_fisher_horizontal_lift(
                        batch,
                        sphere,
                        estimate.jacobian_transpose,
                        semantic_target.unsqueeze(0),
                        damping=1.0e-6,
                        rank_rtol=1.0e-2,
                    )
                    target_energy = semantic_target.square().sum().clamp_min(1.0e-12)
                    reachability.append(float(
                        (lifted.reachable_target[0].square().sum() / target_energy).item()
                    ))
                    commutation.append(float(
                        (lifted.residual_norm[0]
                         / lifted.reachable_target[0].norm().clamp_min(1.0e-8)).item()
                    ))
                    ranks.append(int(lifted.effective_rank[0].item()))
                    conditions.append(float(lifted.condition_number[0].item()))
                    ess_values.append(float(importance_ess[0].item()))
                    lifts.append(lifted.velocity.detach())
                sample_records.append({
                    "sample_count_per_component": sample_count,
                    "completion_count": sample_count * len(proposal_probabilities),
                    "reachability_mean": sum(reachability) / len(reachability),
                    "commutation_error_mean": sum(commutation) / len(commutation),
                    "effective_rank_mean": sum(ranks) / len(ranks),
                    "condition_number_mean": sum(conditions) / len(conditions),
                    "importance_ess_mean": sum(ess_values) / len(ess_values),
                    "cross_seed_lift_cosine": _pairwise_mean_cosine(lifts),
                })
            time_records.append({"t": time, "samples": sample_records})
        task_results.append({
            "formula": formula,
            "status": "ok",
            "candidate_r2": candidate.fitted_r2,
            "semantic_target_norm": float(semantic_target.norm().item()),
            "times": time_records,
        })
    ok = [task for task in task_results if task.get("status") == "ok"]
    stable = [
        sample
        for task in ok for time in task["times"] for sample in time["samples"]
        if sample["sample_count_per_component"] == 64
    ]
    return {
        "seed": seed,
        "graph_signature": spec.graph_signature,
        "task_count": len(ok),
        "summary_stable_bank": {
            "sample_count_per_component": 64,
            "completion_count": 320,
            "reachability_mean": sum(v["reachability_mean"] for v in stable) / max(len(stable), 1),
            "commutation_error_mean": sum(v["commutation_error_mean"] for v in stable) / max(len(stable), 1),
            "cross_seed_lift_cosine_mean": sum(v["cross_seed_lift_cosine"] for v in stable) / max(len(stable), 1),
            "effective_rank_mean": sum(v["effective_rank_mean"] for v in stable) / max(len(stable), 1),
            "importance_ess_mean": sum(v["importance_ess_mean"] for v in stable) / max(len(stable), 1),
        },
        "tasks": task_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument(
        "--out",
        default="results/graph_flow/mainline/semantic_image_flow/diagnostics/reachability_small_graph.json",
    )
    args = parser.parse_args()
    result = diagnose(args.seed)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary_stable_bank"], indent=2))
    print(path)


if __name__ == "__main__":
    main()
