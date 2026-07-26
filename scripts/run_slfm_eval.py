#!/usr/bin/env python3
"""Unified task-level SLFM evaluation and ablation entrypoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_semantic_task_refinement import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument(
        "--semantic-metric",
        default="results/graph_flow/mainline/semantic_metric/sorted_projective_jl_r128_p80/semantic_metric.pt",
    )
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--variant", choices=("main", "no_search", "one_particle", "no_adapt"), default="main")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--task-limit", type=int, default=200)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--particles", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=16)
    parser.add_argument("--support-rounds", type=int, default=3)
    parser.add_argument("--support-samples", type=int, default=64)
    parser.add_argument("--support-size", type=int, default=32)
    parser.add_argument("--refinement-rounds", type=int, default=3)
    parser.add_argument("--reward-beta", type=float, default=128.0)
    parser.add_argument("--target-ess-ratio", type=float, default=0.05)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=0)
    args = parser.parse_args()

    particles = 1 if args.variant == "one_particle" else int(args.particles)
    refinement_rounds = 0 if args.variant == "no_adapt" else int(args.refinement_rounds)
    support_rounds = 0 if args.variant == "no_search" else int(args.support_rounds)
    namespace = SimpleNamespace(
        config=args.config,
        reference=args.reference,
        semantic_metric=args.semantic_metric,
        semantic_field="",
        projector="analytic",
        teacher_ridge=0.001,
        balance_route_rows=False,
        exact_replicator_step=True,
        device=args.device,
        split=args.split,
        task_limit=args.task_limit,
        task_offset=args.task_offset,
        particles=particles,
        ode_steps=args.ode_steps,
        support_threshold=0.01,
        support_rounds=support_rounds,
        support_samples=args.support_samples,
        support_elites=8,
        support_size=args.support_size,
        importance_chart_samples=0,
        minimum_support_r2=-1.0,
        reward_beta=args.reward_beta,
        target_ess_ratio=args.target_ess_ratio,
        terminal_ess=1.0,
        anneal_power=1.0,
        refinement_rounds=refinement_rounds,
        refinement_step=0.05,
        trust_radius=0.05,
        support_prior_mass=0.0,
        particle_local_law=True,
        responsibility_temperature=1.0,
        noise_level=args.noise_level,
        noise_seed=args.noise_seed,
    )
    result = run(namespace)
    output = Path("results/graph_flow/v2") / args.run_tag
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    (output / "resolved_args.json").write_text(json.dumps(vars(args), indent=2))
    with (output / "per_task.jsonl").open("w") as handle:
        for row in result.get("tasks", ()):
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
