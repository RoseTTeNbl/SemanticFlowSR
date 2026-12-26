#!/usr/bin/env python3
"""Unified task-level SLFM evaluation and ablation entrypoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from semflow_sr.graph_flow.mainline.inference import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument(
        "--semantic-metric",
        default="checkpoints/semantic_metric.pt",
    )
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--output-root", default="runs/evaluation")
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
    parser.set_defaults(
        semantic_field="",
        projector="analytic",
        teacher_ridge=0.001,
        balance_route_rows=False,
        exact_replicator_step=True,
        support_threshold=0.01,
        support_elites=8,
        importance_chart_samples=0,
        minimum_support_r2=-1.0,
        terminal_ess=1.0,
        anneal_power=1.0,
        refinement_step=0.05,
        trust_radius=0.05,
        support_prior_mass=0.0,
        particle_local_law=True,
        responsibility_temperature=1.0,
    )
    args = parser.parse_args()
    if args.variant == "one_particle":
        args.particles = 1
    if args.variant in {"no_search", "no_adapt"}:
        args.support_rounds = 0
    if args.variant == "no_adapt":
        args.refinement_rounds = 0
    result = run(args)
    output = Path(args.output_root) / args.run_tag
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    (output / "resolved_args.json").write_text(json.dumps(vars(args), indent=2))
    with (output / "per_task.jsonl").open("w") as handle:
        for row in result.get("tasks", ()):
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
