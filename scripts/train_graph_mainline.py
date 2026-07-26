#!/usr/bin/env python3
"""Train the retained references, semantic metric, or analytic refinement gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import yaml

from semflow_sr.graph_flow.mainline.reference import train_reference
from semflow_sr.graph_flow.mainline.semantic_metric_training import train_semantic_metric
from semflow_sr.graph_flow.mainline.on_policy_semantic_reference import (
    train_on_policy_semantic_reference,
)
from run_semantic_task_refinement import run as run_semantic_refinement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/graph_mainline.yaml")
    parser.add_argument(
        "--stage", default="reference",
        choices=(
            "reference", "semantic_metric", "semantic_refine", "on_policy_reference",
        ),
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--device")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--ode-steps", type=int)
    parser.add_argument("--semantic-checkpoint")
    parser.add_argument("--initial-checkpoint")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    stage_key = (
        "semantic_refinement_stage"
        if args.stage == "semantic_refine" else f"{args.stage}_stage"
    )
    if args.run_tag:
        cfg["run_tag"] = args.run_tag
        cfg.setdefault(stage_key, {})["run_tag"] = args.run_tag
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.train_limit is not None:
        cfg.setdefault("data", {})["train_limit"] = int(args.train_limit)
    if args.test_limit is not None:
        cfg.setdefault("data", {})["test_limit"] = int(args.test_limit)
    if args.particles is not None:
        cfg.setdefault("eval", {})["particles"] = int(args.particles)
        if args.stage == "on_policy_reference":
            cfg.setdefault(stage_key, {})["validation_particles"] = int(args.particles)
    if args.ode_steps is not None:
        cfg.setdefault("eval", {})["ode_steps"] = int(args.ode_steps)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)
        cfg.setdefault("train", {})["warm_start_epochs"] = int(args.epochs)
        cfg.setdefault("reference_stage", {})["epochs"] = int(args.epochs)
    if args.semantic_checkpoint:
        cfg.setdefault("semantic_refinement_stage", {})["semantic_checkpoint"] = str(
            args.semantic_checkpoint
        )
    if args.initial_checkpoint:
        cfg.setdefault("train", {})["initial_checkpoint"] = str(
            args.initial_checkpoint
        )
    if args.resume_checkpoint:
        cfg.setdefault(stage_key, {})["resume_checkpoint"] = str(
            args.resume_checkpoint
        )
    if args.steps is not None:
        cfg.setdefault(stage_key, {})["steps"] = int(args.steps)
    if args.log_every is not None:
        cfg.setdefault(stage_key, {})["log_every"] = int(args.log_every)
    if args.stage == "reference":
        result = train_reference(cfg, profile_only=args.profile_only)
    elif args.stage == "on_policy_reference":
        result = train_on_policy_semantic_reference(cfg, profile_only=args.profile_only)
    elif args.stage == "semantic_metric":
        result = train_semantic_metric(cfg, profile_only=args.profile_only)
    else:
        if args.profile_only:
            raise ValueError("semantic_refine is a task-level evaluation stage")
        stage = cfg.get("semantic_refinement_stage", {})
        output_root = Path(stage.get(
            "results_root", "results/graph_flow/mainline/semantic_metric_simplex_flow",
        )) / str(stage.get("run_tag", cfg.get("run_tag", "semantic_refine")))
        output_root.mkdir(parents=True, exist_ok=True)
        stage_args = SimpleNamespace(
            config=str(args.config),
            reference=str(stage["reference_checkpoint"]),
            semantic_metric=str(stage["semantic_checkpoint"]),
            semantic_field="",
            projector=str(stage.get("projector", "route_tilt")),
            teacher_ridge=float(stage.get("teacher_ridge", 1.0e-3)),
            balance_route_rows=bool(stage.get("balance_route_rows", False)),
            exact_replicator_step=bool(stage.get("exact_replicator_step", True)),
            output=str(output_root / "summary.json"),
            device=str(args.device or cfg.get("runtime", {}).get("device", "cpu")),
            split=str(stage.get("split", "test")),
            task_limit=int(args.test_limit or stage.get("task_limit", 8)),
            task_offset=int(stage.get("task_offset", 0)),
            particles=int(args.particles or stage.get("particles", 4)),
            ode_steps=int(args.ode_steps or stage.get("ode_steps", 8)),
            support_threshold=float(stage.get("support_threshold", 0.01)),
            support_rounds=int(stage.get("support_rounds", 2)),
            support_samples=int(stage.get("support_samples", 32)),
            support_elites=int(stage.get("support_elites", 8)),
            support_size=int(stage.get("support_size", 16)),
            importance_chart_samples=int(stage.get("importance_chart_samples", 0)),
            minimum_support_r2=float(stage.get("minimum_support_r2", 0.50)),
            reward_beta=float(stage.get("reward_beta", 16.0)),
            target_ess_ratio=float(stage.get("target_ess_ratio", 0.35)),
            terminal_ess=float(stage.get("terminal_ess", 0.0)),
            anneal_power=float(stage.get("anneal_power", 1.0)),
            refinement_rounds=int(stage.get("refinement_rounds", 4)),
            refinement_step=float(stage.get("refinement_step", 0.05)),
            trust_radius=float(stage.get("trust_radius", 0.05)),
            support_prior_mass=float(stage.get("support_prior_mass", 0.0)),
            particle_local_law=bool(stage.get("particle_local_law", True)),
            responsibility_temperature=float(
                stage.get("responsibility_temperature", 1.0)
            ),
        )
        result = run_semantic_refinement(stage_args)
        Path(stage_args.output).write_text(json.dumps(result, indent=2))
        (output_root / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(result, indent=2))
    if result.get("status") in {"profile_rejected", "support_rejected"}:
        sys.exit(2)


if __name__ == "__main__":
    main()
