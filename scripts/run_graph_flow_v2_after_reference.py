#!/usr/bin/env python3
"""Wait for the production reference, then run task adaptation evaluations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference-run",
        type=Path,
        default=Path("results/graph_flow/v2/reference_robust_v1"),
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    reference = args.reference_run / "reference_flow.pt"
    while not reference.exists():
        time.sleep(max(int(args.poll_seconds), 10))

    gate_output = Path("results/graph_flow/v2/exchange_deployment_gate/summary.json")
    gate_command = [
        sys.executable, "scripts/run_reference_only_exchange_gate.py",
        "--config", "configs/train/graph_exchange_deployment_gate_v1.yaml",
        "--reference", str(reference),
        "--tasks", "8",
        "--device", args.device,
        "--output", str(gate_output),
    ]
    gate_completed = subprocess.run(gate_command, check=False)
    gate_status = {
        "run_tag": "exchange_deployment_gate",
        "returncode": gate_completed.returncode,
        "command": gate_command,
    }
    (args.reference_run / "downstream_status.json").write_text(
        json.dumps([gate_status], indent=2)
    )
    if gate_completed.returncode != 0 or not gate_output.exists():
        return
    gate = json.loads(gate_output.read_text())
    gate_passed = bool(
        gate.get("adapted_best_r2_gain") is not None
        and float(gate["adapted_best_r2_gain"]) > 0.0
        and gate.get("adapted_population_mean_r2") is not None
        and float(gate["adapted_population_mean_r2"]) > 0.0
        and gate.get("semantic_cosine_mean") is not None
        and float(gate["semantic_cosine_mean"]) > 0.5
    )
    gate_status["gate_passed"] = gate_passed
    gate_status["metrics"] = {
        key: gate.get(key) for key in (
            "baseline_best_r2_mean", "adapted_best_r2_mean",
            "adapted_best_r2_gain", "baseline_population_mean_r2",
            "adapted_population_mean_r2", "semantic_cosine_mean",
            "semantic_relative_error_mean", "population_success", "valid_rate",
        )
    }
    (args.reference_run / "downstream_status.json").write_text(
        json.dumps([gate_status], indent=2)
    )
    if not gate_passed:
        return

    jobs = [
        ("eval_test200_v1", "configs/eval/graph_route_mixture_trajectory_task121.yaml", "main", 200),
        ("eval_srbench_v1", "configs/eval/graph_route_mixture_formula_dev.yaml", "main", 34),
        ("ablation_no_search_v1", "configs/eval/graph_route_mixture_formula_dev.yaml", "no_search", 34),
        ("ablation_one_particle_v1", "configs/eval/graph_route_mixture_formula_dev.yaml", "one_particle", 34),
        ("ablation_no_adapt_v1", "configs/eval/graph_route_mixture_formula_dev.yaml", "no_adapt", 34),
    ]
    status = [gate_status]
    for tag, config, variant, limit in jobs:
        command = [
            sys.executable, "scripts/run_slfm_eval.py",
            "--config", config,
            "--reference", str(reference),
            "--run-tag", tag,
            "--variant", variant,
            "--task-limit", str(limit),
            "--device", args.device,
        ]
        completed = subprocess.run(command, check=False)
        status.append({"run_tag": tag, "returncode": completed.returncode, "command": command})
        (args.reference_run / "downstream_status.json").write_text(json.dumps(status, indent=2))
        if completed.returncode != 0:
            break
    if status and all(row["returncode"] == 0 for row in status):
        noise_command = [
            sys.executable, "scripts/run_slfm_noise_recovery.py",
            "--reference", str(reference),
            "--device", args.device,
            "--execute",
        ]
        completed = subprocess.run(noise_command, check=False)
        status.append({
            "run_tag": "noise_recovery_v1",
            "returncode": completed.returncode,
            "command": noise_command,
        })
        (args.reference_run / "downstream_status.json").write_text(json.dumps(status, indent=2))
    if status and all(row["returncode"] == 0 for row in status):
        subprocess.run([
            sys.executable, "scripts/build_graph_flow_v2_results.py",
            "--runs", *(tag for tag, _config, _variant, _limit in jobs),
        ], check=False)


if __name__ == "__main__":
    main()
