#!/usr/bin/env python3
"""Reproduce the public SLFM and RLFM experiments from a clean checkout."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(*args: str) -> None:
    command = [str(arg) for arg in args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(*, smoke: bool) -> None:
    if smoke:
        run(
            PYTHON, "scripts/generate_symbolicgpt_subset.py",
            "--root", "data/symbolicgpt_smoke",
            "--train_count", "32", "--val_count", "8", "--test_count", "8",
            "--num_vars_min", "1", "--num_vars_max", "3",
            "--num_points", "48", "--max_depth", "3",
            "--seed", "20260718", "--depth-balanced",
        )
        run(
            PYTHON, "scripts/build_sorted_projective_semantic_metric.py",
            "--output", "checkpoints/semantic_metric_smoke.pt",
            "--embedding-dim", "64", "--probe-count", "48",
        )
        return
    run(
        PYTHON, "scripts/generate_symbolicgpt_subset.py",
        "--root", "data/symbolicgpt_depthbalanced_2000_200_200",
        "--train_count", "2000", "--val_count", "200", "--test_count", "200",
        "--num_vars_min", "1", "--num_vars_max", "5",
        "--num_points", "100", "--max_depth", "4",
        "--seed", "20260718", "--depth-balanced",
    )
    run(
        PYTHON, "scripts/build_sorted_projective_semantic_metric.py",
        "--output", "checkpoints/semantic_metric.pt",
        "--embedding-dim", "128", "--probe-count", "80",
    )
    run(
        PYTHON, "scripts/materialize_formula_benchmark.py",
        "--seeds", "0", "--out", "data/materialized",
    )


def train(*, smoke: bool, device: str) -> None:
    slfm = "configs/slfm_smoke.yaml" if smoke else "configs/slfm.yaml"
    rlfm = "configs/rlfm_smoke.yaml" if smoke else "configs/rlfm.yaml"
    run(PYTHON, "scripts/train_exchange_reference_v2.py", "--config", slfm, "--device", device)
    run(PYTHON, "scripts/train_graph_rlfm.py", "--config", rlfm, "--device", device)


def evaluate_smoke(device: str) -> None:
    run(
        PYTHON, "scripts/run_slfm_eval.py",
        "--config", "configs/eval_smoke.yaml",
        "--reference", "runs/smoke/slfm/smoke_stage1/reference_flow.pt",
        "--semantic-metric", "checkpoints/semantic_metric_smoke.pt",
        "--run-tag", "smoke", "--output-root", "runs/smoke/evaluation",
        "--task-limit", "2", "--particles", "4", "--ode-steps", "2",
        "--support-rounds", "1", "--support-samples", "8",
        "--support-size", "8", "--refinement-rounds", "1", "--device", device,
    )
    run(PYTHON, "scripts/train_graph_rlfm.py", "--config", "configs/rlfm_smoke.yaml", "--device", device, "--eval-only")


def slfm_eval(
    *, config: str, reference: str, tag: str, device: str,
    variant: str = "main", noise: float = 0.0,
) -> None:
    task_limit = "34" if "classic34" in config else "200"
    run(
        PYTHON, "scripts/run_slfm_eval.py",
        "--config", config,
        "--reference", reference,
        "--semantic-metric", "checkpoints/semantic_metric.pt",
        "--run-tag", tag, "--output-root", "runs/evaluation",
        "--variant", variant, "--task-limit", task_limit,
        "--particles", "32", "--ode-steps", "16",
        "--support-rounds", "3", "--support-samples", "64",
        "--support-size", "32", "--refinement-rounds", "3",
        "--reward-beta", "128", "--target-ess-ratio", "0.05",
        "--noise-level", str(noise), "--device", device,
    )


def evaluate_full(device: str) -> None:
    reference = "runs/slfm/stage1/reference_flow.pt"
    slfm_eval(
        config="configs/eval_symbolicgpt.yaml", reference=reference,
        tag="symbolicgpt200", device=device,
    )
    slfm_eval(
        config="configs/eval_classic34.yaml", reference=reference,
        tag="classic34", device=device,
    )
    for variant in ("no_search", "one_particle", "no_adapt"):
        slfm_eval(
            config="configs/eval_classic34.yaml", reference=reference,
            tag=f"ablation_{variant}", variant=variant, device=device,
        )
    for noise in (0.01, 0.05, 0.10):
        slfm_eval(
            config="configs/eval_classic34.yaml", reference=reference,
            tag=f"noise_{str(noise).replace('.', 'p')}", noise=noise, device=device,
        )
    run(PYTHON, "scripts/train_graph_rlfm.py", "--config", "configs/rlfm.yaml", "--device", device, "--eval-only")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("prepare", "smoke", "train", "evaluate", "all"),
        help="Reproduction stage to execute.",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(smoke=False)
    elif args.mode == "smoke":
        prepare(smoke=True); train(smoke=True, device=args.device); evaluate_smoke(args.device)
    elif args.mode == "train":
        train(smoke=False, device=args.device)
    elif args.mode == "evaluate":
        evaluate_full(args.device)
    else:
        prepare(smoke=False); train(smoke=False, device=args.device); evaluate_full(args.device)


if __name__ == "__main__":
    main()
