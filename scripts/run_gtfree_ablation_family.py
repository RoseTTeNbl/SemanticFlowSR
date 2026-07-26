#!/usr/bin/env python3
"""Run the GT-free mechanism-ablation family and aggregate one table.

Every variant is evaluated by the deployment gate (observation-only
reference/CEM/GP support, steps=0 frozen field) on the same test tasks.
Each run additionally records a no-guidance trunk baseline
(``baseline_task_metrics``, target=None), so the family yields:

  trunk-only < mirror-only (s_u, r=0) < A-product < A+B geomean

plus an eval-side B ablation (A+B head under product weights).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

AB_CKPT = (
    "results/graph_flow/v3/"
    "exchange_reference_gate32_stage1_conditioned_geomean_gate100_gpu1/"
    "reference_flow.pt"
)
A_CKPT = (
    "results/graph_flow/_archive/exchange_gates_20260726/"
    "exchange_reference_gate32_stage1_conditioned_product_gate100_gpu1/"
    "reference_flow.pt"
)
TRUNK_CKPT = (
    "results/graph_flow/reference/"
    "gt_canonical_causal_stratified_native5_1600_full/reference_flow.pt"
)

VARIANTS = (
    # (tag, checkpoint, length_normalize, paper_name)
    # Directory tags are internal; paper_name is the only label that may
    # appear in manuscript assets (no internal debug codenames).
    (
        "ab_geomean", AB_CKPT, True,
        "SLFM guidance (tempered bank)",
    ),
    (
        "ab_product_eval", AB_CKPT, False,
        "likelihood-weighted bank at eval (non-tempered)",
    ),
    (
        "a_product", A_CKPT, False,
        "likelihood-weighted bank, trained (non-tempered)",
    ),
    (
        "mirror_only", TRUNK_CKPT, True,
        "analytic guidance only (no learned residual)",
    ),
)
# Every run's baseline_task_metrics block additionally measures
# "unguided simplex flow" (trunk rollout, no latent guidance).


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def aggregate(root: Path) -> dict:
    table = []
    for tag, checkpoint, length_normalize, paper_name in VARIANTS:
        summary_path = root / tag / "summary.json"
        if not summary_path.is_file():
            table.append({"variant": tag, "paper_name": paper_name, "status": "missing"})
            continue
        payload = json.loads(summary_path.read_text())
        tasks = [
            row for row in payload.get("tasks", ())
            if row.get("status") == "complete"
        ]
        adapted = [
            (row.get("task_metrics") or [{}])[0] for row in tasks
        ]
        baseline = [
            (row.get("baseline_task_metrics") or [{}])[0] for row in tasks
        ]
        ceilings = [item.get("support_best_r2") for item in adapted]
        bests = [item.get("best_r2") for item in adapted]
        # Algorithm-2 answer convention: the system returns the best member
        # of bank ∪ decoded particles, so the headline metric is their max.
        system_bests = [
            max(value for value in pair if value is not None)
            if any(value is not None for value in pair) else None
            for pair in zip(ceilings, bests)
        ]
        table.append({
            "variant": tag,
            "paper_name": paper_name,
            "checkpoint": checkpoint,
            "support_length_normalize": length_normalize,
            "tasks": len(tasks),
            "support_ceiling_mean": _mean(ceilings),
            "support_ceiling_gt_095": sum(
                1 for value in ceilings if value is not None and value > 0.95
            ),
            "best_r2_mean": _mean(bests),
            "best_gt_095": sum(
                1 for value in bests if value is not None and value > 0.95
            ),
            "system_best_r2_mean": _mean(system_bests),
            "system_best_gt_095": sum(
                1 for value in system_bests if value is not None and value > 0.95
            ),
            "population_mean_r2": _mean(
                [item.get("population_mean_r2") for item in adapted]
            ),
            "population_success_mean": _mean(
                [item.get("population_success") for item in adapted]
            ),
            "valid_rate_mean": _mean(
                [item.get("valid_rate") for item in adapted]
            ),
            "realization_ratio_mean": _mean([
                best / max(ceiling, 1.0e-6)
                for best, ceiling in zip(bests, ceilings)
                if best is not None and ceiling is not None
            ]),
            "baseline_best_r2_mean": _mean(
                [item.get("best_r2") for item in baseline]
            ),
            "baseline_population_mean_r2": _mean(
                [item.get("population_mean_r2") for item in baseline]
            ),
            "bank_weighted_effective_rank_mean": _mean([
                row.get("bank_weighted_semantic_effective_rank_mean")
                for row in tasks
            ]),
            "bank_uniform_ess_mean": _mean([
                row.get("bank_uniform_ess_mean") for row in tasks
            ]),
            "validation_gt_free": all(
                bool(row.get("validation_gt_free")) for row in tasks
            ) if tasks else None,
        })
    return {"variants": table}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-root",
        default="results/graph_flow/v2/ablation_gate100_gtfree",
    )
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        for tag, checkpoint, length_normalize, _paper_name in VARIANTS:
            command = [
                sys.executable, "scripts/run_reference_only_exchange_gate.py",
                "--reference", checkpoint,
                "--tasks", str(int(args.tasks)),
                "--steps", "0",
                "--device", args.device,
                "--support-source", "reference_cem_gp",
                (
                    "--support-length-normalize" if length_normalize
                    else "--no-support-length-normalize"
                ),
                "--output", str(root / tag / "summary.json"),
            ]
            print(f"[ablation] {tag}: {' '.join(command)}", flush=True)
            subprocess.run(command, check=True)
            (root / "ablation_summary.json").write_text(
                json.dumps(aggregate(root), indent=2),
            )
    report = aggregate(root)
    (root / "ablation_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
