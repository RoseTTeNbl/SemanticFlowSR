#!/usr/bin/env python3
"""Plan or execute the SLFM SR-benchmark noise-recovery matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval/graph_route_mixture_formula_dev.yaml")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--semantic-metric", default="results/graph_flow/mainline/semantic_metric/sorted_projective_jl_r128_p80/semantic_metric.pt")
    parser.add_argument("--noise-levels", nargs="+", type=float, default=(0.0, 0.01, 0.05, 0.1))
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="results/graph_flow/v2/noise_recovery_v1")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for level in args.noise_levels:
        for seed in args.seeds:
            label = str(level).replace(".", "p")
            tag = f"noise_recovery_v1/noise{label}_seed{seed}"
            command = [
                sys.executable, "scripts/run_slfm_eval.py",
                "--config", args.config,
                "--reference", args.reference,
                "--semantic-metric", args.semantic_metric,
                "--run-tag", tag,
                "--task-limit", "34",
                "--device", args.device,
                "--noise-level", str(level),
                "--noise-seed", str(seed),
            ]
            jobs.append({"noise_level": level, "seed": seed, "command": command})
            if args.execute:
                subprocess.run(command, check=True)
    (output / "plan.json").write_text(json.dumps(jobs, indent=2))
    if not args.execute:
        print(json.dumps(jobs, indent=2))
        return

    rows = []
    for job in jobs:
        label = str(job["noise_level"]).replace(".", "p")
        summary_path = Path("results/graph_flow/v2") / (
            f"noise_recovery_v1/noise{label}_seed{job['seed']}/summary.json"
        )
        payload = json.loads(summary_path.read_text())
        rows.append({
            "method": "slfm",
            "noise_level_rms": job["noise_level"],
            "seed": job["seed"],
            "n_records": payload.get("complete_task_count", 0),
            "r2_mean": payload.get("refined_mean_best_r2", -1.0),
            "recovery_r2_gt_0_95": payload.get("refined_success_rate", 0.0),
            "off_library_win_rate": payload.get("off_library_win_rate", 0.0),
        })
    (output / "noise_recovery_summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
