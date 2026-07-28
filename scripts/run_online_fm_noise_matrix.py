#!/usr/bin/env python3
"""Evaluate a frozen online-FM baseline under train-target noise."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def level_tag(level: float) -> str:
    return f"{level:g}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", required=True, choices=("rlfm_token", "dfm_graph"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", default="data/generated/classic34_fm_bridge")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--noise-levels", nargs="+", type=float, default=(0.0, 0.01, 0.05, 0.1))
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evaluator = Path(__file__).with_name("eval_online_fm_checkpoint.py")
    rows = []
    for seed in args.seeds:
        for level in args.noise_levels:
            target = out / f"{args.algorithm}_noise{level_tag(level)}_seed{seed}.json"
            if not target.exists():
                command = [
                    sys.executable, str(evaluator),
                    "--run-dir", args.run_dir,
                    "--algorithm", args.algorithm,
                    "--data-root", args.data_root,
                    "--split", "test",
                    "--device", args.device,
                    "--out", str(target),
                    "--particles", str(args.particles),
                    "--steps", str(args.steps),
                    "--noise-level", str(level),
                    "--noise-seed", str(seed),
                ]
                print("running", args.algorithm, "noise", level, "seed", seed, flush=True)
                subprocess.run(command, check=True)
            payload = json.loads(target.read_text())
            summary = payload["summary"]
            rows.append({
                "algorithm": args.algorithm,
                "noise_level_rms": float(level),
                "noise_seed": int(seed),
                "task_count": int(summary["task_count"]),
                "r2_mean": float(summary["selected_test_r2_mean"]),
                "r2_median": float(summary["selected_test_r2_median"]),
                "recovery_r2_gt_0_95": float(summary["task_success_r2_095"]),
                "valid_rate": float(summary["valid_rate"]),
                "particles": int(args.particles),
                "steps": int(args.steps),
                "source": str(target),
            })

    aggregated = []
    for level in args.noise_levels:
        subset = [row for row in rows if row["noise_level_rms"] == float(level)]
        aggregated.append({
            "algorithm": args.algorithm,
            "noise_level_rms": float(level),
            "seeds": len(subset),
            "task_count_per_seed": subset[0]["task_count"] if subset else 0,
            "r2_mean": sum(row["r2_mean"] for row in subset) / max(len(subset), 1),
            "recovery_r2_gt_0_95": sum(row["recovery_r2_gt_0_95"] for row in subset) / max(len(subset), 1),
            "valid_rate": sum(row["valid_rate"] for row in subset) / max(len(subset), 1),
        })
    (out / f"{args.algorithm}_summary.json").write_text(json.dumps({
        "protocol": "iid_gaussian_train_target_only_clean_test",
        "budget": {"particles": args.particles, "steps": args.steps},
        "runs": rows,
        "by_noise_level": aggregated,
    }, indent=2))
    print(json.dumps(aggregated, indent=2), flush=True)


if __name__ == "__main__":
    main()
