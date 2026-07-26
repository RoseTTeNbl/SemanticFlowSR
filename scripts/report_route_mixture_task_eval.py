#!/usr/bin/env python3
"""Create the compact formal task scorecard for a completed route-mixture run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--output", required=True)
    parser.add_argument("--success-threshold", type=float, default=0.95)
    args = parser.parse_args()

    source = json.loads(Path(args.summary).read_text())
    rows = list(source["records"])
    threshold = float(args.success_threshold)
    r2 = [float(row["fitted_r2"]) for row in rows]
    clipped = [max(0.0, min(1.0, value)) for value in r2]
    success = [value > threshold for value in r2]
    solver_success = [
        float(row.get("solver_best_r2") if row.get("solver_best_r2") is not None else -1.0)
        > threshold for row in rows
    ]
    fallback_success = [good and not solver for good, solver in zip(success, solver_success)]
    quality_mass = [float(row["final_quality_route_mass"]) for row in rows]
    support_success = [bool(row["support_has_success"]) for row in rows]
    valid = [bool(row["valid"]) for row in rows]
    ordered = sorted(r2)
    p25 = ordered[max(int(0.25 * (len(ordered) - 1)), 0)]
    report = {
        "protocol": "GT-free cached fast-GP + frozen-reference CEM fallback + ESS-controlled reward-Gibbs complete-route flow",
        "success_definition": f"fitted_r2 > {threshold}",
        "tasks": len(rows),
        "strict_task_success_rate": sum(success) / len(rows),
        "strict_task_success_count": sum(success),
        "support_success_rate": sum(support_success) / len(rows),
        "supported_task_recovery_rate": (
            sum(good and supported for good, supported in zip(success, support_success))
            / max(sum(support_success), 1)
        ),
        "population_high_r2_mass_mean": sum(quality_mass) / len(rows),
        "population_high_r2_mass_median": statistics.median(quality_mass),
        "raw_r2_mean": sum(r2) / len(rows),
        "raw_r2_median": statistics.median(r2),
        "raw_r2_p25": p25,
        "clipped_r2_mean": sum(clipped) / len(rows),
        "valid_rate": sum(valid) / len(rows),
        "fast_gp_strict_success_rate": sum(solver_success) / len(rows),
        "fallback_incremental_success_rate": sum(fallback_success) / len(rows),
        "off_library_rate": float(source.get("off_library_rate", 0.0)),
        "off_library_win_rate": float(source.get("off_library_win_rate", 0.0)),
        "off_library_conditional_mean_r2": source.get(
            "off_library_conditional_mean_r2"
        ),
        "mean_r2_minus_support_best": float(
            source.get("mean_r2_minus_support_best", 0.0)
        ),
        "runtime_seconds": float(source["seconds"]),
        "runtime_seconds_per_task": float(source["seconds"]) / len(rows),
        "per_task": [{
            "task_id": row["task_id"],
            "fitted_r2": row["fitted_r2"],
            "success": float(row["fitted_r2"]) > threshold,
            "valid": row["valid"],
            "expression": row["expression"],
            "support_best_r2": row["support_best_r2"],
            "solver_best_r2": row.get("solver_best_r2"),
            "final_high_r2_mass": row["final_quality_route_mass"],
            "decoded_off_library": row.get("decoded_off_library", False),
            "r2_minus_support_best": row.get("decoded_r2_minus_support_best"),
            "library_argmax_fitted_r2": row.get("library_argmax_fitted_r2"),
            "library_argmax_expression": row.get("library_argmax_expression"),
        } for row in rows],
    }
    if args.baseline and Path(args.baseline).exists():
        baseline = json.loads(Path(args.baseline).read_text())
        baseline_success = float(baseline["learned_task_success_rate"])
        baseline_mean = float(baseline["learned_best_r2_mean"])
        report["baseline"] = {
            "name": "frozen_gt_conditional_reference",
            "strict_task_success_rate": baseline_success,
            "raw_r2_mean": baseline_mean,
            "strict_success_gain_points": 100.0 * (
                report["strict_task_success_rate"] - baseline_success
            ),
            "raw_r2_mean_gain": report["raw_r2_mean"] - baseline_mean,
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "per_task"}, indent=2))


if __name__ == "__main__":
    main()
