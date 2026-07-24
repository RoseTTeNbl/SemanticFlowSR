#!/usr/bin/env python3
"""Freeze paper-facing experiment tables from retained result artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

from semflow_sr.graph_flow.mainline.support_search import expression_structure_metrics
from semflow_sr.graph_flow.mainline.data_loading import _load_materialized_formula_tasks
from semflow_sr.eval.symbolic_metrics import with_skeleton_metrics
from semflow_sr.sr.parser import parse_formula
from semflow_sr.sr.printer import to_string


SUITES = ("nguyen", "jin", "constant", "livermore")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _external_tables(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    selected = [row for row in rows if row["benchmark"] in SUITES]
    detail = []
    for row in selected:
        detail.append({
            "suite": row["benchmark"],
            "method": row["method"],
            "tasks": int(row["n"]),
            "r2_mean": float(row["r2_mean"]),
            "accuracy_r2_ge_0_999": float(row["accuracy"]),
            "mean_simplified_complexity": (
                float(row["complexity"]) if row.get("complexity") else None
            ),
            "symbolic_equivalence_rate": float(row["symbolic"]),
            "skeleton_recovery_rate": float(row["skeleton"]),
            "parse_rate": float(row["parse_rate"]),
        })
    by_method: dict[str, list[dict]] = {}
    for row in detail:
        by_method.setdefault(str(row["method"]), []).append(row)
    macro = []
    for method, method_rows in sorted(by_method.items()):
        total = sum(int(row["tasks"]) for row in method_rows)

        def weighted(key: str):
            available = [row for row in method_rows if row[key] is not None]
            denominator = sum(int(row["tasks"]) for row in available)
            if denominator == 0:
                return None
            return sum(float(row[key]) * int(row["tasks"]) for row in available) / denominator

        macro.append({
            "method": method,
            "tasks": total,
            "r2_mean": weighted("r2_mean"),
            "accuracy_r2_ge_0_999": weighted("accuracy_r2_ge_0_999"),
            "mean_simplified_complexity": weighted("mean_simplified_complexity"),
            "symbolic_equivalence_rate": weighted("symbolic_equivalence_rate"),
            "skeleton_recovery_rate": weighted("skeleton_recovery_rate"),
            "parse_rate": weighted("parse_rate"),
        })
    return detail, macro


def _mainline_formula_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    config_path = path.parent / "resolved_config.json"
    config = json.loads(config_path.read_text())
    task_by_id = {
        task.name: task
        for task in _load_materialized_formula_tasks(config["data"], "test")
    }
    grouped: dict[str, list[dict]] = {}
    for row in payload.get("records", ()):
        suite = str(row["task_id"]).split("/", 1)[0]
        grouped.setdefault(suite, []).append(row)
    output = []
    for suite in SUITES:
        rows = grouped.get(suite, ())
        complexities = []
        symbolic = []
        skeleton = []
        dependencies = []
        for row in rows:
            expression = str(row.get("expression", ""))
            task = task_by_id.get(str(row["task_id"]))
            indices = [int(value) for value in re.findall(r"\bx(\d+)\b", expression)]
            num_vars = (
                int(task.X_train.shape[1]) if task is not None
                else max(indices, default=0) + 1
            )
            try:
                parsed = parse_formula(
                    expression,
                    [f"x{index}" for index in range(num_vars)],
                )
                complexities.append(float(expression_structure_metrics(parsed)["complexity"]))
                if task is not None:
                    structural = with_skeleton_metrics({
                        "ground_truth": str(task.expression),
                        "expression": to_string(parsed, num_vars, simplify=True),
                    })
                    symbolic.append(bool(structural["simplified_symbolic_equivalence"]))
                    skeleton.append(bool(structural["skeleton_match"]))
                    dependencies.append(bool(structural["operator_dependency_match"]))
            except Exception:
                if task is not None:
                    symbolic.append(False)
                    skeleton.append(False)
                    dependencies.append(False)
        scores = [float(row.get("fitted_r2", -1.0)) for row in rows]
        output.append({
            "suite": suite,
            "method": "SLFM + external support",
            "tasks": len(rows),
            "r2_mean": sum(scores) / len(scores) if scores else None,
            "accuracy_r2_ge_0_999": (
                sum(score >= 0.999 for score in scores) / len(scores) if scores else None
            ),
            "strict_success_r2_gt_0_95": (
                sum(score > 0.95 for score in scores) / len(scores) if scores else None
            ),
            "mean_simplified_complexity": (
                sum(complexities) / len(complexities) if complexities else None
            ),
            "symbolic_equivalence_rate": (
                sum(symbolic) / len(rows) if rows else None
            ),
            "skeleton_recovery_rate": (
                sum(skeleton) / len(rows) if rows else None
            ),
            "operator_dependency_recovery_rate": (
                sum(dependencies) / len(rows) if rows else None
            ),
            "parse_rate": len(complexities) / len(rows) if rows else None,
            "solver_assisted": True,
        })
    return output


def _macro_from_detail(detail: list[dict]) -> list[dict]:
    by_method: dict[str, list[dict]] = {}
    for row in detail:
        by_method.setdefault(str(row["method"]), []).append(row)
    macro = []
    keys = (
        "r2_mean", "accuracy_r2_ge_0_999", "mean_simplified_complexity",
        "symbolic_equivalence_rate", "skeleton_recovery_rate",
        "operator_dependency_recovery_rate", "parse_rate",
    )
    for method, rows in sorted(by_method.items()):
        record = {"method": method, "tasks": sum(int(row["tasks"]) for row in rows)}
        for key in keys:
            available = [row for row in rows if row.get(key) is not None]
            denominator = sum(int(row["tasks"]) for row in available)
            record[key] = (
                sum(float(row[key]) * int(row["tasks"]) for row in available) / denominator
                if denominator else None
            )
        macro.append(record)
    return macro


def _graph_table(payload: dict) -> list[dict]:
    rows = []
    for row in payload.get("methods", ()):
        rows.append({
            "method": row.get("method"),
            "dataset": row.get("dataset"),
            "tasks": row.get("tasks"),
            "particles": row.get("particles"),
            "strict_success_r2_gt_0_95": row.get("strict_success_rate"),
            "accuracy_r2_gt_0_999": row.get("accuracy_r2_gt_0_999"),
            "symbolic_family_recovery_rate": row.get("symbolic_family_recovery_rate"),
            "population_success_r2_gt_0_95": row.get("population_success_rate"),
            "raw_r2_mean": row.get("raw_r2_mean"),
            "raw_r2_median": row.get("raw_r2_median"),
            "clipped_r2_mean": row.get("clipped_r2_mean"),
            "valid_rate": row.get("valid_rate"),
            "constant_rate": row.get("constant_rate"),
            "mean_unique_expressions": row.get("mean_unique_expressions"),
            "mean_operator_count": row.get("mean_operator_count"),
            "mean_expression_depth": row.get("mean_expression_depth"),
            "mean_active_rows": row.get("mean_active_rows"),
            "runtime_seconds": row.get("runtime_seconds"),
            "gt_inference": row.get("gt_inference"),
            "notes": row.get("notes"),
        })
    return rows


def _mechanism_metrics(
    semantic_path: Path | None,
    mainline_path: Path | None,
    direct_path: Path | None,
) -> list[dict]:
    rows = []
    if semantic_path is not None and semantic_path.exists():
        payload = json.loads(semantic_path.read_text())
        for name, value in (
            ("heldout semantic-distance correlation", payload.get("distance_correlation")),
            ("local semantic retrieval recall@5", payload.get("local_retrieval_recall_at_5")),
            ("semantic embedding effective rank", payload.get("embedding_effective_rank")),
            ("affine-invariance error mean", payload.get("invariance_error_mean")),
            ("task fraction with metric correlation > 0.5", payload.get("task_fraction_above_0_5")),
        ):
            rows.append({"component": "semantic metric", "metric": name, "value": value})
    if mainline_path is not None and mainline_path.exists():
        payload = json.loads(mainline_path.read_text())
        records = payload.get("records", ())
        curve = [item for row in records for item in row.get("curve", ())]
        values = (
            ("pushforward velocity cosine", statistics.mean(item["cosine"] for item in curve)),
            ("pushforward relative error", statistics.mean(item["relative_error"] for item in curve)),
            ("tasks with decreasing latent distance", statistics.mean(
                row["final_latent_distance"] < row["initial_latent_distance"] for row in records
            )),
            ("initial high-reward route mass", statistics.mean(
                row["initial_quality_route_mass"] for row in records
            )),
            ("final high-reward route mass", statistics.mean(
                row["final_quality_route_mass"] for row in records
            )),
            ("supported task recovery", payload.get("supported_task_recovery_rate")),
        )
        for name, value in values:
            rows.append({"component": "semantic route flow", "metric": name, "value": value})
    if direct_path is not None and direct_path.exists():
        payload = json.loads(direct_path.read_text())
        curve_path = direct_path.parent / "diagnostics/train_curve.json"
        curve = json.loads(curve_path.read_text()) if curve_path.exists() else []
        last = curve[-1] if curve else {}
        for name, value in (
            ("relative Fisher bridge loss", last.get("relative_fisher_loss")),
            ("source relative Fisher bridge loss", last.get("source_relative_fisher_loss")),
            ("condition bridge gap", last.get("condition_bridge_gap")),
            ("test condition endpoint FR", payload.get("condition_endpoint_fr_mean")),
            ("test condition argmax change", payload.get("condition_argmax_change_rate")),
        ):
            rows.append({"component": "direct Fisher FM", "metric": name, "value": value})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--external-metrics",
        default="../paper/generated/clean_benchmark_metrics.csv",
    )
    parser.add_argument("--graph-comparison", required=True)
    parser.add_argument("--formula-mainline")
    parser.add_argument("--semantic-gate")
    parser.add_argument("--mainline-mechanism")
    parser.add_argument("--direct-summary")
    parser.add_argument(
        "--output-root",
        default="../paper/generated/experiments_20260722",
    )
    args = parser.parse_args()
    external_path = Path(args.external_metrics).resolve()
    graph_path = Path(args.graph_comparison).resolve()
    output = Path(args.output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)

    detail, _macro = _external_tables(_read_csv(external_path))
    formula_path = Path(args.formula_mainline).resolve() if args.formula_mainline else None
    if formula_path is not None and formula_path.exists():
        detail.extend(_mainline_formula_rows(formula_path))
    macro = _macro_from_detail(detail)
    graph_payload = json.loads(graph_path.read_text())
    graph = _graph_table(graph_payload)
    _write_csv(output / "external_suite_detail.csv", detail)
    _write_csv(output / "external_suite_macro.csv", macro)
    _write_csv(output / "graph_flow_scorecard.csv", graph)
    mechanism = _mechanism_metrics(
        Path(args.semantic_gate).resolve() if args.semantic_gate else None,
        Path(args.mainline_mechanism).resolve() if args.mainline_mechanism else None,
        Path(args.direct_summary).resolve() if args.direct_summary else None,
    )
    _write_csv(output / "mechanism_diagnostics.csv", mechanism)
    (output / "mechanism_diagnostics.json").write_text(json.dumps(mechanism, indent=2))
    (output / "graph_flow_scorecard.json").write_text(json.dumps({
        "success_definition": graph_payload.get("success_definition"),
        "comparison_caveat": graph_payload.get("comparison_caveat"),
        "methods": graph,
    }, indent=2))
    optional_sources = []
    for raw in (
        args.semantic_gate, args.mainline_mechanism, args.direct_summary,
    ):
        if raw:
            path = Path(raw).resolve()
            if path.exists():
                optional_sources.append({"path": str(path), "sha256": _sha256(path)})
    manifest = {
        "schema": "semanticflowsr_paper_experiment_sources_v1",
        "sources": [
            {"path": str(external_path), "sha256": _sha256(external_path)},
            {"path": str(graph_path), "sha256": _sha256(graph_path)},
        ] + ([{
            "path": str(formula_path), "sha256": _sha256(formula_path),
        }] if formula_path is not None and formula_path.exists() else []) + optional_sources,
        "outputs": [
            "external_suite_detail.csv",
            "external_suite_macro.csv",
            "graph_flow_scorecard.csv",
            "graph_flow_scorecard.json",
            "mechanism_diagnostics.csv",
            "mechanism_diagnostics.json",
        ],
        "metric_contract": {
            "graph_strict_success": "best fitted R2 > 0.95",
            "graph_accuracy": "best fitted R2 > 0.999 where sample records exist",
            "external_accuracy": "R2 >= 0.999 in retained clean-benchmark postprocessing",
            "symbolic_recovery": "reported only when equivalence/family evidence exists",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
