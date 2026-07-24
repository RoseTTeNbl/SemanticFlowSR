#!/usr/bin/env python3
"""Build a compact, baseline-aligned graph-flow scorecard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from semflow_sr.graph_flow.mainline.support_search import expression_structure_metrics
from semflow_sr.sr.parser import parse_formula


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _expression_stats(expression: str) -> dict | None:
    if not expression:
        return None
    matches = [int(value) for value in re.findall(r"\bx(\d+)\b", expression)]
    variables = [f"x{index}" for index in range(max(matches, default=0) + 1)]
    try:
        parsed = parse_formula(expression, variables)
    except Exception:
        return None
    metric = expression_structure_metrics(parsed)
    stack = [parsed]
    operators = 0
    while stack:
        node = stack.pop()
        operators += int(node.kind == "op")
        stack.extend(node.children)
    metric["operator_count"] = float(operators)
    metric["variable_count"] = float(len(set(matches)))
    return metric


def _structure_summary(expressions: list[str]) -> dict:
    rows = [value for value in (_expression_stats(item) for item in expressions) if value]
    keys = (
        "operator_count", "depth", "complexity", "weighted_complexity",
        "protected_operator_count", "protected_chain_count", "cancellation_count",
        "variable_count",
    )
    if not rows:
        return {f"mean_{key}": None for key in keys}
    return {
        f"mean_{key}": sum(float(row[key]) for row in rows) / len(rows)
        for key in keys
    }


def _jsonl_best(path: Path, expression_key: str, score_key: str) -> dict:
    best = {}
    if not path.exists():
        return {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            task = str(row["task_id"])
            score = float(row.get(score_key, -1.0))
            if task not in best or score > best[task][0]:
                best[task] = (score, str(row.get(expression_key, "")))
    return _structure_summary([value[1] for value in best.values()])


def _jsonl_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _best_task_rows(rows: list[dict], score_key: str = "fitted_r2") -> list[dict]:
    best: dict[str, dict] = {}
    for row in rows:
        task = str(row["task_id"])
        if task not in best or float(row.get(score_key, -1.0)) > float(best[task].get(score_key, -1.0)):
            best[task] = row
    return list(best.values())


def _register_best(path: Path) -> dict:
    payload = _load(path)
    expressions = []
    for row in payload or []:
        adapted = row.get("adapted", {})
        choices = list(adapted.get("expressions", ()))
        scores = list(adapted.get("fitted_r2", ()))
        if choices and scores:
            expressions.append(choices[max(range(len(scores)), key=lambda i: float(scores[i]))])
    return _structure_summary(expressions)


def _mainline(payload: dict, dataset: str | None) -> dict:
    structure = payload.get("structure", {})
    return {
        "method": "semantic_route_mixture_fastgp",
        "dataset": dataset,
        "tasks": payload.get("tasks"),
        "strict_success_rate": payload.get("strict_task_success_rate"),
        "raw_r2_mean": payload.get("raw_r2_mean"),
        "raw_r2_median": payload.get("raw_r2_median"),
        "clipped_r2_mean": payload.get("clipped_r2_mean"),
        "valid_rate": payload.get("valid_rate"),
        "constant_rate": payload.get("constant_rate"),
        "mean_unique_expressions": None,
        "mean_operator_count": structure.get("mean_operator_count"),
        "mean_expression_depth": structure.get("mean_depth"),
        "mean_active_rows": structure.get("mean_active_row_count"),
        "deep_expression_rate": structure.get("deep_expression_rate"),
        "mean_protected_operator_count": structure.get("mean_protected_operator_count"),
        "mean_protected_chain_count": structure.get("mean_protected_chain_count"),
        "mean_cancellation_count": structure.get("mean_cancellation_count"),
        "runtime_seconds": payload.get(
            "cumulative_runtime_seconds", payload.get("runtime_seconds")
        ),
        "gt_inference": False,
        "notes": "one final hard expression per task; GT-free cached GP/reference support",
    }


def _rlfm(
    payload: dict, method: str, adapted: bool, structure: dict, dataset: str | None,
) -> dict:
    prefix = "adapted" if adapted else "learned"
    return {
        "method": method,
        "dataset": dataset,
        "tasks": payload.get("task_count"),
        "strict_success_rate": payload.get(f"{prefix}_task_success_rate"),
        "raw_r2_mean": payload.get(f"{prefix}_best_r2_mean"),
        "raw_r2_median": None,
        "clipped_r2_mean": None,
        "valid_rate": payload.get(f"{prefix}_valid_rate", payload.get("valid_rate")),
        "constant_rate": payload.get("constant_rate"),
        "mean_unique_expressions": payload.get(
            f"{prefix}_mean_unique_expressions", payload.get("mean_unique_expressions")
        ),
        "mean_operator_count": structure.get("mean_operator_count"),
        "mean_expression_depth": structure.get("mean_depth"),
        "mean_active_rows": None,
        "deep_expression_rate": None,
        "mean_protected_operator_count": structure.get("mean_protected_operator_count"),
        "mean_protected_chain_count": structure.get("mean_protected_chain_count"),
        "mean_cancellation_count": structure.get("mean_cancellation_count"),
        "runtime_seconds": payload.get("eval_seconds"),
        "gt_inference": False,
        "notes": "best-of-particle RLFM evaluation",
    }


def _register(payload: dict, structure: dict, dataset: str | None) -> dict:
    return {
        "method": "register_dfm_adapted",
        "dataset": dataset,
        "tasks": payload.get("eval_tasks"),
        "strict_success_rate": payload.get("adapted_best_success"),
        "raw_r2_mean": None,
        "raw_r2_median": None,
        "clipped_r2_mean": None,
        "valid_rate": payload.get("adapted_valid_rate"),
        "constant_rate": None,
        "mean_unique_expressions": None,
        "mean_operator_count": structure.get(
            "mean_operator_count", payload.get("adapted_mean_operation_count")
        ),
        "mean_expression_depth": structure.get("mean_depth"),
        "mean_active_rows": None,
        "deep_expression_rate": None,
        "mean_protected_operator_count": structure.get("mean_protected_operator_count"),
        "mean_protected_chain_count": structure.get("mean_protected_chain_count"),
        "mean_cancellation_count": structure.get("mean_cancellation_count"),
        "runtime_seconds": None,
        "gt_inference": bool(payload.get("gt_inference", False)),
        "notes": "register-token discrete flow matching",
    }


def _latent(payload: dict, structure: dict, dataset: str | None) -> dict:
    evaluation = payload.get("evaluation", {})
    return {
        "method": "latent_rlfm_adapted",
        "dataset": dataset,
        "tasks": evaluation.get("task_count"),
        "strict_success_rate": evaluation.get("adapted_task_success_rate"),
        "raw_r2_mean": evaluation.get("adapted_best_r2_mean"),
        "raw_r2_median": None,
        "clipped_r2_mean": None,
        "valid_rate": evaluation.get("adapted_valid_rate"),
        "constant_rate": None,
        "mean_unique_expressions": None,
        "mean_operator_count": structure.get("mean_operator_count"),
        "mean_expression_depth": structure.get("mean_depth"),
        "mean_active_rows": None,
        "deep_expression_rate": None,
        "mean_protected_operator_count": structure.get("mean_protected_operator_count"),
        "mean_protected_chain_count": structure.get("mean_protected_chain_count"),
        "mean_cancellation_count": structure.get("mean_cancellation_count"),
        "runtime_seconds": payload.get("training_seconds"),
        "gt_inference": bool(payload.get("gt_inference", False)),
        "notes": "latent Euclidean CFM/RLFM baseline",
    }


def _direct_fisher(payload: dict, samples: list[dict], dataset: str | None) -> dict:
    best = _best_task_rows(samples)
    scores = [float(row.get("fitted_r2", -1.0)) for row in best]
    structure = _structure_summary([str(row.get("expression", "")) for row in best])
    task_ids = {str(row["task_id"]) for row in samples}
    exact_tasks = {
        str(row["task_id"]) for row in samples
        if float(row.get("gt_expression_family_hit", 0.0)) > 0.5
    }
    return {
        "method": "direct_simplex_fisher_fm",
        "dataset": dataset,
        "tasks": len(best),
        "particles": payload.get("particles"),
        "strict_success_rate": (
            sum(score > 0.95 for score in scores) / len(scores) if scores else None
        ),
        "accuracy_r2_gt_0_999": (
            sum(score > 0.999 for score in scores) / len(scores) if scores else None
        ),
        "symbolic_family_recovery_rate": (
            len(exact_tasks) / len(task_ids) if task_ids else None
        ),
        "population_success_rate": (
            sum(float(row.get("fitted_r2", -1.0)) > 0.95 for row in samples) / len(samples)
            if samples else None
        ),
        "raw_r2_mean": sum(scores) / len(scores) if scores else None,
        "raw_r2_median": statistics.median(scores) if scores else None,
        "clipped_r2_mean": (
            sum(min(max(score, 0.0), 1.0) for score in scores) / len(scores)
            if scores else None
        ),
        "valid_rate": payload.get("valid_rate"),
        "constant_rate": payload.get("constant_rate"),
        "mean_unique_expressions": payload.get("mean_unique_expressions"),
        "mean_operator_count": structure.get("mean_operator_count"),
        "mean_expression_depth": structure.get("mean_depth"),
        "mean_active_rows": (
            sum(float(row.get("active_rows", 0.0)) for row in best) / len(best)
            if best else None
        ),
        "gt_active_probability_mean": payload.get("gt_active_probability_mean"),
        "gt_active_argmax_match_mean": payload.get("gt_active_argmax_match_mean"),
        "root_entropy_start_mean": payload.get("root_entropy_start_mean"),
        "root_entropy_end_mean": payload.get("root_entropy_end_mean"),
        "condition_endpoint_fr_mean": payload.get("condition_endpoint_fr_mean"),
        "condition_argmax_change_rate": payload.get("condition_argmax_change_rate"),
        "runtime_seconds": payload.get("eval_seconds"),
        "gt_inference": False,
        "notes": "GT-supervised train-only direct Fisher FM; no reward, latent field, GP support, or task adaptation",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mainline", required=True)
    parser.add_argument("--mainline-config")
    parser.add_argument("--baseline-root", default="results/graph_flow/baselines")
    parser.add_argument(
        "--direct-root",
        help="optional direct Fisher FM result directory; defaults to the canonical medium run",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.baseline_root)
    main_payload = json.loads(Path(args.mainline).read_text())
    main_dataset = None
    if args.mainline_config:
        import yaml
        main_config = yaml.safe_load(Path(args.mainline_config).read_text())
        main_dataset = main_config.get("data", {}).get("root")
    rows = [_mainline(main_payload, main_dataset)]
    direct_root = Path(args.direct_root) if args.direct_root else (
        root / "direct_fisher_fm/depthbalanced_500x8_seed20260722"
    )
    direct = _load(direct_root / "summary.json")
    if direct:
        resolved = _load(direct_root / "resolved_config.json") or {}
        rows.append(_direct_fisher(
            direct,
            _jsonl_rows(direct_root / "samples.jsonl"),
            resolved.get("data", {}).get("root"),
        ))
    rlfm = _load(root / "rlfm/gt_warmstart_reward_replay_2000/summary.json")
    if rlfm:
        resolved = _load(root / "rlfm/gt_warmstart_reward_replay_2000/resolved_config.json") or {}
        structure = _jsonl_best(
            root / "rlfm/gt_warmstart_reward_replay_2000/samples.jsonl",
            "expression", "fitted_r2",
        )
        rows.append(_rlfm(
            rlfm, "rlfm_reference", adapted=False, structure=structure,
            dataset=resolved.get("data", {}).get("root"),
        ))
    rlfm_adapted = _load(root / "rlfm/test_time_velocity_adaptation_200/summary.json")
    if rlfm_adapted:
        resolved = _load(root / "rlfm/test_time_velocity_adaptation_200/resolved_config.json") or {}
        structure = _jsonl_best(
            root / "rlfm/test_time_velocity_adaptation_200/samples.jsonl",
            "adapted_expression", "adapted_fitted_r2",
        )
        rows.append(_rlfm(
            rlfm_adapted, "rlfm_velocity_adapted", adapted=True, structure=structure,
            dataset=resolved.get("data", {}).get("root"),
        ))
    register = _load(root / "register_dfm/causal_register_dfm_1600_v2/summary.json")
    if register:
        resolved = _load(root / "register_dfm/causal_register_dfm_1600_v2/resolved_config.json") or {}
        structure = _register_best(
            root / "register_dfm/causal_register_dfm_1600_v2/samples.json"
        )
        rows.append(_register(
            register, structure, resolved.get("data", {}).get("root"),
        ))
    latent = _load(root / "latent_rlfm/empirical_bank_beta075/summary.json")
    if latent:
        resolved = _load(root / "latent_rlfm/empirical_bank_beta075/resolved_config.json") or {}
        structure = _jsonl_best(
            root / "latent_rlfm/empirical_bank_beta075/samples.jsonl",
            "expression", "fitted_r2",
        )
        rows.append(_latent(
            latent, structure, resolved.get("data", {}).get("root"),
        ))
    outcome_structure = {}
    for name, selected in {
        "strict_success": [row for row in main_payload.get("per_task", ()) if row["fitted_r2"] > 0.95],
        "subthreshold": [row for row in main_payload.get("per_task", ()) if row["fitted_r2"] <= 0.95],
    }.items():
        structures = [row.get("structure", {}) for row in selected]
        outcome_structure[name] = {
            "tasks": len(selected),
            "mean_operator_count": (
                sum(float(row.get("operator_count", 0.0)) for row in structures) / len(structures)
                if structures else None
            ),
            "mean_depth": (
                sum(float(row.get("depth", 0.0)) for row in structures) / len(structures)
                if structures else None
            ),
            "mean_active_rows": (
                sum(float(row.get("active_row_count", 0.0)) for row in structures) / len(structures)
                if structures else None
            ),
            "mean_protected_chain_count": (
                sum(float(row.get("protected_chain_count", 0.0)) for row in structures) / len(structures)
                if structures else None
            ),
            "mean_cancellation_count": (
                sum(float(row.get("cancellation_count", 0.0)) for row in structures) / len(structures)
                if structures else None
            ),
        }
    report = {
        "success_definition": "fitted_r2 > 0.95 where available",
        "comparison_caveat": (
            "null fields were not reported by the retained baseline artifact; "
            "no values are imputed. RLFM uses the retained mixed-variable dataset, "
            "whereas mainline/Register-DFM/latent-RLFM use the retained depth-balanced dataset. "
            "The direct Fisher FM control is a runtime-capped 64-task evaluation from the "
            "medium checkpoint; its incomplete 200-task continuation is excluded"
        ),
        "mainline_structure_by_outcome": outcome_structure,
        "methods": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
