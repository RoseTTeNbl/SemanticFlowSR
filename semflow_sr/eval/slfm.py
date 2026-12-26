"""Per-task predictions and metrics for SLFM deployment."""
from __future__ import annotations

import torch

from .holdout import score_selected, summarize_scores
from .metrics import expression_structure_metrics
from .symbolic_metrics import with_skeleton_metrics
from ..graph_flow import GraphState, decode_graph
from ..graph_flow.data import evaluate_candidate
from ..graph_flow.executor import decode_choices
from ..sr.parser import parse_formula
from ..sr.printer import to_string as expression_to_infix


def _normalized_expression(expression: str, num_vars: int) -> str:
    """Render the protected prefix DSL in canonical infix for GT comparison."""
    try:
        variables = [f"x{index}" for index in range(int(num_vars))]
        return expression_to_infix(
            parse_formula(str(expression), variables), int(num_vars), simplify=True,
        )
    except Exception:
        return str(expression)


def _structure_of_string(expression: str, num_vars: int):
    """expression_structure_metrics expects an AST; parse the string first."""
    try:
        variables = [f"x{index}" for index in range(int(num_vars))]
        return expression_structure_metrics(
            parse_formula(str(expression), variables),
        )
    except Exception:
        return None


@torch.no_grad()
def _score_population(spec, cache, probabilities):
    rows = []
    for probability in probabilities:
        candidate = evaluate_candidate(
            decode_graph(GraphState(spec, probability)), spec, cache.x, cache.y,
            coefficient_steps=12,
        )
        rows.append(candidate)
    return rows


def _population_summary(candidates):
    values = [float(item.fitted_r2) for item in candidates]
    return {
        "best_r2": max(values) if values else -1.0,
        "mean_r2": sum(values) / max(len(values), 1),
        "median_r2": float(torch.tensor(values).median()) if values else -1.0,
        "success_rate": sum(value > 0.95 for value in values) / max(len(values), 1),
        "valid_rate": sum(item.valid for item in candidates) / max(len(candidates), 1),
        "constant_rate": sum(not item.valid or not item.expression for item in candidates) / max(len(candidates), 1),
    }


def _population_records(candidates):
    return [
        {
            "particle": index,
            "expression": item.expression,
            "fitted_expression": item.fitted_expression,
            "fitted_r2": float(item.fitted_r2),
            "raw_r2": float(item.raw_r2),
            "valid": bool(item.valid),
            "active_rows": len(item.active_rows),
        }
        for index, item in enumerate(candidates)
    ]


def evaluate_population(spec, cache, candidates, *, structure=False):
    result = score_selected(spec, candidates, cache.eval_x, cache.eval_y)
    if not structure or result["status"] != "ok":
        return result
    winner = candidates[result["selected_index"]]
    result["complexity_best"] = expression_structure_metrics(
        decode_choices(spec, winner.choices).expression
    )
    gt = str(cache.diagnostics.get("ground_truth") or "")
    if gt:
        # Structural diagnostics use the predicted core before affine readout.
        metrics = with_skeleton_metrics({
            "ground_truth": _normalized_expression(gt, spec.num_vars),
            "expression": _normalized_expression(winner.expression, spec.num_vars),
        })
        result.update(metrics, gt_expression=gt)
    return result


def compare_populations(spec, cache, refined, support):
    """The support-only comparator uses the same training-side selection rule."""
    selected = evaluate_population(spec, cache, refined, structure=True)
    baseline = evaluate_population(spec, cache, support)
    selected["support_selected"] = baseline
    if selected["status"] == baseline["status"] == "ok":
        selected["flow_marginal_gain"] = selected["r2"] - baseline["r2"]

    def active_key(candidate):
        return tuple((row, candidate.choices[row]) for row in sorted(candidate.active_rows))

    # Two choices differing only off the decoded subgraph denote the same route.
    bank = {active_key(candidate) for candidate in support}
    records = _population_records(refined)
    for record, candidate in zip(records, refined, strict=True):
        record["off_library"] = active_key(candidate) not in bank
        record["structure"] = expression_structure_metrics(
            decode_choices(spec, candidate.choices).expression
        )
    selected["off_library_rate"] = sum(r["off_library"] for r in records) / max(len(records), 1)
    return selected, records


def summarize_tasks(rows):
    scored = [row.get("evaluation", {}) for row in rows]
    heldout = summarize_scores(scored)
    reference = summarize_scores([row["reference_selected"] for row in rows])
    support = summarize_scores([score.get("support_selected", {}) for score in scored])
    gains = [score["flow_marginal_gain"] for score in scored if "flow_marginal_gain" in score]
    diagnostics = [row["semantic_diagnostics"] for row in rows if "semantic_diagnostics" in row]

    def mean(items, key):
        return sum(item[key] for item in items) / len(items) if items else None

    return {
        "task_count": len(rows),
        "complete_task_count": sum(row["status"] == "complete" for row in rows),
        "reference_heldout": reference,
        "support_heldout": support,
        "refined_heldout": heldout,
        "reference_success_rate": reference["success_rate"],
        "support_success_rate": support["success_rate"],
        "refined_success_rate": heldout["success_rate"],
        "flow_marginal_gain_mean": sum(gains) / len(gains) if gains else None,
        "paired_gain_task_count": len(gains),
        "skeleton_match_rate": sum(bool(s.get("skeleton_match")) for s in scored) / len(rows),
        "symbolic_equivalence_rate": sum(
            bool(s.get("simplified_symbolic_equivalence")) for s in scored
        ) / len(rows),
        "diagnostic_task_count": len(diagnostics),
        "dominant_fiber_hit_rate": mean(diagnostics, "dominant_fiber_hit_fraction"),
        "latent_target_cosine_terminal_mean": mean(diagnostics, "latent_target_cosine_terminal_mean"),
        "tasks": rows,
    }
