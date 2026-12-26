"""Choose a fitted graph on observed data and score its frozen prediction once."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ..graph_flow.data import GraphCandidate
from ..graph_flow.executor import decode_choices
from ..graph_flow.spec import GraphSpec
from ..sr.ast import eval_expr


PROTOCOL = "observed_selection_frozen_test_v1"


def select_index(candidates: Sequence[GraphCandidate]) -> int | None:
    """Only training-side scores enter the ranking. Break ties by active size."""
    valid = (
        i for i, candidate in enumerate(candidates)
        if candidate.valid and math.isfinite(candidate.fitted_r2)
    )
    return min(
        valid, default=None,
        key=lambda i: (-candidates[i].fitted_r2, len(candidates[i].active_rows), i),
    )


@torch.no_grad()
def score_selected(
    spec: GraphSpec, candidates: Sequence[GraphCandidate],
    x_test: torch.Tensor, y_test: torch.Tensor,
) -> dict:
    """Evaluate the selected expression with the original protected operators.

    The candidates have already been fit and ranked on the observed task.
    No coefficient fitting, reranking, or replacement is allowed on test data.
    """
    winner = select_index(candidates)
    result = {"selected_index": winner, "r2": None, "r2_positive": 0.0}
    if winner is None:
        return dict(result, status="no_valid_candidate")
    candidate = candidates[winner]
    result.update(
        selection_r2=candidate.fitted_r2,
        best_expression=candidate.expression,
        fitted_expression=candidate.fitted_expression,
        affine_scale=candidate.affine_scale,
        affine_bias=candidate.affine_bias,
        coefficients=list(candidate.coefficients),
    )
    expr = decode_choices(spec, candidate.choices).expression
    x = torch.as_tensor(x_test, dtype=torch.float32)
    y = torch.as_tensor(y_test, dtype=torch.float64, device=x.device).flatten()
    if len(x) != len(y) or not len(y) or not torch.isfinite(y).all():
        raise ValueError("Expected nonempty, aligned, finite held-out targets")
    curve = eval_expr(expr, x, x.new_tensor(candidate.coefficients))
    prediction = candidate.affine_scale * curve.double() + candidate.affine_bias
    total = (y - y.mean()).square().sum()
    if not total > 0:
        return dict(result, status="constant_target")
    r2 = float(1 - (prediction - y).square().sum() / total)
    if not math.isfinite(r2):
        return dict(result, status="nonfinite_prediction")
    return dict(result, status="ok", r2=r2, r2_positive=max(0.0, r2))


def summarize_scores(scores: Sequence[dict]) -> dict:
    """Success and positive-part R² use all tasks. Raw R² uses defined scores."""
    if not scores:
        raise ValueError("Cannot report an empty evaluation")
    raw = [row["r2"] for row in scores if row.get("r2") is not None]
    return {
        "protocol": PROTOCOL,
        "task_count": len(scores),
        "scored_task_count": len(raw),
        "mean_r2": sum(raw) / len(raw) if raw else None,
        "mean_r2_positive": sum(max(0.0, value) for value in raw) / len(scores),
        "success_rate": sum(value > 0.95 for value in raw) / len(scores),
    }
