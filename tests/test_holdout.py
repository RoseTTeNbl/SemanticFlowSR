"""Regression tests for the deployment train/test boundary."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from semflow_sr.eval.holdout import score_selected, select_index, summarize_scores
from semflow_sr.eval.slfm import compare_populations, summarize_tasks
from semflow_sr.graph_flow import build_graph_spec
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.data import evaluate_candidate
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.sr.ast import Expr


@pytest.fixture
def task():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "square"))
    x_train = torch.randn(100, 2, generator=torch.Generator().manual_seed(51))
    y_train = 3 * x_train[:, 0] + 2
    candidates = [
        evaluate_candidate(
            decode_choices(spec, compile_expression(spec, Expr.var(i)).choices),
            spec, x_train, y_train,
        )
        for i in range(2)
    ]
    x_test = torch.randn(20, 2, generator=torch.Generator().manual_seed(63))
    return spec, candidates, x_test


def test_test_labels_cannot_change_winner_or_fit(task):
    spec, candidates, x = task
    direct = score_selected(spec, candidates, x, 3 * x[:, 0] + 2)
    flipped = score_selected(spec, candidates, x, -3 * x[:, 0] - 2)
    another = score_selected(spec, candidates, x, x[:, 1])
    assert direct["selected_index"] == flipped["selected_index"] == another["selected_index"] == 0
    assert direct["best_expression"] == "x0"
    assert direct["affine_scale"] == flipped["affine_scale"] == pytest.approx(3.0)
    assert direct["affine_bias"] == flipped["affine_bias"] == pytest.approx(2.0)
    assert direct["r2"] == pytest.approx(1.0)
    assert flipped["r2"] < -1.0
    assert flipped["r2_positive"] == 0.0


def test_tie_break_and_invalid_candidates(task):
    _, (first, second), _ = task
    assert select_index([replace(first, valid=False), second]) == 1
    assert select_index([replace(first, fitted_r2=float("nan"))]) is None
    assert select_index([replace(first, active_rows=(*first.active_rows, 99)), first]) == 1
    assert select_index([first, first]) == 0


def test_no_fallback_for_missing_or_constant_test_data(task):
    spec, candidates, x = task
    assert score_selected(spec, [], x, x[:, 0])["status"] == "no_valid_candidate"
    assert score_selected(spec, candidates, x, torch.ones(len(x)))["status"] == "constant_target"
    with pytest.raises(ValueError):
        score_selected(spec, candidates, x, x[:-1, 0])


def test_failure_penalty_and_strict_success():
    scores = summarize_scores([{"r2": 1.0}, {"r2": 0.95}, {"r2": None}, {"r2": -2.0}])
    assert scores["scored_task_count"] == 3
    assert scores["success_rate"] == 0.25
    assert scores["mean_r2"] == pytest.approx(-0.05 / 3)
    assert scores["mean_r2_positive"] == pytest.approx(1.95 / 4)
    with pytest.raises(ValueError):
        summarize_scores([])


def test_structure_follows_train_selection_even_when_another_test_expression_fits(task):
    spec, candidates, x = task
    cache = SimpleNamespace(eval_x=x, eval_y=x[:, 1], diagnostics={"ground_truth": "x1"})
    result, records = compare_populations(spec, cache, candidates, candidates[1:])
    assert result["best_expression"] == "x0"
    assert result["support_selected"]["best_expression"] == "x1"
    assert not result["simplified_symbolic_equivalence"]
    assert records[0]["off_library"]
    assert not records[1]["off_library"]
    assert all("heldout_fitted_r2" not in record for record in records)


def test_support_failure_stays_in_all_task_denominators():
    success = {"r2": 1.0, "skeleton_match": True, "simplified_symbolic_equivalence": True}
    summary = summarize_tasks([
        {"status": "complete", "reference_selected": success, "evaluation": success},
        {"status": "support_failure", "reference_selected": success},
    ])
    assert summary["task_count"] == 2 and summary["complete_task_count"] == 1
    assert summary["refined_success_rate"] == summary["skeleton_match_rate"] == 0.5
    assert summary["symbolic_equivalence_rate"] == 0.5
    assert summary["reference_success_rate"] == 1
    assert summary["flow_marginal_gain_mean"] is None
