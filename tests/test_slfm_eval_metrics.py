"""Dialect-neutral structural metrics used by the SLFM deployment eval."""
from scripts.run_semantic_task_refinement import (
    _normalized_expression,
    _structure_of_string,
)
from semflow_sr.eval.symbolic_metrics import with_skeleton_metrics


def test_structure_of_string_accepts_dsl_strings():
    metrics = _structure_of_string("protected_div(sin(x1),x0)", 2)
    assert metrics is not None and metrics.get("weighted_complexity", 0) > 0


def test_structure_of_string_returns_none_on_garbage():
    assert _structure_of_string("@@not-a-formula@@", 1) is None


def test_normalized_expression_converts_protected_dsl():
    assert _normalized_expression("protected_div(sin(x1),x0)", 2) == "sin(x1)/x0"
    assert _normalized_expression("cube(x0)", 1) == "x0**3"


def test_normalized_expression_passes_through_unparseable():
    assert _normalized_expression("@@not-a-formula@@", 1) == "@@not-a-formula@@"


def test_skeleton_match_is_dialect_neutral():
    row = with_skeleton_metrics({
        "ground_truth": _normalized_expression("(1+x1)**2", 2),
        "expression": _normalized_expression(
            "square(add(exp(sub(x0,x0)),x1))", 2,
        ),
    })
    assert row["skeleton_match"]
    assert row["simplified_symbolic_equivalence"]


def test_skeleton_mismatch_on_different_structure():
    row = with_skeleton_metrics({
        "ground_truth": _normalized_expression("sin(x0)", 1),
        "expression": _normalized_expression("exp(x0)", 1),
    })
    assert not row["skeleton_match"]
