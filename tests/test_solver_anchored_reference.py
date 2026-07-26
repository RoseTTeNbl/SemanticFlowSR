import torch

from semflow_sr.graph_flow.data import TaskCandidateCache
from semflow_sr.graph_flow.mainline.endpoint_population import compile_endpoint_family
from semflow_sr.graph_flow.mainline.reference import (
    _sample_solver_pair_batch,
    _solver_reference_pairs,
    _solver_reference_records,
)
from semflow_sr.graph_flow.spec import build_graph_spec


def _cache(task_id="train/task0"):
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    return TaskCandidateCache(
        task_id=task_id,
        num_vars=1,
        x=x,
        y=x[:, 0].square(),
        candidates=(),
        diagnostics={},
    )


def test_solver_family_is_recompiled_and_rescored_in_active_graph():
    cache = _cache()
    spec = build_graph_spec(1, num_layers=3)
    family = compile_endpoint_family(
        spec,
        {
            "task_id": cache.task_id,
            "solver_role": "reaction_train",
            "top_solutions": [{"expression": "x0**2", "r2": 0.99}],
        },
        cache.x,
        cache.y,
        minimum_r2=0.80,
    )
    assert family
    assert family[0].valid
    assert family[0].fitted_r2 > 0.999


def test_solver_reference_rejects_evaluation_cache_by_default():
    cache = _cache("test/task0")
    payload = {
        cache.task_id: {
            "task_id": cache.task_id,
            "solver_role": "test_time_adaptation",
            "top_solutions": [{"expression": "x0**2", "r2": 1.0}],
        }
    }
    records, metrics = _solver_reference_records(
        [cache], payload, {"num_layers": 3},
        {"minimum_r2": 0.8, "allow_evaluation_cache": False},
    )
    assert records == []
    assert metrics["rejected_role_count"] == 1


def test_sacb_curriculum_filters_endpoint_quality_without_changing_source_fiber():
    cache = _cache()
    payload = {
        cache.task_id: {
            "task_id": cache.task_id,
            "solver_role": "reaction_train",
            "top_solutions": [{"expression": "x0**2", "r2": 1.0}],
        }
    }
    records, _ = _solver_reference_records(
        [cache], payload, {"num_layers": 3}, {"minimum_r2": 0.8},
    )
    pairs = _solver_reference_pairs(
        records, {"sources_per_task": 4, "endpoint_epsilon": 0.1}, seed=7,
    )
    selected = _sample_solver_pair_batch(
        pairs,
        minimum_r2=0.95,
        task_batch_size=1,
        pairs_per_task=2,
        seed=11,
    )
    assert len(selected) == 2
    for pair in selected:
        inactive = ~pair["active"]
        spec = pair["spec"]
        assert torch.equal(
            pair["target"][inactive[spec.edge_row]],
            pair["source"][inactive[spec.edge_row]],
        )


def test_sacb_tasks_with_same_graph_shape_share_source_bank():
    caches = [_cache("train/task0"), _cache("train/task1")]
    payload = {
        cache.task_id: {
            "task_id": cache.task_id,
            "solver_role": "reaction_train",
            "top_solutions": [{"expression": "x0**2", "r2": 1.0}],
        }
        for cache in caches
    }
    records, _ = _solver_reference_records(
        caches, payload, {"num_layers": 3}, {"minimum_r2": 0.8},
    )
    pairs = _solver_reference_pairs(
        records, {"sources_per_task": 4, "endpoint_epsilon": 0.1}, seed=23,
    )
    left = pairs["train/task0"]
    right = pairs["train/task1"]
    assert all(
        torch.equal(left[index]["source"], right[index]["source"])
        for index in range(4)
    )
