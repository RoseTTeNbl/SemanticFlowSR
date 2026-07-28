from pathlib import Path

import torch

from semflow_sr.graph_flow.baselines.online_reward_fm import _risk_weights
from semflow_sr.graph_flow.experimental.discrete_flow.core import (
    ConvexPathScheduler,
    eq24_probability_velocity,
)
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs


def test_risk_weights_are_detached_and_top_selective():
    reward = torch.tensor([-1.0, 0.1, 0.8, 0.9], requires_grad=True)
    weight = _risk_weights(reward, top_fraction=0.5, temperature=0.2)
    assert not weight.requires_grad
    assert int((weight > 0).sum()) == 2
    assert torch.isclose(weight.mean(), torch.tensor(1.0))


def test_dfm_eq24_is_valid_probability_velocity():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    current = torch.zeros(spec.num_rows, dtype=torch.long)
    logits = torch.randn(spec.num_edges)
    velocity = eq24_probability_velocity(
        batch, current, logits, 0.4, ConvexPathScheduler("linear"),
    )
    row_sum = torch.zeros(spec.num_rows).index_add(0, batch.edge_row, velocity)
    assert torch.allclose(row_sum, torch.zeros_like(row_sum), atol=1e-5)
    current_edge = batch.row_ptr[:-1] + current
    mask = torch.ones(spec.num_edges, dtype=torch.bool)
    mask[current_edge] = False
    assert bool((velocity[mask] >= 0).all())


def test_online_runner_has_no_forbidden_search_imports():
    source = Path("semflow_sr/graph_flow/baselines/online_reward_fm.py").read_text()
    for forbidden in ("support_search", "gplearn", "solver_cache", "compile_expression"):
        assert forbidden not in source
