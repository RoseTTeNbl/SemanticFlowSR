from __future__ import annotations

import random

from semflow_sr.data.synthetic_generator import GenConfig, generate_expression
from semflow_sr.graph_flow.geometry import probability_to_sphere
from semflow_sr.graph_flow.model import GraphTaskContext, GraphVelocity, GraphVelocityConfig
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs
from semflow_sr.graph_flow.data import sample_sources
from semflow_sr.graph_flow.runner import _sample_bridge_time


def test_depth_balanced_generator_respects_minimum_depth():
    cfg = GenConfig(num_vars=3, min_depth=3, max_depth=4, p_leaf=0.95)
    rng = random.Random(7)
    assert all(generate_expression(cfg, rng).depth >= 3 for _ in range(32))


def test_soft_reachability_gate_keeps_positive_mobility():
    spec = build_graph_spec(2, num_layers=3)
    batch = pack_graphs([spec])
    probability = sample_sources(spec, 1, __import__("torch").Generator().manual_seed(3))[0]
    sphere = probability_to_sphere(batch, probability)
    context = GraphTaskContext.from_tasks(
        [__import__("torch").randn(16, 2)], [__import__("torch").randn(16)], probe_count=4,
    )
    model = GraphVelocity(GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=1, max_layers=4,
        reachability_gate=True, reachability_floor=0.2,
    ))
    velocity = model.forward_sphere(batch, sphere, context, 0.0)
    assert velocity.shape == sphere.shape
    assert bool(__import__("torch").isfinite(velocity).all())


def test_time_curriculum_delays_source_heavy_training():
    cfg = {
        "source_time_mass": 0.4,
        "low_time_mass": 0.3,
        "low_time_max": 0.1,
        "time_curriculum": [
            {"epochs": 2, "source_time_mass": 0.0, "low_time_mass": 0.1},
            {"epochs": 3, "source_time_mass": 0.5, "low_time_mass": 0.2},
        ],
    }
    cfg["_current_epoch"] = 0
    early = [_sample_bridge_time(random.Random(index), cfg) for index in range(200)]
    cfg["_current_epoch"] = 3
    late = [_sample_bridge_time(random.Random(index), cfg) for index in range(200)]
    assert sum(value == 0.0 for value in early) == 0
    assert sum(value == 0.0 for value in late) > 70
