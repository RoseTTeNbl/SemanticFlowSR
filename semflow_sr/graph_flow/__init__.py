"""Shared Occam graph state, execution, geometry, and conditional fields."""

from .spec import GraphBatch, GraphSpec, GraphState, build_graph_spec, pack_graphs
from .executor import (
    DecodedGraph,
    decode_graph,
    execute_hard_choice_batch,
    execute_soft_graph,
    soft_reachability,
)
from .geometry import (
    causal_row_progress,
    causal_sphere_bridge,
    fisher_distance_sq,
    probability_to_sphere,
    project_sphere_tangent,
    sphere_bridge,
    sphere_log_map,
    sphere_rk2_step,
    sphere_to_probability,
)
from .model import GraphTaskContext, GraphVelocity, GraphVelocityConfig

__all__ = [
    "DecodedGraph",
    "GraphBatch",
    "GraphSpec",
    "GraphState",
    "GraphTaskContext",
    "GraphVelocity",
    "GraphVelocityConfig",
    "build_graph_spec",
    "causal_row_progress",
    "causal_sphere_bridge",
    "decode_graph",
    "execute_soft_graph",
    "execute_hard_choice_batch",
    "fisher_distance_sq",
    "pack_graphs",
    "soft_reachability",
    "probability_to_sphere",
    "sphere_to_probability",
    "project_sphere_tangent",
    "sphere_bridge",
    "sphere_log_map",
    "sphere_rk2_step",
]
