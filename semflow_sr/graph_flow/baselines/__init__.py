"""Reproducible comparison baselines for the shared graph representation."""

from .rlfm import (
    complete_graph_posterior,
    grouped_exponential_reward_weights,
    grouped_risk_seeking_weights,
    layer_balanced_sphere_flow_loss,
    reward_weighted_sphere_flow_loss,
    trace_coherent_sphere_flow_loss,
    trace_coherent_residual_sphere_flow_loss,
    sample_complete_graph_targets,
)
from .task_adaptation import (
    TaskAdaptationConfig,
    adapt_task_context,
    adapt_task_velocity,
    repeat_adapted_context,
)

__all__ = [
    "complete_graph_posterior",
    "grouped_exponential_reward_weights",
    "grouped_risk_seeking_weights",
    "layer_balanced_sphere_flow_loss",
    "reward_weighted_sphere_flow_loss",
    "trace_coherent_sphere_flow_loss",
    "trace_coherent_residual_sphere_flow_loss",
    "sample_complete_graph_targets",
    "TaskAdaptationConfig",
    "adapt_task_context",
    "adapt_task_velocity",
    "repeat_adapted_context",
]
