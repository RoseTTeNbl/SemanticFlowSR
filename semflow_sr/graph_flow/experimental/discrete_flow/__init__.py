"""Discrete Flow Matching primitives for complete Occam-DAG states.

The backend follows the probability-denoiser parameterisation of Discrete
Flow Matching.  A state is one local categorical choice per existing graph
row; the graph specification and hard executor remain the shared mainline
ones.
"""

from .core import (
    CompleteGraphChoices,
    ConditionalPathSample,
    ConvexPathScheduler,
    ExactPathDiagnostic,
    TauLeapResult,
    conditional_path_probabilities,
    enumerate_complete_graph_states,
    eq24_probability_velocity,
    finite_coupling_ctmc_generator,
    finite_coupling_semantic_velocity,
    exact_conditional_path_diagnostic,
    posterior_denoising_cross_entropy,
    safe_tau_leap,
    sample_conditional_path,
    semantic_generator_pushforward,
)
from .model import DiscreteGraphDenoiser, choices_to_smoothed_probability
from .runner import rollout_discrete_task, run_discrete_flow

__all__ = [
    "CompleteGraphChoices",
    "ConditionalPathSample",
    "ConvexPathScheduler",
    "ExactPathDiagnostic",
    "TauLeapResult",
    "DiscreteGraphDenoiser",
    "conditional_path_probabilities",
    "choices_to_smoothed_probability",
    "enumerate_complete_graph_states",
    "eq24_probability_velocity",
    "finite_coupling_ctmc_generator",
    "finite_coupling_semantic_velocity",
    "exact_conditional_path_diagnostic",
    "posterior_denoising_cross_entropy",
    "safe_tau_leap",
    "rollout_discrete_task",
    "run_discrete_flow",
    "sample_conditional_path",
    "semantic_generator_pushforward",
]
