"""Canonical simplex SemanticFlowSR mainline.

The public surface is intentionally small:

    reference proposal -> semantic metric -> analytic simplex refinement gate

Older semantic-posterior/image/cooling modules remain importable only for
isolated historical diagnostics and are not part of this mainline namespace.
Register-DFM has its own package and is not imported here.
"""

from .data_loading import load_task_caches, load_training_caches
from .endpoint_population import (
    GibbsEndpointLaw,
    SupportSelection,
    compile_endpoint_family,
    effective_sample_size_ratio,
    ess_controlled_gibbs_law,
    load_endpoint_cache,
)
from .reference import (
    ConditionalReferenceField,
    load_reference_checkpoint,
    rollout_task_endpoint,
    rollout_task_population,
    train_gt_reference,
    train_reference,
)
from .semantic_metric import (
    SemanticMetricConfig,
    SemanticMetricEncoder,
    SemanticMetricLoss,
    canonicalize_function_curve,
    correlation_semantic_distance,
    semantic_metric_stress_loss,
)
from .semantic_metric_training import load_semantic_metric, train_semantic_metric
from .semantic_coordinate import TaskSemanticCoordinate, task_semantic_coordinate
from .semantic_refinement import (
    FiniteSemanticSupport,
    SemanticEndpointFlow,
    finite_support_semantic_state,
    semantic_reward_endpoint_flow,
    trust_region_velocity,
)
from .support_search import RewardSupportBank, batch_affine_fitted_r2, search_reference_support

__all__ = [
    "ConditionalReferenceField",
    "TaskSemanticCoordinate",
    "FiniteSemanticSupport",
    "GibbsEndpointLaw",
    "RewardSupportBank",
    "SemanticMetricConfig",
    "SemanticMetricEncoder",
    "SemanticMetricLoss",
    "SemanticEndpointFlow",
    "SupportSelection",
    "batch_affine_fitted_r2",
    "canonicalize_function_curve",
    "compile_endpoint_family",
    "correlation_semantic_distance",
    "effective_sample_size_ratio",
    "ess_controlled_gibbs_law",
    "finite_support_semantic_state",
    "load_endpoint_cache",
    "load_reference_checkpoint",
    "load_semantic_metric",
    "load_task_caches",
    "load_training_caches",
    "rollout_task_endpoint",
    "rollout_task_population",
    "search_reference_support",
    "semantic_metric_stress_loss",
    "semantic_reward_endpoint_flow",
    "task_semantic_coordinate",
    "train_gt_reference",
    "train_reference",
    "train_semantic_metric",
    "trust_region_velocity",
]
