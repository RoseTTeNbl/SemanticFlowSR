"""Canonical simplex SemanticFlowSR mainline.

The public surface is intentionally small:

    reference proposal -> semantic metric -> direct semantic simplex field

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
from .latent_reference import train_latent_pushforward_reference
from .route_mixture import train_route_mixture_semantic_gate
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
from .semantic_field import (
    DirectSemanticFieldConfig,
    DirectSemanticFieldLoss,
    DirectSemanticSimplexField,
    TaskLocalEdgeAdapter,
    direct_semantic_field_loss,
)
from .latent_task_adaptation import (
    LatentTaskAdaptationConfig,
    LatentTaskAdaptationResult,
    adapt_task_latent_field,
)
from .semantic_field_training import load_semantic_field, train_semantic_field
from .support_search import RewardSupportBank, batch_affine_fitted_r2, search_reference_support

__all__ = [
    "ConditionalReferenceField",
    "DirectSemanticFieldConfig",
    "DirectSemanticFieldLoss",
    "DirectSemanticSimplexField",
    "LatentTaskAdaptationConfig",
    "LatentTaskAdaptationResult",
    "TaskLocalEdgeAdapter",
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
    "adapt_task_latent_field",
    "canonicalize_function_curve",
    "compile_endpoint_family",
    "correlation_semantic_distance",
    "effective_sample_size_ratio",
    "ess_controlled_gibbs_law",
    "finite_support_semantic_state",
    "direct_semantic_field_loss",
    "load_endpoint_cache",
    "load_reference_checkpoint",
    "load_semantic_metric",
    "load_semantic_field",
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
    "train_latent_pushforward_reference",
    "train_route_mixture_semantic_gate",
    "train_semantic_metric",
    "train_semantic_field",
    "trust_region_velocity",
]
