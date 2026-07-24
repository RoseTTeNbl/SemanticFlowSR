"""Offline empirical endpoint laws for reward-tilted semantic training.

External solver candidates are proposals, not automatically samples from the
reference endpoint law.  This module makes that distinction explicit and
records whether a tilt is importance-corrected or is instead defined relative
to a solver-augmented empirical base measure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class TiltedSemanticLaw:
    weights: torch.Tensor
    mean: torch.Tensor
    covariance: torch.Tensor
    ess_ratio: float
    log_normalizer: float
    base_measure: str
    provenance: tuple[str, ...]


@dataclass(frozen=True)
class AdjacentTemperatureCoupling:
    """Exact finite coupling with the maximum possible diagonal mass."""

    matrix: torch.Tensor
    source_weights: torch.Tensor
    target_weights: torch.Tensor
    diagonal_mass: float
    moved_mass: float


@dataclass(frozen=True)
class SemanticEndpointBank:
    """A finite proposal bank in a fixed semantic feature space."""

    features: torch.Tensor  # [candidate, semantic_feature]
    rewards: torch.Tensor  # [candidate]
    provenance: tuple[str, ...]
    proposal_log_prob: torch.Tensor | None = None
    reference_log_prob: torch.Tensor | None = None

    def __post_init__(self) -> None:
        feature = torch.as_tensor(self.features)
        reward = torch.as_tensor(self.rewards).flatten()
        if feature.ndim != 2 or int(feature.shape[0]) == 0:
            raise ValueError("semantic endpoint features must be a non-empty matrix")
        if int(reward.numel()) != int(feature.shape[0]):
            raise ValueError("one reward is required per endpoint feature")
        if len(self.provenance) != int(feature.shape[0]):
            raise ValueError("one provenance label is required per endpoint")
        for value, name in (
            (self.proposal_log_prob, "proposal_log_prob"),
            (self.reference_log_prob, "reference_log_prob"),
        ):
            if value is not None and int(torch.as_tensor(value).numel()) != int(feature.shape[0]):
                raise ValueError(f"{name} must contain one value per endpoint")

    def tilt(
        self,
        beta: float,
        *,
        empirical_base: bool = False,
        max_log_weight_span: float | None = 30.0,
    ) -> TiltedSemanticLaw:
        """Construct a finite Gibbs law with explicit proposal semantics.

        If proposal and reference log probabilities are available, importance
        correction estimates a reference-law tilt.  Otherwise callers must opt
        into ``empirical_base=True``; this defines a valid but solver-biased
        empirical Gibbs target and is deliberately labelled as such.
        """
        feature = torch.as_tensor(self.features)
        reward = torch.as_tensor(self.rewards, dtype=feature.dtype, device=feature.device).flatten()
        if self.proposal_log_prob is not None and self.reference_log_prob is not None:
            proposal = torch.as_tensor(
                self.proposal_log_prob, dtype=feature.dtype, device=feature.device,
            ).flatten()
            reference = torch.as_tensor(
                self.reference_log_prob, dtype=feature.dtype, device=feature.device,
            ).flatten()
            log_weight = reference - proposal + float(beta) * reward
            base_measure = "importance_corrected_reference"
        elif empirical_base:
            log_weight = float(beta) * reward
            base_measure = "solver_augmented_empirical"
        else:
            raise ValueError(
                "external endpoints need proposal/reference probabilities or explicit empirical_base=True"
            )
        finite = torch.isfinite(log_weight) & torch.isfinite(feature).all(dim=1)
        if not bool(finite.any()):
            raise ValueError("endpoint bank contains no finite weighted sample")
        log_weight = torch.where(finite, log_weight, torch.full_like(log_weight, -torch.inf))
        maximum = log_weight[finite].max()
        if max_log_weight_span is not None:
            log_weight = torch.maximum(
                log_weight,
                maximum - float(max_log_weight_span),
            )
            log_weight = torch.where(finite, log_weight, torch.full_like(log_weight, -torch.inf))
        normalizer = torch.logsumexp(log_weight, dim=0)
        weight = torch.softmax(log_weight, dim=0)
        mean = (weight[:, None] * feature).sum(dim=0)
        centered = feature - mean.unsqueeze(0)
        covariance = (weight[:, None, None] * centered[:, :, None] * centered[:, None, :]).sum(dim=0)
        ess = 1.0 / weight.square().sum().clamp_min(1.0e-12)
        return TiltedSemanticLaw(
            weights=weight,
            mean=mean,
            covariance=covariance,
            ess_ratio=float((ess / int(weight.numel())).item()),
            log_normalizer=float(normalizer.item()),
            base_measure=base_measure,
            provenance=tuple(self.provenance),
        )

    @classmethod
    def from_tensors(
        cls,
        features: torch.Tensor,
        rewards: torch.Tensor,
        *,
        provenance: Sequence[str] | str,
        proposal_log_prob: torch.Tensor | None = None,
        reference_log_prob: torch.Tensor | None = None,
    ) -> "SemanticEndpointBank":
        count = int(torch.as_tensor(features).shape[0])
        labels = (
            tuple(str(provenance) for _ in range(count))
            if isinstance(provenance, str)
            else tuple(str(value) for value in provenance)
        )
        return cls(
            features=torch.as_tensor(features),
            rewards=torch.as_tensor(rewards),
            provenance=labels,
            proposal_log_prob=proposal_log_prob,
            reference_log_prob=reference_log_prob,
        )


def maximal_diagonal_coupling(
    source_weights: torch.Tensor,
    target_weights: torch.Tensor,
) -> AdjacentTemperatureCoupling:
    """Couple adjacent finite Gibbs laws without matching or hidden routes.

    ``min(p_i, q_i)`` remains on the same expression.  Remaining source mass
    is distributed to the target deficits by their outer product.  The result
    has the requested marginals exactly and maximizes identity retention.
    """
    source = torch.as_tensor(source_weights).flatten()
    target = torch.as_tensor(
        target_weights, dtype=source.dtype, device=source.device,
    ).flatten()
    if source.ndim != 1 or tuple(source.shape) != tuple(target.shape) or int(source.numel()) == 0:
        raise ValueError("temperature coupling requires two equally sized non-empty laws")
    if bool((source < 0).any()) or bool((target < 0).any()):
        raise ValueError("temperature law weights must be non-negative")
    source = source / source.sum().clamp_min(1.0e-12)
    target = target / target.sum().clamp_min(1.0e-12)
    diagonal = torch.minimum(source, target)
    surplus = (source - diagonal).clamp_min(0.0)
    deficit = (target - diagonal).clamp_min(0.0)
    moved = surplus.sum()
    matrix = torch.diag(diagonal)
    if float(moved) > 1.0e-12:
        matrix = matrix + surplus[:, None] * deficit[None, :] / moved
    # Remove roundoff without changing the constructive coupling.
    matrix = matrix.clamp_min(0.0)
    return AdjacentTemperatureCoupling(
        matrix=matrix,
        source_weights=source,
        target_weights=target,
        diagonal_mass=float(diagonal.sum().item()),
        moved_mass=float(moved.item()),
    )


def empirical_temperature_weights(
    rewards: torch.Tensor,
    beta: float,
    *,
    base_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the exact finite reward-temperature law on all candidates."""
    reward = torch.as_tensor(rewards).flatten()
    if int(reward.numel()) == 0:
        raise ValueError("temperature law needs at least one reward")
    base = (
        torch.full_like(reward, 1.0 / int(reward.numel()))
        if base_weights is None
        else torch.as_tensor(base_weights, dtype=reward.dtype, device=reward.device).flatten()
    )
    if tuple(base.shape) != tuple(reward.shape) or bool((base < 0).any()):
        raise ValueError("base law must be non-negative with one weight per reward")
    logits = base.clamp_min(1.0e-30).log() + float(beta) * reward
    finite = torch.isfinite(logits) & torch.isfinite(reward)
    if not bool(finite.any()):
        raise ValueError("temperature law contains no finite reward")
    logits = torch.where(finite, logits, torch.full_like(logits, -torch.inf))
    return torch.softmax(logits, dim=0)


__all__ = [
    "AdjacentTemperatureCoupling",
    "SemanticEndpointBank",
    "TiltedSemanticLaw",
    "empirical_temperature_weights",
    "maximal_diagonal_coupling",
]
