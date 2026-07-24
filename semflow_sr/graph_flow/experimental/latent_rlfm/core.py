"""Finite-bank latent RLFM primitives.

The latent state is the existing clean functional anchor ``zeta_X(C)``.  For
each task, the reward-independent source law is uniform over its finite endpoint
bank and the target law is the empirical Gibbs tilt over the same bank.  No
syntax decoder is learned: terminal latents are decoded by nearest neighbour in
that exact task bank.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ...mainline.semantic_endpoint_law import SemanticEndpointBank


@dataclass(frozen=True)
class LatentEndpointBank:
    """One deterministic task endpoint bank in a clean semantic feature space."""

    task_id: str
    cache: object
    spec: object
    candidates: tuple[object, ...]
    features: torch.Tensor
    rewards: torch.Tensor
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        features = torch.as_tensor(self.features).float()
        rewards = torch.as_tensor(self.rewards).float().flatten()
        if features.ndim != 2 or int(features.shape[0]) < 2:
            raise ValueError("latent endpoint bank requires at least two feature rows")
        count = int(features.shape[0])
        if int(rewards.numel()) != count:
            raise ValueError("latent endpoint bank needs one reward per feature")
        if len(self.candidates) != count or len(self.provenance) != count:
            raise ValueError("latent endpoint bank metadata must align with features")
        if not bool(torch.isfinite(features).all()) or not bool(torch.isfinite(rewards).all()):
            raise ValueError("latent endpoint bank must be finite")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "rewards", rewards.clamp(-1.0, 1.0))

    @property
    def count(self) -> int:
        return int(self.features.shape[0])

    @property
    def latent_dim(self) -> int:
        return int(self.features.shape[1])

    def uniform_weights(self) -> torch.Tensor:
        return torch.full((self.count,), 1.0 / self.count, dtype=self.features.dtype)

    def gibbs_law(self, beta: float):
        semantic = SemanticEndpointBank.from_tensors(
            self.features,
            self.rewards,
            provenance=self.provenance,
        )
        return semantic.tilt(float(beta), empirical_base=True)


@dataclass(frozen=True)
class CFMPairBatch:
    source: torch.Tensor
    target: torch.Tensor
    source_index: torch.Tensor
    target_index: torch.Tensor
    transport_key: torch.Tensor


def gibbs_inverse_cdf_indices(
    probabilities: torch.Tensor,
    transport_key: torch.Tensor,
) -> torch.Tensor:
    """Map reward-independent uniform keys to categorical Gibbs samples."""
    probability = torch.as_tensor(probabilities).float().flatten()
    key = torch.as_tensor(
        transport_key, dtype=probability.dtype, device=probability.device,
    ).flatten()
    if int(probability.numel()) == 0 or not bool(torch.isfinite(probability).all()):
        raise ValueError("Gibbs inverse CDF requires finite probabilities")
    if bool((probability < 0).any()) or float(probability.sum()) <= 0.0:
        raise ValueError("Gibbs inverse CDF probabilities must be non-negative")
    if not bool(torch.isfinite(key).all()) or bool(((key < 0) | (key >= 1)).any()):
        raise ValueError("transport keys must lie in [0, 1)")
    probability = probability / probability.sum()
    cdf = probability.cumsum(dim=0)
    return torch.searchsorted(cdf, key.contiguous(), right=False).clamp_max(
        int(probability.numel()) - 1,
    )


def sample_empirical_cfm_pairs(
    bank: LatentEndpointBank,
    count: int,
    *,
    beta: float,
    generator: torch.Generator,
    device: torch.device | str | None = None,
) -> CFMPairBatch:
    """Sample independent uniform-source/Gibbs-target latent pairs."""
    count = int(count)
    if count <= 0:
        raise ValueError("CFM pair count must be positive")
    source_index = torch.randint(bank.count, (count,), generator=generator)
    transport_key = torch.rand(count, generator=generator)
    target_probability = bank.gibbs_law(float(beta)).weights.cpu()
    target_index = gibbs_inverse_cdf_indices(target_probability, transport_key)
    source = bank.features[source_index]
    target = bank.features[target_index]
    if device is not None:
        source = source.to(device)
        target = target.to(device)
        source_index = source_index.to(device)
        target_index = target_index.to(device)
        transport_key = transport_key.to(device)
    return CFMPairBatch(source, target, source_index, target_index, transport_key)


def linear_cfm_state(
    source: torch.Tensor,
    target: torch.Tensor,
    time: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return linear Euclidean bridge state and its constant conditional velocity."""
    source = torch.as_tensor(source)
    target = torch.as_tensor(target, dtype=source.dtype, device=source.device)
    if tuple(source.shape) != tuple(target.shape) or source.ndim != 2:
        raise ValueError("linear CFM endpoints must be aligned [sample, latent]")
    value = torch.as_tensor(time, dtype=source.dtype, device=source.device).flatten()
    if int(value.numel()) == 1:
        value = value.expand(int(source.shape[0]))
    if int(value.numel()) != int(source.shape[0]):
        raise ValueError("CFM time must be scalar or one value per sample")
    state = (1.0 - value[:, None]) * source + value[:, None] * target
    return state, target - source


def velocity_matching_loss(
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if tuple(prediction.shape) != tuple(target_velocity.shape):
        raise ValueError("predicted and target latent velocities must align")
    per_sample = (prediction - target_velocity).square().mean(dim=1)
    if sample_weight is None:
        return per_sample.mean()
    weight = torch.as_tensor(
        sample_weight, dtype=per_sample.dtype, device=per_sample.device,
    ).flatten()
    if tuple(weight.shape) != tuple(per_sample.shape) or bool((weight < 0).any()):
        raise ValueError("CFM sample weights must be aligned and non-negative")
    weight = weight / weight.sum().clamp_min(1.0e-12)
    return (weight * per_sample).sum()


def nearest_bank_indices(latent: torch.Tensor, bank_features: torch.Tensor) -> torch.Tensor:
    latent = torch.as_tensor(latent).float()
    bank = torch.as_tensor(bank_features, dtype=latent.dtype, device=latent.device)
    if latent.ndim != 2 or bank.ndim != 2 or int(latent.shape[1]) != int(bank.shape[1]):
        raise ValueError("nearest-bank decode needs aligned latent feature matrices")
    if int(bank.shape[0]) == 0:
        raise ValueError("cannot decode against an empty endpoint bank")
    return torch.argmin(torch.cdist(latent, bank), dim=1)


@torch.no_grad()
def midpoint_rollout(
    model,
    source: torch.Tensor,
    task_token: torch.Tensor,
    *,
    steps: int,
    transport_key: torch.Tensor | None = None,
) -> torch.Tensor:
    """Midpoint integration conditional on independent uniform source entropy."""
    steps = int(steps)
    if steps <= 0:
        raise ValueError("latent rollout requires a positive step count")
    state = torch.as_tensor(source).float()
    token = torch.as_tensor(task_token, dtype=state.dtype, device=state.device)
    if token.ndim == 1:
        token = token.unsqueeze(0)
    if int(token.shape[0]) == 1 and int(state.shape[0]) != 1:
        token = token.expand(int(state.shape[0]), -1)
    if int(token.shape[0]) != int(state.shape[0]):
        raise ValueError("one task token is required per latent particle")
    if transport_key is None:
        key = torch.full(
            (int(state.shape[0]),), 0.5, dtype=state.dtype, device=state.device,
        )
    else:
        key = torch.as_tensor(
            transport_key, dtype=state.dtype, device=state.device,
        ).flatten()
        if int(key.numel()) == 1:
            key = key.expand(int(state.shape[0]))
        if int(key.numel()) != int(state.shape[0]):
            raise ValueError("one transport key is required per latent particle")
    dt = 1.0 / steps
    for step in range(steps):
        time = torch.full(
            (int(state.shape[0]),), step * dt,
            dtype=state.dtype, device=state.device,
        )
        first = model.forward_with_token(state, token, time, transport_key=key)
        middle = state + 0.5 * dt * first
        second = model.forward_with_token(
            middle, token, time + 0.5 * dt, transport_key=key,
        )
        state = state + dt * second
    return state


__all__ = [
    "CFMPairBatch",
    "LatentEndpointBank",
    "gibbs_inverse_cdf_indices",
    "linear_cfm_state",
    "midpoint_rollout",
    "nearest_bank_indices",
    "sample_empirical_cfm_pairs",
    "velocity_matching_loss",
]
