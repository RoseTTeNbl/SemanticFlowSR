"""STOP-aware coherent block corruption and discrete probability flow."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn.functional as F

from .program import RegisterProgramSpec, clean_slot_mask, infer_event_mask


@dataclass(frozen=True)
class RegisterPathScheduler:
    kind: Literal["linear", "quadratic", "cubic", "cosine"] = "cubic"

    def value(self, t: float | torch.Tensor) -> torch.Tensor:
        x = _time(t)
        if self.kind == "linear":
            return x
        if self.kind == "quadratic":
            return x.square()
        if self.kind == "cubic":
            return 3.0 * x.square() - 2.0 * x.pow(3)
        if self.kind == "cosine":
            return 0.5 - 0.5 * torch.cos(math.pi * x)
        raise ValueError(f"unknown register DFM scheduler: {self.kind}")

    def derivative(self, t: float | torch.Tensor) -> torch.Tensor:
        x = _time(t)
        if self.kind == "linear":
            return torch.ones_like(x)
        if self.kind == "quadratic":
            return 2.0 * x
        if self.kind == "cubic":
            return 6.0 * x * (1.0 - x)
        if self.kind == "cosine":
            return 0.5 * math.pi * torch.sin(math.pi * x)
        raise ValueError(f"unknown register DFM scheduler: {self.kind}")

    def rate(self, t: float | torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        kappa = self.value(t)
        if bool((kappa >= 1.0 - float(eps)).any()):
            raise ValueError("register DFM probability velocity is defined only for t < 1")
        return self.derivative(t) / (1.0 - kappa).clamp_min(float(eps))

    def safe_step(self, t: float | torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        derivative = self.derivative(t)
        infinity = torch.full_like(derivative, float("inf"))
        return torch.where(
            derivative > float(eps),
            (1.0 - self.value(t)).clamp_min(0.0) / derivative,
            infinity,
        )


@dataclass(frozen=True)
class CorruptedRegisterProgram:
    tokens: torch.Tensor
    clean_block: torch.Tensor
    frontier_mask: torch.Tensor
    event_mask: torch.Tensor
    time: float
    kappa: float


@dataclass(frozen=True)
class RegisterDenoisingLoss:
    total: torch.Tensor
    operator: torch.Tensor
    argument: torch.Tensor
    supervised_blocks: int
    supervised_arguments: int


@dataclass(frozen=True)
class RegisterTauLeapResult:
    tokens: torch.Tensor
    step_size: float
    refresh_probability: float
    refreshed_blocks: torch.Tensor


@dataclass(frozen=True)
class BlockProbabilityVelocity:
    """Compressed Eq. (24) generator row for each complete block state."""

    rate_scale: float
    current_probability: torch.Tensor
    diagonal_rate: torch.Tensor
    off_diagonal_mass: torch.Tensor


def corrupt_register_program(
    spec: RegisterProgramSpec,
    clean_tokens: torch.Tensor,
    t: float,
    scheduler: RegisterPathScheduler,
    *,
    generator: torch.Generator | None = None,
    event_mask: torch.Tensor | None = None,
    prefix_length: int | torch.Tensor | None = None,
) -> CorruptedRegisterProgram:
    """Apply a STOP-aware causal prefix MASK path.

    A sample first draws how many event blocks are visible, then reveals that
    many blocks as one contiguous prefix.  The first hidden event block is the
    only denoising frontier.  Operator and arguments are never corrupted
    separately; the true STOP is part of the event and its suffix remains
    canonical.
    """
    clean = _batch_tokens(spec, clean_tokens)
    event = infer_event_mask(spec, clean) if event_mask is None else torch.as_tensor(
        event_mask, dtype=torch.bool, device=clean.device,
    )
    if event.ndim == 1:
        event = event.unsqueeze(0).expand(clean.shape[0], -1)
    if tuple(event.shape) != tuple(clean.shape[:2]):
        raise ValueError("event mask must be [batch, blocks]")
    kappa = scheduler.value(t).to(device=clean.device, dtype=torch.float32)
    if prefix_length is None:
        reveal_trials = torch.rand(
            clean.shape[:2], device=clean.device, generator=generator,
        ) < kappa
        visible_count = (reveal_trials & event).sum(dim=1)
    else:
        visible_count = torch.as_tensor(
            prefix_length, dtype=torch.long, device=clean.device,
        ).flatten()
        if visible_count.numel() == 1:
            visible_count = visible_count.expand(clean.shape[0])
        if visible_count.numel() != clean.shape[0]:
            raise ValueError("prefix length must contain one value per program")
        if bool(((visible_count < 0) | (visible_count > event.sum(dim=1))).any()):
            raise ValueError("prefix length must lie within the clean event")
    # Training samples use t<1.  Keep one event block masked so every sample
    # contributes a causal frontier; t=1 remains the exact clean endpoint.
    if float(kappa.item()) < 1.0 - 1.0e-8:
        visible_count = torch.minimum(
            visible_count,
            (event.sum(dim=1) - 1).clamp_min(0),
        )
    block_index = torch.arange(spec.blocks, device=clean.device).unsqueeze(0)
    reveal = event & (block_index < visible_count.unsqueeze(1))
    frontier = event & (block_index == visible_count.unsqueeze(1))
    corrupted = clean.clone()
    hide = event & ~reveal
    corrupted[:, :, 0] = torch.where(
        hide, torch.full_like(corrupted[:, :, 0], spec.mask_token), corrupted[:, :, 0],
    )
    corrupted[:, :, 1] = torch.where(
        hide, torch.full_like(corrupted[:, :, 1], spec.mask_arg), corrupted[:, :, 1],
    )
    corrupted[:, :, 2] = torch.where(
        hide, torch.full_like(corrupted[:, :, 2], spec.mask_arg), corrupted[:, :, 2],
    )
    return CorruptedRegisterProgram(
        tokens=corrupted,
        clean_block=reveal,
        frontier_mask=frontier,
        event_mask=event,
        time=float(t),
        kappa=float(kappa.item()),
    )


def register_denoising_cross_entropy(
    spec: RegisterProgramSpec,
    op_logits: torch.Tensor,
    arg0_logits: torch.Tensor,
    arg1_logits: torch.Tensor,
    clean_tokens: torch.Tensor,
    *,
    event_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> RegisterDenoisingLoss:
    """Arity-aware x-prediction loss for clean complete programs."""
    clean = _batch_tokens(spec, clean_tokens).to(op_logits.device)
    expected_op = (clean.shape[0], spec.blocks, spec.clean_op_vocab_size)
    expected_arg = (clean.shape[0], spec.blocks, spec.clean_arg_vocab_size)
    if tuple(op_logits.shape) != expected_op:
        raise ValueError(f"operator logits must be {expected_op}")
    if tuple(arg0_logits.shape) != expected_arg or tuple(arg1_logits.shape) != expected_arg:
        raise ValueError(f"argument logits must be {expected_arg}")
    event = infer_event_mask(spec, clean) if event_mask is None else torch.as_tensor(
        event_mask, dtype=torch.bool, device=clean.device,
    )
    if event.ndim == 1:
        event = event.unsqueeze(0).expand(clean.shape[0], -1)
    slots = clean_slot_mask(spec, clean, event)
    op_loss = F.cross_entropy(
        op_logits.reshape(-1, op_logits.shape[-1]), clean[:, :, 0].reshape(-1),
        reduction="none",
    ).reshape(clean.shape[:2])
    arg0_loss = F.cross_entropy(
        arg0_logits.reshape(-1, arg0_logits.shape[-1]), clean[:, :, 1].reshape(-1),
        reduction="none",
    ).reshape(clean.shape[:2])
    arg1_loss = F.cross_entropy(
        arg1_logits.reshape(-1, arg1_logits.shape[-1]), clean[:, :, 2].reshape(-1),
        reduction="none",
    ).reshape(clean.shape[:2])
    weight = torch.ones(clean.shape[0], dtype=op_loss.dtype, device=op_loss.device)
    if sample_weight is not None:
        weight = torch.as_tensor(sample_weight, dtype=op_loss.dtype, device=op_loss.device).flatten()
        if int(weight.numel()) != clean.shape[0]:
            raise ValueError("sample weight must contain one value per program")
    weighted_event = event.to(op_loss.dtype) * weight[:, None]
    op_total = (op_loss * weighted_event).sum() / weighted_event.sum().clamp_min(1.0e-12)
    arg_mask0 = slots[:, :, 1]
    arg_mask1 = slots[:, :, 2]
    arg_weight0 = arg_mask0.to(op_loss.dtype) * weight[:, None]
    arg_weight1 = arg_mask1.to(op_loss.dtype) * weight[:, None]
    arg_denominator = (arg_weight0.sum() + arg_weight1.sum()).clamp_min(1.0e-12)
    arg_total = (
        (arg0_loss * arg_weight0).sum() + (arg1_loss * arg_weight1).sum()
    ) / arg_denominator
    return RegisterDenoisingLoss(
        total=op_total + arg_total,
        operator=op_total,
        argument=arg_total,
        supervised_blocks=int(event.sum().item()),
        supervised_arguments=int(arg_mask0.sum().item() + arg_mask1.sum().item()),
    )


def safe_register_tau_leap(
    spec: RegisterProgramSpec,
    current_tokens: torch.Tensor,
    op_logits: torch.Tensor,
    arg0_logits: torch.Tensor,
    arg1_logits: torch.Tensor,
    t: float,
    proposed_step: float,
    scheduler: RegisterPathScheduler,
    *,
    generator: torch.Generator | None = None,
    block_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    op_bias: torch.Tensor | None = None,
    arg0_bias: torch.Tensor | None = None,
    arg1_bias: torch.Tensor | None = None,
    safety: float = 1.0 - 1.0e-7,
) -> RegisterTauLeapResult:
    """Eq. (24) coherent-block refresh with an adaptive safe step.

    ``delta_current + h * rate * (posterior - delta_current)`` is sampled by
    retaining a block with probability ``1-h*rate`` and otherwise drawing one
    complete, arity-valid block from the denoiser posterior.  This is exactly
    the Eq. (24) Euler/τ-leap update without enumerating the combinatorial block
    alphabet.
    """
    current = _batch_tokens(spec, current_tokens).to(op_logits.device)
    batch_size = current.shape[0]
    eligible = causal_frontier_mask(spec, current)
    if block_mask is not None:
        eligible = torch.as_tensor(block_mask, dtype=torch.bool, device=current.device)
        if eligible.ndim == 1:
            eligible = eligible.unsqueeze(0).expand(batch_size, -1)
        if tuple(eligible.shape) != tuple(current.shape[:2]):
            raise ValueError("block mask must be [batch, blocks]")
    rate = float(scheduler.rate(t).item())
    bound = float(scheduler.safe_step(t).item())
    step = max(0.0, min(float(proposed_step), float(safety) * bound))
    refresh_probability = min(max(step * rate, 0.0), 1.0)
    refresh = torch.rand(
        current.shape[:2], device=current.device, generator=generator,
    ) < refresh_probability
    refresh &= eligible
    proposed = sample_clean_blocks(
        spec, op_logits, arg0_logits, arg1_logits,
        generator=generator, temperature=temperature,
        op_bias=op_bias, arg0_bias=arg0_bias, arg1_bias=arg1_bias,
        block_mask=eligible,
    )
    updated = torch.where(refresh.unsqueeze(-1), proposed, current)
    updated = canonicalize_stop_suffix(spec, updated)
    return RegisterTauLeapResult(updated, step, refresh_probability, refresh)


def causal_frontier_mask(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
) -> torch.Tensor:
    """Return the first unresolved block of each non-terminated program."""
    state = _batch_tokens(spec, tokens)
    frontier = torch.zeros(state.shape[:2], dtype=torch.bool, device=state.device)
    for sample in range(state.shape[0]):
        operators = state[sample, :, 0]
        stop = torch.nonzero(operators == spec.stop_token, as_tuple=False).flatten()
        first_stop = int(stop[0]) if stop.numel() else spec.blocks
        masked = torch.nonzero(
            (operators == spec.mask_token)
            & (torch.arange(spec.blocks, device=state.device) < first_stop),
            as_tuple=False,
        ).flatten()
        if masked.numel():
            frontier[sample, int(masked[0])] = True
    return frontier


def canonicalize_stop_suffix(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
) -> torch.Tensor:
    """Replace every post-STOP unresolved block with canonical STOP tokens."""
    state = _batch_tokens(spec, tokens).clone()
    for sample in range(state.shape[0]):
        stop = torch.nonzero(state[sample, :, 0] == spec.stop_token, as_tuple=False).flatten()
        if not stop.numel():
            continue
        first_stop = int(stop[0])
        if first_stop + 1 < spec.blocks:
            state[sample, first_stop + 1 :, 0] = spec.stop_token
            state[sample, first_stop + 1 :, 1:] = spec.unused_arg
    return state


def causal_state_time(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
) -> torch.Tensor:
    """Use constructed prefix depth as the denoiser's actual noise clock."""
    state = _batch_tokens(spec, tokens)
    result = torch.zeros(state.shape[0], dtype=torch.float32, device=state.device)
    for sample in range(state.shape[0]):
        operators = state[sample, :, 0]
        masked = torch.nonzero(operators == spec.mask_token, as_tuple=False).flatten()
        if masked.numel():
            prefix = int(masked[0])
        else:
            stop = torch.nonzero(operators == spec.stop_token, as_tuple=False).flatten()
            prefix = int(stop[0]) if stop.numel() else spec.blocks
        result[sample] = float(prefix) / float(spec.blocks)
    return result


def eq24_block_probability_velocity(
    spec: RegisterProgramSpec,
    current_tokens: torch.Tensor,
    op_logits: torch.Tensor,
    arg0_logits: torch.Tensor,
    arg1_logits: torch.Tensor,
    t: float,
    scheduler: RegisterPathScheduler,
    *,
    temperature: float = 1.0,
    op_bias: torch.Tensor | None = None,
    arg0_bias: torch.Tensor | None = None,
    arg1_bias: torch.Tensor | None = None,
) -> BlockProbabilityVelocity:
    """Return Eq. (24) diagonal and total off-diagonal block rates.

    The full clean-block alphabet is implicit and factorized, so materializing
    every off-diagonal entry would be wasteful.  For posterior ``p`` and current
    block ``z``, Eq. (24) gives diagonal ``-lambda(1-p(z))`` and total
    off-diagonal mass ``lambda(1-p(z))``.  Their sum is exactly zero.
    """
    current = _batch_tokens(spec, current_tokens).to(op_logits.device)
    temperature = max(float(temperature), 1.0e-4)
    op_prob = torch.softmax(op_logits / temperature + _broadcast_bias(op_bias, op_logits), dim=2)
    arg0_prob = torch.softmax(arg0_logits / temperature + _broadcast_bias(arg0_bias, arg0_logits), dim=2)
    arg1_prob = torch.softmax(arg1_logits / temperature + _broadcast_bias(arg1_bias, arg1_logits), dim=2)
    current_probability = torch.zeros(current.shape[:2], dtype=op_prob.dtype, device=op_prob.device)
    for sample in range(current.shape[0]):
        for block in range(spec.blocks):
            token, first, second = (int(v) for v in current[sample, block])
            if not 0 <= token < spec.clean_op_vocab_size:
                continue
            probability = op_prob[sample, block, token]
            arity = spec.operator_arity(token)
            if arity >= 1:
                if (
                    first < 0 or first >= spec.available_registers(block)
                    or first in (spec.num_vars, spec.num_vars + 1)
                ):
                    continue
                probability = probability * arg0_prob[sample, block, first]
            if arity == 2:
                if second < 0 or second >= spec.available_registers(block):
                    continue
                probability = probability * arg1_prob[sample, block, second]
            current_probability[sample, block] = probability
    rate = float(scheduler.rate(t).item())
    off_diagonal = rate * (1.0 - current_probability)
    return BlockProbabilityVelocity(
        rate_scale=rate,
        current_probability=current_probability,
        diagonal_rate=-off_diagonal,
        off_diagonal_mass=off_diagonal,
    )


def sample_clean_blocks(
    spec: RegisterProgramSpec,
    op_logits: torch.Tensor,
    arg0_logits: torch.Tensor,
    arg1_logits: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    temperature: float = 1.0,
    op_bias: torch.Tensor | None = None,
    arg0_bias: torch.Tensor | None = None,
    arg1_bias: torch.Tensor | None = None,
    block_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample a complete clean block from the factorized posterior."""
    temperature = max(float(temperature), 1.0e-4)
    op = op_logits / temperature + _broadcast_bias(op_bias, op_logits)
    op = op.clone()
    # A valid program contains at least one operation and always terminates.
    op[:, 0, spec.stop_token] = -torch.inf
    op[:, -1, :spec.stop_token] = -torch.inf
    arg0 = arg0_logits / temperature + _broadcast_bias(arg0_bias, arg0_logits)
    arg1 = arg1_logits / temperature + _broadcast_bias(arg1_bias, arg1_logits)
    op_choice = _categorical(op, generator)
    result = torch.empty(
        (*op_choice.shape, 3), dtype=torch.long, device=op_choice.device,
    )
    result[:, :, 0] = spec.stop_token
    result[:, :, 1:] = spec.unused_arg
    active = torch.ones(op_choice.shape, dtype=torch.bool, device=op_choice.device)
    if block_mask is not None:
        active = torch.as_tensor(block_mask, dtype=torch.bool, device=op_choice.device)
        if active.ndim == 1:
            active = active.unsqueeze(0).expand(op_choice.shape[0], -1)
        if tuple(active.shape) != tuple(op_choice.shape):
            raise ValueError("block mask must be [batch, blocks]")
    result[:, :, 0] = torch.where(active, op_choice, result[:, :, 0])
    for block in range(spec.blocks):
        for sample in range(result.shape[0]):
            if not bool(active[sample, block]):
                continue
            token = int(result[sample, block, 0])
            arity = spec.operator_arity(token)
            if arity == 0:
                result[sample, block, 1:] = spec.unused_arg
                continue
            available = spec.available_registers(block)
            first_logits = arg0[sample, block, :available].clone()
            first_logits[spec.num_vars:spec.base_registers] = -torch.inf
            if not bool(torch.isfinite(first_logits).any()):
                raise ValueError("operator has no legal non-constant first argument")
            result[sample, block, 1] = torch.multinomial(
                torch.softmax(first_logits, dim=0), 1, generator=generator,
            )
            if arity == 1:
                result[sample, block, 2] = spec.unused_arg
            else:
                second_logits = arg1[sample, block, :available]
                result[sample, block, 2] = torch.multinomial(
                    torch.softmax(second_logits, dim=0), 1, generator=generator,
                )
    if block_mask is not None:
        return result
    for sample in range(result.shape[0]):
        stops = torch.nonzero(
            result[sample, :, 0] == spec.stop_token, as_tuple=False,
        ).flatten()
        if stops.numel():
            first_stop = int(stops[0])
            result[sample, first_stop:, 0] = spec.stop_token
            result[sample, first_stop:, 1:] = spec.unused_arg
    return result


def reward_tilt_weights(
    rewards: torch.Tensor,
    *,
    temperature: float = 0.2,
    top_quantile: float = 0.25,
) -> torch.Tensor:
    """Risk-seeking endpoint weights; non-top candidates receive zero mass."""
    reward = torch.as_tensor(rewards, dtype=torch.float32).flatten()
    if reward.numel() == 0:
        return reward
    keep = max(int(math.ceil(reward.numel() * float(top_quantile))), 1)
    threshold = torch.topk(reward, keep).values.min()
    active = reward >= threshold
    logits = (reward - threshold) / max(float(temperature), 1.0e-6)
    logits = torch.where(active, logits, torch.full_like(logits, -torch.inf))
    return torch.softmax(logits, dim=0)


def _batch_tokens(spec: RegisterProgramSpec, tokens: torch.Tensor) -> torch.Tensor:
    state = torch.as_tensor(tokens, dtype=torch.long)
    if state.ndim == 2:
        state = state.unsqueeze(0)
    if state.ndim != 3 or tuple(state.shape[1:]) != (spec.blocks, 3):
        raise ValueError("program tokens must be [batch, blocks, 3]")
    return state


def _categorical(logits: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    flat = torch.softmax(logits, dim=-1).reshape(-1, logits.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).reshape(logits.shape[:-1])


def _broadcast_bias(bias: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor:
    if bias is None:
        return torch.zeros((), dtype=target.dtype, device=target.device)
    value = torch.as_tensor(bias, dtype=target.dtype, device=target.device)
    if value.ndim == 2:
        value = value.unsqueeze(0)
    return value


def _time(t: float | torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(t, dtype=torch.float64)
    if bool(((value < 0.0) | (value > 1.0)).any()):
        raise ValueError("flow time must lie in [0,1]")
    return value
