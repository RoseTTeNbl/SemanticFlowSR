"""GT-free endpoint reward tilt for register-DFM task adaptation."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .corruption import (
    RegisterPathScheduler,
    causal_state_time,
    corrupt_register_program,
    register_denoising_cross_entropy,
    reward_tilt_weights,
)
from .model import RegisterDFMDenoiser
from .program import RegisterProgramSpec


class TaskPosteriorAdapter(nn.Module):
    """Small task-local posterior bias; shared denoiser remains frozen."""

    def __init__(self, spec: RegisterProgramSpec):
        super().__init__()
        self.op_bias = nn.Parameter(torch.zeros(spec.blocks, spec.clean_op_vocab_size))
        self.arg0_bias = nn.Parameter(torch.zeros(spec.blocks, spec.clean_arg_vocab_size))
        self.arg1_bias = nn.Parameter(torch.zeros(spec.blocks, spec.clean_arg_vocab_size))

    def add(self, output):
        return (
            output.op_logits + self.op_bias.unsqueeze(0),
            output.arg0_logits + self.arg0_bias.unsqueeze(0),
            output.arg1_logits + self.arg1_bias.unsqueeze(0),
        )


@dataclass(frozen=True)
class AdaptationResult:
    adapter: TaskPosteriorAdapter
    curve: tuple[dict, ...]
    weights: torch.Tensor


def fit_reward_tilt_adapter(
    model: RegisterDFMDenoiser,
    spec: RegisterProgramSpec,
    endpoint_tokens: torch.Tensor,
    rewards: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    scheduler: RegisterPathScheduler,
    steps: int = 5,
    lr: float = 0.05,
    top_quantile: float = 0.25,
    temperature: float = 0.2,
    seed: int = 0,
) -> AdaptationResult:
    """Fit only task-local posterior biases using sampled endpoint rewards.

    No expression/GT metadata is accepted by this interface.  The adaptation
    target population must come from actual model/solver samples scored on the
    task's support-validation data.
    """
    device = next(model.parameters()).device
    endpoint = torch.as_tensor(endpoint_tokens, dtype=torch.long, device=device)
    reward = torch.as_tensor(rewards, dtype=torch.float32, device=device).flatten()
    if endpoint.ndim != 3 or endpoint.shape[0] != reward.numel():
        raise ValueError("endpoint programs and rewards must have matching population size")
    weights = reward_tilt_weights(
        reward, temperature=float(temperature), top_quantile=float(top_quantile),
    )
    adapter = TaskPosteriorAdapter(spec).to(device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(lr))
    generator = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    curve: list[dict] = []
    shared_requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    was_training = model.training
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    try:
        model.eval()
        for step in range(int(steps)):
            t = 0.15 + 0.75 * float(torch.rand((), generator=generator, device=device).item())
            corrupted = corrupt_register_program(
                spec, endpoint, t, scheduler, generator=generator,
            )
            with torch.no_grad():
                output = model(
                    spec, corrupted.tokens,
                    x.unsqueeze(0).expand(endpoint.shape[0], -1, -1),
                    y.unsqueeze(0).expand(endpoint.shape[0], -1),
                    causal_state_time(spec, corrupted.tokens),
                )
            op, arg0, arg1 = adapter.add(output)
            loss = register_denoising_cross_entropy(
                spec, op, arg0, arg1, endpoint,
                event_mask=corrupted.frontier_mask, sample_weight=weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            optimizer.step()
            curve.append({
                "step": step,
                "loss": float(loss.total.detach().cpu()),
                "operator_loss": float(loss.operator.detach().cpu()),
                "argument_loss": float(loss.argument.detach().cpu()),
            })
    finally:
        for parameter, flag in zip(model.parameters(), shared_requires_grad):
            parameter.requires_grad_(flag)
        model.train(was_training)
    return AdaptationResult(adapter, tuple(curve), weights.detach().cpu())
