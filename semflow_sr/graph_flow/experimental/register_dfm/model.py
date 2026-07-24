"""Task-conditioned denoiser for fixed-register symbolic programs."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .program import RegisterExecution, RegisterProgramSpec, execute_register_program


@dataclass(frozen=True)
class RegisterDFMConfig:
    blocks: int = 12
    max_vars: int = 9
    hidden: int = 64
    point_hidden: int = 64
    embedding: int = 24
    transformer_layers: int = 2
    attention_heads: int = 4
    dropout: float = 0.0


@dataclass(frozen=True)
class RegisterDenoiserOutput:
    op_logits: torch.Tensor
    arg0_logits: torch.Tensor
    arg1_logits: torch.Tensor
    task_token: torch.Tensor
    register_token: torch.Tensor
    execution: RegisterExecution


class RegisterDFMDenoiser(nn.Module):
    """Denoise complete construction blocks using current register semantics.

    Unlike a flat token decoder, every candidate register is represented by
    its deterministic curve on the current task points.  The model therefore
    observes what the already constructed nodes compute, not just their token
    identities.  It remains a single shared task-conditioned network.
    """

    def __init__(self, cfg: RegisterDFMConfig, operator_count: int):
        super().__init__()
        self.cfg = cfg
        self.operator_count = int(operator_count)
        if cfg.hidden % cfg.attention_heads:
            raise ValueError("hidden size must be divisible by attention heads")
        if cfg.hidden < cfg.embedding:
            raise ValueError("hidden size must be at least the token embedding size")
        self.global_max_registers = int(cfg.max_vars) + 2 + int(cfg.blocks)
        self.op_embedding = nn.Embedding(self.operator_count + 2, cfg.embedding)
        self.arg_embedding = nn.Embedding(self.global_max_registers + 2, cfg.embedding)
        self.position_embedding = nn.Embedding(cfg.blocks, cfg.embedding)
        self.register_position = nn.Embedding(self.global_max_registers, cfg.embedding)
        self.register_type = nn.Embedding(4, cfg.embedding)
        point_input = int(cfg.max_vars) + 1
        self.point_encoder = nn.Sequential(
            nn.Linear(point_input, cfg.point_hidden), nn.SiLU(),
            nn.Linear(cfg.point_hidden, cfg.hidden), nn.SiLU(),
        )
        self.task_pool = nn.Sequential(
            nn.Linear(2 * cfg.hidden, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.semantic_encoder = nn.Sequential(
            nn.Linear(7, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.register_fuse = nn.Sequential(
            nn.Linear(cfg.hidden + 2 * cfg.embedding, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(4, cfg.embedding), nn.SiLU(),
            nn.Linear(cfg.embedding, cfg.embedding),
        )
        block_input = 4 * cfg.embedding + 4 * cfg.hidden
        self.block_fuse = nn.Sequential(
            nn.Linear(block_input, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden,
            nhead=cfg.attention_heads,
            dim_feedforward=2 * cfg.hidden,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.sequence = nn.TransformerEncoder(layer, num_layers=cfg.transformer_layers)
        self.op_head = nn.Linear(cfg.hidden, self.operator_count + 1)
        self.arg0_query = nn.Linear(cfg.hidden, cfg.hidden)
        self.arg1_query = nn.Linear(cfg.hidden, cfg.hidden)
        self.register_key = nn.Linear(cfg.hidden, cfg.hidden)
        self.unused_key = nn.Parameter(torch.randn(cfg.hidden) / math.sqrt(cfg.hidden))

    def forward(
        self,
        spec: RegisterProgramSpec,
        current_tokens: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        t: float | torch.Tensor,
        *,
        point_mask: torch.Tensor | None = None,
    ) -> RegisterDenoiserOutput:
        state = torch.as_tensor(current_tokens, dtype=torch.long, device=next(self.parameters()).device)
        if state.ndim == 2:
            state = state.unsqueeze(0)
        x = torch.as_tensor(x, dtype=torch.float32, device=state.device)
        y = torch.as_tensor(y, dtype=torch.float32, device=state.device)
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(state.shape[0], -1, -1)
        if y.ndim == 1:
            y = y.unsqueeze(0).expand(state.shape[0], -1)
        if state.shape[1] != self.cfg.blocks or spec.blocks != self.cfg.blocks:
            raise ValueError("model and register program block counts differ")
        if spec.num_vars > self.cfg.max_vars:
            raise ValueError("task variable count exceeds model max_vars")
        if tuple(x.shape[:2]) != tuple(y.shape) or x.shape[0] != state.shape[0]:
            raise ValueError("state, X, and y batch/point shapes must agree")
        mask = torch.ones_like(y, dtype=torch.bool) if point_mask is None else torch.as_tensor(
            point_mask, dtype=torch.bool, device=state.device,
        )
        task = self._encode_task(x, y, mask)
        execution = execute_register_program(spec, state, x)
        register = self._encode_registers(spec, execution, y, mask)
        op_input = self.op_embedding(state[:, :, 0])
        arg0_input = self._selected_argument_token(spec, state[:, :, 1], register)
        arg1_input = self._selected_argument_token(spec, state[:, :, 2], register)
        positions = torch.arange(spec.blocks, device=state.device)
        position = self.position_embedding(positions).unsqueeze(0).expand(state.shape[0], -1, -1)
        time = self._time_token(t, state.shape[0], state.device).unsqueeze(1).expand(-1, spec.blocks, -1)
        output_indices = spec.base_registers + positions
        output_semantics = register[:, output_indices]
        block = self.block_fuse(torch.cat((
            op_input, position, time,
            self.arg_embedding(self._global_arg_index(spec, state[:, :, 1])),
            task.unsqueeze(1).expand(-1, spec.blocks, -1),
            arg0_input, arg1_input, output_semantics,
        ), dim=-1))
        hidden = self.sequence(block)
        op_logits = self.op_head(hidden)
        keys = self.register_key(register)
        unused = self.unused_key.view(1, 1, -1).expand(state.shape[0], 1, -1)
        keys = torch.cat((keys, unused), dim=1)
        arg0_logits = torch.einsum("blh,brh->blr", self.arg0_query(hidden), keys) / math.sqrt(self.cfg.hidden)
        arg1_logits = torch.einsum("blh,brh->blr", self.arg1_query(hidden), keys) / math.sqrt(self.cfg.hidden)
        # Keys were built from this task's actual register bank, followed by
        # UNUSED. They already have exactly the spec-local clean alphabet.
        actual = spec.max_registers
        for block_index in range(spec.blocks):
            available = spec.available_registers(block_index)
            arg0_logits[:, block_index, available:actual] = -1.0e9
            arg1_logits[:, block_index, available:actual] = -1.0e9
            # Typed constants are legal only in binary arg1.  Arg0 is shared
            # by identity/unary/binary heads and therefore always excludes it.
            arg0_logits[:, block_index, spec.num_vars:spec.base_registers] = -1.0e9
        return RegisterDenoiserOutput(op_logits, arg0_logits, arg1_logits, task, register, execution)

    def _encode_task(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normalized_x = _masked_standardize(x, mask.unsqueeze(2))
        normalized_y = _masked_standardize(y.unsqueeze(2), mask.unsqueeze(2)).squeeze(2)
        padded = torch.zeros(
            (x.shape[0], x.shape[1], self.cfg.max_vars), dtype=x.dtype, device=x.device,
        )
        padded[:, :, : x.shape[2]] = normalized_x
        point = self.point_encoder(torch.cat((padded, normalized_y.unsqueeze(2)), dim=2))
        weight = mask.to(point.dtype).unsqueeze(2)
        mean = (point * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        masked = torch.where(mask.unsqueeze(2), point, torch.full_like(point, -torch.inf))
        maximum = masked.amax(dim=1)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.task_pool(torch.cat((mean, maximum), dim=1))

    def _encode_registers(
        self,
        spec: RegisterProgramSpec,
        execution: RegisterExecution,
        y: torch.Tensor,
        point_mask: torch.Tensor,
    ) -> torch.Tensor:
        values = execution.register_values
        weight = point_mask.to(values.dtype).unsqueeze(2)
        count = weight.sum(dim=1).clamp_min(1.0)
        mean = (values * weight).sum(dim=1) / count
        centered = values - mean.unsqueeze(1)
        variance = (centered.square() * weight).sum(dim=1) / count
        std = variance.clamp_min(1.0e-8).sqrt()
        rms = (values.square() * weight).sum(dim=1).div(count).clamp_min(0.0).sqrt()
        y_mean = (y * point_mask).sum(dim=1, keepdim=True) / point_mask.sum(dim=1, keepdim=True).clamp_min(1)
        y_centered = y - y_mean
        y_std = ((y_centered.square() * point_mask).sum(dim=1, keepdim=True)
                 / point_mask.sum(dim=1, keepdim=True).clamp_min(1)).clamp_min(1.0e-8).sqrt()
        covariance = (centered * y_centered.unsqueeze(2) * weight).sum(dim=1) / count
        correlation = covariance / (std * y_std + 1.0e-8)
        normalized_mse = (
            ((values - y.unsqueeze(2)).square() * weight).sum(dim=1) / count
        ) / (y_std.square() + 1.0e-8)
        finite = torch.isfinite(values).to(values.dtype).mean(dim=1)
        summary = torch.stack((
            torch.tanh(mean), torch.log1p(std), torch.log1p(rms),
            correlation.clamp(-1.0, 1.0), torch.log1p(normalized_mse.clamp_max(1.0e6)),
            finite, execution.written_mask.to(values.dtype),
        ), dim=2)
        semantic = self.semantic_encoder(summary)
        positions = torch.arange(spec.max_registers, device=values.device)
        register_position = self.register_position(positions).unsqueeze(0).expand(values.shape[0], -1, -1)
        types = torch.full((spec.max_registers,), 3, dtype=torch.long, device=values.device)
        types[: spec.num_vars] = 0
        types[spec.num_vars:spec.base_registers] = 1
        types[spec.base_registers:] = 2
        register_type = self.register_type(types).unsqueeze(0).expand(values.shape[0], -1, -1)
        return self.register_fuse(torch.cat((semantic, register_position, register_type), dim=2))

    def _selected_argument_token(
        self, spec: RegisterProgramSpec, choices: torch.Tensor, register: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.zeros(
            (*choices.shape, self.cfg.hidden), dtype=register.dtype, device=register.device,
        )
        real = choices < spec.max_registers
        if bool(real.any()):
            batch = torch.arange(choices.shape[0], device=choices.device).unsqueeze(1).expand_as(choices)
            result[real] = register[batch[real], choices[real]]
        special = ~real
        if bool(special.any()):
            embedded = self.arg_embedding(self._global_arg_index(spec, choices))
            # Match semantic-token width without another free path.
            result[special] = torch.nn.functional.pad(
                embedded[special], (0, self.cfg.hidden - self.cfg.embedding),
            )
        return result

    def _global_arg_index(self, spec: RegisterProgramSpec, choices: torch.Tensor) -> torch.Tensor:
        result = choices.clone()
        result[choices == spec.unused_arg] = self.global_max_registers
        result[choices == spec.mask_arg] = self.global_max_registers + 1
        return result

    def _time_token(self, t: float | torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
        value = torch.as_tensor(t, dtype=torch.float32, device=device).flatten()
        if value.numel() == 1:
            value = value.expand(batch)
        features = torch.stack((
            value, value.square(), torch.sin(math.pi * value), torch.cos(math.pi * value),
        ), dim=1)
        return self.time_encoder(features)


def _masked_standardize(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(values.dtype)
    count = weight.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (values * weight).sum(dim=1, keepdim=True) / count
    variance = ((values - mean).square() * weight).sum(dim=1, keepdim=True) / count
    return (values - mean) / variance.clamp_min(1.0e-6).sqrt()
