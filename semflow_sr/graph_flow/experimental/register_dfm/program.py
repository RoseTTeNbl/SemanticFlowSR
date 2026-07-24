"""Fixed-register symbolic programs for the experimental DFM backend.

Each construction block writes exactly one new register and stores three
decisions: ``(operator, arg0, arg1)``.  ``STOP`` terminates the program and
``MASK`` is used only by the forward corruption process.  The representation
is deliberately independent of the product-simplex graph while reusing the
same SR AST and protected operator registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import torch

from ....sr.ast import Expr
from ....sr.ops import NAME_TO_ID, get_op
from ....sr.printer import to_structural_string


IDENTITY_NAME = "identity"
DEFAULT_REGISTER_OPERATORS = (
    "identity", "add", "sub", "mul", "protected_div", "sin", "cos",
    "square", "cube", "exp", "protected_log", "protected_sqrt", "tanh",
)


@dataclass(frozen=True)
class RegisterProgramSpec:
    num_vars: int
    blocks: int = 12
    operator_names: tuple[str, ...] = DEFAULT_REGISTER_OPERATORS

    def __post_init__(self) -> None:
        if int(self.num_vars) <= 0 or int(self.blocks) < 2:
            raise ValueError("register program requires variables and at least two blocks")
        names = tuple(str(name) for name in self.operator_names)
        if len(set(names)) != len(names) or not names:
            raise ValueError("operator names must be unique and non-empty")
        for name in names:
            if name != IDENTITY_NAME:
                get_op(NAME_TO_ID[name])
        object.__setattr__(self, "operator_names", names)

    @property
    def base_registers(self) -> int:
        return int(self.num_vars) + 2  # x_i, +1, -1

    @property
    def max_registers(self) -> int:
        return self.base_registers + int(self.blocks)

    @property
    def stop_token(self) -> int:
        return len(self.operator_names)

    @property
    def mask_token(self) -> int:
        return len(self.operator_names) + 1

    @property
    def op_vocab_size(self) -> int:
        return len(self.operator_names) + 2

    @property
    def clean_op_vocab_size(self) -> int:
        return len(self.operator_names) + 1

    @property
    def unused_arg(self) -> int:
        return self.max_registers

    @property
    def mask_arg(self) -> int:
        return self.max_registers + 1

    @property
    def arg_vocab_size(self) -> int:
        return self.max_registers + 2

    @property
    def clean_arg_vocab_size(self) -> int:
        return self.max_registers + 1

    def available_registers(self, block: int) -> int:
        return self.base_registers + int(block)

    def operator_arity(self, token: int) -> int:
        token = int(token)
        if token == self.stop_token:
            return 0
        if token == self.mask_token:
            return -1
        name = self.operator_names[token]
        return 1 if name == IDENTITY_NAME else int(get_op(NAME_TO_ID[name]).arity)

    def global_operator_id(self, token: int) -> int | None:
        name = self.operator_names[int(token)]
        return None if name == IDENTITY_NAME else int(NAME_TO_ID[name])


@dataclass(frozen=True)
class CompiledRegisterProgram:
    tokens: torch.Tensor  # [block, 3]
    event_mask: torch.Tensor  # actual blocks plus first STOP
    slot_mask: torch.Tensor  # arity-aware clean supervision mask [block, 3]
    operation_count: int


@dataclass(frozen=True)
class DecodedRegisterProgram:
    expression: Expr | None
    expression_string: str
    valid: bool
    variable_dependent: bool
    operation_count: int
    stop_block: int | None


@dataclass(frozen=True)
class RegisterExecution:
    register_values: torch.Tensor  # [batch, point, register]
    root_values: torch.Tensor  # [batch, point]
    written_mask: torch.Tensor  # [batch, register]
    valid: torch.Tensor  # [batch]
    stopped: torch.Tensor  # [batch]


@dataclass(frozen=True)
class ProgramEvaluation:
    expression: str
    fitted_expression: str
    fitted_r2: float
    raw_r2: float
    valid: bool
    affine_scale: float
    affine_bias: float
    operation_count: int
    tokens: tuple[tuple[int, int, int], ...]


def compile_expression_to_registers(
    spec: RegisterProgramSpec,
    expression: Expr,
) -> CompiledRegisterProgram | None:
    """Compile an AST to a canonical post-order register program.

    Common subexpressions share the same previously written register.  The
    compiler intentionally supports only the structural constants ``+1`` and
    ``-1``; arbitrary scale and intercept remain the endpoint affine fit.
    """
    blocks: list[tuple[int, int, int]] = []
    memo: dict[Expr, int] = {}

    def emit(node: Expr) -> int | None:
        if node in memo:
            return memo[node]
        if node.kind == "var":
            index = int(node.var_index)
            return index if 0 <= index < spec.num_vars else None
        if node.kind == "const":
            value = float(node.value)
            if abs(value - 1.0) <= 1.0e-8:
                return spec.num_vars
            if abs(value + 1.0) <= 1.0e-8:
                return spec.num_vars + 1
            return None
        if node.kind != "op":
            return None
        name = get_op(int(node.op_id)).name
        if name not in spec.operator_names:
            return None
        args = [emit(child) for child in node.children]
        if any(arg is None for arg in args):
            return None
        if len(blocks) >= spec.blocks - 1:
            return None
        token = spec.operator_names.index(name)
        arity = spec.operator_arity(token)
        if len(args) != arity:
            return None
        if arity == 2 and int(args[0]) in (spec.num_vars, spec.num_vars + 1):
            if name in {"add", "mul"} and int(args[1]) not in (spec.num_vars, spec.num_vars + 1):
                args = [args[1], args[0]]
            else:
                return None
        if int(args[0]) in (spec.num_vars, spec.num_vars + 1):
            return None
        arg0 = int(args[0])
        arg1 = int(args[1]) if arity == 2 else spec.unused_arg
        blocks.append((token, arg0, arg1))
        register = spec.base_registers + len(blocks) - 1
        memo[node] = register
        return register

    root = emit(expression)
    if root is None:
        return None
    if expression.kind != "op":
        if IDENTITY_NAME not in spec.operator_names or len(blocks) >= spec.blocks - 1:
            return None
        blocks.append((spec.operator_names.index(IDENTITY_NAME), int(root), spec.unused_arg))
    operation_count = len(blocks)
    stop = (spec.stop_token, spec.unused_arg, spec.unused_arg)
    blocks.append(stop)
    blocks.extend([stop] * (spec.blocks - len(blocks)))
    tokens = torch.tensor(blocks, dtype=torch.long)
    event_mask = torch.zeros(spec.blocks, dtype=torch.bool)
    event_mask[: operation_count + 1] = True
    return CompiledRegisterProgram(
        tokens=tokens,
        event_mask=event_mask,
        slot_mask=clean_slot_mask(spec, tokens, event_mask),
        operation_count=operation_count,
    )


def compile_expression_family_to_registers(
    spec: RegisterProgramSpec,
    expression: Expr,
    *,
    max_variants: int = 8,
) -> tuple[CompiledRegisterProgram, ...]:
    """Compile commutative child-order variants into distinct programs."""
    variants = _commutative_expression_variants(expression, max_variants=max_variants)
    compiled: list[CompiledRegisterProgram] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for variant in variants:
        program = compile_expression_to_registers(spec, variant)
        if program is None:
            continue
        key = tuple(tuple(int(v) for v in row) for row in program.tokens.tolist())
        if key in seen:
            continue
        seen.add(key)
        compiled.append(program)
        if len(compiled) >= int(max_variants):
            break
    return tuple(compiled)


def _commutative_expression_variants(
    expression: Expr,
    *,
    max_variants: int,
) -> tuple[Expr, ...]:
    if expression.kind != "op":
        return (expression,)
    child_families = [
        _commutative_expression_variants(child, max_variants=max_variants)
        for child in expression.children
    ]
    out: list[Expr] = []
    seen: set[Expr] = set()
    name = get_op(int(expression.op_id)).name
    for children in product(*child_families):
        orders = (children,)
        if name in {"add", "mul"} and len(children) == 2 and children[0] != children[1]:
            orders = (children, (children[1], children[0]))
        for ordered in orders:
            variant = Expr.op(int(expression.op_id), tuple(ordered))
            if variant in seen:
                continue
            seen.add(variant)
            out.append(variant)
            if len(out) >= int(max_variants):
                return tuple(out)
    return tuple(out)


def clean_slot_mask(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
    event_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    input_ndim = torch.as_tensor(tokens).ndim
    tokens = _program_batch(spec, tokens)
    event = (
        infer_event_mask(spec, tokens)
        if event_mask is None
        else torch.as_tensor(event_mask, dtype=torch.bool, device=tokens.device)
    )
    if event.ndim == 1:
        event = event.unsqueeze(0).expand(tokens.shape[0], -1)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[:, :, 0] = event
    for batch_index in range(tokens.shape[0]):
        for block in torch.nonzero(event[batch_index], as_tuple=False).flatten().tolist():
            arity = spec.operator_arity(int(tokens[batch_index, block, 0]))
            if arity >= 1:
                mask[batch_index, block, 1] = True
            if arity == 2:
                mask[batch_index, block, 2] = True
    return mask[0] if input_ndim == 2 else mask


def infer_event_mask(spec: RegisterProgramSpec, tokens: torch.Tensor) -> torch.Tensor:
    state = _program_batch(spec, tokens)
    result = torch.zeros(state.shape[:2], dtype=torch.bool, device=state.device)
    for index in range(state.shape[0]):
        stop = torch.nonzero(state[index, :, 0] == spec.stop_token, as_tuple=False).flatten()
        end = int(stop[0]) if stop.numel() else spec.blocks - 1
        result[index, : end + 1] = True
    return result[0] if torch.as_tensor(tokens).ndim == 2 else result


def all_mask_state(spec: RegisterProgramSpec, count: int = 1) -> torch.Tensor:
    state = torch.empty((int(count), spec.blocks, 3), dtype=torch.long)
    state[:, :, 0] = spec.mask_token
    state[:, :, 1:] = spec.mask_arg
    return state


def decode_register_program(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
) -> DecodedRegisterProgram:
    state = _program_batch(spec, tokens)
    if state.shape[0] != 1:
        raise ValueError("decode_register_program expects one program")
    rows = state[0]
    registers: list[Expr | None] = [Expr.var(i) for i in range(spec.num_vars)]
    registers.extend((Expr.const(1.0), Expr.const(-1.0)))
    last: Expr | None = None
    valid = True
    stopped = False
    stop_block: int | None = None
    operation_count = 0
    for block in range(spec.blocks):
        op_token, arg0, arg1 = (int(v) for v in rows[block].tolist())
        if op_token == spec.stop_token:
            stopped = True
            stop_block = block
            break
        if not 0 <= op_token < len(spec.operator_names):
            valid = False
            break
        arity = spec.operator_arity(op_token)
        args = (arg0,) if arity == 1 else (arg0, arg1)
        available = spec.available_registers(block)
        typed_constant_violation = arg0 in (spec.num_vars, spec.num_vars + 1)
        if (
            typed_constant_violation
            or any(arg < 0 or arg >= available or registers[arg] is None for arg in args)
        ):
            valid = False
            break
        children = tuple(registers[arg] for arg in args)
        if spec.operator_names[op_token] == IDENTITY_NAME:
            expr = children[0]
        else:
            expr = Expr.op(int(spec.global_operator_id(op_token)), children)
        registers.append(expr)
        last = expr
        operation_count += 1
    valid = bool(valid and stopped and last is not None)
    return DecodedRegisterProgram(
        expression=last if valid else None,
        expression_string=to_structural_string(last) if valid else "",
        valid=valid,
        variable_dependent=_depends_on_variable(last) if valid else False,
        operation_count=operation_count,
        stop_block=stop_block,
    )


def execute_register_program(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
    x: torch.Tensor,
) -> RegisterExecution:
    state = _program_batch(spec, tokens)
    x = torch.as_tensor(x, dtype=torch.float32, device=state.device)
    if x.ndim == 2:
        x = x.unsqueeze(0).expand(state.shape[0], -1, -1)
    if x.ndim != 3 or x.shape[0] != state.shape[0] or x.shape[2] < spec.num_vars:
        raise ValueError("X must be [batch, point, variable] or [point, variable]")
    batch_size, points = int(state.shape[0]), int(x.shape[1])
    values = torch.zeros(
        (batch_size, points, spec.max_registers), dtype=x.dtype, device=x.device,
    )
    values[:, :, : spec.num_vars] = x[:, :, : spec.num_vars]
    values[:, :, spec.num_vars] = 1.0
    values[:, :, spec.num_vars + 1] = -1.0
    written = torch.zeros((batch_size, spec.max_registers), dtype=torch.bool, device=x.device)
    written[:, : spec.base_registers] = True
    valid = torch.ones(batch_size, dtype=torch.bool, device=x.device)
    stopped = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
    last_register = torch.full((batch_size,), -1, dtype=torch.long, device=x.device)
    for block in range(spec.blocks):
        output_register = spec.base_registers + block
        for sample in range(batch_size):
            if bool(stopped[sample]):
                continue
            op_token, arg0, arg1 = (int(v) for v in state[sample, block].tolist())
            if op_token == spec.stop_token:
                stopped[sample] = True
                continue
            if op_token == spec.mask_token:
                valid[sample] = False
                continue
            if not 0 <= op_token < len(spec.operator_names):
                valid[sample] = False
                continue
            arity = spec.operator_arity(op_token)
            args = (arg0,) if arity == 1 else (arg0, arg1)
            available = spec.available_registers(block)
            typed_constant_violation = arg0 in (spec.num_vars, spec.num_vars + 1)
            if (
                typed_constant_violation
                or any(arg < 0 or arg >= available or not bool(written[sample, arg]) for arg in args)
            ):
                valid[sample] = False
                continue
            operands = [values[sample, :, arg] for arg in args]
            if spec.operator_names[op_token] == IDENTITY_NAME:
                output = operands[0]
            else:
                output = get_op(int(spec.global_operator_id(op_token))).fn(*operands)
            output = torch.nan_to_num(output, nan=0.0, posinf=1.0e6, neginf=-1.0e6).clamp(-1.0e6, 1.0e6)
            values[sample, :, output_register] = output
            written[sample, output_register] = True
            last_register[sample] = output_register
    root = torch.zeros((batch_size, points), dtype=x.dtype, device=x.device)
    for sample in range(batch_size):
        if int(last_register[sample]) >= 0:
            root[sample] = values[sample, :, int(last_register[sample])]
    valid &= stopped & (last_register >= 0)
    return RegisterExecution(values, root, written, valid, stopped)


def evaluate_register_program(
    spec: RegisterProgramSpec,
    tokens: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    support_fraction: float = 0.8,
) -> ProgramEvaluation:
    decoded = decode_register_program(spec, tokens)
    state = _program_batch(spec, tokens)
    y = torch.as_tensor(y, dtype=torch.float32).flatten()
    x = torch.as_tensor(x, dtype=torch.float32)
    execution = execute_register_program(spec, state, x)
    raw = execution.root_values[0].cpu()
    cut = min(max(int(round(len(y) * float(support_fraction))), 2), len(y) - 1)
    finite = bool(torch.isfinite(raw).all())
    valid = bool(decoded.valid and decoded.variable_dependent and execution.valid[0] and finite)
    if valid:
        design = torch.stack((raw[:cut], torch.ones(cut)), dim=1)
        target = y[:cut]
        # A syntactically variable-dependent program can still be constant on
        # the sampled support.  Solving the normal equations is then singular
        # (or badly conditioned) and used to abort the entire final eval.
        # Least squares returns the finite minimum-norm affine fit directly.
        coefficient = torch.linalg.lstsq(
            design.to(torch.float64), target.to(torch.float64), rcond=1.0e-10,
        ).solution.to(raw.dtype)
        if not bool(torch.isfinite(coefficient).all()):
            coefficient = torch.tensor(
                [0.0, float(target.mean())], dtype=raw.dtype,
            )
        scale, bias = (float(v) for v in coefficient.tolist())
        raw_r2 = _r2(y[cut:], raw[cut:])
        fitted_r2 = _r2(y[cut:], scale * raw[cut:] + bias)
    else:
        scale, bias, raw_r2, fitted_r2 = 1.0, 0.0, -1.0, -1.0
    fitted_r2 = max(-1.0, min(1.0, float(fitted_r2)))
    expression = decoded.expression_string if valid else ""
    fitted_expression = f"({scale:.6g})*({expression})+({bias:.6g})" if valid else ""
    return ProgramEvaluation(
        expression=expression,
        fitted_expression=fitted_expression,
        fitted_r2=fitted_r2,
        raw_r2=float(raw_r2),
        valid=valid,
        affine_scale=scale,
        affine_bias=bias,
        operation_count=int(decoded.operation_count),
        tokens=tuple(tuple(int(v) for v in row) for row in state[0].cpu().tolist()),
    )


def _program_batch(spec: RegisterProgramSpec, tokens: torch.Tensor) -> torch.Tensor:
    state = torch.as_tensor(tokens, dtype=torch.long)
    if state.ndim == 2:
        state = state.unsqueeze(0)
    if state.ndim != 3 or tuple(state.shape[1:]) != (spec.blocks, 3):
        raise ValueError("register program tokens must have shape [batch, blocks, 3]")
    return state


def _depends_on_variable(expr: Expr | None) -> bool:
    if expr is None:
        return False
    if expr.kind == "var":
        return True
    return any(_depends_on_variable(child) for child in expr.children)


def _r2(target: torch.Tensor, prediction: torch.Tensor) -> float:
    target = torch.as_tensor(target).float().flatten()
    prediction = torch.as_tensor(prediction).float().flatten()
    if target.numel() == 0 or not bool(torch.isfinite(prediction).all()):
        return -1.0
    denominator = ((target - target.mean()) ** 2).sum().clamp_min(1.0e-8)
    return float(1.0 - ((target - prediction) ** 2).sum() / denominator)
