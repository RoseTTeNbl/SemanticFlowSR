"""Discrete Flow Matching on hard complete-DAG choices.

This module deliberately contains no graph model.  A denoiser may be any
network that returns one packed logit per existing edge.  The mathematical
backend then supplies:

* the convex conditional probability path, row by row;
* posterior denoising cross entropy on packed, variable-width rows;
* the Eq. (24) CTMC probability velocity;
* a positivity-preserving tau-leap sampler; and
* the exact generator pushforward ``L phi`` for bounded diagnostics.

Local choices follow the existing :class:`GraphSpec` contract: choice ``j``
in row ``r`` refers to edge ``row_ptr[r] + j``.  Consequently every sampled
state is a complete executable graph even while its expression may be invalid
numerically.  No second graph representation is introduced here.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Callable, Literal

import torch

from ...spec import GraphBatch, GraphSpec, segment_sum


@dataclass(frozen=True)
class CompleteGraphChoices:
    """A batch of hard complete-DAG states in graph-local row coordinates.

    ``values`` is ``[sample, row]`` for a single :class:`GraphSpec`.  A
    one-dimensional input is promoted to one sample.  Keeping this object
    graph-local avoids padding variable graph shapes or leaking a second
    global state convention into the shared code.
    """

    spec: GraphSpec
    values: torch.Tensor

    def __post_init__(self) -> None:
        values = torch.as_tensor(self.values, dtype=torch.long)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if values.ndim != 2 or int(values.shape[1]) != self.spec.num_rows:
            raise ValueError("complete graph choices must have shape [sample, spec.num_rows]")
        widths = self.spec.row_ptr[1:] - self.spec.row_ptr[:-1]
        if bool(((values < 0) | (values >= widths.to(values.device))).any()):
            raise ValueError("complete graph choice is outside its row alphabet")
        object.__setattr__(self, "values", values)

    @property
    def sample_count(self) -> int:
        return int(self.values.shape[0])

    def to(self, device: torch.device | str) -> "CompleteGraphChoices":
        return CompleteGraphChoices(self.spec.to(device), self.values.to(device))


@dataclass(frozen=True)
class ConvexPathScheduler:
    """Monotone scheduler ``kappa: [0,1] -> [0,1]``.

    ``cubic`` uses the smoothstep polynomial ``3t^2-2t^3`` rather than
    ``t^3``.  It has zero endpoint derivatives, which avoids a nonzero jump
    rate at the sharp target while retaining monotonicity.
    """

    kind: Literal["linear", "quadratic", "cubic", "cosine"] = "linear"

    def value(self, t: float | torch.Tensor) -> torch.Tensor:
        x = _unit_time(t)
        if self.kind == "linear":
            return x
        if self.kind == "quadratic":
            return x.square()
        if self.kind == "cubic":
            return 3.0 * x.square() - 2.0 * x.pow(3)
        if self.kind == "cosine":
            return 0.5 - 0.5 * torch.cos(math.pi * x)
        raise ValueError(f"unknown convex path scheduler: {self.kind}")

    def derivative(self, t: float | torch.Tensor) -> torch.Tensor:
        x = _unit_time(t)
        if self.kind == "linear":
            return torch.ones_like(x)
        if self.kind == "quadratic":
            return 2.0 * x
        if self.kind == "cubic":
            return 6.0 * x * (1.0 - x)
        if self.kind == "cosine":
            return 0.5 * math.pi * torch.sin(math.pi * x)
        raise ValueError(f"unknown convex path scheduler: {self.kind}")

    def forward_rate(self, t: float | torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        """Return ``kappa_dot / (1-kappa)`` from Eq. (24)."""
        kappa = self.value(t)
        derivative = self.derivative(t)
        return derivative / (1.0 - kappa).clamp_min(float(eps))

    def safe_step_bound(self, t: float | torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        """Eq. (30) bound ``(1-kappa)/kappa_dot``.

        A zero derivative means the instantaneous generator is zero, hence no
        scheduler-imposed upper bound is needed.
        """
        kappa = self.value(t)
        derivative = self.derivative(t)
        infinity = torch.full_like(kappa, float("inf"))
        return torch.where(
            derivative > float(eps),
            (1.0 - kappa).clamp_min(0.0) / derivative,
            infinity,
        )


@dataclass(frozen=True)
class ConditionalPathSample:
    state: CompleteGraphChoices
    target_rows: torch.Tensor
    kappa: torch.Tensor


@dataclass(frozen=True)
class TauLeapResult:
    choices: torch.Tensor
    step_size: float
    transition_probability: torch.Tensor


@dataclass(frozen=True)
class ExactPathDiagnostic:
    state_count: int
    path_mass: float
    derivative_mass: float
    generator_mass: float
    max_abs_residual: float
    l1_residual: float
    path_probability: torch.Tensor
    analytic_derivative: torch.Tensor
    generator_derivative: torch.Tensor


def finite_coupling_ctmc_generator(
    coupling: torch.Tensor,
    source_weights: torch.Tensor,
    duration: float,
) -> torch.Tensor:
    """Realize an adjacent-temperature expression coupling as a CTMC.

    This is the discrete lower-transport counterpart of the Fisher horizontal
    lift.  The upper semantic reward law and coupling are identical in both
    branches.  For positive ``duration`` the returned generator satisfies
    ``source @ Q = (target - source) / duration`` exactly.
    """
    matrix = torch.as_tensor(coupling)
    source = torch.as_tensor(
        source_weights, dtype=matrix.dtype, device=matrix.device,
    ).flatten()
    if matrix.ndim != 2 or int(matrix.shape[0]) != int(matrix.shape[1]):
        raise ValueError("finite coupling must be a square matrix")
    if int(source.numel()) != int(matrix.shape[0]) or float(duration) <= 0.0:
        raise ValueError("CTMC coupling needs aligned source weights and positive duration")
    if bool((matrix < 0).any()) or bool((source < 0).any()):
        raise ValueError("coupling and source weights must be non-negative")
    if not torch.allclose(matrix.sum(dim=1), source, atol=1.0e-6, rtol=1.0e-6):
        raise ValueError("coupling row marginal must equal source weights")
    off_diagonal = matrix / source[:, None].clamp_min(1.0e-12) / float(duration)
    off_diagonal = off_diagonal.clone()
    off_diagonal.fill_diagonal_(0.0)
    generator = off_diagonal
    generator.diagonal().copy_(-off_diagonal.sum(dim=1))
    return generator


def finite_coupling_semantic_velocity(
    generator: torch.Tensor,
    semantic_features: torch.Tensor,
) -> torch.Tensor:
    """Return ``L phi`` for every complete-expression state in a finite bank."""
    rate = torch.as_tensor(generator)
    feature = torch.as_tensor(
        semantic_features, dtype=rate.dtype, device=rate.device,
    )
    if rate.ndim != 2 or feature.ndim != 2 or int(rate.shape[1]) != int(feature.shape[0]):
        raise ValueError("generator and semantic feature bank do not align")
    return rate @ feature


def conditional_path_probabilities(
    spec: GraphSpec,
    source_choices: torch.Tensor,
    target_choices: torch.Tensor,
    t: float | torch.Tensor,
    scheduler: ConvexPathScheduler,
    *,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return packed row probabilities for the convex conditional path.

    The returned vector has one value per graph edge and is normalized within
    every row.  If source and target agree, their masses are accumulated rather
    than overwritten.
    """
    source, target = _validate_choice_pair(spec, source_choices, target_choices)
    device = source.device
    kappa = scheduler.value(t).to(device=device, dtype=torch.float32)
    if kappa.numel() != 1:
        raise ValueError("conditional path currently expects one shared scalar time")
    probability = torch.zeros(spec.num_edges, dtype=torch.float32, device=device)
    begins = spec.row_ptr[:-1].to(device)
    active = _row_mask(spec.num_rows, row_mask, device)
    effective_kappa = kappa * active.to(kappa.dtype)
    probability[begins + source] += 1.0 - kappa
    probability[begins + source] += kappa - effective_kappa
    probability[begins + target] += effective_kappa
    return probability


def sample_conditional_path(
    spec: GraphSpec,
    source_choices: torch.Tensor,
    target_choices: torch.Tensor,
    t: float | torch.Tensor,
    scheduler: ConvexPathScheduler,
    *,
    generator: torch.Generator | None = None,
    row_mask: torch.Tensor | None = None,
) -> ConditionalPathSample:
    """Sample ``X_t`` by independently choosing source/target in each row."""
    source, target = _validate_choice_pair(spec, source_choices, target_choices)
    kappa = scheduler.value(t).to(device=source.device, dtype=torch.float32)
    if kappa.numel() != 1:
        raise ValueError("conditional path currently expects one shared scalar time")
    selected_target = torch.rand(
        spec.num_rows, generator=generator, device=source.device,
    ) < kappa
    active = _row_mask(spec.num_rows, row_mask, source.device)
    selected_target &= active
    state = torch.where(selected_target, target, source)
    return ConditionalPathSample(
        state=CompleteGraphChoices(spec, state),
        target_rows=selected_target,
        kappa=kappa,
    )


def posterior_denoising_cross_entropy(
    batch: GraphBatch,
    packed_logits: torch.Tensor,
    target_choices: torch.Tensor,
    *,
    row_mask: torch.Tensor | None = None,
    row_weight: torch.Tensor | None = None,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Probability-denoiser CE over variable-width graph rows.

    ``target_choices`` contains one graph-local action index per *packed* row.
    Unary-unused rows, inactive fibers, or any experiment-specific subset can
    be excluded through ``row_mask`` without changing the graph state.
    """
    logits = torch.as_tensor(packed_logits).float()
    if logits.ndim != 1 or int(logits.numel()) != batch.num_edges:
        raise ValueError("posterior logits must contain one value per packed edge")
    target = torch.as_tensor(target_choices, dtype=torch.long, device=logits.device).flatten()
    if int(target.numel()) != batch.num_rows:
        raise ValueError("target choices must contain one local action per packed row")
    widths = (batch.row_ptr[1:] - batch.row_ptr[:-1]).to(logits.device)
    if bool(((target < 0) | (target >= widths)).any()):
        raise ValueError("target choice is outside its row alphabet")
    log_probability = _packed_row_log_softmax(batch, logits)
    target_edge = batch.row_ptr[:-1].to(logits.device) + target
    loss = -log_probability[target_edge]
    mask = _row_mask(batch.num_rows, row_mask, logits.device)
    if row_weight is not None:
        weight = torch.as_tensor(row_weight, dtype=loss.dtype, device=loss.device).flatten()
        if int(weight.numel()) != batch.num_rows:
            raise ValueError("row weight must contain one value per packed row")
        loss = loss * weight
    if reduction == "none":
        return torch.where(mask, loss, torch.zeros_like(loss))
    selected = loss[mask]
    if selected.numel() == 0:
        return logits.sum() * 0.0
    if reduction == "sum":
        return selected.sum()
    if reduction == "mean":
        if row_weight is not None:
            return selected.sum() / weight[mask].sum().clamp_min(1.0e-12)
        return selected.mean()
    raise ValueError(f"unknown reduction: {reduction}")


def eq24_probability_velocity(
    batch: GraphBatch,
    current_choices: torch.Tensor,
    posterior: torch.Tensor,
    t: float | torch.Tensor,
    scheduler: ConvexPathScheduler,
    *,
    posterior_is_logits: bool = True,
    row_mask: torch.Tensor | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Compute the packed Eq. (24) probability velocity.

    For every row ``r`` and current action ``z_r``:

    ``u_r(a,z) = kappa_dot/(1-kappa) * (p_1|t(a|z) - 1[a=z_r])``.

    Off-diagonal entries are non-negative and every row sums to zero.  The
    result is a per-current-state CTMC generator row, packed on graph edges.
    """
    current = torch.as_tensor(current_choices, dtype=torch.long, device=batch.edge_row.device).flatten()
    if int(current.numel()) != batch.num_rows:
        raise ValueError("current choices must contain one local action per packed row")
    widths = (batch.row_ptr[1:] - batch.row_ptr[:-1]).to(current.device)
    if bool(((current < 0) | (current >= widths)).any()):
        raise ValueError("current choice is outside its row alphabet")
    values = torch.as_tensor(posterior, dtype=torch.float32, device=current.device).flatten()
    if int(values.numel()) != batch.num_edges:
        raise ValueError("posterior must contain one value per packed edge")
    probability = (
        _packed_row_log_softmax(batch, values).exp()
        if posterior_is_logits
        else _packed_row_normalize_probability(batch, values, eps=eps)
    )
    rate = scheduler.forward_rate(t, eps=eps).to(values)
    if rate.numel() != 1:
        raise ValueError("Eq. (24) currently expects one shared scalar time")
    if bool((scheduler.value(t) >= 1.0 - float(eps)).any()):
        raise ValueError("Eq. (24) is defined for t < 1; use the terminal hard state at t=1")
    velocity = probability * rate
    current_edge = batch.row_ptr[:-1].to(current.device) + current
    velocity = velocity.clone()
    # Construct the diagonal from the actual off-diagonal escape mass instead
    # of subtracting ``rate``.  The two are algebraically identical, but the
    # latter amplifies row-softmax roundoff near t=1 where the rate is large.
    velocity[current_edge] = 0.0
    escape = segment_sum(velocity, batch.edge_row, batch.num_rows)
    velocity[current_edge] = -escape
    mask = _row_mask(batch.num_rows, row_mask, current.device)
    velocity = velocity * mask[batch.edge_row].to(velocity.dtype)
    return velocity


def safe_tau_leap(
    batch: GraphBatch,
    current_choices: torch.Tensor,
    probability_velocity: torch.Tensor,
    proposed_step: float,
    *,
    row_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    safety: float = 1.0 - 1.0e-7,
    atol: float = 1.0e-6,
    rtol: float = 1.0e-6,
) -> TauLeapResult:
    """Apply one positivity-preserving independent-row tau-leap.

    The bound is computed from the actual diagonal escape rates, making it at
    least as permissive as Eq. (30) while remaining valid for masked rows and
    imperfect posterior estimates.  No clipping is used to hide an invalid
    generator: row mass and off-diagonal signs are checked first.
    """
    current = torch.as_tensor(current_choices, dtype=torch.long, device=batch.edge_row.device).flatten()
    velocity = torch.as_tensor(
        probability_velocity, dtype=torch.float32, device=current.device,
    ).flatten()
    if int(current.numel()) != batch.num_rows or int(velocity.numel()) != batch.num_edges:
        raise ValueError("tau-leap state or velocity has an incompatible packed shape")
    mask = _row_mask(batch.num_rows, row_mask, current.device)
    current_edge = batch.row_ptr[:-1].to(current.device) + current
    row_mass = segment_sum(velocity, batch.edge_row, batch.num_rows)
    row_scale = segment_sum(velocity.abs(), batch.edge_row, batch.num_rows)
    tolerance = float(atol) + float(rtol) * row_scale
    if bool((row_mass[mask].abs() > tolerance[mask]).any()):
        raise ValueError("probability velocity rows must sum to zero")
    off_diagonal = torch.ones(batch.num_edges, dtype=torch.bool, device=current.device)
    off_diagonal[current_edge] = False
    checked_offdiag = off_diagonal & mask[batch.edge_row]
    if bool((velocity[checked_offdiag] < -float(atol)).any()):
        raise ValueError("CTMC off-diagonal probability velocities must be non-negative")
    diagonal = velocity[current_edge]
    if bool((diagonal[mask] > float(atol)).any()):
        raise ValueError("CTMC diagonal probability velocities must be non-positive")
    escape = (-diagonal[mask]).clamp_min(0.0)
    if escape.numel() and bool((escape > 0).any()):
        bound = float((1.0 / escape[escape > 0]).min().item())
    else:
        bound = float("inf")
    step = max(0.0, min(float(proposed_step), float(safety) * bound))
    transition = velocity * step
    transition = transition.clone()
    transition[current_edge] += 1.0
    transition = torch.where(
        mask[batch.edge_row], transition, torch.zeros_like(transition),
    )
    transition[current_edge] += (~mask).to(transition.dtype)
    if bool((transition < -float(atol)).any()):
        raise RuntimeError("safe tau-leap produced a negative transition probability")
    transition = transition.clamp_min(0.0)
    transition = transition / segment_sum(
        transition, batch.edge_row, batch.num_rows,
    ).clamp_min(1.0e-12)[batch.edge_row]
    next_choices = current.clone()
    for row in torch.nonzero(mask, as_tuple=False).flatten().tolist():
        begin, end = int(batch.row_ptr[row]), int(batch.row_ptr[row + 1])
        next_choices[row] = torch.multinomial(
            transition[begin:end], 1, generator=generator,
        ).squeeze(0)
    return TauLeapResult(next_choices, step, transition)


def semantic_generator_pushforward(
    spec: GraphSpec,
    current_choices: torch.Tensor,
    probability_velocity: torch.Tensor,
    semantic_function: Callable[[torch.Tensor], torch.Tensor],
    *,
    row_mask: torch.Tensor | None = None,
    max_transitions: int = 4096,
) -> torch.Tensor:
    """Evaluate the exact single-jump generator action ``L phi``.

    ``semantic_function`` receives a ``[sample, row]`` complete-choice matrix
    and returns ``[sample, ...]`` semantic values.  This helper is deliberately
    bounded: it enumerates every legal one-row alternative, which is an exact
    diagnostic but not an ODE/CTMC inner-loop approximation.
    """
    current = torch.as_tensor(current_choices, dtype=torch.long).flatten()
    if int(current.numel()) != spec.num_rows:
        raise ValueError("current choices must match the graph rows")
    velocity = torch.as_tensor(probability_velocity).float().flatten()
    if int(velocity.numel()) != spec.num_edges:
        raise ValueError("probability velocity must match the graph edges")
    mask = _row_mask(spec.num_rows, row_mask, current.device)
    neighbors: list[torch.Tensor] = []
    rates: list[torch.Tensor] = []
    for row in torch.nonzero(mask, as_tuple=False).flatten().tolist():
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        for action in range(end - begin):
            if action == int(current[row]):
                continue
            rate = velocity[begin + action]
            if float(rate) == 0.0:
                continue
            changed = current.clone()
            changed[row] = action
            neighbors.append(changed)
            rates.append(rate)
    if len(neighbors) > int(max_transitions):
        raise ValueError("semantic generator diagnostic exceeds max_transitions")
    base = torch.as_tensor(semantic_function(current.unsqueeze(0)))[0]
    if not neighbors:
        return torch.zeros_like(base)
    states = torch.stack(neighbors, dim=0)
    values = torch.as_tensor(semantic_function(states), device=base.device, dtype=base.dtype)
    rate_tensor = torch.stack(rates).to(device=base.device, dtype=base.dtype)
    view = (len(rates),) + (1,) * base.ndim
    return ((values - base) * rate_tensor.reshape(view)).sum(dim=0)


def enumerate_complete_graph_states(
    spec: GraphSpec,
    *,
    max_states: int = 4096,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Enumerate all complete choices for a tiny graph, with a hard bound."""
    widths = (spec.row_ptr[1:] - spec.row_ptr[:-1]).tolist()
    count = math.prod(int(width) for width in widths)
    if count > int(max_states):
        raise ValueError(f"graph has {count} states, above max_states={max_states}")
    states = torch.tensor(list(itertools.product(*(range(int(w)) for w in widths))), dtype=torch.long)
    return states.to(device) if device is not None else states


def exact_conditional_path_diagnostic(
    spec: GraphSpec,
    source_choices: torch.Tensor,
    target_choices: torch.Tensor,
    t: float,
    scheduler: ConvexPathScheduler,
    *,
    row_mask: torch.Tensor | None = None,
    max_states: int = 4096,
) -> ExactPathDiagnostic:
    """Verify the discrete continuity equation exactly on a tiny graph.

    The denoiser is the exact conditional posterior ``delta_target``.  The
    returned generator derivative is the master-equation derivative ``p Q``;
    it should equal the analytic derivative of the convex product path.
    """
    source, target = _validate_choice_pair(spec, source_choices, target_choices)
    states = enumerate_complete_graph_states(spec, max_states=max_states, device=source.device)
    active = _row_mask(spec.num_rows, row_mask, source.device)
    kappa = scheduler.value(t).to(dtype=torch.float64, device=source.device)
    derivative = scheduler.derivative(t).to(dtype=torch.float64, device=source.device)
    row_probability: list[torch.Tensor] = []
    row_derivative: list[torch.Tensor] = []
    for row in range(spec.num_rows):
        width = int(spec.row_ptr[row + 1] - spec.row_ptr[row])
        probability = torch.zeros(width, dtype=torch.float64, device=source.device)
        change = torch.zeros_like(probability)
        probability[source[row]] += 1.0
        if bool(active[row]):
            probability[source[row]] -= kappa
            probability[target[row]] += kappa
            change[source[row]] -= derivative
            change[target[row]] += derivative
        row_probability.append(probability)
        row_derivative.append(change)
    path = torch.ones(len(states), dtype=torch.float64, device=source.device)
    for row, probability in enumerate(row_probability):
        path *= probability[states[:, row]]
    analytic = torch.zeros_like(path)
    for changed_row, change in enumerate(row_derivative):
        term = change[states[:, changed_row]].clone()
        for row, probability in enumerate(row_probability):
            if row != changed_row:
                term *= probability[states[:, row]]
        analytic += term

    index = {tuple(int(v) for v in state): idx for idx, state in enumerate(states.tolist())}
    generated = torch.zeros_like(path)
    rate = scheduler.forward_rate(t).to(dtype=torch.float64, device=source.device)
    for state_index, state in enumerate(states):
        mass = path[state_index]
        if float(mass) == 0.0:
            continue
        total_escape = torch.zeros((), dtype=torch.float64, device=source.device)
        for row in torch.nonzero(active, as_tuple=False).flatten().tolist():
            if int(state[row]) == int(target[row]):
                continue
            destination = state.clone()
            destination[row] = target[row]
            destination_index = index[tuple(int(v) for v in destination.tolist())]
            generated[destination_index] += mass * rate
            total_escape += rate
        generated[state_index] -= mass * total_escape
    residual = generated - analytic
    return ExactPathDiagnostic(
        state_count=len(states),
        path_mass=float(path.sum().item()),
        derivative_mass=float(analytic.sum().item()),
        generator_mass=float(generated.sum().item()),
        max_abs_residual=float(residual.abs().max().item()),
        l1_residual=float(residual.abs().sum().item()),
        path_probability=path,
        analytic_derivative=analytic,
        generator_derivative=generated,
    )


def _packed_row_log_softmax(batch: GraphBatch, logits: torch.Tensor) -> torch.Tensor:
    edge_row = batch.edge_row.to(logits.device)
    maximum = torch.full(
        (batch.num_rows,), -torch.inf, dtype=logits.dtype, device=logits.device,
    )
    maximum.scatter_reduce_(
        0, edge_row, logits, reduce="amax", include_self=True,
    )
    shifted = logits - maximum[edge_row]
    normalizer = segment_sum(shifted.exp(), edge_row, batch.num_rows).log()
    return shifted - normalizer[edge_row]


def _packed_row_normalize_probability(
    batch: GraphBatch, values: torch.Tensor, *, eps: float,
) -> torch.Tensor:
    """Normalize PMFs without injecting artificial mass into zero actions."""
    edge_row = batch.edge_row.to(values.device)
    clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = segment_sum(clean, edge_row, batch.num_rows)
    if bool((total <= float(eps)).any()):
        raise ValueError("each posterior probability row must have positive mass")
    return clean / total[edge_row]


def _validate_choice_pair(
    spec: GraphSpec, source_choices: torch.Tensor, target_choices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = torch.as_tensor(source_choices, dtype=torch.long).flatten()
    target = torch.as_tensor(target_choices, dtype=torch.long, device=source.device).flatten()
    if int(source.numel()) != spec.num_rows or int(target.numel()) != spec.num_rows:
        raise ValueError("source and target choices must match the graph rows")
    widths = (spec.row_ptr[1:] - spec.row_ptr[:-1]).to(source.device)
    if bool(((source < 0) | (source >= widths) | (target < 0) | (target >= widths)).any()):
        raise ValueError("source or target choice is outside its row alphabet")
    return source, target


def _row_mask(count: int, row_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if row_mask is None:
        return torch.ones(count, dtype=torch.bool, device=device)
    mask = torch.as_tensor(row_mask, dtype=torch.bool, device=device).flatten()
    if int(mask.numel()) != int(count):
        raise ValueError("row mask must contain one value per row")
    return mask


def _unit_time(t: float | torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(t, dtype=torch.float64)
    if bool(((value < 0.0) | (value > 1.0)).any()):
        raise ValueError("flow time must lie in [0, 1]")
    return value
