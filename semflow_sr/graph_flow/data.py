"""Candidate sampling, hard reward evaluation, and source-shaped endpoints."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..sr.ast import Expr, eval_expr
from ..sr.ops import NAME_TO_ID, get_op
from .compiler import compile_expression
from .executor import DecodedGraph, decode_choices
from .spec import GraphSpec, segment_normalize, uniform_edge_prob


@dataclass(frozen=True)
class GraphCandidate:
    choices: tuple[int, ...]
    active_rows: tuple[int, ...]
    expression: str
    fitted_r2: float
    raw_r2: float
    energy: float
    valid: bool
    fitted_expression: str = ""
    coefficients: tuple[float, ...] = ()
    affine_scale: float = 1.0
    affine_bias: float = 0.0


@dataclass
class TaskCandidateCache:
    task_id: str
    num_vars: int
    x: torch.Tensor
    y: torch.Tensor
    candidates: tuple[GraphCandidate, ...]
    diagnostics: dict
    bootstrap_candidate: GraphCandidate | None = None
    bootstrap_family: tuple[GraphCandidate, ...] = ()
    on_policy_candidates: tuple[GraphCandidate, ...] = ()


_CANONICAL_BASIS_CACHE: dict[str, torch.Tensor] = {}


def sample_sources(
    spec: GraphSpec,
    count: int,
    generator: torch.Generator,
    noise_scale: float = 0.5,
) -> torch.Tensor:
    logits = float(noise_scale) * torch.randn((int(count), spec.num_edges), generator=generator)
    out = torch.empty_like(logits)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        out[:, begin:end] = torch.softmax(logits[:, begin:end], dim=1)
    return out


def assign_family_to_sources(
    source: torch.Tensor,
    family_size: int,
    row_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministically partition source basins across a trace family.

    The source state is the only routing signal.  This keeps a repeated source
    on one complete family fiber while allowing a bank of independent sources to
    cover multiple equivalent DAGs; no route ID is exposed to the field.
    """
    source = torch.as_tensor(source, dtype=torch.float32)
    if source.ndim != 2 or int(family_size) <= 0:
        raise ValueError("source family assignment requires [K,E] sources and a positive family size")
    # A symmetric source prior concentrates the expected edge index near 0.5,
    # which used to put almost every source into the same family basin.  A
    # log-ratio is still a smooth source-local coordinate, but remains broad
    # under a logistic-normal/Dirichlet prior and therefore exposes all modes.
    if row_ptr is not None:
        begin = int(row_ptr[0]); end = int(row_ptr[1])
        row = source[:, begin:end].clamp_min(1.0e-8)
        if int(row.shape[1]) >= 2:
            fingerprint = torch.sigmoid(torch.log(row[:, 0]) - torch.log(row[:, 1]))
        else:
            fingerprint = row[:, 0]
    else:
        coordinate = torch.arange(source.shape[1], dtype=source.dtype) / max(source.shape[1] - 1, 1)
        fingerprint = (source * coordinate).sum(dim=1) / source.sum(dim=1).clamp_min(1.0e-8)
    scaled = fingerprint
    return torch.floor(
        scaled.clamp(0.0, 1.0) * int(family_size)
    ).long().clamp_max(int(family_size) - 1)


def assign_nearest_family_to_sources(
    spec: GraphSpec,
    source: torch.Tensor,
    family: tuple[GraphCandidate, ...],
    *,
    epsilon: float = 0.1,
) -> torch.Tensor:
    """Choose the closest complete family endpoint independently per source.

    This is a source-local deterministic coupling, not a population assignment.
    A tiny source fingerprint tie-break keeps equal-distance fibers reproducible
    without exposing a route variable to the velocity field.
    """
    source = torch.as_tensor(source, dtype=torch.float32)
    if source.ndim != 2 or not family:
        raise ValueError("nearest family assignment requires sources and a non-empty family")
    distances = torch.empty((source.shape[0], len(family)), dtype=source.dtype)
    coordinate = torch.arange(1, source.shape[1] + 1, dtype=source.dtype)
    fingerprint = (source * coordinate).sum(dim=1)
    for family_index, candidate in enumerate(family):
        for source_index in range(source.shape[0]):
            endpoint, _active = endpoint_for_candidate(
                spec, source[source_index], candidate, epsilon=float(epsilon),
            )
            row_distance = []
            for row in candidate.active_rows:
                begin = int(spec.row_ptr[int(row)]); end = int(spec.row_ptr[int(row) + 1])
                affinity = torch.sqrt(
                    source[source_index, begin:end].clamp_min(0.0)
                    * endpoint[begin:end].clamp_min(0.0)
                ).sum().clamp(-1.0, 1.0)
                row_distance.append((2.0 * torch.acos(affinity)).square())
            distances[source_index, family_index] = (
                torch.stack(row_distance).mean() if row_distance else torch.tensor(0.0)
            )
    tie = torch.stack([
        1.0e-8 * torch.abs(torch.sin(fingerprint + float(index)))
        for index in range(len(family))
    ], dim=1)
    return torch.argmin(distances + tie, dim=1)


def sample_grammar_sources(
    spec: GraphSpec,
    count: int,
    generator: torch.Generator,
    *,
    noise_scale: float = 0.35,
) -> torch.Tensor:
    """Full-support depth-balanced logistic-normal source law.

    Mass is assigned to semantic source *categories* before being divided
    among duplicated envelope nodes.  Otherwise a primitive with six copies,
    or a wide previous layer, receives six times the prior probability for an
    implementation reason unrelated to the expression grammar.
    """
    prior = torch.empty(spec.num_edges, dtype=torch.float32)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        sources = spec.edge_src[begin:end]
        weights = torch.full((end - begin,), 1.0e-6, dtype=torch.float32)
        if bool(spec.row_is_root[row]):
            primitive_groups: dict[int, list[int]] = {}
            for local, source in enumerate(sources.tolist()):
                primitive_groups.setdefault(int(spec.node_primitive[source]), []).append(local)
            identity = primitive_groups.pop(-2, [])
            if identity:
                _assign_total_mass(weights, identity, 0.15)
            binary = []
            unary = []
            for primitive, members in primitive_groups.items():
                (binary if get_op(primitive).arity == 2 else unary).append(members)
            _assign_group_mass(weights, binary, 0.50)
            _assign_group_mass(weights, unary, 0.35)
        else:
            variable = [local for local, source in enumerate(sources.tolist()) if source < spec.num_vars]
            constant = [
                local for local, source in enumerate(sources.tolist())
                if spec.num_vars <= source < spec.base_count
            ]
            operation_groups: dict[int, list[int]] = {}
            for local, source in enumerate(sources.tolist()):
                if source >= spec.base_count:
                    operation_groups.setdefault(int(spec.node_primitive[source]), []).append(local)
            target_node = int(spec.row_target[row])
            target_primitive = int(spec.node_primitive[target_node])
            arity = 1 if target_primitive == -2 else int(get_op(target_primitive).arity)
            # Coefficient slots are essential for coverage but expensive to fit
            # inside every Monte-Carlo residual sample. Keep full support while
            # reserving most prior mass for structural variable/operator edges.
            variable_mass = 0.49 if arity == 2 else 0.45
            operation_mass = 0.49 if arity == 2 else 0.55
            constant_mass = 0.02 if arity == 2 else 0.0
            _assign_total_mass(weights, variable, variable_mass)
            _assign_group_mass(weights, list(operation_groups.values()), operation_mass)
            _assign_total_mass(weights, constant, constant_mass)
        weights = weights / weights.sum().clamp_min(1.0e-8)
        prior[begin:end] = weights / weights.sum()
    logits = prior.clamp_min(1.0e-8).log().unsqueeze(0) + float(noise_scale) * torch.randn(
        (int(count), spec.num_edges), generator=generator,
    )
    out = torch.empty_like(logits)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        out[:, begin:end] = torch.softmax(logits[:, begin:end], dim=1)
    basis_count = int(round(0.25 * int(count)))
    if int(count) >= 4 and basis_count > 0:
        basis = sample_canonical_basis_choices(spec, basis_count, generator)
        for sample in range(basis_count):
            decoded = decode_choices(spec, basis[sample].tolist())
            for row in decoded.active_rows:
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                out[sample, begin:end] *= 0.5
                out[sample, begin + int(basis[sample, row])] += 0.5
    return out


def _assign_total_mass(weights: torch.Tensor, members: list[int], mass: float) -> None:
    if members and float(mass) > 0:
        weights[members] += float(mass) / len(members)


def _assign_group_mass(weights: torch.Tensor, groups: list[list[int]], mass: float) -> None:
    groups = [members for members in groups if members]
    if not groups or float(mass) <= 0:
        return
    per_group = float(mass) / len(groups)
    for members in groups:
        _assign_total_mass(weights, members, per_group)


def migrate_graph_probability(
    source_spec: GraphSpec,
    target_spec: GraphSpec,
    source_probability: torch.Tensor,
) -> torch.Tensor:
    """Lift a nested budget state by exact structural row/edge identity."""
    if source_spec.num_vars != target_spec.num_vars:
        raise ValueError("graph migration requires the same variable count")
    source = segment_normalize(
        torch.as_tensor(source_probability).float(), source_spec.edge_row, source_spec.num_rows,
    )
    prior = sample_grammar_sources(
        target_spec, 1, torch.Generator().manual_seed(0), noise_scale=0.0,
    )[0]
    out = prior.clone()
    source_nodes = _node_keys(source_spec)
    target_nodes = _node_keys(target_spec)
    source_node_by_key = {key: node for node, key in source_nodes.items()}
    source_rows = _row_keys(source_spec, source_nodes)
    target_rows = _row_keys(target_spec, target_nodes)
    source_row_by_key = {key: row for row, key in source_rows.items()}
    for target_row, row_key in target_rows.items():
        source_row = source_row_by_key.get(row_key)
        if source_row is None:
            continue
        sb, se = int(source_spec.row_ptr[source_row]), int(source_spec.row_ptr[source_row + 1])
        tb, te = int(target_spec.row_ptr[target_row]), int(target_spec.row_ptr[target_row + 1])
        source_edge = {
            source_nodes[int(source_spec.edge_src[index])]: float(source[index])
            for index in range(sb, se)
        }
        values = out[tb:te].clone()
        copied = torch.zeros_like(values, dtype=torch.bool)
        for local, edge in enumerate(range(tb, te)):
            key = target_nodes[int(target_spec.edge_src[edge])]
            if key in source_edge:
                values[local] = source_edge[key]
                copied[local] = True
        if bool(copied.any()):
            remaining = max(1.0 - float(values[copied].sum()), 1.0e-6)
            if bool((~copied).any()):
                values[~copied] = values[~copied] / values[~copied].sum().clamp_min(1.0e-8) * remaining
            out[tb:te] = values / values.sum().clamp_min(1.0e-8)
    return segment_normalize(out, target_spec.edge_row, target_spec.num_rows)


def _node_keys(spec: GraphSpec) -> dict[int, tuple]:
    keys: dict[int, tuple] = {}
    for node in range(spec.num_vars):
        keys[node] = ("var", node)
    keys[spec.num_vars] = ("const", 1)
    keys[spec.num_vars + 1] = ("const", -1)
    for index in range(spec.num_coefficients):
        keys[spec.coefficient_start + index] = ("coeff", index)
    counts: dict[tuple[int, int], int] = {}
    for node in range(spec.base_count, spec.num_nodes):
        primitive = int(spec.node_primitive[node])
        base = (int(spec.node_layer[node]), primitive)
        copy_index = counts.get(base, 0); counts[base] = copy_index + 1
        keys[node] = ("op", base[0], primitive, copy_index)
    return keys


def _row_keys(spec: GraphSpec, node_keys: dict[int, tuple]) -> dict[int, tuple]:
    out = {}
    for row in range(spec.num_rows):
        out[row] = (
            ("root",) if bool(spec.row_is_root[row])
            else ("arg", node_keys[int(spec.row_target[row])], int(spec.row_slot[row]))
        )
    return out


def sample_candidate_choices(
    spec: GraphSpec,
    count: int,
    generator: torch.Generator,
    prior: torch.Tensor | None = None,
) -> torch.Tensor:
    prior = uniform_edge_prob(spec) if prior is None else segment_normalize(prior, spec.edge_row, spec.num_rows)
    choices = torch.empty((int(count), spec.num_rows), dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            prior[begin:end].expand(int(count), -1), 1, generator=generator,
        ).squeeze(1)
    return choices


def sample_structured_candidate_choices(
    spec: GraphSpec,
    count: int,
    generator: torch.Generator,
    *,
    identity_weight: float = 0.05,
    binary_weight: float = 1.5,
    constant_weight: float = 0.15,
) -> torch.Tensor:
    """Sample complete deep DAGs without GT or reward information.

    The root and its recursively active ancestry prefer real operations over
    identity carries. Inactive rows remain ordinary grammar noise, preserving
    graph-fiber diversity while removing the prior's dominant shallow shortcut.
    """
    choices = sample_candidate_choices(spec, count, generator)
    root_begin, root_end = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
    root_sources = spec.edge_src[root_begin:root_end]
    root_weights = torch.ones(root_end - root_begin, dtype=torch.float32)
    for idx, node in enumerate(root_sources.tolist()):
        primitive = int(spec.node_primitive[node])
        if primitive == -2:
            root_weights[idx] = 0.0
        elif get_op(primitive).arity == 2:
            root_weights[idx] = float(binary_weight)

    for sample in range(int(count)):
        root_choice = int(torch.multinomial(root_weights, 1, generator=generator).item())
        choices[sample, spec.root_row] = root_choice
        visited: set[int] = set()

        def choose_node(node: int) -> None:
            if node < spec.base_count or node in visited:
                return
            visited.add(node)
            primitive = int(spec.node_primitive[node])
            arity = 1 if primitive == -2 else int(get_op(primitive).arity)
            for slot in range(arity):
                row = int(spec.node_arg_rows[node, slot])
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                sources = spec.edge_src[begin:end]
                weights = torch.ones(end - begin, dtype=torch.float32)
                for local, source in enumerate(sources.tolist()):
                    if source == spec.num_vars or source == spec.num_vars + 1:
                        weights[local] = float(constant_weight)
                    elif source >= spec.base_count:
                        source_primitive = int(spec.node_primitive[source])
                        if source_primitive == -2:
                            weights[local] = float(identity_weight)
                        elif get_op(source_primitive).arity == 2:
                            weights[local] = float(binary_weight)
                selected = int(torch.multinomial(weights, 1, generator=generator).item())
                choices[sample, row] = selected
                choose_node(int(sources[selected]))

        choose_node(int(root_sources[root_choice]))
    return choices


def sample_canonical_basis_choices(
    spec: GraphSpec,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Task-independent exact fibers for common shallow/depth-two structures."""
    cached = _CANONICAL_BASIS_CACHE.get(spec.graph_signature)
    if cached is None:
        variables = [Expr.var(index) for index in range(spec.num_vars)]
        unary_names = (
            "square", "cube", "sin", "cos", "protected_log",
            "protected_sqrt", "exp", "tanh", "protected_asin", "protected_acos",
        )
        binary_names = ("add", "sub", "mul", "protected_div")
        expressions = list(variables)
        unary_level = []
        for name in unary_names:
            if name not in NAME_TO_ID:
                continue
            for variable in variables:
                node = Expr.op(NAME_TO_ID[name], (variable,))
                expressions.append(node)
                unary_level.append(node)
        for name in binary_names:
            for left in variables:
                for right in variables:
                    expressions.append(Expr.op(NAME_TO_ID[name], (left, right)))
        for outer in ("square", "sin", "cos", "protected_log", "protected_sqrt"):
            if outer not in NAME_TO_ID:
                continue
            for inner in unary_level:
                expressions.append(Expr.op(NAME_TO_ID[outer], (inner,)))
        for name in binary_names:
            for left in unary_level:
                for right in variables:
                    expressions.append(Expr.op(NAME_TO_ID[name], (left, right)))
        choices = []
        seen = set()
        for expression in expressions:
            if len(choices) >= 512:
                break
            compiled = compile_expression(spec, expression)
            if compiled is None or compiled.choices in seen:
                continue
            seen.add(compiled.choices)
            choices.append(compiled.choices)
        cached = torch.tensor(choices, dtype=torch.long)
        _CANONICAL_BASIS_CACHE[spec.graph_signature] = cached
    if int(cached.shape[0]) == 0:
        return torch.empty((0, spec.num_rows), dtype=torch.long)
    order = torch.randperm(int(cached.shape[0]), generator=generator)
    if int(count) <= int(order.numel()):
        return cached[order[: int(count)]].clone()
    repeats = (int(count) + int(order.numel()) - 1) // int(order.numel())
    return cached[order.repeat(repeats)[: int(count)]].clone()


def sample_candidate(
    spec: GraphSpec,
    generator: torch.Generator,
    prior: torch.Tensor | None = None,
) -> DecodedGraph:
    return decode_choices(spec, sample_candidate_choices(spec, 1, generator, prior=prior)[0].tolist())


def evaluate_candidate(
    decoded: DecodedGraph,
    spec: GraphSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    support_fraction: float = 0.8,
    coefficient_steps: int = 12,
    coefficient_initializers: tuple[float, ...] | None = None,
) -> GraphCandidate:
    x = x.float()
    y = y.float().flatten()
    cut = min(max(int(round(len(y) * float(support_fraction))), 2), len(y) - 1)
    coefficient_values = spec.coefficient_defaults.clone().to(x)
    if coefficient_initializers:
        count = min(len(coefficient_initializers), int(coefficient_values.numel()))
        coefficient_values[:count] = torch.tensor(
            coefficient_initializers[:count], dtype=x.dtype, device=x.device,
        )
    active_coefficients = _active_coefficient_indices(decoded.expression)
    try:
        coefficient_values, affine_scale, affine_bias = _fit_expression_coefficients(
            decoded.expression,
            x[:cut],
            y[:cut],
            coefficient_values,
            active_coefficients,
            steps=int(coefficient_steps),
        )
        values = eval_expr(decoded.expression, x, coefficient_values)
        finite = bool(torch.isfinite(values).all()) and float(values.abs().max()) < 1.0e6
    except Exception:
        values = torch.zeros_like(y)
        affine_scale, affine_bias = 1.0, 0.0
        finite = False
    raw_r2 = _r2(y[cut:], values[cut:]) if finite else -1.0
    prediction = affine_scale * values[cut:] + affine_bias
    fitted_r2 = _r2(y[cut:], prediction) if finite else -1.0
    valid = bool(finite and decoded.variable_dependent)
    fitted_r2 = float(max(-1.0, min(1.0, fitted_r2))) if valid else -1.0
    structural_expression = _expression_string(decoded.expression, coefficient_values)
    fitted_expression = _affine_expression_string(
        structural_expression, float(affine_scale), float(affine_bias),
    )
    return GraphCandidate(
        choices=decoded.choices,
        active_rows=decoded.active_rows,
        expression=structural_expression,
        fitted_r2=fitted_r2,
        raw_r2=float(raw_r2),
        energy=float(1.0 - fitted_r2 if valid else 2.0),
        valid=valid,
        fitted_expression=fitted_expression,
        coefficients=tuple(float(value) for value in coefficient_values.detach().cpu()),
        affine_scale=float(affine_scale),
        affine_bias=float(affine_bias),
    )


def build_task_candidate_cache(
    task_id: str,
    spec: GraphSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    candidate_count: int = 64,
    candidate_choices: torch.Tensor | None = None,
    bootstrap_expression: Expr | None = None,
    bootstrap_family_size: int = 8,
    bootstrap_min_fitted_r2: float = 0.999,
    seed: int = 0,
) -> TaskCandidateCache:
    generator = torch.Generator().manual_seed(int(seed))
    candidates: list[GraphCandidate] = []
    seen: set[tuple[int, ...]] = set()
    for _attempt in range(20):
        choices_batch = (
            torch.as_tensor(candidate_choices).long()
            if candidate_choices is not None
            else sample_candidate_choices(spec, int(candidate_count), generator)
        )
        for choices in choices_batch.tolist():
            decoded = decode_choices(spec, choices)
            if decoded.choices in seen:
                continue
            seen.add(decoded.choices)
            candidates.append(evaluate_candidate(decoded, spec, x, y))
            if len(candidates) >= int(candidate_count):
                break
        if len(candidates) >= int(candidate_count) or candidate_choices is not None:
            break
    if not candidates:
        raise RuntimeError(f"task {task_id} produced no graph candidates")
    bootstrap_family = compile_bootstrap_candidate_family(
        spec, bootstrap_expression, x, y,
        max_variants=int(bootstrap_family_size),
        minimum_fitted_r2=float(bootstrap_min_fitted_r2),
    )
    bootstrap_candidate = bootstrap_family[0] if bootstrap_family else None
    diagnostics = {
        "cache_schema": "graph_flow_complete_dag_v3",
        "graph_signature": spec.graph_signature,
        "candidate_count": len(candidates),
        "candidate_valid_rate": sum(item.valid for item in candidates) / len(candidates),
        "candidate_constant_rate": sum(not item.valid for item in candidates) / len(candidates),
        "candidate_success": any(item.fitted_r2 > 0.95 for item in candidates),
        "candidate_best_r2": max(item.fitted_r2 for item in candidates),
        "candidate_r2_mean": sum(item.fitted_r2 for item in candidates) / len(candidates),
        "candidate_unique_expression_count": len({item.expression for item in candidates}),
        "bootstrap_available": bootstrap_candidate is not None,
        "bootstrap_family_count": len(bootstrap_family),
        "bootstrap_fitted_r2": (
            bootstrap_candidate.fitted_r2 if bootstrap_candidate is not None else -1.0
        ),
        "bootstrap_min_fitted_r2": float(bootstrap_min_fitted_r2),
    }
    return TaskCandidateCache(
        task_id=str(task_id),
        num_vars=spec.num_vars,
        x=x.detach().cpu().float(),
        y=y.detach().cpu().float(),
        candidates=tuple(candidates),
        diagnostics=diagnostics,
        bootstrap_candidate=bootstrap_candidate,
        bootstrap_family=tuple(bootstrap_family),
    )


def compile_bootstrap_candidate(
    spec: GraphSpec,
    expression: Expr | None,
    x: torch.Tensor,
    y: torch.Tensor,
) -> GraphCandidate | None:
    """Compile one train-only expert DAG; return ``None`` when the chart cannot express it."""
    if expression is None:
        return None
    compiled = compile_expression(spec, expression)
    if compiled is None:
        return None
    candidate = evaluate_candidate(
        decode_choices(spec, compiled.choices), spec, x, y,
        coefficient_steps=48,
        coefficient_initializers=compiled.coefficient_initializers,
    )
    return candidate if candidate.valid and candidate.fitted_r2 >= 0.95 else None


def compile_bootstrap_candidate_family(
    spec: GraphSpec,
    expression: Expr | None,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    max_variants: int = 8,
    minimum_fitted_r2: float = 0.999,
) -> tuple[GraphCandidate, ...]:
    """Compile a bounded family of choice-distinct, semantically valid GT fibers."""
    if expression is None:
        return ()
    from .compiler import compile_expression_family

    out = []
    seen: set[tuple[int, ...]] = set()
    for compiled in compile_expression_family(
        spec, expression, max_variants=max(int(max_variants), 1),
    ):
        if compiled.choices in seen:
            continue
        candidate = evaluate_candidate(
            decode_choices(spec, compiled.choices), spec, x, y,
            coefficient_steps=48,
            coefficient_initializers=compiled.coefficient_initializers,
        )
        if candidate.valid and candidate.fitted_r2 >= float(minimum_fitted_r2):
            seen.add(compiled.choices)
            out.append(candidate)
    return tuple(out)


def endpoint_for_candidate(
    spec: GraphSpec,
    source: torch.Tensor,
    candidate: GraphCandidate,
    *,
    epsilon: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = torch.as_tensor(source).float()
    target = source.clone()
    active = torch.zeros(spec.num_rows, dtype=torch.bool, device=source.device)
    for row in candidate.active_rows:
        row = int(row)
        active[row] = True
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        target[begin:end] = float(epsilon) * source[begin:end]
        target[begin + int(candidate.choices[row])] += 1.0 - float(epsilon)
    return target, active


def _affine_query_r2(support_x, support_y, query_x, query_y) -> float:
    design = torch.stack([support_x, torch.ones_like(support_x)], dim=1)
    gram = design.T @ design + 1.0e-6 * torch.eye(2, dtype=design.dtype, device=design.device)
    try:
        coefficient = torch.linalg.solve(gram, design.T @ support_y)
    except RuntimeError:
        coefficient = torch.linalg.pinv(gram) @ (design.T @ support_y)
    prediction = torch.stack([query_x, torch.ones_like(query_x)], dim=1) @ coefficient
    return _r2(query_y, prediction)


def _fit_expression_coefficients(
    expression: Expr,
    support_x: torch.Tensor,
    support_y: torch.Tensor,
    coefficient_values: torch.Tensor,
    active_indices: tuple[int, ...],
    *,
    steps: int,
) -> tuple[torch.Tensor, float, float]:
    """Small deterministic Levenberg--Marquardt fit for internal constants."""
    if not active_indices:
        values = eval_expr(expression, support_x, coefficient_values)
        scale, bias = _affine_coefficients(values, support_y)
        return coefficient_values.detach(), float(scale), float(bias)
    indices = torch.tensor(active_indices, dtype=torch.long, device=support_x.device)
    def residual(current: torch.Tensor) -> torch.Tensor:
        full = coefficient_values.index_copy(0, indices, current[:-2])
        curve = eval_expr(expression, support_x, full)
        return current[-2] * curve + current[-1] - support_y

    initial_values = coefficient_values[indices]
    # Endpoint populations are scored many times while fitting the reaction
    # mechanism.  Materialising the full sample-by-parameter Jacobian for every
    # random graph made that stage depend on pathological coefficient-bearing
    # expressions and could dominate (or exhaust) the collection process.  A
    # few reverse-mode Adam steps still fit the internal slots and affine head,
    # but keep memory independent of the number of support points.  The longer
    # final-candidate path below retains deterministic LM refinement.
    if 0 < int(steps) <= 4:
        start_curve = eval_expr(expression, support_x, coefficient_values)
        initial_scale, initial_bias = _affine_coefficients(start_curve, support_y)
        current = torch.cat([
            initial_values,
            torch.tensor(
                [initial_scale, initial_bias], dtype=support_x.dtype, device=support_x.device,
            ),
        ]).detach()
        best = current
        best_loss = float(residual(current).square().mean().detach().cpu())
        first = torch.zeros_like(current)
        second = torch.zeros_like(current)
        for step_index in range(int(steps)):
            variable = current.detach().requires_grad_(True)
            loss = residual(variable).square().mean()
            gradient, = torch.autograd.grad(loss, variable)
            first = 0.9 * first + 0.1 * gradient.detach()
            second = 0.999 * second + 0.001 * gradient.detach().square()
            first_hat = first / (1.0 - 0.9 ** (step_index + 1))
            second_hat = second / (1.0 - 0.999 ** (step_index + 1))
            current = (variable.detach() - 0.05 * first_hat / (second_hat.sqrt() + 1.0e-8)).clamp(-1.0e4, 1.0e4)
            current_loss = float(residual(current).square().mean().detach().cpu())
            if math.isfinite(current_loss) and current_loss < best_loss:
                best = current
                best_loss = current_loss
        fitted = coefficient_values.index_copy(0, indices, best[:-2]).detach()
        return fitted, float(best[-2]), float(best[-1])
    starts = [initial_values]
    if int(steps) > 12:
        library = torch.tensor(
            [2.0, 3.141592653589793, 0.5, -1.0, -0.5, 1.0],
            dtype=support_x.dtype,
            device=support_x.device,
        )
        starts.extend([
            library[(torch.arange(len(indices), device=support_x.device) + shift) % len(library)]
            for shift in (0, 2, 4)
        ])
    local_steps = max(int(steps) // len(starts), 0)
    best = None
    best_loss = float("inf")
    for start in starts:
        start_full = coefficient_values.index_copy(0, indices, start)
        start_curve = eval_expr(expression, support_x, start_full)
        initial_scale, initial_bias = _affine_coefficients(start_curve, support_y)
        current_best = torch.cat([
            start,
            torch.tensor(
                [initial_scale, initial_bias], dtype=support_x.dtype, device=support_x.device,
            ),
        ]).detach()
        current_loss = float(residual(current_best).square().mean().detach().cpu())
        damping = 1.0e-2
        for _ in range(local_steps):
            current = current_best.detach().requires_grad_(True)
            value = residual(current)
            jacobian = torch.autograd.functional.jacobian(residual, current, vectorize=True)
            gram = jacobian.T @ jacobian
            rhs = -(jacobian.T @ value.detach())
            eye = torch.eye(int(current.numel()), dtype=current.dtype, device=current.device)
            try:
                delta = torch.linalg.solve(gram + damping * eye, rhs)
            except RuntimeError:
                delta = torch.linalg.pinv(gram + damping * eye) @ rhs
            proposal = (current.detach() + delta.detach()).clamp(-1.0e4, 1.0e4)
            proposal_loss = float(residual(proposal).square().mean().detach().cpu())
            if torch.isfinite(proposal).all() and proposal_loss < current_loss:
                current_best = proposal
                current_loss = proposal_loss
                damping = max(damping * 0.5, 1.0e-6)
            else:
                damping = min(damping * 4.0, 1.0e6)
        if current_loss < best_loss:
            best = current_best
            best_loss = current_loss
    assert best is not None
    fitted = coefficient_values.index_copy(0, indices, best[:-2]).detach()
    return fitted, float(best[-2]), float(best[-1])


def _affine_coefficients(values: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    design = torch.stack([values, torch.ones_like(values)], dim=1)
    gram = design.T @ design + 1.0e-6 * torch.eye(2, dtype=design.dtype, device=design.device)
    try:
        coefficient = torch.linalg.solve(gram, design.T @ target)
    except RuntimeError:
        coefficient = torch.linalg.pinv(gram) @ (design.T @ target)
    return float(coefficient[0].detach()), float(coefficient[1].detach())


def _active_coefficient_indices(expression: Expr) -> tuple[int, ...]:
    indices: set[int] = set()
    stack = [expression]
    while stack:
        current = stack.pop()
        if current.kind == "coeff":
            indices.add(int(current.var_index))
        stack.extend(current.children)
    return tuple(sorted(indices))


def _r2(y: torch.Tensor, prediction: torch.Tensor) -> float:
    denominator = ((y - y.mean()) ** 2).sum().clamp_min(1.0e-12)
    return float((1.0 - ((y - prediction) ** 2).sum() / denominator).detach().cpu())


def _expression_string(expr, coefficient_values: torch.Tensor | None = None) -> str:
    if expr.kind == "var":
        return f"x{int(expr.var_index)}"
    if expr.kind == "const":
        return f"{float(expr.value):.6g}"
    if expr.kind == "coeff":
        value = (
            float(expr.value) if coefficient_values is None
            else float(coefficient_values[int(expr.var_index)])
        )
        return f"{value:.9g}"
    return f"{get_op(int(expr.op_id)).name}(" + ",".join(
        _expression_string(child, coefficient_values) for child in expr.children
    ) + ")"


def _affine_expression_string(expression: str, scale: float, bias: float) -> str:
    if abs(scale - 1.0) < 1.0e-8 and abs(bias) < 1.0e-8:
        return expression
    return f"add(mul({scale:.9g},{expression}),{bias:.9g})"
