"""Batched GT-free reward search inside reference-supported graph choices."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..compiler import compile_expression_family
from ..data import GraphCandidate, evaluate_candidate
from ..executor import decode_choices, execute_hard_choice_batch
from ..spec import GraphSpec
from .semantic_metric import canonical_semantic_probe
from ...sr.ast import Expr
from ...sr.ops import NAME_TO_ID, get_op


@dataclass(frozen=True)
class RewardSupportBank:
    choices: torch.Tensor
    active_rows: torch.Tensor
    curves: torch.Tensor
    rewards: torch.Tensor
    initial_best_r2: float
    evaluated_count: int
    unique_fibers: int


@dataclass(frozen=True)
class SemanticSupportExpansion:
    candidates: tuple[GraphCandidate, ...]
    initial_best_r2: float
    expanded_best_r2: float
    generated_count: int
    evaluated_count: int
    improving_fibers: int


@dataclass(frozen=True)
class AnalyticEndpointFamily:
    """GT-free complete-DAG family selected in projective probe semantics."""

    candidates: tuple[GraphCandidate, ...]
    analytic_scores: torch.Tensor
    view_variances: torch.Tensor
    canonical_curves: torch.Tensor
    rejected_canonical_count: int
    evaluated_count: int
    unique_fibers: int


@dataclass(frozen=True)
class FastGPEndpointFamily:
    """Fresh no-cache GP proposals compiled into the active graph grammar."""

    candidates: tuple[GraphCandidate, ...]
    discovered_programs: int
    compatible_programs: int
    unique_fibers: int


def _gplearn_program_to_expression(program: str, num_vars: int) -> str:
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    local = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "sin": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "log": sp.log,
        "abs": sp.Abs,
        "neg": lambda a: -a,
        **{f"X{index}": sp.Symbol(f"x{index}") for index in range(int(num_vars))},
    }
    return str(parse_expr(str(program), local_dict=local, evaluate=False))


def _affine_validation_r2(
    train_prediction, train_target, validation_prediction, validation_target,
) -> float:
    import numpy as np

    train_prediction = np.nan_to_num(np.asarray(train_prediction, dtype=float).reshape(-1))
    validation_prediction = np.nan_to_num(
        np.asarray(validation_prediction, dtype=float).reshape(-1)
    )
    train_target = np.asarray(train_target, dtype=float).reshape(-1)
    validation_target = np.asarray(validation_target, dtype=float).reshape(-1)
    design = np.stack([train_prediction, np.ones_like(train_prediction)], axis=1)
    try:
        coefficient = np.linalg.lstsq(design, train_target, rcond=None)[0]
    except np.linalg.LinAlgError:
        coefficient = np.asarray([1.0, 0.0])
    prediction = coefficient[0] * validation_prediction + coefficient[1]
    residual = float(np.square(prediction - validation_target).sum())
    total = float(np.square(validation_target - validation_target.mean()).sum())
    return max(-1.0, min(1.0, 1.0 - residual / (total + 1.0e-12)))


def search_fast_gp_endpoint_family(
    spec: GraphSpec,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    seed: int,
    candidate_count: int = 16,
    restarts: int = 2,
    generations: int = 3,
    population_size: int = 96,
    programs_per_restart: int = 24,
) -> FastGPEndpointFamily:
    """Run a small fresh GP search and return graph-compatible complete routes.

    GP is only a proposal mechanism. Returned programs are compiled into the
    same fixed graph and later selected by semantic diversity; this function
    never supplies a final decoded answer or a velocity target.
    """
    import numpy as np
    from gplearn.functions import make_function
    from gplearn.genetic import SymbolicRegressor
    from ...sr.parser import parse_formula

    values = torch.as_tensor(x).detach().cpu().numpy()[:, : spec.num_vars]
    target = torch.as_tensor(y).detach().cpu().numpy().reshape(-1)
    cut = min(max(int(round(len(target) * 0.8)), 2), len(target) - 1)

    def protected_exp(value):
        return np.exp(np.clip(value, -10.0, 10.0))

    exp_fn = make_function(function=protected_exp, name="exp", arity=1)
    functions = ("add", "sub", "mul", "div", "sin", "cos", "sqrt", "log", exp_fn)
    ranked_programs: dict[str, tuple[float, object]] = {}
    for restart in range(max(int(restarts), 1)):
        model = SymbolicRegressor(
            population_size=max(int(population_size), 8),
            generations=max(int(generations), 1),
            function_set=functions,
            const_range=None,
            parsimony_coefficient=0.001,
            tournament_size=min(20, max(int(population_size), 8)),
            random_state=int(seed) + 1009 * restart,
            n_jobs=1,
            verbose=0,
        )
        model.fit(values[:cut], target[:cut])
        population = [item for item in (model._programs[-1] or ()) if item is not None]
        population.sort(key=lambda item: float(item.raw_fitness_))
        for program in [model._program] + population[: max(int(programs_per_restart), 1)]:
            text = str(program)
            if text in ranked_programs:
                continue
            try:
                score = _affine_validation_r2(
                    program.execute(values[:cut]), target[:cut],
                    program.execute(values[cut:]), target[cut:],
                )
            except Exception:
                continue
            ranked_programs[text] = (float(score), program)

    variables = [f"x{index}" for index in range(spec.num_vars)]
    retained: dict[tuple[tuple[int, int], ...], GraphCandidate] = {}
    compatible = 0
    for _text, (score, program) in sorted(
        ranked_programs.items(), key=lambda item: item[1][0], reverse=True,
    ):
        try:
            expression = parse_formula(
                _gplearn_program_to_expression(str(program), spec.num_vars), variables,
            )
        except Exception:
            continue
        try:
            compiled_family = compile_expression_family(spec, expression, max_variants=2)
        except (ArithmeticError, OverflowError, TypeError, ValueError):
            # Protected GP execution may still serialize a non-finite constant.
            # Such a program is not a valid graph endpoint and must not abort a
            # multi-task bank build.
            continue
        if not compiled_family:
            continue
        compatible += 1
        for compiled in compiled_family:
            decoded = decode_choices(spec, compiled.choices)
            candidate = evaluate_candidate(
                decoded, spec, torch.as_tensor(x), torch.as_tensor(y), coefficient_steps=16,
            )
            if not candidate.valid:
                continue
            key = _decoder_fiber_key(spec, candidate.choices)
            previous = retained.get(key)
            if previous is None or float(candidate.fitted_r2) > float(previous.fitted_r2):
                retained[key] = candidate
        if len(retained) >= max(int(candidate_count) * 3, int(candidate_count)):
            break
    selected = sorted(
        retained.values(), key=lambda item: float(item.fitted_r2), reverse=True,
    )[: max(int(candidate_count), 0)]
    return FastGPEndpointFamily(
        candidates=tuple(selected),
        discovered_programs=len(ranked_programs),
        compatible_programs=int(compatible),
        unique_fibers=len(retained),
    )


def semantic_diversity_select(
    embeddings: torch.Tensor,
    *,
    count: int,
    cosine_threshold: float = 0.95,
    anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select a deterministic farthest-first semantic chart.

    An optional task target chooses the first relevant point. Remaining points
    maximize distance to the selected set. Reward/R2 never enters selection.
    """
    value = torch.as_tensor(embeddings).float()
    if value.ndim != 2 or len(value) == 0 or int(count) <= 0:
        return torch.empty(0, dtype=torch.long)
    unit = value / value.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
    if anchor is None:
        centroid = unit.mean(dim=0)
        first = int((unit @ centroid).argmin())
    else:
        target = torch.as_tensor(anchor, dtype=unit.dtype, device=unit.device)
        target = target / target.norm().clamp_min(1.0e-8)
        first = int((unit @ target).argmax())
    selected = [first]
    available = torch.ones(len(unit), dtype=torch.bool, device=unit.device)
    available[first] = False
    while len(selected) < min(int(count), len(unit)) and bool(available.any()):
        maximum_similarity = (unit @ unit[selected].T).max(dim=1).values
        eligible = available & (maximum_similarity < float(cosine_threshold))
        if not bool(eligible.any()):
            break
        score = maximum_similarity.masked_fill(~eligible, torch.inf)
        index = int(score.argmin())
        selected.append(index)
        available[index] = False
    return torch.tensor(selected, dtype=torch.long)


def expand_support_by_semantic_composition(
    spec: GraphSpec,
    candidates: tuple[GraphCandidate, ...] | list[GraphCandidate],
    x: torch.Tensor,
    y: torch.Tensor,
    device,
    *,
    seed_count: int = 6,
    variants_per_expression: int = 2,
    unary_names: tuple[str, ...] = ("sin", "cos", "square", "exp", "protected_log"),
    binary_names: tuple[str, ...] = ("add", "sub", "mul", "protected_div"),
    maximum_generated: int = 512,
    keep_generated: int = 32,
) -> SemanticSupportExpansion:
    """Expand a finite endpoint law with reward-tested semantic compositions.

    The proposal kernel combines deterministic expressions already discovered
    by different particles. It never supplies a velocity or a target route:
    every proposal is compiled into one legal complete DAG, evaluated with the
    task's real fitted-R2, and only then becomes eligible for the endpoint law.
    This lets the semantic flow improve beyond its initial bank without using
    GT or treating an external solver expression as the generated answer.
    """
    initial = [item for item in candidates if item.valid]
    if not initial:
        return SemanticSupportExpansion((), -1.0, -1.0, 0, 0, 0)
    initial_by_fiber = {
        _decoder_fiber_key(spec, item.choices): item for item in initial
    }
    seeds = sorted(
        initial_by_fiber.values(), key=lambda item: float(item.fitted_r2), reverse=True,
    )[: max(int(seed_count), 1)]
    seed_expr = [decode_choices(spec, item.choices).expression for item in seeds]

    expressions: list[Expr] = []
    for expression in seed_expr:
        for name in unary_names:
            if name not in NAME_TO_ID:
                continue
            op = get_op(NAME_TO_ID[name])
            if int(op.arity) == 1:
                expressions.append(Expr.op(NAME_TO_ID[name], (expression,)))
    for left_index, left in enumerate(seed_expr):
        for right_index, right in enumerate(seed_expr):
            if left_index == right_index:
                continue
            for name in binary_names:
                if name not in NAME_TO_ID:
                    continue
                if name in {"add", "mul"} and right_index < left_index:
                    continue
                op = get_op(NAME_TO_ID[name])
                if int(op.arity) == 2:
                    expressions.append(Expr.op(NAME_TO_ID[name], (left, right)))

    generated: dict[tuple[tuple[int, int], ...], tuple[int, ...]] = {}
    limit = max(int(maximum_generated), 0)
    for expression in expressions:
        if len(generated) >= limit:
            break
        # Compilation itself enforces the fixed graph's layer/register budget.
        for compiled in compile_expression_family(
            spec, expression, max_variants=max(int(variants_per_expression), 1),
        ):
            key = _decoder_fiber_key(spec, compiled.choices)
            if key in initial_by_fiber or key in generated:
                continue
            generated[key] = compiled.choices
            if len(generated) >= limit:
                break
    if not generated:
        best = max(float(item.fitted_r2) for item in initial)
        return SemanticSupportExpansion(tuple(initial), best, best, 0, 0, 0)

    raw_choices = torch.tensor(list(generated.values()), dtype=torch.long)
    if spec.num_coefficients == 0:
        _curves, rewards = batch_affine_fitted_r2(
            spec, raw_choices, x, y, device,
        )
        order = rewards.argsort(descending=True).cpu()
    else:
        rewards = torch.tensor([
            evaluate_candidate(
                decode_choices(spec, raw), spec, x, y, coefficient_steps=24,
            ).fitted_r2
            for raw in raw_choices.tolist()
        ])
        order = rewards.argsort(descending=True)
    keep = order[: max(min(int(keep_generated), len(order)), 0)]
    accepted = []
    for index in keep.tolist():
        candidate = evaluate_candidate(
            decode_choices(spec, raw_choices[int(index)].tolist()),
            spec, x, y, coefficient_steps=24,
        )
        if candidate.valid:
            accepted.append(candidate)

    retained = dict(initial_by_fiber)
    for item in accepted:
        key = _decoder_fiber_key(spec, item.choices)
        previous = retained.get(key)
        if previous is None or float(item.fitted_r2) > float(previous.fitted_r2):
            retained[key] = item
    initial_best = max(float(item.fitted_r2) for item in initial)
    expanded_best = max(float(item.fitted_r2) for item in retained.values())
    improving = sum(float(item.fitted_r2) > initial_best + 1.0e-6 for item in accepted)
    return SemanticSupportExpansion(
        candidates=tuple(retained.values()),
        initial_best_r2=initial_best,
        expanded_best_r2=expanded_best,
        generated_count=len(generated),
        evaluated_count=len(raw_choices),
        improving_fibers=int(improving),
    )


def expression_structure_metrics(expression) -> dict[str, float]:
    """Measure the pathologies seen in decoded multi-layer expressions."""
    protected = {
        "protected_div", "protected_log", "protected_sqrt",
        "protected_asin", "protected_acos",
    }

    def visit(node, parent_protected: bool = False):
        if node.kind != "op":
            return 0.0, 0, 0, 0
        op = get_op(int(node.op_id))
        weighted = float(op.cost)
        protected_count = int(op.name in protected)
        protected_chain = int(parent_protected and op.name in protected)
        cancellation = int(
            op.name in {"sub", "protected_div"}
            and len(node.children) == 2
            and node.children[0] == node.children[1]
        )
        for child in node.children:
            child_values = visit(child, op.name in protected)
            weighted += child_values[0]
            protected_count += child_values[1]
            protected_chain += child_values[2]
            cancellation += child_values[3]
        return weighted, protected_count, protected_chain, cancellation

    weighted, protected_count, protected_chain, cancellation = visit(expression)
    return {
        "depth": float(expression.depth),
        "complexity": float(expression.complexity),
        "weighted_complexity": float(weighted),
        "protected_operator_count": float(protected_count),
        "protected_chain_count": float(protected_chain),
        "cancellation_count": float(cancellation),
    }


def _structure_penalty(
    spec: GraphSpec,
    choices: torch.Tensor,
    *,
    complexity_weight: float,
    protected_chain_weight: float,
    cancellation_weight: float,
) -> torch.Tensor:
    values = []
    for raw in torch.as_tensor(choices).cpu().tolist():
        metric = expression_structure_metrics(decode_choices(spec, raw).expression)
        values.append(
            float(complexity_weight) * metric["weighted_complexity"]
            + float(protected_chain_weight) * metric["protected_chain_count"]
            + float(cancellation_weight) * metric["cancellation_count"]
        )
    return torch.tensor(values, dtype=torch.float32)


def commit_probability_to_choices(
    spec: GraphSpec,
    probability: torch.Tensor,
    choices: torch.Tensor | list[int] | tuple[int, ...],
    *,
    strength: float = 1.0,
    epsilon: float = 0.01,
) -> torch.Tensor:
    """Sharpen every active row coherently toward one complete decoder fiber.

    The update follows the Fisher-sphere geodesic independently per active
    categorical row, but the selected choices always come from one complete
    expression.  It is therefore a terminal commitment, not block-marginal
    reward assignment.
    """
    value = torch.as_tensor(probability).float().clone()
    raw = torch.as_tensor(choices, dtype=torch.long).flatten()
    if int(value.numel()) != spec.num_edges or int(raw.numel()) != spec.num_rows:
        raise ValueError("terminal commitment shape does not match graph spec")
    amount = min(max(float(strength), 0.0), 1.0)
    endpoint_epsilon = min(max(float(epsilon), 0.0), 1.0)
    decoded = decode_choices(spec, raw.tolist())
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        source = value[begin:end] / value[begin:end].sum().clamp_min(1.0e-12)
        target = endpoint_epsilon * source
        target[int(raw[row])] += 1.0 - endpoint_epsilon
        left = source.clamp_min(1.0e-30).sqrt()
        right = target.clamp_min(1.0e-30).sqrt()
        omega = torch.acos((left * right).sum().clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7))
        if float(omega.abs()) < 1.0e-6:
            sphere = right
        else:
            denom = torch.sin(omega).clamp_min(1.0e-7)
            sphere = (
                torch.sin((1.0 - amount) * omega) / denom * left
                + torch.sin(amount * omega) / denom * right
            )
        local = sphere.square()
        value[begin:end] = local / local.sum().clamp_min(1.0e-12)
    return value


def _decoder_fiber_key(
    spec: GraphSpec,
    choices: list[int] | tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    """Canonical decoder event, with every inactive row marginalized."""
    decoded = decode_choices(spec, choices)
    return tuple(
        (int(row), int(choices[row]))
        for row in sorted(decoded.active_rows)
    )


def batch_affine_fitted_r2(spec, choices, x, y, device):
    if spec.num_coefficients:
        raise ValueError("batched support search requires a coefficient-free graph")
    curve = execute_hard_choice_batch(
        spec, torch.as_tensor(choices, dtype=torch.long, device=device),
        x[:, :spec.num_vars].to(device),
    ).double()
    target = y.flatten().double().to(device)
    cut = min(max(int(round(len(target) * 0.8)), 2), len(target) - 1)
    support = curve[:, :cut]
    centered = support - support.mean(dim=1, keepdim=True)
    centered_y = target[:cut] - target[:cut].mean()
    scale = (centered * centered_y).sum(dim=1) / centered.square().sum(dim=1).clamp_min(1.0e-12)
    bias = target[:cut].mean() - scale * support.mean(dim=1)
    prediction = scale[:, None] * curve[:, cut:] + bias[:, None]
    query = target[cut:]
    denominator = (query - query.mean()).square().sum().clamp_min(1.0e-12)
    reward = 1.0 - (prediction - query).square().sum(dim=1) / denominator
    finite = torch.isfinite(curve).all(dim=1) & (curve.abs().amax(dim=1) < 1.0e6)
    dependent = torch.tensor([
        decode_choices(spec, raw).variable_dependent
        for raw in torch.as_tensor(choices).cpu().tolist()
    ], dtype=torch.bool, device=device)
    reward = torch.where(finite & dependent, reward.clamp(-1.0, 1.0), -torch.ones_like(reward))
    return curve.float(), reward.float()


def _proposal(spec, probability, threshold, power):
    out = torch.zeros_like(probability)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = probability[begin:end]
        mask = local >= float(threshold)
        mask[int(local.argmax())] = True
        value = torch.where(mask, local.clamp_min(1.0e-12).pow(float(power)), 0.0)
        out[begin:end] = value / value.sum().clamp_min(1.0e-12)
    return out


def _sample(spec, proposal, count, generator):
    choices = torch.empty(int(count), spec.num_rows, dtype=torch.long)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        choices[:, row] = torch.multinomial(
            proposal[begin:end].expand(int(count), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1)
    return torch.unique(choices, dim=0)


def _coordinate_complete_routes(
    spec: GraphSpec,
    seed: torch.Tensor,
    proposal: torch.Tensor,
    alternatives_per_row: int,
) -> torch.Tensor:
    """Enumerate deterministic one-row neighbours of one complete route.

    This is a small complete-DAG coordinate search, not an edge marginal
    update.  Every proposal retains the full decoder choice vector and changes
    exactly one currently active row to one of the strongest alternatives in
    the reference/CEM proposal.
    """
    count = int(alternatives_per_row)
    if count <= 0:
        return torch.empty((0, spec.num_rows), dtype=torch.long)
    raw_seed = torch.as_tensor(seed, dtype=torch.long).flatten().cpu()
    value = torch.as_tensor(proposal, dtype=torch.float32).flatten().cpu()
    decoded = decode_choices(spec, raw_seed.tolist())
    generated = []
    for row in decoded.active_rows:
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        local = value[begin:end].clone()
        current = int(raw_seed[row])
        local[current] = -1.0
        keep = min(count, max(end - begin - 1, 0))
        if keep <= 0:
            continue
        for choice in local.argsort(descending=True)[:keep].tolist():
            if float(local[int(choice)]) < 0.0:
                continue
            neighbour = raw_seed.clone()
            neighbour[int(row)] = int(choice)
            generated.append(neighbour)
    if not generated:
        return torch.empty((0, spec.num_rows), dtype=torch.long)
    return torch.unique(torch.stack(generated), dim=0)


def _update(spec, proposal, elite, smoothing, floor):
    active = [[] for _ in range(spec.num_rows)]
    for raw in elite.tolist():
        decoded = decode_choices(spec, raw)
        for row in decoded.active_rows:
            active[int(row)].append(int(raw[row]))
    updated = proposal.clone()
    for row, choices in enumerate(active):
        if not choices:
            continue
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        allowed = proposal[begin:end] > 0
        frequency = torch.bincount(torch.tensor(choices), minlength=end - begin).to(proposal)
        frequency = torch.where(allowed, frequency + float(floor), 0.0)
        frequency /= frequency.sum().clamp_min(1.0e-12)
        local = (1.0 - float(smoothing)) * proposal[begin:end] + float(smoothing) * frequency
        updated[begin:end] = local / local.sum().clamp_min(1.0e-12)
    return updated


def search_reference_support(
    spec: GraphSpec,
    endpoints: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    device,
    *,
    seed: int,
    threshold: float = 0.01,
    proposal_power: float = 0.5,
    rounds: int = 3,
    samples: int = 64,
    elites: int = 8,
    smoothing: float = 0.6,
    floor: float = 0.05,
    bank_size: int = 32,
    complexity_weight: float = 0.0,
    protected_chain_weight: float = 0.0,
    cancellation_weight: float = 0.0,
    semantic_x: torch.Tensor | None = None,
    route_coordinate_alternatives: int = 0,
    route_coordinate_sweeps: int = 1,
) -> RewardSupportBank:
    archive: dict[
        tuple[tuple[int, int], ...], tuple[tuple[int, ...], float]
    ] = {}
    initial = []
    evaluated = 0
    for particle, probability in enumerate(endpoints):
        generator = torch.Generator().manual_seed(int(seed) + 7919 * particle)
        proposal = _proposal(spec, probability, threshold, proposal_power)
        hard = torch.tensor([[
            int(probability[int(spec.row_ptr[row]):int(spec.row_ptr[row + 1])].argmax())
            for row in range(spec.num_rows)
        ]], dtype=torch.long)
        _curve, hard_reward = batch_affine_fitted_r2(spec, hard, x, y, device)
        initial.append(float(hard_reward[0]))
        hard_key = _decoder_fiber_key(spec, hard[0].tolist())
        archive[hard_key] = (tuple(hard[0].tolist()), float(hard_reward[0]))
        particle_best = hard[0].clone()
        particle_best_reward = float(hard_reward[0])
        for _round in range(int(rounds)):
            choices = _sample(spec, proposal, samples, generator)
            _curve, reward = batch_affine_fitted_r2(spec, choices, x, y, device)
            penalty = _structure_penalty(
                spec, choices,
                complexity_weight=float(complexity_weight),
                protected_chain_weight=float(protected_chain_weight),
                cancellation_weight=float(cancellation_weight),
            ).to(reward.device)
            search_score = reward - penalty
            evaluated += len(choices)
            for raw, score in zip(choices.tolist(), reward.tolist()):
                key = _decoder_fiber_key(spec, raw)
                previous = archive.get(key)
                if previous is None or float(score) > previous[1]:
                    archive[key] = (tuple(raw), float(score))
                if float(score) > particle_best_reward:
                    particle_best = torch.tensor(raw, dtype=torch.long)
                    particle_best_reward = float(score)
            order = search_score.argsort(descending=True).cpu()
            elite = choices[order[: max(1, min(int(elites), len(order)))]]

            proposal = _update(spec, proposal, elite, smoothing, floor)
        for _sweep in range(max(int(route_coordinate_sweeps), 0)):
            coordinate = _coordinate_complete_routes(
                spec, particle_best, proposal, int(route_coordinate_alternatives),
            )
            if not len(coordinate):
                break
            _coordinate_curve, coordinate_reward = batch_affine_fitted_r2(
                spec, coordinate, x, y, device,
            )
            evaluated += len(coordinate)
            for raw, score in zip(coordinate.tolist(), coordinate_reward.tolist()):
                key = _decoder_fiber_key(spec, raw)
                previous = archive.get(key)
                if previous is None or float(score) > previous[1]:
                    archive[key] = (tuple(raw), float(score))
            best_coordinate = int(coordinate_reward.argmax())
            best_coordinate_reward = float(coordinate_reward[best_coordinate])
            if best_coordinate_reward <= particle_best_reward + 1.0e-7:
                break
            particle_best = coordinate[best_coordinate].clone()
            particle_best_reward = best_coordinate_reward
    # Re-score the complete archive in one final pass before truncating it.
    # Rewards computed in different batch shapes can differ slightly for
    # protected operators and affine fitting on GPU.  Ranking the stale
    # per-round values made adding a proposal capable of evicting an actually
    # better route, even though the archive was otherwise monotone.
    all_choices = torch.tensor(
        [item[0] for item in archive.values()], dtype=torch.long,
    )
    _all_curves, all_rewards = batch_affine_fitted_r2(
        spec, all_choices, x, y, device,
    )
    evaluated += len(all_choices)
    order = all_rewards.argsort(descending=True).cpu()
    keep = order[: max(1, min(int(bank_size), len(order)))]
    choices = all_choices[keep]
    reward_curves, rewards = batch_affine_fitted_r2(spec, choices, x, y, device)
    if semantic_x is None:
        curves = reward_curves
    else:
        curves = execute_hard_choice_batch(
            spec,
            choices.to(device),
            torch.as_tensor(semantic_x, dtype=torch.float32, device=device)[
                :, :spec.num_vars
            ],
        ).float()
    active = torch.zeros(len(choices), spec.num_rows, dtype=torch.bool)
    for index, raw in enumerate(choices.tolist()):
        active[index, list(decode_choices(spec, raw).active_rows)] = True
    return RewardSupportBank(
        choices=choices,
        active_rows=active,
        curves=curves.cpu(),
        rewards=rewards.cpu(),
        initial_best_r2=max(initial),
        evaluated_count=evaluated,
        unique_fibers=len(archive),
    )


def _bootstrap_projective_scores(
    spec: GraphSpec,
    choices: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    device,
    *,
    seed: int,
    bootstrap_views: int = 20,
    bootstrap_fraction: float = 0.60,
    quantile: float = 0.25,
    variance_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust squared correlation over deterministic bootstrap views."""
    curves = execute_hard_choice_batch(
        spec, choices.to(device), x[:, :spec.num_vars].to(device),
    ).float()
    target = y.to(device).float().flatten()
    point_count = int(target.numel())
    sample_count = max(2, min(point_count, int(point_count * float(bootstrap_fraction))))
    generator = torch.Generator().manual_seed(int(seed))
    views = []
    for _ in range(max(int(bootstrap_views), 1)):
        index = torch.randint(point_count, (sample_count,), generator=generator).to(device)
        local_curve = curves.index_select(1, index)
        local_target = target.index_select(0, index)
        local_curve = local_curve - local_curve.mean(dim=1, keepdim=True)
        local_target = local_target - local_target.mean()
        curve_norm = local_curve.norm(dim=1)
        target_norm = local_target.norm()
        finite = torch.isfinite(local_curve).all(dim=1) & (curve_norm > 1.0e-8)
        score = (
            (local_curve * local_target.unsqueeze(0)).sum(dim=1)
            / (curve_norm * target_norm).clamp_min(1.0e-8)
        ).square()
        views.append(torch.where(
            finite & (target_norm > 1.0e-8), score, score.new_full(score.shape, -1.0),
        ))
    view_score = torch.stack(views, dim=1)
    variance = view_score.var(dim=1, unbiased=False)
    robust = torch.quantile(view_score, float(quantile), dim=1) - float(variance_weight) * variance.sqrt()
    return robust, variance


def search_analytic_endpoint_family(
    spec: GraphSpec,
    endpoints: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    device,
    *,
    seed: int,
    probe_count: int = 32,
    bootstrap_views: int = 20,
    bootstrap_fraction: float = 0.60,
    robust_quantile: float = 0.25,
    variance_weight: float = 1.0,
    minimum_robust_score: float = 0.0,
    maximum_view_variance: float = 1.0,
    canonical_low: float = -5.0,
    canonical_high: float = 5.0,
    canonical_maximum_absolute: float = 1.0e6,
    threshold: float = 0.01,
    proposal_power: float = 0.5,
    rounds: int = 3,
    samples: int = 64,
    elites: int = 8,
    smoothing: float = 0.6,
    floor: float = 0.05,
    top_k: int = 8,
) -> AnalyticEndpointFamily:
    """Search diverse endpoint fibers using only deterministic probe semantics.

    No GT expression or fitted coefficient/R2 evaluation participates in CEM.
    The deterministic probe subset is shared by the target and every candidate,
    so its score is the exact pre-JL projective inner product.
    """
    archive: dict[tuple[tuple[int, int], ...], tuple[tuple[int, ...], float]] = {}
    archive_variance: dict[tuple[tuple[int, int], ...], float] = {}
    evaluated = 0
    for particle, probability in enumerate(torch.as_tensor(endpoints)):
        generator = torch.Generator().manual_seed(int(seed) + 7919 * particle)
        proposal = _proposal(spec, probability, threshold, proposal_power)
        for _round in range(int(rounds)):
            choices = _sample(spec, proposal, samples, generator)
            scores, variances = _bootstrap_projective_scores(
                spec, choices, torch.as_tensor(x).float(), torch.as_tensor(y).float(), device,
                seed=int(seed) + 104729 * particle + 1009 * _round,
                bootstrap_views=int(bootstrap_views),
                bootstrap_fraction=float(bootstrap_fraction),
                quantile=float(robust_quantile),
                variance_weight=float(variance_weight),
            )
            scores, variances = scores.cpu(), variances.cpu()
            evaluated += len(choices)
            for raw, score, variance in zip(
                choices.tolist(), scores.tolist(), variances.tolist(),
            ):
                key = _decoder_fiber_key(spec, raw)
                previous = archive.get(key)
                if previous is None or float(score) > previous[1]:
                    archive[key] = (tuple(raw), float(score))
                    archive_variance[key] = float(variance)
            order = scores.argsort(descending=True)
            elite = choices[order[: max(1, min(int(elites), len(order)))]]
            proposal = _update(spec, proposal, elite, smoothing, floor)
    if not archive:
        return AnalyticEndpointFamily(
            (), torch.empty(0), torch.empty(0), torch.empty((0, int(probe_count))),
            0, evaluated, 0,
        )
    ranked = sorted(archive.values(), key=lambda item: item[1], reverse=True)
    # Canonical semantics can validate a candidate without requiring target y
    # on the Sobol grid. It must not be used as a target-alignment score.
    canonical_x = canonical_semantic_probe(
        spec.num_vars, int(probe_count), low=float(canonical_low), high=float(canonical_high),
        seed=int(seed), device=device,
    )
    retained = []
    retained_canonical = []
    rejected_canonical = 0
    scan_count = min(len(ranked), max(int(top_k) * 16, int(top_k)))
    for raw, score in ranked[:scan_count]:
        key = _decoder_fiber_key(spec, raw)
        variance = float(archive_variance.get(key, float("inf")))
        if float(score) < float(minimum_robust_score) or variance > float(maximum_view_variance):
            continue
        curve = execute_hard_choice_batch(
            spec, torch.tensor([raw], dtype=torch.long, device=device), canonical_x,
        )[0].float()
        centered = curve - curve.mean()
        finite = bool(torch.isfinite(curve).all())
        nonconstant = float(centered.norm()) > 1.0e-8
        bounded = float(curve.abs().max()) < float(canonical_maximum_absolute)
        if not (finite and nonconstant and bounded):
            rejected_canonical += 1
            continue
        retained.append((raw, score, variance))
        retained_canonical.append(curve.cpu())
        if len(retained) >= int(top_k):
            break
    candidates = []
    scores = []
    variances = []
    for raw, score, variance in retained:
        decoded = decode_choices(spec, raw)
        candidates.append(GraphCandidate(
            choices=tuple(raw),
            active_rows=tuple(sorted(decoded.active_rows)),
            expression=str(decoded.expression),
            fitted_r2=float(score),
            raw_r2=float(score),
            energy=float(-score),
            valid=bool(float(score) >= 0.0),
        ))
        scores.append(float(score))
        variances.append(float(variance))
    return AnalyticEndpointFamily(
        candidates=tuple(candidates),
        analytic_scores=torch.tensor(scores, dtype=torch.float32),
        view_variances=torch.tensor(variances, dtype=torch.float32),
        canonical_curves=(
            torch.stack(retained_canonical) if retained_canonical
            else torch.empty((0, int(probe_count)), dtype=torch.float32)
        ),
        rejected_canonical_count=int(rejected_canonical),
        evaluated_count=evaluated,
        unique_fibers=len(archive),
    )


__all__ = [
    "AnalyticEndpointFamily",
    "FastGPEndpointFamily",
    "RewardSupportBank",
    "SemanticSupportExpansion",
    "batch_affine_fitted_r2",
    "commit_probability_to_choices",
    "expand_support_by_semantic_composition",
    "expression_structure_metrics",
    "search_fast_gp_endpoint_family",
    "search_reference_support",
    "search_analytic_endpoint_family",
    "semantic_diversity_select",
]
