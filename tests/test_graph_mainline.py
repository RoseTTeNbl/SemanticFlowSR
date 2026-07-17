"""Focused tests for the single semantic-preconditioned RLFM mainline."""
from __future__ import annotations

import inspect
import random

import pytest
import torch

from semflow_sr.graph_flow import (
    GraphState,
    GraphTaskContext,
    build_graph_spec,
    decode_graph,
    pack_graphs,
    probability_to_sphere,
    project_sphere_tangent,
)
from semflow_sr.graph_flow.data import (
    GraphCandidate,
    assign_family_to_sources,
    assign_nearest_family_to_sources,
    sample_grammar_sources,
)
from semflow_sr.graph_flow.mainline import (
    CoefficientReactionField,
    ConditionalReferenceField,
    FisherPreconditioner,
    FullReactionField,
    FullReactionHead,
    SharedTangentBasis,
    TaskLocalRankAdapter,
    advantage_to_probability_tangent,
    ess_controlled_gibbs_law,
    inverse_cdf_source_targets,
    select_risk_seeking_support,
    source_key_tilt_indices,
    systematic_source_targets,
    centered_reward_tilt,
    complete_route_residual_loss,
    orthonormalize_fisher_basis,
    solve_projected_coefficient,
    train_gt_reference,
)
from semflow_sr.graph_flow.mainline.reference import ReferenceCorrectionHead
from semflow_sr.graph_flow.mainline.preconditioned_tilt import (
    solve_bridge_delta_coefficient,
    time_gate_matrix,
)
from semflow_sr.graph_flow.mainline.pipeline import (
    SupportGatedField,
    _endpoint_variation_to_modes,
    _source_key_endpoint_variation,
    _task_fingerprint,
)
from semflow_sr.graph_flow.model import GraphVelocityConfig
from semflow_sr.graph_flow.spec import segment_sum
from semflow_sr.graph_flow.runner import _sample_bridge_time
from semflow_sr.graph_flow.runner import (
    _cyclic_source_indices,
    _gt_structure_balanced_order,
    _select_distinct_family_modes,
)


def _candidate(expression: str, reward: float, *, valid: bool = True) -> GraphCandidate:
    return GraphCandidate(
        choices=(0,), active_rows=(0,), expression=expression, fitted_r2=reward,
        raw_r2=reward, energy=1.0 - reward, valid=valid,
    )


def test_universal_graph_compiles_inverse_trig_and_internal_coefficients():
    from semflow_sr.graph_flow.compiler import compile_expression, compile_expression_family
    from semflow_sr.graph_flow.data import evaluate_candidate
    from semflow_sr.graph_flow.executor import decode_choices
    from semflow_sr.sr.parser import parse_formula

    spec = build_graph_spec(2, template="srbench_universal", budget="full")
    expression = parse_formula("asin(x0) + 3.25*x1**2", ["x0", "x1"])
    compiled = compile_expression(spec, expression)
    assert compiled is not None
    x = 1.8 * torch.rand(64, 2) - 0.9
    y = torch.asin(x[:, 0]) + 3.25 * x[:, 1].square()
    candidate = evaluate_candidate(
        decode_choices(spec, compiled.choices), spec, x, y,
        coefficient_initializers=compiled.coefficient_initializers, coefficient_steps=12,
    )
    assert candidate.fitted_r2 > 0.999
    family = compile_expression_family(spec, expression, max_variants=4)
    assert len(family) >= 2
    assert len({item.choices for item in family}) == len(family)


def test_real_part_is_normalized_for_real_symbolic_regression_inputs():
    from semflow_sr.graph_flow.compiler import compile_expression
    from semflow_sr.sr.parser import parse_formula

    expression = parse_formula("exp(re(x0)/2)", ["x0"])
    spec = build_graph_spec(1, template="srbench_universal", budget="compact")
    assert compile_expression(spec, expression) is not None


def test_gt_bootstrap_family_retains_distinct_graph_fibers():
    from semflow_sr.graph_flow.data import compile_bootstrap_candidate_family
    from semflow_sr.sr.parser import parse_formula

    spec = build_graph_spec(2, template="srbench_universal", budget="standard")
    x = torch.randn(64, 2, generator=torch.Generator().manual_seed(21))
    y = torch.sin(x[:, 0]) + x[:, 1].square()
    family = compile_bootstrap_candidate_family(
        spec, parse_formula("sin(x0)+x1**2", ["x0", "x1"]), x, y, max_variants=8,
    )
    assert len(family) >= 2
    assert len({item.choices for item in family}) == len(family)
    assert all(item.fitted_r2 >= 0.999 for item in family)


def test_source_fingerprint_family_assignment_is_stable_without_route_input():
    spec = build_graph_spec(2, template="srbench_universal", budget="standard")
    source = sample_grammar_sources(spec, 32, torch.Generator().manual_seed(23))
    first = assign_family_to_sources(source, 8, row_ptr=spec.row_ptr)
    second = assign_family_to_sources(source.clone(), 8, row_ptr=spec.row_ptr)
    assert torch.equal(first, second)
    assert int(torch.unique(first).numel()) >= 2


def test_source_fingerprint_family_assignment_covers_symmetric_prior_modes():
    spec = build_graph_spec(2, num_layers=3)
    source = sample_grammar_sources(
        spec, 256, torch.Generator().manual_seed(2301),
    )
    assignment = assign_family_to_sources(source, 4, row_ptr=spec.row_ptr)
    counts = torch.bincount(assignment, minlength=4).float()

    assert torch.all(counts > 0)
    assert float(counts.max() / counts.sum()) < 0.55


def test_training_family_modes_deduplicate_active_routes_and_are_stable():
    candidates = [
        GraphCandidate(
            choices=choices,
            active_rows=active,
            expression=f"z{index}", fitted_r2=1.0, raw_r2=1.0,
            energy=0.0, valid=True,
        )
        for index, (choices, active) in enumerate((
            ((0, 1, 2, 0), (0, 1, 2)),
            ((0, 1, 2, 3), (0, 1, 2)),  # inactive-only difference
            ((1, 1, 2, 0), (0, 1, 2)),
            ((0, 2, 1, 0), (0, 1, 2)),
        ))
    ]
    first = _select_distinct_family_modes(candidates, 3)
    second = _select_distinct_family_modes(candidates, 3)

    assert [item.choices for item in first] == [item.choices for item in second]
    assert len(first) == 3
    assert len({tuple((row, item.choices[row]) for row in item.active_rows) for item in first}) == 3


def test_gt_structure_balanced_order_preserves_all_tasks():
    class Cache:
        def __init__(self, active):
            self.bootstrap_family = (
                GraphCandidate(
                    choices=tuple(range(active)), active_rows=tuple(range(active)),
                    expression=str(active), fitted_r2=1.0, raw_r2=1.0,
                    energy=0.0, valid=True,
                ),
            )

    caches = [Cache(4), Cache(5), Cache(7), Cache(8), Cache(9), Cache(11)]
    order = _gt_structure_balanced_order(caches, random.Random(17))

    assert sorted(order) == list(range(len(caches)))
    first_cycle = [len(caches[index].bootstrap_family[0].active_rows) for index in order[:3]]
    assert first_cycle[0] >= 9
    assert 7 <= first_cycle[1] <= 8
    assert first_cycle[2] <= 6


def test_cyclic_source_subset_covers_bank_without_changing_source_identity():
    first = _cyclic_source_indices(8, 4, 6)
    second = _cyclic_source_indices(8, 4, 6)

    assert first.tolist() == [6, 7, 0, 1]
    assert torch.equal(first, second)
    covered = torch.cat([_cyclic_source_indices(8, 4, offset) for offset in range(8)])
    assert set(covered.tolist()) == set(range(8))


def test_bridge_time_sampler_has_explicit_source_mass_and_low_time_support():
    rng = random.Random(17)
    values = [_sample_bridge_time(
        rng,
        {"source_time_mass": 0.25, "low_time_mass": 0.25, "low_time_max": 0.1},
    ) for _ in range(400)]
    assert sum(value == 0.0 for value in values) > 60
    assert any(0.0 < value < 0.1 for value in values)
    assert any(value >= 0.1 for value in values)


def test_nearest_family_assignment_is_source_local_and_deterministic():
    from semflow_sr.graph_flow.data import compile_bootstrap_candidate_family
    from semflow_sr.sr.parser import parse_formula

    spec = build_graph_spec(2, template="srbench_universal", budget="standard")
    x = torch.randn(64, 2, generator=torch.Generator().manual_seed(24))
    y = torch.sin(x[:, 0]) + x[:, 1].square()
    family = compile_bootstrap_candidate_family(
        spec, parse_formula("sin(x0)+x1**2", ["x0", "x1"]), x, y, max_variants=8,
    )
    source = sample_grammar_sources(spec, 16, torch.Generator().manual_seed(25))
    first = assign_nearest_family_to_sources(spec, source, family)
    second = assign_nearest_family_to_sources(spec, source.clone(), family)
    assert torch.equal(first, second)
    assert int(torch.unique(first).numel()) >= 1


def test_nested_graph_budgets_are_one_increasing_graph_family():
    compact = build_graph_spec(3, template="srbench_universal", budget="compact")
    standard = build_graph_spec(3, template="srbench_universal", budget="standard")
    full = build_graph_spec(3, template="srbench_universal", budget="full")
    assert (compact.num_layers, standard.num_layers, full.num_layers) == (5, 7, 9)
    assert compact.num_nodes < standard.num_nodes < full.num_nodes
    assert compact.num_edges < standard.num_edges < full.num_edges


def test_bad_only_population_cannot_train_reaction():
    selection = select_risk_seeking_support([
        _candidate("sin(x0)", 0.4), _candidate("square(x0)", 0.9),
        _candidate("invalid", -1.0, valid=False),
    ])
    assert not selection.supported
    assert selection.selected_indices == ()
    assert selection.reason == "support_failure"


def test_full_reaction_is_block_tangent_and_task_copy_is_isolated():
    config = GraphVelocityConfig(hidden=16, probe_count=4, message_layers=1, max_layers=4)
    reference = ConditionalReferenceField(config).freeze()
    head = FullReactionHead(config.hidden, reference.reference.edge_meta_dim)
    with torch.no_grad():
        head.network[-1].weight.normal_(std=0.02)
    field = FullReactionField(reference, head)
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec])
    probability = sample_grammar_sources(spec, 2, torch.Generator().manual_seed(101))
    sphere = probability_to_sphere(batch, probability.flatten())
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x, x], [x[:, 0].square()] * 2, probe_count=4)
    tangent = field.reaction_sphere(batch, sphere, context, torch.tensor([0.2, 0.8]))
    radial = segment_sum(sphere * tangent, batch.edge_row, batch.num_rows)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1.0e-5)

    shared_before = {name: value.detach().clone() for name, value in head.state_dict().items()}
    local = head.task_copy()
    optimizer = torch.optim.SGD(local.parameters(), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    FullReactionField(reference, local).reaction_sphere(
        batch, sphere, context, 0.5,
    ).square().mean().backward()
    optimizer.step()
    assert all(torch.equal(value, shared_before[name]) for name, value in head.state_dict().items())


def test_full_endpoint_variation_is_deterministic_and_preserves_inactive_rows():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    source = sample_grammar_sources(spec, 4, torch.Generator().manual_seed(103))
    base = sample_grammar_sources(spec, 4, torch.Generator().manual_seed(107))
    decoded = decode_graph(GraphState(spec, source[0]))
    mode = GraphCandidate(
        choices=decoded.choices,
        active_rows=decoded.active_rows,
        expression=decoded.expression,
        fitted_r2=0.99,
        raw_r2=0.99,
        energy=0.01,
        valid=True,
    )
    first, metrics = _endpoint_variation_to_modes(
        spec, source, base, [mode], epsilon=0.1,
        eta_candidates=(0.25, 0.125, 0.0625), correction_budget=10.0,
        device=torch.device("cpu"),
    )
    second, _ = _endpoint_variation_to_modes(
        spec, source, base, [mode], epsilon=0.1,
        eta_candidates=(0.25, 0.125, 0.0625), correction_budget=10.0,
        device=torch.device("cpu"),
    )
    assert metrics["eta"] == 0.25
    assert torch.equal(first["selected_mode"], second["selected_mode"])
    assert torch.allclose(first["varied_endpoint"], second["varied_endpoint"])
    for particle in range(len(source)):
        inactive = ~first["active_rows"][particle]
        for row in torch.nonzero(inactive, as_tuple=False).flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            assert torch.allclose(
                first["varied_endpoint"][particle, begin:end],
                base[particle, begin:end], atol=1.0e-6,
            )


def test_complete_route_loss_uses_actual_inactive_reaction_output():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec])
    active = torch.zeros(batch.num_rows, dtype=torch.bool)
    active[spec.root_row] = True
    active[spec.num_rows + spec.root_row] = True
    target = torch.zeros(batch.num_edges)
    prediction = torch.zeros_like(target)
    prediction[~active[batch.edge_row]] = 2.0
    loss, metrics = complete_route_residual_loss(
        batch, prediction, target, active, torch.ones(2), inactive_weight=0.05,
    )
    assert loss > 0
    assert metrics["inactive_loss"] > 0


def test_support_filter_keeps_complete_diverse_modes_only():
    rows = [
        _candidate("square(x0)", 0.999), _candidate("square(x0)", 0.998),
        _candidate("x0*x0", 0.997), _candidate("cube(x0)", 0.96),
    ]
    selection = select_risk_seeking_support(rows, top_fraction=1.0, max_modes=3)
    assert selection.supported
    assert [rows[index].expression for index in selection.selected_indices] == [
        "square(x0)", "x0*x0", "cube(x0)",
    ]


def test_endpoint_variation_uses_only_complete_high_reward_support():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    source = sample_grammar_sources(spec, 3, torch.Generator().manual_seed(29))
    decoded = [decode_graph(GraphState(spec, row)) for row in source]
    candidates = [
        GraphCandidate(
            choices=item.choices,
            active_rows=item.active_rows,
            expression=item.expression,
            fitted_r2=reward,
            raw_r2=reward,
            energy=1.0 - reward,
            valid=True,
        )
        for item, reward in zip(decoded, (0.1, 0.99, 0.2))
    ]
    base, varied, active, metrics = _source_key_endpoint_variation(
        spec,
        source,
        source,
        candidates,
        torch.arange(3),
        torch.tensor([1]),
        eta=0.25,
        epsilon=0.1,
        device=torch.device("cpu"),
    )
    assert metrics["support_count"] == 1
    assert torch.all(active == active[0])
    assert not torch.allclose(base[0], varied[0])
    inactive = ~active[0]
    for row in torch.nonzero(inactive, as_tuple=False).flatten().tolist():
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        assert torch.allclose(base[:, begin:end], varied[:, begin:end], atol=1.0e-6)


def test_systematic_source_assignment_is_deterministic_and_quota_preserving():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    source = sample_grammar_sources(spec, 16, torch.Generator().manual_seed(7))
    weights = torch.tensor([0.5, 0.25, 0.25])
    first = systematic_source_targets(weights, source, spec)
    second = systematic_source_targets(weights, source, spec)
    assert torch.equal(first, second)
    assert torch.bincount(first, minlength=3).tolist() == [8, 4, 4]


def test_middle_temperature_gibbs_law_hits_ess_without_hard_top_filtering():
    reward = torch.tensor([-1.0, -0.2, 0.1, 0.5, 0.8, 1.0])
    law = ess_controlled_gibbs_law(reward, target_ess_ratio=0.60)
    assert torch.all(law.probability > 0)
    assert law.beta > 0
    assert law.ess_ratio == pytest.approx(0.60, abs=1.0e-4)
    assert int(law.probability.argmax()) == int(reward.argmax())


def test_equal_reward_gibbs_law_preserves_base_distribution():
    base = torch.tensor([0.1, 0.2, 0.3, 0.4])
    law = ess_controlled_gibbs_law(
        torch.ones(4), base_probability=base, target_ess_ratio=0.60,
    )
    assert law.beta == 0.0
    assert torch.allclose(law.probability, base)


def test_gibbs_law_flattens_concentrated_anchor_before_reward_tilt():
    base = torch.tensor([0.75 / 16] * 16 + [0.25])
    reward = torch.tensor([0.0] * 16 + [1.0])
    law = ess_controlled_gibbs_law(
        reward,
        base_probability=base,
        target_ess_ratio=0.60,
        minimum_base_ess_ratio=0.85,
    )
    assert law.base_ess_ratio == pytest.approx(0.85, abs=1.0e-4)
    assert law.base_tempering_power < 1.0
    assert law.ess_ratio == pytest.approx(0.60, abs=1.0e-4)


def test_inverse_cdf_source_reparameterization_is_deterministic_and_has_quota():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "square", "add"))
    source = sample_grammar_sources(spec, 16, torch.Generator().manual_seed(113))
    probability = torch.tensor([0.5, 0.25, 0.25])
    first = inverse_cdf_source_targets(probability, source, spec)
    second = inverse_cdf_source_targets(probability, source.clone(), spec)
    assert torch.equal(first, second)
    assert torch.bincount(first, minlength=3).tolist() == [8, 4, 4]


def test_complete_graph_advantage_is_a_legal_probability_tangent():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec])
    probability = sample_grammar_sources(spec, 1, torch.Generator().manual_seed(11))[0]
    advantage = torch.randn(spec.num_edges, generator=torch.Generator().manual_seed(13))
    tangent = advantage_to_probability_tangent(
        batch, probability, advantage, torch.ones(spec.num_rows, dtype=torch.bool),
    )
    assert torch.allclose(
        segment_sum(tangent, batch.edge_row, batch.num_rows),
        torch.zeros(spec.num_rows), atol=1.0e-6,
    )


def test_preconditioner_is_psd_and_stays_on_product_sphere():
    config = GraphVelocityConfig(hidden=16, probe_count=4, message_layers=1, max_layers=4)
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec])
    probability = sample_grammar_sources(spec, 2, torch.Generator().manual_seed(17))
    sphere = probability_to_sphere(batch, probability.flatten())
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1); y = x[:, 0].square()
    context = GraphTaskContext.from_tasks([x, x], [y, y], probe_count=4)
    score = torch.randn_like(sphere)
    operator = FisherPreconditioner(config, rank=3, identity=0.1)
    output = operator(batch, sphere, context, 0.4, score)
    radial = segment_sum(sphere * output, batch.edge_row, batch.num_rows)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1.0e-5)
    assert torch.all(operator.quadratic_form(batch, sphere, context, 0.4, score) >= -1.0e-5)


def test_task_adapter_is_zero_initialized_and_does_not_hold_shared_model():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec])
    sphere = probability_to_sphere(
        batch, sample_grammar_sources(spec, 2, torch.Generator().manual_seed(19)).flatten(),
    )
    adapter = TaskLocalRankAdapter(spec.num_edges, rank=4)
    output = adapter(batch, sphere, torch.tensor([0.2, 0.8]), torch.randn_like(sphere))
    assert torch.count_nonzero(output) == 0
    assert not any("reference" in name or "critic" in name for name, _ in adapter.named_parameters())
    with torch.no_grad():
        adapter.left_time.normal_(std=0.02)
    score = project_sphere_tangent(batch, sphere, torch.randn_like(sphere))
    total = adapter.identity * score + adapter(batch, sphere, 0.5, score)
    quadratic = segment_sum(4.0 * score * total, batch.edge_graph, batch.num_graphs)
    assert torch.all(quadratic >= -1.0e-5)


def test_reference_correction_head_is_exactly_zero_initialized():
    head = ReferenceCorrectionHead(hidden=16, meta_dim=7)
    features = torch.randn(11, 3 * 16 + 7)
    assert torch.count_nonzero(head(features)) == 0


def test_reaction_support_gate_preserves_reference_for_unsupported_tasks():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec])
    sphere = probability_to_sphere(
        batch, sample_grammar_sources(spec, 2, torch.Generator().manual_seed(31)).flatten(),
    )
    x0 = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    x1 = torch.linspace(-0.8, 1.2, 16).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x0, x1], [x0[:, 0].square(), x1[:, 0].pow(3)], probe_count=4)

    class Base(torch.nn.Module):
        def forward_sphere(self, _batch, value, _context, _t):
            return torch.zeros_like(value)

    class Field(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.reference = Base(); self.cfg = GraphVelocityConfig(probe_count=4)
            self.critic = None; self.preconditioner = None; self.active_rows = None
        def encode_task_context(self, value):
            return value
        def forward_sphere(self, _batch, value, _context, _t):
            return torch.ones_like(value)

    supported = {_task_fingerprint(context)[0]}
    output = SupportGatedField(Field(), supported).forward_sphere(batch, sphere, context, 0.5)
    first_end = int(batch.graph_edge_ptr[1])
    assert torch.all(output[:first_end] == 1)
    assert torch.all(output[first_end:] == 0)


def test_centered_reward_tilt_is_zero_for_equal_rewards():
    tilt, ess = centered_reward_tilt(torch.ones(8), beta=3.0)
    assert torch.allclose(tilt, torch.zeros_like(tilt), atol=1.0e-6)
    assert ess == pytest.approx(1.0)


def test_two_channel_reaction_time_basis_separates_early_and_late_updates():
    gates = time_gate_matrix(
        torch.tensor([0.0, 0.25, 1.0]), 3, 2,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert torch.allclose(gates.sum(dim=1), torch.ones(3))
    assert torch.allclose(gates[0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(gates[-1], torch.tensor([0.0, 1.0]))


def test_bridge_coefficient_solver_penalizes_real_inactive_drift():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec])
    active_rows = torch.zeros(spec.num_rows, dtype=torch.bool)
    active_rows[spec.root_row] = True
    active_edges = active_rows[batch.edge_row]
    basis = torch.ones(batch.num_edges, 1)
    basis[~active_edges] = 10.0
    target = torch.zeros(batch.num_edges)
    target[active_edges] = 1.0
    unconstrained, _ = solve_bridge_delta_coefficient(
        batch, basis, target, active_rows, inactive_weight=0.0, ridge=1.0e-6,
    )
    constrained, _ = solve_bridge_delta_coefficient(
        batch, basis, target, active_rows, inactive_weight=0.05, ridge=1.0e-6,
    )
    assert constrained.abs().item() < unconstrained.abs().item()


def test_source_key_tilt_is_identity_for_uniform_weights_and_complete_for_skew():
    spec = build_graph_spec(2, template="srbench_universal", budget="compact")
    source = torch.stack([
        torch.roll(torch.linspace(0.1, 1.0, spec.num_edges), shifts=index)
        for index in range(6)
    ])
    uniform = source_key_tilt_indices(torch.ones(6), source, spec)
    assert torch.equal(uniform, torch.arange(6))
    skewed = source_key_tilt_indices(
        torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01, 0.95]), source, spec,
    )
    assert int((skewed == 5).sum()) >= 4
    assert int(skewed[5]) == 5


def test_source_key_tilt_preserves_all_positive_advantage_sources():
    spec = build_graph_spec(2, template="srbench_universal", budget="compact")
    source = sample_grammar_sources(spec, 8, torch.Generator().manual_seed(17))
    weight = torch.tensor([0.20, 0.02, 0.18, 0.02, 0.02, 0.02, 0.52, 0.02])
    assigned = source_key_tilt_indices(weight, source, spec)
    elite = weight > 1.0 / len(weight)
    assert torch.equal(assigned[elite], torch.arange(len(weight))[elite])


def test_fisher_basis_is_orthonormal_per_graph():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "add", "square"))
    batch = pack_graphs([spec, spec])
    probability = torch.full((2, spec.num_edges), 0.0)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        probability[:, begin:end] = 1.0 / (end - begin)
    sphere = probability_to_sphere(batch, probability.flatten())
    raw = torch.randn(batch.num_edges, 3)
    tangent = torch.stack([
        project_sphere_tangent(batch, sphere, raw[:, index]) for index in range(3)
    ], dim=1)
    frame = orthonormalize_fisher_basis(batch, tangent)
    for graph in range(batch.num_graphs):
        local = frame[batch.edge_graph == graph]
        gram = 4.0 * local.T @ local
        assert torch.allclose(gram, torch.eye(3), atol=3.0e-3)


def test_projected_coefficient_recovers_reward_correlated_basis_direction():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square", "add"))
    batch = pack_graphs([spec, spec, spec, spec])
    probability = sample_grammar_sources(spec, 4, torch.Generator().manual_seed(41))
    sphere = probability_to_sphere(batch, probability.flatten())
    column = project_sphere_tangent(batch, sphere, torch.randn_like(sphere))
    basis = column[:, None]
    reward = torch.tensor([-1.0, -0.5, 0.5, 1.0])
    tilt, _ = centered_reward_tilt(reward, beta=2.0)
    residual = torch.cat([
        tilt[index] * column[batch.edge_graph == index]
        for index in range(4)
    ])
    active = torch.ones(batch.num_rows, dtype=torch.bool)
    coefficient, metrics = solve_projected_coefficient(
        batch, basis, residual, active, reward, beta=2.0, ridge=1.0e-5,
    )
    assert coefficient.numel() == 1
    assert coefficient[0] > 0
    assert metrics["reward_variance"] > 0


def test_reference_public_field_and_gt_training_entry_are_separate(monkeypatch):
    assert tuple(inspect.signature(ConditionalReferenceField.forward_sphere).parameters) == (
        "self", "batch", "sphere", "context", "t",
    )
    captured = {}

    def fake_run(config, *, profile_only=False):
        captured.update(config)
        return {"status": "ok", "profile_only": profile_only}

    import semflow_sr.graph_flow.runner as runner
    monkeypatch.setattr(runner, "run_rlfm", fake_run)
    result = train_gt_reference({
        "train": {"epochs": 9, "warm_start_epochs": 0},
        "reference_stage": {"epochs": 3},
    })
    assert result["status"] == "ok"
    assert captured["train"]["epochs"] == 3
    assert captured["train"]["warm_start_epochs"] == 3
    assert captured["train"]["include_bootstrap_in_posterior"] is False
    assert captured["results_root"] == "results/graph_flow/reference"
