import pytest
import itertools

import torch

from semflow_sr.graph_flow import (
    GraphTaskContext,
    build_graph_spec,
    execute_hard_choice_batch,
    pack_graphs,
    probability_to_sphere,
    project_sphere_tangent,
    sphere_to_probability,
)
from semflow_sr.graph_flow.spec import segment_sum, uniform_edge_prob
from semflow_sr.graph_flow.executor import decode_choices
from semflow_sr.graph_flow.mainline.distributional_semantics import (
    DistributionalSemanticConfig,
    DistributionalSemanticEncoder,
    commutation_loss,
    minimum_fisher_horizontal_lift,
    semantic_pushforward,
    semantic_reward_tilt_velocity,
    vertical_projection,
)
from semflow_sr.graph_flow.mainline.finite_bank_lift import (
    active_route_bank_geometry,
    finite_bank_geometry,
    restrict_tangent_to_edge_support,
    route_support_compatibility,
    update_adaptive_edge_support,
)

pytestmark = pytest.mark.legacy


def _tiny_problem(feature_dim=8):
    spec = build_graph_spec(
        2, num_layers=1, primitives=("identity", "square"),
    )
    batch = pack_graphs([spec])
    x = torch.stack([
        torch.linspace(-1.0, 1.0, 6),
        torch.linspace(0.2, 1.4, 6),
    ], dim=1)
    y = x[:, 0].square() + x[:, 1]
    context = GraphTaskContext.from_tasks([x], [y], probe_count=6)
    encoder = DistributionalSemanticEncoder(DistributionalSemanticConfig(
        sample_count=32,
        feature_dim=feature_dim,
        probe_count=6,
        affine_invariant=False,
        sign_invariant=False,
        lift_damping=0.0,
    ))
    probability = uniform_edge_prob(spec)
    return spec, batch, context, encoder, probability_to_sphere(batch, probability)


def _all_choices(spec):
    sizes = [int(spec.row_ptr[row + 1] - spec.row_ptr[row]) for row in range(spec.num_rows)]
    return torch.tensor(list(itertools.product(*[range(size) for size in sizes])), dtype=torch.long)


def _choice_weights(spec, probability, choices):
    weight = torch.ones(len(choices), dtype=probability.dtype)
    for row in range(spec.num_rows):
        begin = int(spec.row_ptr[row])
        weight = weight * probability[begin + choices[:, row]]
    return weight / weight.sum()


def _sphere_retract(batch, sphere):
    positive = sphere.clamp_min(1.0e-7)
    norm = segment_sum(positive.square(), batch.edge_row, batch.num_rows).sqrt()
    return positive / norm[batch.edge_row]


def test_single_complete_dag_embedding_matches_hard_feature_map():
    spec, batch, context, encoder, sphere = _tiny_problem()
    choices = torch.zeros((1, spec.num_rows), dtype=torch.long)
    estimate = encoder.estimate_choices(batch, sphere, context, [choices])
    hard = execute_hard_choice_batch(spec, choices, context.probe_x[0, :, :2])
    expected = encoder.feature_map(hard)[0]
    assert torch.allclose(estimate.embedding[0], expected, atol=1.0e-6)


def test_distributional_semantics_is_y_blind_and_seed_deterministic():
    _spec, batch, context, encoder, sphere = _tiny_problem()
    changed = GraphTaskContext(
        probe_x=context.probe_x,
        probe_y=context.probe_y.flip(1) * 100.0,
        variable_mask=context.variable_mask,
        set_x=context.set_x,
        set_y=context.set_y.flip(1) * -50.0,
        point_mask=context.point_mask,
    )
    first = encoder(batch, sphere, context, seed=19)
    second = encoder(batch, sphere, changed, seed=19)
    assert torch.equal(first.embedding, second.embedding)
    assert torch.equal(first.jacobian_transpose, second.jacobian_transpose)
    assert torch.equal(first.sample_choices[0], second.sample_choices[0])


def test_exact_score_jacobian_matches_finite_difference():
    spec, batch, context, encoder, sphere = _tiny_problem(feature_dim=6)
    choices = _all_choices(spec)
    probability = sphere_to_probability(batch, sphere)
    weights = _choice_weights(spec, probability, choices)
    estimate = encoder.estimate_choices(
        batch, sphere, context, [choices], weights_by_graph=[weights],
    )
    generator = torch.Generator().manual_seed(23)
    direction = project_sphere_tangent(
        batch, sphere, torch.randn(sphere.shape, generator=generator),
    )
    direction = direction / direction.norm().clamp_min(1.0e-8)
    epsilon = 2.0e-4
    embeddings = []
    for sign in (-1.0, 1.0):
        perturbed = _sphere_retract(batch, sphere + sign * epsilon * direction)
        perturbed_probability = sphere_to_probability(batch, perturbed)
        perturbed_weights = _choice_weights(spec, perturbed_probability, choices)
        embeddings.append(encoder.estimate_choices(
            batch, perturbed, context, [choices], weights_by_graph=[perturbed_weights],
        ).embedding[0])
    finite_difference = (embeddings[1] - embeddings[0]) / (2.0 * epsilon)
    analytic = semantic_pushforward(
        batch, estimate.jacobian_transpose, direction,
    )[0]
    assert torch.allclose(analytic, finite_difference, atol=2.5e-3, rtol=2.5e-2)


def test_full_support_keeps_dormant_route_jacobian_nonzero():
    spec, batch, context, encoder, _sphere = _tiny_problem(feature_dim=8)
    probability = uniform_edge_prob(spec)
    # Make the root strongly prefer identity while keeping square at full support.
    rb, re = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
    probability[rb:re] = torch.tensor([0.995, 0.005])
    sphere = probability_to_sphere(batch, probability)
    choices = _all_choices(spec)
    weights = _choice_weights(spec, probability, choices)
    estimate = encoder.estimate_choices(
        batch, sphere, context, [choices], weights_by_graph=[weights],
    )
    square_node = int(spec.layer_nodes(0)[1])
    square_row = int(spec.node_arg_rows[square_node, 0])
    begin, end = int(spec.row_ptr[square_row]), int(spec.row_ptr[square_row + 1])
    assert estimate.jacobian_transpose[begin:end].norm().item() > 1.0e-5


def test_horizontal_lift_commutes_on_reachable_semantic_subspace():
    spec, batch, context, encoder, sphere = _tiny_problem(feature_dim=8)
    choices = _all_choices(spec)
    weights = _choice_weights(spec, sphere_to_probability(batch, sphere), choices)
    estimate = encoder.estimate_choices(
        batch, sphere, context, [choices], weights_by_graph=[weights],
    )
    target = torch.randn(1, encoder.feature_dim, generator=torch.Generator().manual_seed(29))
    lift = minimum_fisher_horizontal_lift(
        batch, sphere, estimate.jacobian_transpose, target, damping=0.0,
    )
    assert torch.allclose(lift.achieved_velocity, lift.reachable_target, atol=2.0e-5)
    assert lift.residual_norm.max().item() < 2.0e-5
    assert commutation_loss(
        batch, estimate.jacobian_transpose, lift.velocity, lift.reachable_target,
    ).item() < 1.0e-8
    row_radial = segment_sum(
        sphere * lift.velocity, batch.edge_row, batch.num_rows,
    )
    assert row_radial.abs().max().item() < 1.0e-6


def test_vertical_projection_removes_semantic_leakage():
    spec, batch, context, encoder, sphere = _tiny_problem(feature_dim=8)
    choices = _all_choices(spec)
    weights = _choice_weights(spec, sphere_to_probability(batch, sphere), choices)
    estimate = encoder.estimate_choices(
        batch, sphere, context, [choices], weights_by_graph=[weights],
    )
    velocity = project_sphere_tangent(
        batch, sphere, torch.randn(sphere.shape, generator=torch.Generator().manual_seed(31)),
    )
    projected = vertical_projection(
        batch, sphere, estimate.jacobian_transpose, velocity,
    )
    assert projected.semantic_leakage_before.norm().item() > 1.0e-5
    assert projected.semantic_leakage_after.norm().item() < 2.0e-5


def test_reward_tilt_is_zero_for_equal_rewards_and_points_toward_elite():
    feature = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    zero = semantic_reward_tilt_velocity([feature], [torch.ones(3)])
    assert torch.allclose(zero, torch.zeros_like(zero))
    tilted = semantic_reward_tilt_velocity([feature], [torch.tensor([2.0, 0.0, -1.0])])
    assert tilted[0, 0] > 0.0


def test_fixed_completion_bank_matches_exact_enumeration_with_importance_weights():
    spec, batch, context, encoder, sphere = _tiny_problem(feature_dim=6)
    choices = _all_choices(spec)
    proposal_log_prob = torch.full(
        (len(choices),), -torch.log(torch.tensor(float(len(choices)))),
    )
    probability = sphere_to_probability(batch, sphere)
    exact_weight = _choice_weights(spec, probability, choices)
    exact = encoder.estimate_choices(
        batch, sphere, context, [choices], weights_by_graph=[exact_weight],
    )
    bank, ess = encoder.estimate_importance_bank(
        batch, sphere, context, [choices], [proposal_log_prob],
    )
    assert torch.allclose(bank.embedding, exact.embedding, atol=1.0e-6)
    assert torch.allclose(bank.jacobian_transpose, exact.jacobian_transpose, atol=1.0e-6)
    assert ess[0].item() > 0.99


def test_packed_variable_graphs_return_shape_correct_semantics():
    specs = [
        build_graph_spec(1, num_layers=1, primitives=("identity", "square")),
        build_graph_spec(3, num_layers=1, primitives=("identity", "square")),
    ]
    batch = pack_graphs(specs)
    probability = torch.cat([uniform_edge_prob(spec) for spec in specs])
    sphere = probability_to_sphere(batch, probability)
    x1 = torch.linspace(-1.0, 1.0, 6).unsqueeze(1)
    x3 = torch.stack([x1[:, 0], x1[:, 0].square(), x1[:, 0].pow(3)], dim=1)
    context = GraphTaskContext.from_tasks(
        [x1, x3], [x1[:, 0], x3.sum(dim=1)], probe_count=6,
    )
    encoder = DistributionalSemanticEncoder(DistributionalSemanticConfig(
        sample_count=5, feature_dim=7, probe_count=6,
    ))
    estimate = encoder(batch, sphere, context, seed=37)
    assert tuple(estimate.embedding.shape) == (2, 7)
    assert tuple(estimate.jacobian_transpose.shape) == (batch.num_edges, 7)
    assert tuple(estimate.sample_choices[0].shape) == (5, specs[0].num_rows)
    assert tuple(estimate.sample_choices[1].shape) == (5, specs[1].num_rows)


def test_decoder_fiber_likelihood_marginalizes_inactive_rows():
    spec = build_graph_spec(
        2, num_layers=1, primitives=("identity", "square"),
    )
    batch = pack_graphs([spec])
    choices = _all_choices(spec)
    keys = []
    decoded = []
    for raw in choices.tolist():
        item = decode_choices(spec, raw)
        keys.append((
            repr(item.expression),
            tuple((row, raw[row]) for row in item.active_rows),
        ))
        decoded.append(item)
    ids = {}
    family = []
    representative = []
    for atom, key in enumerate(keys):
        if key not in ids:
            ids[key] = len(ids)
            representative.append(atom)
        family.append(ids[key])
    feature = torch.eye(len(ids), dtype=torch.float64)
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec).double())
    result = finite_bank_geometry(
        spec, sphere, choices,
        torch.tensor(family), feature,
    )
    probability = sphere.square()
    for index, atom in enumerate(representative):
        item = decoded[atom]
        raw = choices[atom]
        active_product = torch.ones((), dtype=probability.dtype)
        for row in item.active_rows:
            active_product *= probability[int(spec.row_ptr[row]) + raw[row]]
        assert torch.allclose(
            result.family_likelihood[index], active_product, atol=1.0e-12,
        )
        for row in range(spec.num_rows):
            if row in item.active_rows:
                continue
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            assert result.family_score[index, begin:end].abs().max().item() < 1.0e-12

    route_choice = choices[torch.tensor(representative)]
    route_active = torch.zeros(len(representative), spec.num_rows, dtype=torch.bool)
    for index, atom in enumerate(representative):
        route_active[index, list(decoded[atom].active_rows)] = True
    route = active_route_bank_geometry(
        spec, sphere, route_choice, route_active,
        torch.arange(len(representative)), feature,
    )
    assert torch.allclose(route.family_likelihood, result.family_likelihood, atol=1.0e-12)
    assert torch.allclose(route.family_score, result.family_score, atol=1.0e-12)
    assert torch.allclose(route.jacobian_transpose, result.jacobian_transpose, atol=1.0e-12)


def test_adaptive_support_uses_hysteresis_argmax_and_probability_guard():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    probability = uniform_edge_prob(spec).double()
    first = update_adaptive_edge_support(
        spec, probability, enter_probability=0.4, exit_probability=0.1,
    )
    assert first.edge_mask.any()
    changed = probability.clone()
    retained_edge = int(first.edge_mask.nonzero()[0])
    row = int(spec.edge_row[retained_edge])
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    changed[begin:end] = torch.tensor([0.85, 0.15], dtype=changed.dtype)[: end - begin]
    second = update_adaptive_edge_support(
        spec, changed, previous=first.edge_mask,
        enter_probability=0.4, exit_probability=0.1,
        velocity=torch.full_like(changed, 100.0),
        velocity_threshold=1.0, velocity_min_probability=0.2,
        max_edges_per_row=2,
    )
    assert second.edge_mask[retained_edge]
    assert not bool((second.velocity_promoted & (changed < 0.2)).any())
    for local_row in range(spec.num_rows):
        rb, re = int(spec.row_ptr[local_row]), int(spec.row_ptr[local_row + 1])
        assert second.edge_mask[rb + int(changed[rb:re].argmax())]


def test_route_compatibility_requires_all_active_choices_in_support():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    choices = _all_choices(spec)[:2]
    active = torch.ones_like(choices, dtype=torch.bool)
    support = torch.zeros(spec.num_edges, dtype=torch.bool)
    for row in range(spec.num_rows):
        support[int(spec.row_ptr[row]) + int(choices[0, row])] = True
    compatible = route_support_compatibility(spec, choices, active, support)
    assert compatible.tolist()[0] is True
    assert compatible.tolist()[1] is False


def test_support_restricted_velocity_is_tangent_and_zero_outside_support():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec).double())
    support = torch.zeros(spec.num_edges, dtype=torch.bool)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        keep = 1 if row == 0 else 2
        support[begin:min(begin + keep, end)] = True
    raw = torch.linspace(-1.0, 1.0, spec.num_edges, dtype=sphere.dtype)
    restricted = restrict_tangent_to_edge_support(spec, sphere, raw, support)
    assert restricted[~support].abs().max().item() == 0.0
    row_radial = segment_sum(sphere * restricted, batch.edge_row, batch.num_rows)
    assert row_radial.abs().max().item() < 1.0e-10
