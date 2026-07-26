import itertools

import torch

from semflow_sr.graph_flow import (
    GraphTaskContext,
    build_graph_spec,
    pack_graphs,
    probability_to_sphere,
)
from semflow_sr.graph_flow.model import GraphVelocity, GraphVelocityConfig
from semflow_sr.graph_flow.executor import decode_choices, execute_hard_choice_batch
from semflow_sr.graph_flow.mainline.semantic_metric import (
    ProjectiveJLSemanticEncoder,
    ProjectiveSemanticConfig,
    SemanticMetricConfig,
    SemanticMetricEncoder,
    canonical_semantic_probe,
    correlation_semantic_distance,
)
from semflow_sr.graph_flow.mainline.semantic_refinement import (
    analytic_route_tilt_teacher,
    analytic_score_teacher,
    analytic_semantic_mirror_score,
    condition_support_on_particle,
    coherent_semantic_departure_score,
    FiniteSemanticSupport,
    SemanticProjectorConfig,
    SemanticSimplexProjector,
    finite_support_semantic_state,
    particle_route_responsibilities,
    semantic_projection_loss,
    semantic_reward_endpoint_flow,
    support_edge_consequence_features,
    support_edge_semantic_covariance,
    support_pushforward_velocity,
    trust_region_velocity,
)
from semflow_sr.graph_flow.mainline.semantic_field import (
    DirectSemanticFieldConfig,
    DirectSemanticSimplexField,
    TaskLocalEdgeAdapter,
    amortized_semantic_field_loss,
    direct_semantic_field_loss,
    hierarchical_mirror_score,
)
from semflow_sr.graph_flow.mainline.simplex_semantic_encoder import (
    SimplexSemanticEncoder,
    SimplexSemanticEncoderConfig,
)
from semflow_sr.graph_flow.mainline.latent_reference import analytic_latent_velocity
from semflow_sr.graph_flow.mainline.importance_semantic_support import (
    build_importance_semantic_support,
    importance_support_state,
)
from semflow_sr.graph_flow.mainline.semantic_coordinate import TaskSemanticCoordinate
from semflow_sr.graph_flow.mainline.latent_task_adaptation import (
    EmpiricalLatentConditionalFlow,
    refinement_bridge_coordinates,
)
from semflow_sr.graph_flow.mainline.route_mixture import (
    complete_route_log_likelihood,
    normalize_route_weights,
    particle_route_priors,
    reward_tilted_route_weights,
    route_mixture_edge_marginals,
    route_mixture_state,
)
from semflow_sr.graph_flow.mainline.route_mixture import (
    _candidate_fiber_key,
    _support_fiber_keys,
    analytic_projective_route_scores,
)
from semflow_sr.graph_flow.mainline.route_mixture import _rollout_route_particles
from semflow_sr.graph_flow.geometry import replicator_sphere_velocity, replicator_step
from semflow_sr.graph_flow.mainline.atomic_route_lift import (
    atomic_route_geodesic_step,
    atomic_route_lift,
    largest_remainder_route_quota,
)
from semflow_sr.graph_flow.spec import segment_sum, uniform_edge_prob
from semflow_sr.graph_flow.mainline.support_search import (
    _coordinate_complete_routes,
    _decoder_fiber_key,
    expand_support_by_semantic_composition,
    search_reference_support,
    semantic_diversity_select,
)
from semflow_sr.graph_flow.mainline.endpoint_population import ess_controlled_gibbs_law
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.data import evaluate_candidate
from semflow_sr.sr.ast import Expr
from semflow_sr.sr.ops import NAME_TO_ID


def _support(spec):
    sizes = [int(spec.row_ptr[row + 1] - spec.row_ptr[row]) for row in range(spec.num_rows)]
    all_choices = list(itertools.product(*[range(size) for size in sizes]))
    selected = torch.tensor([all_choices[0], all_choices[-1]], dtype=torch.long)
    active = torch.zeros(2, spec.num_rows, dtype=torch.bool)
    for index, raw in enumerate(selected.tolist()):
        active[index, list(decode_choices(spec, raw).active_rows)] = True
    return FiniteSemanticSupport(
        choices=selected,
        active_rows=active,
        embeddings=torch.tensor([[0.0, 0.0], [1.0, 0.5]]),
    )


def test_semantic_diversity_select_anchors_target_and_rejects_duplicates():
    embedding = torch.tensor([
        [1.0, 0.0],
        [0.999, 0.001],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])
    selected = semantic_diversity_select(
        embedding, count=4, cosine_threshold=0.95,
        anchor=torch.tensor([1.0, 0.0]),
    )
    assert int(selected[0]) == 0
    assert 1 not in selected.tolist()
    assert set(selected.tolist()) == {0, 2, 3}


def test_mc_local_chart_is_uniform_at_source_and_tracks_importance_ratio():
    spec = build_graph_spec(1, num_layers=2, primitives=("identity", "square"))
    support = _support(spec)
    source = uniform_edge_prob(spec).double()
    row_begin = spec.row_ptr[:-1].long()
    selected = row_begin.unsqueeze(0) + support.choices
    source_log_mass = torch.where(
        support.active_rows,
        source[selected].log(),
        torch.zeros_like(source[selected]),
    ).sum(dim=1)
    local = FiniteSemanticSupport(
        choices=support.choices,
        active_rows=support.active_rows,
        embeddings=support.embeddings.double(),
        base_log_weights=-source_log_mass,
    )
    _state, source_weight = finite_support_semantic_state(spec, source, local)
    assert torch.allclose(source_weight, torch.full_like(source_weight, 0.5), atol=1.0e-8)

    destination = source.clone()
    begin, end = int(spec.row_ptr[0]), int(spec.row_ptr[1])
    destination[begin:end] = torch.softmax(
        source[begin:end].log() + torch.linspace(-0.5, 0.5, end - begin), dim=0,
    )
    _state, destination_weight = finite_support_semantic_state(
        spec, destination, local,
    )
    destination_log_mass = torch.where(
        support.active_rows,
        destination[selected].log(),
        torch.zeros_like(destination[selected]),
    ).sum(dim=1)
    expected = torch.softmax(destination_log_mass - source_log_mass, dim=0)
    assert torch.allclose(destination_weight, expected, atol=1.0e-8)


def test_analytic_score_teacher_realizes_supported_latent_direction():
    spec = build_graph_spec(
        1, num_layers=2, primitives=("identity", "square"),
    )
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    state, before_weight = finite_support_semantic_state(
        spec, probability, support,
    )
    direction = support.embeddings[1].double() - state
    teacher = analytic_score_teacher(
        spec, probability, support, direction, ridge=1.0e-6,
    )
    cosine = torch.nn.functional.cosine_similarity(
        teacher.induced_velocity.unsqueeze(0), direction.unsqueeze(0),
    )
    assert float(cosine) > 0.999
    assert float(teacher.residual_norm / teacher.target_norm) < 1.0e-3
    stepped = torch.empty_like(probability)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        stepped[begin:end] = torch.softmax(
            probability[begin:end].log() + 0.1 * teacher.score[begin:end], dim=0,
        )
    _after_state, after_weight = finite_support_semantic_state(
        spec, stepped, support,
    )
    assert float(after_weight[1]) > float(before_weight[1])


def test_analytic_route_tilt_teacher_increases_high_reward_route_mass():
    spec = build_graph_spec(
        1, num_layers=2, primitives=("identity", "square"),
    )
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    _state, before_weight = finite_support_semantic_state(
        spec, probability, support,
    )
    teacher = analytic_route_tilt_teacher(
        spec, probability, support, torch.tensor([0.0, 1.0]), ridge=1.0e-6,
    )
    assert float(teacher.rate_cosine) > 0.999
    assert float(teacher.expected_reward_derivative) > 0.0
    assert float(teacher.route_log_rate[1]) > float(teacher.route_log_rate[0])
    stepped = torch.empty_like(probability)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        stepped[begin:end] = torch.softmax(
            probability[begin:end].log() + 0.1 * teacher.score[begin:end], dim=0,
        )
    _after_state, after_weight = finite_support_semantic_state(
        spec, stepped, support,
    )
    assert float(after_weight[1]) > float(before_weight[1])


def test_balanced_route_tilt_spreads_positive_credit_across_active_rows():
    spec = build_graph_spec(
        1, num_layers=2, primitives=("identity", "square"),
    )
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    teacher = analytic_route_tilt_teacher(
        spec, probability, support, torch.tensor([0.0, 1.0]),
        ridge=1.0e-6, balance_active_rows=True,
    )
    route = 1
    selected = []
    for row in support.active_rows[route].nonzero().flatten().tolist():
        if int(spec.row_ptr[row + 1] - spec.row_ptr[row]) <= 1:
            continue
        selected.append(
            teacher.score[int(spec.row_ptr[row]) + int(support.choices[route, row])]
        )
    assert float(torch.stack(selected).min()) > 0.0


def test_particle_route_responsibilities_separate_complete_route_basins():
    spec = build_graph_spec(
        1, num_layers=2, primitives=("identity", "square"),
    )
    support = _support(spec)
    first = uniform_edge_prob(spec).double()
    second = first.clone()
    for route, probability in ((0, first), (1, second)):
        for row in support.active_rows[route].nonzero().flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            if end - begin <= 1:
                continue
            probability[begin:end] = 0.1 / float(end - begin - 1)
            probability[begin + int(support.choices[route, row])] = 0.9
    responsibility = particle_route_responsibilities(
        spec, torch.stack([first, second]), support, temperature=0.5,
    )
    assert torch.allclose(
        responsibility.sum(dim=0), torch.ones(2, dtype=responsibility.dtype),
    )
    assert float(responsibility[0, 0]) > 0.9
    assert float(responsibility[1, 1]) > 0.9
    local = condition_support_on_particle(support, responsibility[0])
    _state, weights = finite_support_semantic_state(spec, first, local)
    assert float(weights[0]) > float(weights[1])


def test_semantic_composition_can_improve_beyond_initial_support():
    spec = build_graph_spec(
        1, num_layers=3,
        primitives=("identity", "add", "mul", "square"),
    )
    variable = Expr.var(0)
    square = Expr.op(NAME_TO_ID["square"], (variable,))
    target_expression = Expr.op(NAME_TO_ID["add"], (variable, square))
    x = torch.linspace(-1.0, 1.0, 80).unsqueeze(1)
    y = x[:, 0] + x[:, 0].square()
    candidates = []
    for expression in (variable, square):
        compiled = compile_expression(spec, expression)
        assert compiled is not None
        candidates.append(evaluate_candidate(
            decode_choices(spec, compiled.choices), spec, x, y,
        ))
    assert max(item.fitted_r2 for item in candidates) < 0.95
    expanded = expand_support_by_semantic_composition(
        spec, candidates, x, y, "cpu",
        seed_count=2, variants_per_expression=2,
        unary_names=(), binary_names=("add",),
    )
    assert expanded.expanded_best_r2 > 0.95
    assert expanded.expanded_best_r2 > expanded.initial_best_r2
    assert expanded.improving_fibers >= 1


def test_refinement_bridge_coordinates_start_at_reference_state():
    model_time = torch.tensor([0.5, 0.75, 0.9])
    bridge_time, remaining = refinement_bridge_coordinates(model_time, 0.5)
    assert remaining == 0.5
    assert torch.allclose(bridge_time, torch.tensor([0.0, 0.5, 0.8]))


def test_metric_encoder_is_affine_and_sign_invariant():
    torch.manual_seed(1)
    encoder = SemanticMetricEncoder(SemanticMetricConfig(
        max_variables=2, hidden=16, embedding_dim=8,
    )).eval()
    x = torch.randn(3, 12, 2)
    curve = torch.randn(3, 12)
    base = encoder(x, curve)
    assert torch.allclose(base, encoder(x, 3.0 * curve + 7.0), atol=1.0e-5)
    assert torch.allclose(base, encoder(x, -2.0 * curve - 4.0), atol=1.0e-5)
    distance, valid = correlation_semantic_distance(curve, -5.0 * curve + 2.0)
    assert valid.all()
    assert distance.max().item() < 1.0e-3


def test_projective_latent_uses_a_shared_canonical_probe_coordinate_system():
    probe = canonical_semantic_probe(2, 24, seed=17)
    repeated = canonical_semantic_probe(2, 24, seed=17)
    changed = canonical_semantic_probe(2, 24, seed=18)
    assert torch.equal(probe, repeated)
    assert not torch.equal(probe, changed)

    encoder = ProjectiveJLSemanticEncoder(ProjectiveSemanticConfig(
        probe_count=24, embedding_dim=32, seed=23,
    ))
    curve = probe[:, 0].square() + torch.sin(probe[:, 1])
    first = encoder(probe.unsqueeze(0), curve.unsqueeze(0))
    # Dataset row order is not part of the semantic coordinate contract: the
    # expression is always re-evaluated on the canonical ordered probe.
    second = encoder(repeated.unsqueeze(0), curve.unsqueeze(0))
    assert torch.equal(first, second)


def test_analytic_latent_velocity_tracks_the_remaining_target_displacement():
    current = torch.tensor([[0.2, -0.1], [0.0, 0.5]])
    target = torch.tensor([[0.8, 0.2], [0.4, -0.1]])
    velocity = analytic_latent_velocity(current, target, torch.tensor([0.0, 0.5]))
    assert torch.allclose(velocity[0], target[0] - current[0])
    assert torch.allclose(velocity[1], 2.0 * (target[1] - current[1]))


def test_amortized_semantic_loss_backpropagates_only_to_simplex_velocity_field():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    probability = torch.full((spec.num_edges,), 0.0)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        probability[begin:end] = 1.0 / (end - begin)
    sphere = probability_to_sphere(batch, probability)
    x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x], [x[:, 0].square()], probe_count=8)
    encoder = SimplexSemanticEncoder(SimplexSemanticEncoderConfig(
        latent_dim=4, hidden=16, probe_count=8, message_layers=1,
    ))
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(
        latent_dim=4, hidden=16, probe_count=8, message_layers=1,
        dynamics="replicator",
    ))
    encoder.requires_grad_(False)
    current = encoder(batch, sphere, context, 0.4)
    target_velocity = torch.tensor([[0.2, -0.1, 0.05, 0.15]])
    velocity = field.forward_sphere(
        batch, sphere, context, target_velocity, 0.4,
        current_semantic=current,
    )
    result = amortized_semantic_field_loss(
        encoder, batch, sphere, context, velocity, target_velocity,
        t=0.4, step_size=0.05,
    )
    result.loss.backward()
    assert any(parameter.grad is not None for parameter in field.parameters())
    assert all(parameter.grad is None for parameter in encoder.parameters())


def test_task_local_edge_adapter_is_zero_initialized_and_isolated():
    torch.manual_seed(11)
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x], [x[:, 0].square()], probe_count=8)
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(
        latent_dim=4, hidden=16, probe_count=8, message_layers=1,
        dynamics="replicator",
    ))
    adapter = TaskLocalEdgeAdapter(16)
    direction = torch.tensor([[0.2, -0.1, 0.05, 0.15]])
    base = field.forward_sphere(batch, sphere, context, direction, 0.5)
    adapted = field.forward_sphere(
        batch, sphere, context, direction, 0.5, task_adapter=adapter,
    )
    assert torch.equal(base, adapted)
    field.requires_grad_(False)
    adapted = field.forward_sphere(
        batch, sphere, context, direction, 0.5, task_adapter=adapter,
    )
    adapted.square().sum().backward()
    assert adapter.weight.grad is not None
    assert all(parameter.grad is None for parameter in field.parameters())


def test_finite_support_state_uses_complete_active_route_likelihood():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    state, weight = finite_support_semantic_state(spec, probability, support)
    masses = []
    for route in range(2):
        mass = 1.0
        for row in support.active_rows[route].nonzero().flatten().tolist():
            mass *= float(probability[int(spec.row_ptr[row]) + support.choices[route, row]])
        masses.append(mass)
    expected_weight = torch.tensor(masses, dtype=torch.float64)
    expected_weight /= expected_weight.sum()
    assert torch.allclose(weight, expected_weight)
    assert torch.allclose(state, expected_weight @ support.embeddings.double())


def test_importance_support_state_reports_normalized_ess():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    state, weight, ess = importance_support_state(spec, probability, support)
    expected_state, expected_weight = finite_support_semantic_state(
        spec, probability, support,
    )
    assert torch.allclose(state, expected_state)
    assert torch.allclose(weight, expected_weight)
    expected_ess = 1.0 / (len(weight) * expected_weight.square().sum())
    assert torch.allclose(ess, expected_ess)


def test_importance_support_keeps_required_complete_route():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    probability = uniform_edge_prob(spec)
    required = torch.tensor([[int(
        (spec.row_ptr[row + 1] - spec.row_ptr[row]) - 1
    ) for row in range(spec.num_rows)]])
    x = torch.stack([
        torch.linspace(-1.0, 1.0, 8),
        torch.linspace(1.0, -1.0, 8),
    ], dim=1)

    class Metric(torch.nn.Module):
        def forward(self, repeated_x, curves):
            return torch.stack([curves.mean(dim=1), curves.std(dim=1)], dim=1)

    coordinate = TaskSemanticCoordinate.from_observations(
        Metric(), x, x[:, 0], device="cpu",
    )
    support = build_importance_semantic_support(
        spec,
        probability.unsqueeze(0),
        coordinate,
        samples_per_proposal=1,
        generator=torch.Generator().manual_seed(1),
        device="cpu",
        required_choices=required,
    )
    required_key = _decoder_fiber_key(spec, required[0].tolist())
    retained = {
        _decoder_fiber_key(spec, choices)
        for choices in support.choices.tolist()
    }
    assert required_key in retained


def test_task_semantic_coordinate_uses_the_identical_map_for_target_and_support_atom():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
    choices = torch.zeros(spec.num_rows, dtype=torch.long)
    curve = execute_hard_choice_batch(spec, choices.unsqueeze(0), x)[0]

    class Metric(torch.nn.Module):
        def forward(self, repeated_x, curves):
            return torch.stack([curves.mean(dim=1), curves.square().mean(dim=1)], dim=1)

    coordinate = TaskSemanticCoordinate.from_observations(Metric(), x, curve, device="cpu")
    support = build_importance_semantic_support(
        spec,
        uniform_edge_prob(spec).unsqueeze(0),
        coordinate,
        samples_per_proposal=1,
        generator=torch.Generator().manual_seed(9),
        device="cpu",
        required_choices=choices.unsqueeze(0),
    )
    route = next(
        index for index, value in enumerate(support.choices)
        if torch.equal(value, choices)
    )
    assert torch.equal(support.embeddings[route], coordinate.target)


def test_decoder_fiber_key_marginalizes_inactive_rows():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "square"))
    first = [0] * spec.num_rows
    decoded = decode_choices(spec, first)
    inactive = next(
        row for row in range(spec.num_rows)
        if row not in decoded.active_rows and int(spec.row_ptr[row + 1] - spec.row_ptr[row]) > 1
    )
    second = list(first)
    second[inactive] = 1
    assert _decoder_fiber_key(spec, first) == _decoder_fiber_key(spec, second)


def test_route_consequence_keeps_edge_occurrence_mass():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    velocity = torch.tensor([0.7, -0.2], dtype=torch.float64)
    mean, weight = finite_support_semantic_state(spec, probability, support)
    feature = support_edge_consequence_features(
        spec, probability, support, velocity,
    )
    covariance = torch.zeros(spec.num_edges, 2, dtype=torch.float64)
    for route in range(len(support.choices)):
        for row in support.active_rows[route].nonzero().flatten().tolist():
            edge = int(spec.row_ptr[row]) + int(support.choices[route, row])
            covariance[edge] += weight[route] * (
                support.embeddings[route].double() - mean
            )
    expected = torch.zeros(spec.num_edges, dtype=torch.float64)
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        row_covariance = covariance[begin:end].sum(dim=0)
        logit = covariance[begin:end] - probability[begin:end, None] * row_covariance
        expected[begin:end] = logit @ velocity
    assert torch.allclose(feature[:, 0], expected, atol=1.0e-8)


def test_support_edge_covariance_matches_logit_finite_difference():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    state, _weight, covariance, _mass = support_edge_semantic_covariance(
        spec, probability, support,
    )
    row = next(
        row for row in range(spec.num_rows)
        if int(spec.row_ptr[row + 1] - spec.row_ptr[row]) > 1
    )
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    edge = begin
    row_covariance = covariance[begin:end].sum(dim=0)
    analytic = covariance[edge] - probability[edge] * row_covariance
    epsilon = 1.0e-5
    changed = probability.clone()
    logits = changed[begin:end].log()
    logits[edge - begin] += epsilon
    changed[begin:end] = torch.softmax(logits, dim=0)
    shifted, _ = finite_support_semantic_state(spec, changed, support)
    finite_difference = (shifted - state) / epsilon
    assert torch.allclose(analytic, finite_difference, atol=2.0e-5, rtol=2.0e-4)


def test_length_normalized_covariance_matches_logit_finite_difference():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "add", "square"))
    sizes = [
        int(spec.row_ptr[row + 1] - spec.row_ptr[row])
        for row in range(spec.num_rows)
    ]
    routes = []
    for raw in itertools.product(*[range(size) for size in sizes]):
        active = tuple(decode_choices(spec, raw).active_rows)
        routes.append((len(active), raw, active))
    shortest = min(routes, key=lambda item: item[0])
    longest = max(routes, key=lambda item: item[0])
    choices = torch.tensor([shortest[1], longest[1]], dtype=torch.long)
    active = torch.zeros(2, spec.num_rows, dtype=torch.bool)
    active[0, list(shortest[2])] = True
    active[1, list(longest[2])] = True
    support = FiniteSemanticSupport(
        choices=choices,
        active_rows=active,
        embeddings=torch.tensor([[0.0, 0.0], [1.0, 0.5]], dtype=torch.float64),
        length_normalize=True,
    )
    probability = uniform_edge_prob(spec).double()
    state, _weight, covariance, _mass = support_edge_semantic_covariance(
        spec, probability, support,
    )
    row = next(
        row for row in range(spec.num_rows)
        if int(spec.row_ptr[row + 1] - spec.row_ptr[row]) > 1
    )
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    edge = begin
    analytic = covariance[edge] - probability[edge] * covariance[begin:end].sum(dim=0)
    epsilon = 1.0e-5
    changed = probability.clone()
    logits = changed[begin:end].log()
    logits[edge - begin] += epsilon
    changed[begin:end] = torch.softmax(logits, dim=0)
    shifted, _ = finite_support_semantic_state(spec, changed, support)
    finite_difference = (shifted - state) / epsilon

    assert shortest[0] != longest[0]
    assert torch.allclose(analytic, finite_difference, atol=2.0e-5, rtol=2.0e-4)


def test_analytic_semantic_mirror_has_positive_pushforward_alignment():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    direction = torch.tensor([0.7, -0.2], dtype=torch.float64)
    mirror = analytic_semantic_mirror_score(
        spec, probability, support, direction,
    )
    direct = support_pushforward_velocity(
        spec, probability, mirror.probability_velocity, support,
    )
    assert torch.allclose(mirror.induced_velocity, direct, atol=1.0e-10)
    assert float(torch.dot(mirror.induced_velocity, direction)) >= -1.0e-10


def test_support_mirror_feature_uses_replicator_coordinates():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    direction = torch.tensor([0.7, -0.2], dtype=torch.float64)
    feature = support_edge_consequence_features(
        spec, probability, support, direction, include_mirror_score=True,
    )
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, probability)
    sphere_velocity = replicator_sphere_velocity(batch, sphere, feature[:, 3])
    probability_velocity = 2.0 * sphere * sphere_velocity
    induced = support_pushforward_velocity(
        spec, probability, probability_velocity, support,
    )
    mirror = analytic_semantic_mirror_score(
        spec, probability, support, direction,
    )
    assert torch.allclose(induced, mirror.induced_velocity, atol=1.0e-10)


def test_hierarchical_score_preserves_row_order_and_boosts_low_layers_early():
    spec = build_graph_spec(2, num_layers=3, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    probability = uniform_edge_prob(spec)
    score = torch.linspace(-1.0, 1.0, spec.num_edges)
    early, gain_early = hierarchical_mirror_score(
        batch, probability, score, 0.0, early_gain=1.0, lower_layer_gain=1.0,
    )
    late, gain_late = hierarchical_mirror_score(
        batch, probability, score, 1.0, early_gain=1.0, lower_layer_gain=1.0,
    )
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        assert torch.equal(early[begin:end].argsort(), score[begin:end].argsort())
        assert torch.equal(late[begin:end].argsort(), score[begin:end].argsort())
    low = (~batch.row_is_root) & (batch.row_layer == batch.row_layer[~batch.row_is_root].min())
    high = (~batch.row_is_root) & (batch.row_layer == batch.row_layer[~batch.row_is_root].max())
    assert gain_early[low].mean() > gain_early[high].mean()
    assert torch.allclose(gain_late, torch.ones_like(gain_late))


def test_hierarchical_score_does_not_promote_negligible_rows_to_unit_scale():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    probability = uniform_edge_prob(spec)
    score = torch.zeros(spec.num_edges)
    first_begin, first_end = int(spec.row_ptr[0]), int(spec.row_ptr[1])
    last_begin, last_end = int(spec.row_ptr[-2]), int(spec.row_ptr[-1])
    score[first_begin:first_end] = torch.linspace(-1.0e-7, 1.0e-7, first_end - first_begin)
    score[last_begin:last_end] = torch.linspace(-1.0, 1.0, last_end - last_begin)
    shaped, gain = hierarchical_mirror_score(
        batch, probability, score, 0.0, early_gain=0.25, lower_layer_gain=0.5,
    )
    assert shaped[first_begin:first_end].abs().max() < 1.0e-5
    assert shaped[last_begin:last_end].abs().max() > 0.1
    assert gain.max() <= 1.75 + 1.0e-6


def test_coherent_departure_selects_one_positive_aligned_complete_route():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    direction = support.embeddings[1].double() - support.embeddings[0].double()
    departure = coherent_semantic_departure_score(
        spec, probability, support, direction,
    )
    assert departure.route_index == 1
    assert departure.available
    assert departure.alignment > 0
    assert departure.route_weight > 0
    selected = departure.score.nonzero().flatten().tolist()
    expected = [
        int(spec.row_ptr[row]) + int(support.choices[1, row])
        for row in support.active_rows[1].nonzero().flatten().tolist()
    ]
    assert selected == expected


def test_coherent_departure_only_selects_currently_visible_routes():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    probability = uniform_edge_prob(spec).double()
    direction = support.embeddings[1].double() - support.embeddings[0].double()
    unrestricted = coherent_semantic_departure_score(
        spec, probability, support, direction,
    )
    minimum = float(unrestricted.route_weight) + 0.01
    restricted = coherent_semantic_departure_score(
        spec, probability, support, direction,
        minimum_route_weight=minimum,
    )
    assert restricted.route_index != unrestricted.route_index or not restricted.available
    if restricted.available:
        assert float(restricted.route_weight) >= minimum


def test_route_mixture_off_library_detection_uses_active_decoder_fiber():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    support_keys = _support_fiber_keys(support)
    for choices, active in zip(support.choices, support.active_rows):
        candidate = type("Candidate", (), {
            "choices": tuple(int(value) for value in choices.tolist()),
            "active_rows": tuple(int(row) for row in active.nonzero().flatten().tolist()),
        })()
        assert _candidate_fiber_key(candidate) in support_keys


def test_analytic_projective_route_score_prefers_target_embedding():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    score = analytic_projective_route_scores(support, support.embeddings[1])
    assert int(score.argmax()) == 1
    assert float(score[1]) > float(score[0])


def test_particle_route_priors_preserve_source_specific_complete_route_basins():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    source = uniform_edge_prob(spec).double().repeat(2, 1)
    for particle in range(2):
        for row in support.active_rows[particle].nonzero().flatten().tolist():
            begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
            source[particle, begin:end] = 0.1 / max(end - begin - 1, 1)
            source[particle, begin + int(support.choices[particle, row])] = 0.9
            source[particle, begin:end] /= source[particle, begin:end].sum()
    likelihood = complete_route_log_likelihood(spec, source, support)
    assert int(likelihood[0].argmax()) == 0
    assert int(likelihood[1].argmax()) == 1
    priors = particle_route_priors(
        spec, support, 2, source_probability=source,
        temperature=1.0, basin_mass=0.2,
    )
    assert priors.unique_basins == 2
    assert int(priors.weight[0].argmax()) == 0
    assert int(priors.weight[1].argmax()) == 1
    assert torch.allclose(priors.weight.sum(dim=1), torch.ones(2, dtype=priors.weight.dtype))


def test_particle_logit_noise_creates_reward_blind_distinct_source_laws():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    torch.manual_seed(17)
    priors = particle_route_priors(
        spec, support, 8, basin_mass=0.0, particle_logit_noise=0.5,
    )
    assert torch.unique(priors.weight.round(decimals=6), dim=0).shape[0] == 8
    assert torch.allclose(priors.weight.sum(dim=1), torch.ones(8, dtype=priors.weight.dtype))


def test_reward_tilt_keeps_particle_prior_and_increases_good_route_mass():
    base = torch.tensor([[0.8, 0.2], [0.2, 0.8]], dtype=torch.float64)
    reward = torch.tensor([0.0, 1.0], dtype=torch.float64)
    at_zero = reward_tilted_route_weights(base, reward, 0.0)
    tilted = reward_tilted_route_weights(base, reward, 2.0)
    assert torch.allclose(at_zero, base)
    assert torch.all(tilted[:, 1] > base[:, 1])
    assert not torch.allclose(tilted[0], tilted[1])


def test_particle_reward_flow_preserves_joint_support_and_increases_each_visible_elite():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    support = _support(spec)
    initial = torch.tensor([[0.85, 0.15], [0.15, 0.85]], dtype=torch.float64)
    reward = torch.tensor([0.0, 1.0], dtype=torch.float64)
    final, curves, *_ = _rollout_route_particles(
        support, initial, support.embeddings[1].double(),
        target_law="reward_gibbs", reward=reward, rollout_steps=4,
        stage={"target_ess_ratio": 0.5, "beta_max": 8.0},
        record_trajectory=True,
    )
    assert torch.allclose(final.sum(dim=1), torch.ones(2, dtype=final.dtype))
    assert torch.all(final[:, 1] >= initial[:, 1])
    assert all(curve[-1]["cosine"] > 0.99 for curve in curves)


def test_reward_search_keeps_full_data_reward_but_returns_probe_aligned_curves():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    endpoint = uniform_edge_prob(spec).unsqueeze(0)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = x[:, 0].square()
    bank = search_reference_support(
        spec, endpoint, x, y, torch.device("cpu"),
        seed=7, rounds=1, samples=8, elites=2, bank_size=4,
        semantic_x=x[:8],
    )
    assert bank.curves.shape == (len(bank.choices), 8)
    assert bank.rewards.shape == (len(bank.choices),)
    assert bank.evaluated_count > 0


def test_coordinate_route_search_changes_one_active_row_per_complete_route():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    seed = torch.zeros(spec.num_rows, dtype=torch.long)
    proposal = uniform_edge_prob(spec)
    neighbours = _coordinate_complete_routes(
        spec, seed, proposal, alternatives_per_row=2,
    )
    active = set(decode_choices(spec, seed.tolist()).active_rows)
    assert len(neighbours) > 0
    for neighbour in neighbours:
        changed = set((neighbour != seed).nonzero().flatten().tolist())
        assert len(changed) == 1
        assert changed <= active
        assert decode_choices(spec, neighbour.tolist()).expression is not None


def test_reward_gibbs_law_increases_mass_on_high_reward_complete_routes():
    reward = torch.tensor([-0.5, 0.1, 1.0, 0.8], dtype=torch.float32)
    law = ess_controlled_gibbs_law(
        reward, target_ess_ratio=0.5, beta_max=64.0,
    )
    assert law.probability[2] > 0.25
    assert law.probability[2] == law.probability.max()
    assert law.ess_ratio >= 0.5 - 1.0e-6


def test_semantic_reward_velocity_matches_gibbs_finite_difference():
    embedding = torch.tensor([
        [0.0, 0.2], [0.7, -0.1], [1.1, 0.9], [-0.4, 0.5],
    ], dtype=torch.float64)
    base = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    reward = torch.tensor([-0.2, 0.3, 1.0, 0.1], dtype=torch.float64)
    beta = 0.7
    result = semantic_reward_endpoint_flow(
        embedding, base, reward, beta=beta, beta_rate=1.0,
    )
    epsilon = 1.0e-5
    left = semantic_reward_endpoint_flow(
        embedding, base, reward, beta=beta - epsilon,
    ).mean
    right = semantic_reward_endpoint_flow(
        embedding, base, reward, beta=beta + epsilon,
    ).mean
    finite_difference = (right - left) / (2.0 * epsilon)
    assert torch.allclose(result.velocity, finite_difference, atol=1.0e-8)


def test_projector_is_y_blind_and_trust_region_is_fisher_bounded():
    torch.manual_seed(2)
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.randn(10, 2)
    context = GraphTaskContext.from_tasks([x], [torch.randn(10)], probe_count=4)
    changed = GraphTaskContext.from_tasks([x], [100.0 * torch.randn(10)], probe_count=4)
    projector = SemanticSimplexProjector(SemanticProjectorConfig(
        latent_dim=2, hidden=16, probe_count=4, message_layers=1, max_layers=3,
    ))
    # Break zero initialization while retaining deterministic y-blind comparison.
    torch.nn.init.normal_(projector.edge_head[-1].weight, std=0.01)
    semantic_velocity = torch.tensor([[0.5, -0.2]])
    first = projector.forward_sphere(batch, sphere, context, semantic_velocity, 0.5)
    second = projector.forward_sphere(batch, sphere, changed, semantic_velocity, 0.5)
    assert torch.allclose(first, second, atol=1.0e-6)
    bounded, scale = trust_region_velocity(batch, sphere, first, radius=0.05)
    norm = segment_sum(bounded.square(), batch.edge_graph, batch.num_graphs).sqrt()
    assert norm.max().item() <= 0.050001
    assert bool((scale >= 0).all() and (scale <= 1).all())


def test_projection_loss_backpropagates_without_explicit_pullback():
    torch.manual_seed(3)
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.randn(10, 2)
    context = GraphTaskContext.from_tasks([x], [torch.zeros(10)], probe_count=4)
    projector = SemanticSimplexProjector(SemanticProjectorConfig(
        latent_dim=2, hidden=16, probe_count=4, message_layers=1, max_layers=3,
    ))
    semantic_velocity = torch.tensor([[0.2, 0.1]])
    velocity = projector.forward_sphere(batch, sphere, context, semantic_velocity, 0.5)
    loss = semantic_projection_loss(
        batch, sphere, velocity, semantic_velocity, (_support(spec),),
        step_size=0.05,
    )
    loss.loss.backward()
    assert projector.edge_head[-1].weight.grad is not None
    assert projector.edge_head[-1].weight.grad.abs().sum().item() > 0.0


def test_direct_field_is_y_blind_and_product_sphere_tangent():
    torch.manual_seed(31)
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.randn(10, 2)
    first_context = GraphTaskContext.from_tasks([x], [torch.randn(10)], probe_count=4)
    second_context = GraphTaskContext.from_tasks([x], [50.0 * torch.randn(10)], probe_count=4)
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(
        latent_dim=2, hidden=16, probe_count=4, message_layers=1, max_layers=3,
    ))
    semantic_velocity = torch.tensor([[0.4, -0.3]])
    first = field.forward_sphere(batch, sphere, first_context, semantic_velocity, 0.4)
    second = field.forward_sphere(batch, sphere, second_context, semantic_velocity, 0.4)
    assert torch.allclose(first, second, atol=1.0e-6)
    radial = segment_sum(sphere * first, batch.edge_row, batch.num_rows)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1.0e-6)


def test_direct_field_reference_head_expansion_preserves_base_scores():
    reference = GraphVelocity(GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=1, max_layers=3,
        reachability_gate=False, reachability_feature=True,
    ))
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(
        latent_dim=4, hidden=16, probe_count=4, message_layers=1,
        max_layers=3, consequence_features=True,
    ))
    field.initialize_edge_head_from_reference(reference)
    edge_feature = torch.randn(7, reference.edge_head[0].in_features)
    expanded = torch.cat([
        edge_feature,
        torch.zeros(7, field.edge_head[0].in_features - edge_feature.shape[1]),
    ], dim=1)
    assert torch.allclose(
        field.edge_head(expanded), reference.edge_head(edge_feature), atol=1.0e-6,
    )


def test_direct_field_loss_trains_through_forward_semantic_motion():
    torch.manual_seed(37)
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.randn(10, 2)
    context = GraphTaskContext.from_tasks([x], [torch.randn(10)], probe_count=4)
    field = DirectSemanticSimplexField(DirectSemanticFieldConfig(
        latent_dim=2, hidden=16, probe_count=4, message_layers=1, max_layers=3,
    ))
    target = torch.tensor([[0.2, 0.1]])
    velocity = field.forward_sphere(batch, sphere, context, target, 0.5)
    result = direct_semantic_field_loss(
        batch, sphere, velocity, target, (_support(spec),),
        step_size=0.05, kinetic_weight=0.0, inactive_weight=0.0,
    )
    result.loss.backward()
    assert field.edge_head[-1].weight.grad is not None
    assert field.edge_head[-1].weight.grad.abs().sum().item() > 0.0
    assert torch.isfinite(result.induced_velocity).all()


def test_replicator_velocity_is_tangent_and_exponential_step_normalized():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    score = torch.zeros(spec.num_edges)
    for row in range(spec.num_rows):
        score[int(spec.row_ptr[row])] = 1.0
    velocity = replicator_sphere_velocity(batch, sphere, score)
    assert torch.allclose(
        segment_sum(sphere * velocity, batch.edge_row, batch.num_rows),
        torch.zeros(batch.num_rows), atol=1.0e-6,
    )
    stepped = replicator_step(batch, sphere, score, 0.5)
    assert torch.isfinite(stepped).all()
    assert torch.allclose(
        segment_sum(stepped.square(), batch.edge_row, batch.num_rows),
        torch.ones(batch.num_rows), atol=1.0e-6,
    )


def test_route_consequence_main_term_beats_zero_field():
    torch.manual_seed(4)
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    x = torch.randn(10, 2)
    context = GraphTaskContext.from_tasks([x], [torch.zeros(10)], probe_count=4)
    projector = SemanticSimplexProjector(SemanticProjectorConfig(
        latent_dim=2, hidden=16, probe_count=4, message_layers=1, max_layers=3,
        residual_fraction=0.0,
    ))
    semantic_velocity = torch.tensor([[0.2, 0.1]])
    support = _support(spec)
    velocity = projector.forward_sphere(
        batch, sphere, context, semantic_velocity, 0.5,
        semantic_supports=(support,),
    )
    analytic = semantic_projection_loss(
        batch, sphere, velocity, semantic_velocity, (support,),
        step_size=0.05, kinetic_weight=0.0,
    )
    zero = semantic_projection_loss(
        batch, sphere, torch.zeros_like(velocity), semantic_velocity, (support,),
        step_size=0.05, kinetic_weight=0.0,
    )
    assert analytic.semantic_error.item() < zero.semantic_error.item()


def test_atomic_route_quota_and_lift_keep_one_complete_route():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs([spec, spec])
    sphere = probability_to_sphere(
        batch, torch.cat([uniform_edge_prob(spec), uniform_edge_prob(spec)])
    )
    support = _support(spec)
    assignments = largest_remainder_route_quota(
        torch.tensor([0.75, 0.25]), 2, seed=9,
    )
    assert sorted(assignments.tolist()) == [0, 1]
    lifted = atomic_route_lift(
        batch, sphere, support.choices, support.active_rows, assignments,
    )
    assert torch.isfinite(lifted).all()
    assert torch.allclose(
        segment_sum(sphere * lifted, batch.edge_row, batch.num_rows),
        torch.zeros(batch.num_rows), atol=1.0e-5,
    )
    stepped = atomic_route_geodesic_step(
        batch, sphere, support.choices, support.active_rows, assignments,
        fraction=0.1,
    )
    probability_before = sphere.square()
    probability_after = stepped.square()
    row_mass = segment_sum(probability_after, batch.edge_row, batch.num_rows)
    assert torch.allclose(row_mass, torch.ones_like(row_mass), atol=1.0e-5)
    for graph, route_index in enumerate(assignments.tolist()):
        offset = graph * spec.num_edges
        active = support.active_rows[route_index]
        for row in range(spec.num_rows):
            begin = offset + int(spec.row_ptr[row])
            end = offset + int(spec.row_ptr[row + 1])
            if bool(active[row]):
                target = begin + int(support.choices[route_index, row])
                assert probability_after[target] > probability_before[target]
            else:
                assert torch.allclose(
                    probability_after[begin:end], probability_before[begin:end],
                    atol=1.0e-6,
                )


def test_empirical_latent_flow_preserves_source_dependent_modes():
    flow = EmpiricalLatentConditionalFlow(
        source=torch.tensor([[-1.0], [1.0]]),
        endpoint=torch.tensor([[-2.0], [2.0]]),
        endpoint_probability=torch.tensor([0.5, 0.5]),
        start_time=0.0,
        neighbors=1,
        bandwidth_floor=0.01,
    )
    velocity = flow.velocity(torch.tensor([[-1.5], [1.5]]), 0.5)
    assert velocity[0, 0] < 0.0
    assert velocity[1, 0] > 0.0
    assert not torch.allclose(velocity[0], velocity[1])


def test_empirical_latent_flow_reward_tilt_changes_velocity_without_route_input():
    source = torch.tensor([[0.0]])
    endpoint = torch.tensor([[-1.0], [1.0]])
    base = EmpiricalLatentConditionalFlow(
        source=source, endpoint=endpoint,
        endpoint_probability=torch.tensor([0.5, 0.5]),
        start_time=0.0, neighbors=2,
    )
    tilted = EmpiricalLatentConditionalFlow(
        source=source, endpoint=endpoint,
        endpoint_probability=torch.tensor([0.1, 0.9]),
        start_time=0.0, neighbors=2,
    )
    query = torch.tensor([[0.0]])
    base_velocity = base.velocity(query, 0.0)
    tilted_velocity = tilted.velocity(query, 0.0)
    assert abs(float(base_velocity[0, 0])) < 1.0e-6
    assert float(tilted_velocity[0, 0]) > 0.5
