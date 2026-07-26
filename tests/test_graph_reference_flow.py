import copy
import inspect
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from semflow_sr.graph_flow import (
    GraphState,
    GraphTaskContext,
    GraphVelocity,
    GraphVelocityConfig,
    build_graph_spec,
    causal_row_progress,
    causal_sphere_bridge,
    decode_graph,
    execute_soft_graph,
    pack_graphs,
    probability_to_sphere,
    project_sphere_tangent,
    sphere_rk2_step,
    sphere_bridge,
    sphere_log_map,
    sphere_to_probability,
)
from semflow_sr.graph_flow.baselines import (
    TaskAdaptationConfig,
    adapt_task_context,
    adapt_task_velocity,
    complete_graph_posterior,
    grouped_exponential_reward_weights,
    grouped_risk_seeking_weights,
    reward_weighted_sphere_flow_loss,
    sample_complete_graph_targets,
    trace_coherent_sphere_flow_loss,
    trace_coherent_residual_sphere_flow_loss,
)
from semflow_sr.graph_flow.baselines.task_adaptation import _adaptation_times
from semflow_sr.graph_flow.runner import (
    _atomic_torch_save,
    _assign_source_keyed_family_modes,
    _merge_reference_endpoint_families,
    _reference_checkpoint_payload,
    _sample_bridge_time,
)
from semflow_sr.graph_flow.compiler import compile_expression
from semflow_sr.graph_flow.executor import state_from_choices
from semflow_sr.graph_flow.data import (
    build_task_candidate_cache,
    compile_bootstrap_candidate,
    endpoint_for_candidate,
    evaluate_candidate,
    sample_candidate_choices,
    sample_structured_candidate_choices,
    sample_sources,
)
from semflow_sr.graph_flow.spec import uniform_edge_prob
from semflow_sr.sr.ast import eval_expr
from semflow_sr.sr.parser import parse_formula
from semflow_sr.data.benchmark_loader import SRTask
from semflow_sr.graph_flow.runner import (
    DIRECT_FISHER_FM_ALGORITHM,
    RLFM_ALGORITHM,
    _algorithm_config,
    _load_or_build_caches,
    _training_step,
)
from semflow_sr.graph_flow.mainline.reference import (
    ConditionalReferenceField,
    load_reference_checkpoint,
)


def test_legacy_reference_checkpoint_prefers_model_weights_over_reference_config(tmp_path):
    config = GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=1, max_layers=4,
    )
    field = ConditionalReferenceField(config)
    with torch.no_grad():
        field.reference.edge_head[-1].bias.fill_(0.375)
    checkpoint = tmp_path / "legacy_reference.pt"
    torch.save({
        "model_config": vars(config),
        "model": field.reference.state_dict(),
        # Legacy runner payloads use this name for configuration metadata.
        "reference": {"candidate_count": 32, "endpoint_epsilon": 0.2},
    }, checkpoint)

    loaded = load_reference_checkpoint(checkpoint, "cpu")

    assert torch.equal(
        loaded.reference.edge_head[-1].bias,
        field.reference.edge_head[-1].bias,
    )


def test_support_conditioned_reference_velocity_uses_support_features():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    probability = sample_sources(
        spec, 1, torch.Generator().manual_seed(19),
    )[0]
    sphere = probability_to_sphere(batch, probability)
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
    context = GraphTaskContext.from_tasks(
        [x], [x[:, 0].square()], probe_count=4,
    )
    model = ConditionalReferenceField(GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=1, max_layers=4,
    )).eval()
    head = model.add_correction(kind="support_edge_mlp")
    head.output_gain = 1.0
    absent = torch.zeros(spec.num_edges, 5)
    directed = absent.clone()
    directed[:, 3] = torch.linspace(-1.0, 1.0, spec.num_edges)

    baseline = model.forward_sphere(
        batch, sphere, context, 0.25, correction_features=absent,
    )
    conditioned = model.forward_sphere(
        batch, sphere, context, 0.25, correction_features=directed,
    )

    assert not torch.allclose(baseline, conditioned)


def test_variable_shape_graph_rows_and_root_constraints():
    specs = [build_graph_spec(v, num_layers=3) for v in range(1, 6)]

    assert len({spec.num_edges for spec in specs}) == 5
    for spec in specs:
        root_begin, root_end = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
        root_sources = spec.edge_src[root_begin:root_end]
        assert not torch.any(root_sources < spec.base_count)
        assert set(spec.node_layer[root_sources].tolist()) == {spec.num_layers - 1}
        for node in spec.layer_nodes(0).tolist():
            primitive = int(spec.node_primitive[node])
            if primitive == -2 or int(spec.node_arg_rows[node, 1]) < 0:
                row = int(spec.node_arg_rows[node, 0])
                begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
                assert spec.num_vars not in spec.edge_src[begin:end].tolist()
                assert spec.num_vars + 1 not in spec.edge_src[begin:end].tolist()
        for layer in range(1, spec.num_layers):
            previous = set(spec.layer_nodes(layer - 1).tolist())
            for node in spec.layer_nodes(layer).tolist():
                rows = [int(v) for v in spec.node_arg_rows[node].tolist() if int(v) >= 0]
                first = rows[0]
                begin, end = int(spec.row_ptr[first]), int(spec.row_ptr[first + 1])
                assert set(spec.edge_src[begin:end].tolist()) == previous


def test_semantic_probability_threshold_ignores_only_negligible_execution_mass():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    edge_prob = sample_sources(spec, 1, torch.Generator().manual_seed(3))[0]
    row = 0
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    edge_prob[begin] = 1.0e-8
    edge_prob[begin:end] /= edge_prob[begin:end].sum()
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x], [x[:, 0].square()], probe_count=4)
    dense = execute_soft_graph(
        batch, edge_prob, context.probe_x, context.variable_mask,
    )
    sparse = execute_soft_graph(
        batch, edge_prob, context.probe_x, context.variable_mask,
        probability_threshold=1.0e-4,
    )
    assert torch.allclose(dense.root_values, sparse.root_values, atol=1.0e-5, rtol=1.0e-5)
    assert torch.isfinite(sparse.node_values).all()


def test_semantic_threshold_does_not_mask_low_probability_edge_velocity():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    edge_prob = sample_sources(spec, 1, torch.Generator().manual_seed(5))[0]
    row = next(
        row for row in range(spec.num_rows)
        if int(spec.row_ptr[row + 1] - spec.row_ptr[row]) > 1
    )
    begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
    edge_prob[begin] = 1.0e-8
    edge_prob[begin:end] /= edge_prob[begin:end].sum()
    sphere = probability_to_sphere(batch, edge_prob)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x], [torch.sin(x[:, 0])], probe_count=4)
    model = GraphVelocity(GraphVelocityConfig(
        hidden=24, probe_count=4, message_layers=1,
        semantic_probability_threshold=1.0e-4,
    ))
    velocity = model.forward_sphere(batch, sphere, context, 0.25)
    assert torch.isfinite(velocity).all()
    assert velocity[begin].abs() > 1.0e-8


def test_compiled_one_hot_soft_execution_matches_hard_expression():
    spec = build_graph_spec(1, num_layers=5)
    expr = parse_formula("x0 + x0**2 + x0**3", ["x0"])
    compiled = compile_expression(spec, expr)
    assert compiled is not None
    state = state_from_choices(spec, compiled.choices)
    decoded = decode_graph(state)
    x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
    batch = pack_graphs([spec])
    context = GraphTaskContext.from_tasks([x], [eval_expr(expr, x)], probe_count=8)
    soft = execute_soft_graph(batch, state.edge_prob, context.probe_x, context.variable_mask)

    assert torch.allclose(soft.root_values[:, 0], eval_expr(decoded.expression, x), atol=1e-5)
    assert decoded.variable_dependent
    assert decoded.active_rows[-1] == spec.root_row


def test_identical_graph_rollout_is_bitwise_deterministic():
    spec = build_graph_spec(2, num_layers=3)
    batch = pack_graphs([spec, spec])
    probability = sample_sources(spec, 2, torch.Generator().manual_seed(47))
    sphere = probability_to_sphere(batch, probability.flatten())
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1).repeat(1, 2)
    y = x[:, 0].square() + x[:, 1]
    context = GraphTaskContext.from_tasks([x, x], [y, y], probe_count=4)
    model = GraphVelocity(GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=2, max_layers=4,
    )).eval()
    encoded = model.encode_task_context(context)

    def rollout():
        state = sphere.clone()
        for step in range(4):
            state = sphere_rk2_step(
                batch,
                state,
                lambda current, tt: model.forward_sphere(
                    batch, current, encoded, tt,
                ),
                step / 4.0,
                0.25,
            )
        return sphere_to_probability(batch, state)

    assert torch.equal(rollout(), rollout())


def test_compiler_handles_shared_subexpression_nested_unary_and_internal_constant():
    spec = build_graph_spec(2, num_layers=5)
    formulas = [
        "(x0 + x1)*(x0 + x1)",
        "sin(x0 + 1)",
        "cos((x0 - x1)**2)",
    ]
    for formula in formulas:
        expr = parse_formula(formula, ["x0", "x1"])
        compiled = compile_expression(spec, expr)
        assert compiled is not None, formula
        decoded = decode_graph(state_from_choices(spec, compiled.choices))
        x = torch.randn(16, 2)
        assert torch.allclose(eval_expr(decoded.expression, x), eval_expr(expr, x), atol=1e-5), formula
    # Top-level scale/offset are intentionally delegated to affine fitting.
    affine_equivalent = parse_formula("x0 - 2", ["x0", "x1"])
    assert compile_expression(spec, affine_equivalent) is not None


def test_graph_velocity_is_tangent_and_public_interface_has_no_route_inputs():
    specs = [build_graph_spec(1, num_layers=2), build_graph_spec(3, num_layers=2)]
    batch = pack_graphs(specs)
    probs = torch.cat([uniform_edge_prob(spec) for spec in specs])
    xs = [torch.randn(12, 1), torch.randn(12, 3)]
    ys = [xs[0][:, 0] ** 2, xs[1][:, 0] + xs[1][:, 2]]
    context = GraphTaskContext.from_tasks(xs, ys, probe_count=8)
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=8, message_layers=2, max_layers=4))

    velocity = model(batch, probs, context, 0.3)
    row_sum = torch.zeros(batch.num_rows)
    row_sum.index_add_(0, batch.edge_row, velocity)
    sphere = probability_to_sphere(batch, probs)
    stepped_sphere = sphere_rk2_step(
        batch, sphere, lambda state, t: model.forward_sphere(batch, state, context, t), 0.0, 0.25,
    )
    stepped = sphere_to_probability(batch, stepped_sphere)
    mass = torch.zeros(batch.num_rows)
    mass.index_add_(0, batch.edge_row, stepped)

    assert torch.allclose(row_sum, torch.zeros_like(row_sum), atol=1e-5)
    assert torch.allclose(mass, torch.ones_like(mass), atol=1e-5)
    assert torch.all(stepped > 0)
    parameters = inspect.signature(GraphVelocity.forward).parameters
    assert "theta0" not in parameters
    assert "route" not in parameters
    assert "ground_truth" not in parameters


def test_encoded_task_context_can_expand_without_reencoding():
    x0 = torch.randn(16, 1)
    x1 = torch.randn(16, 2)
    context = GraphTaskContext.from_tasks(
        [x0, x1], [x0[:, 0].square(), x1[:, 0] + x1[:, 1]], probe_count=4,
    )
    model = GraphVelocity(GraphVelocityConfig(
        hidden=16, probe_count=4, message_layers=1, max_layers=4,
    ))
    encoded = model.encode_task_context(context)
    expanded = encoded.index_select(torch.tensor([0, 0, 1, 1]))

    assert expanded.task_token is not None
    assert expanded.variable_token is not None
    assert torch.equal(expanded.task_token[0], expanded.task_token[1])
    assert torch.equal(expanded.task_token[2], expanded.task_token[3])
    assert model.encode_task_context(expanded) is expanded


def test_structured_candidate_prior_has_nonidentity_root_and_full_depth():
    spec = build_graph_spec(2, num_layers=3)
    first = sample_structured_candidate_choices(spec, 32, torch.Generator().manual_seed(91))
    second = sample_structured_candidate_choices(spec, 32, torch.Generator().manual_seed(91))
    assert torch.equal(first, second)
    for choices in first.tolist():
        decoded = decode_graph(state_from_choices(spec, choices))
        assert int(spec.node_primitive[decoded.root_node]) != -2
        assert decoded.variable_dependent
        assert len(decoded.active_nodes) >= spec.num_layers


def test_candidate_cache_is_deterministic_and_inactive_rows_preserve_source():
    spec = build_graph_spec(1, num_layers=2)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = x[:, 0] ** 2
    first = build_task_candidate_cache("square", spec, x, y, candidate_count=8, seed=9)
    second = build_task_candidate_cache("square", spec, x, y, candidate_count=8, seed=9)
    assert [item.choices for item in first.candidates] == [item.choices for item in second.candidates]

    source = sample_sources(spec, 1, torch.Generator().manual_seed(7))[0]
    target, active = endpoint_for_candidate(spec, source, first.candidates[0])
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        if not bool(active[row]):
            assert torch.equal(target[begin:end], source[begin:end])


def test_shared_candidate_bank_choices_do_not_leak_task_randomness():
    spec = build_graph_spec(1, num_layers=2)
    generator = torch.Generator().manual_seed(123)
    bank = sample_candidate_choices(spec, 8, generator)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    square = build_task_candidate_cache(
        "square", spec, x, x[:, 0] ** 2, candidate_count=8,
        candidate_choices=bank, seed=1,
    )
    sine = build_task_candidate_cache(
        "sine", spec, x, torch.sin(x[:, 0]), candidate_count=8,
        candidate_choices=bank, seed=999,
    )

    assert [item.choices for item in square.candidates] == [item.choices for item in sine.candidates]


def test_hard_decode_always_returns_one_pruned_expression():
    spec = build_graph_spec(3, num_layers=3)
    decoded = decode_graph(GraphState(spec, uniform_edge_prob(spec)))

    assert decoded.expression is not None
    assert int(spec.node_layer[decoded.root_node]) in range(spec.num_layers)
    assert spec.root_row in decoded.active_rows
    assert len(decoded.active_nodes) <= spec.num_layers * spec.nodes_per_layer


def test_variable_permutation_preserves_graph_semantics_after_edge_permutation():
    spec = build_graph_spec(2, num_layers=4)
    first = parse_formula("x0 + x1**2", ["x0", "x1"])
    swapped = parse_formula("x1 + x0**2", ["x0", "x1"])
    compiled_first = compile_expression(spec, first)
    compiled_swapped = compile_expression(spec, swapped)
    assert compiled_first is not None and compiled_swapped is not None
    expr_first = decode_graph(state_from_choices(spec, compiled_first.choices)).expression
    expr_swapped = decode_graph(state_from_choices(spec, compiled_swapped.choices)).expression
    x = torch.randn(20, 2)

    assert torch.allclose(eval_expr(expr_first, x), eval_expr(expr_swapped, x[:, [1, 0]]), atol=1e-5)


def test_task_condition_changes_velocity_but_not_graph_shape():
    spec = build_graph_spec(2, num_layers=2)
    batch = pack_graphs([spec])
    probs = uniform_edge_prob(spec)
    x = torch.randn(16, 2)
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=8, message_layers=1, max_layers=4))
    torch.nn.init.normal_(model.edge_head[-1].weight, std=0.05)
    context_a = GraphTaskContext.from_tasks([x], [x[:, 0] + x[:, 1]], probe_count=8)
    context_b = GraphTaskContext.from_tasks([x], [torch.sin(x[:, 0])], probe_count=8)

    velocity_a = model(batch, probs, context_a, 0.5)
    velocity_b = model(batch, probs, context_b, 0.5)

    assert velocity_a.shape == velocity_b.shape == probs.shape
    assert not torch.allclose(velocity_a, velocity_b)


def test_deepset_task_token_is_point_permutation_invariant_and_cacheable():
    spec = build_graph_spec(2, num_layers=2)
    batch = pack_graphs([spec])
    probs = uniform_edge_prob(spec)
    x = torch.randn(20, 2)
    y = torch.sin(x[:, 0]) + x[:, 1].square()
    order = torch.randperm(len(y))
    context = GraphTaskContext.from_tasks([x], [y], probe_count=8)
    permuted = GraphTaskContext.from_tasks([x[order]], [y[order]], probe_count=8)
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=8, message_layers=1, max_layers=4))
    torch.nn.init.normal_(model.edge_head[-1].weight, std=0.05)

    encoded = model.encode_task_context(context)
    encoded_permuted = model.encode_task_context(permuted)
    raw_velocity = model(batch, probs, context, 0.4)
    cached_velocity = model(batch, probs, encoded, 0.4)
    encoded.task_token.sum().backward()

    assert torch.allclose(encoded.task_token, encoded_permuted.task_token, atol=1.0e-5)
    assert torch.allclose(encoded.variable_token, encoded_permuted.variable_token, atol=1.0e-5)
    assert torch.allclose(raw_velocity, cached_velocity, atol=1.0e-6)
    assert any(parameter.grad is not None for parameter in model.task_pair_encoder.parameters())


def test_variable_condition_tokens_are_permutation_equivariant():
    x = torch.randn(24, 3)
    y = torch.sin(x[:, 0]) + x[:, 2].square()
    permutation = torch.tensor([2, 0, 1])
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4))
    original = model.encode_task_context(GraphTaskContext.from_tasks([x], [y], probe_count=4))
    permuted = model.encode_task_context(
        GraphTaskContext.from_tasks([x[:, permutation]], [y], probe_count=4),
    )

    assert torch.allclose(original.task_token, permuted.task_token, atol=1.0e-5)
    assert torch.allclose(original.variable_token[:, permutation], permuted.variable_token, atol=1.0e-5)


def test_candidate_semantic_velocity_has_finite_gradients_at_zero_delta():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    probs = uniform_edge_prob(spec).requires_grad_(True)
    x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    context = GraphTaskContext.from_tasks([x], [x[:, 0] ** 2], probe_count=4)
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4))
    torch.nn.init.normal_(model.edge_head[-1].weight, std=0.05)

    model(batch, probs, context, 0.5).square().sum().backward()

    assert torch.isfinite(probs.grad).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_sphere_projection_removes_only_simplex_radial_dimension():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    sphere = probability_to_sphere(batch, uniform_edge_prob(spec))
    ambient = torch.randn_like(sphere)
    tangent = project_sphere_tangent(batch, sphere, ambient)
    radial = torch.zeros(batch.num_rows)
    radial.index_add_(0, batch.edge_row, sphere * tangent)
    stepped = sphere_rk2_step(batch, sphere, lambda _state, _t: tangent, 0.0, 0.01)
    probability = sphere_to_probability(batch, stepped)
    mass = torch.zeros(batch.num_rows)
    mass.index_add_(0, batch.edge_row, probability)

    relative_radial = radial.detach().abs().max() / tangent.detach().abs().max().clamp_min(1.0)
    assert float(relative_radial) < 1.0e-5
    assert torch.allclose(mass, torch.ones_like(mass), atol=1e-5)
    assert torch.all(probability > 0)


def test_sphere_log_map_is_tangent_and_points_to_endpoint():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    source = probability_to_sphere(batch, uniform_edge_prob(spec))
    target_prob = uniform_edge_prob(spec).clone()
    begin, end = int(spec.row_ptr[spec.root_row]), int(spec.row_ptr[spec.root_row + 1])
    target_prob[begin:end] = 0.01 / (end - begin)
    target_prob[begin] += 0.99
    target = probability_to_sphere(batch, target_prob)
    velocity = sphere_log_map(batch, source, target)
    radial = torch.zeros(batch.num_rows)
    radial.index_add_(0, batch.edge_row, source * velocity)

    assert torch.allclose(radial, torch.zeros_like(radial), atol=1e-5)
    assert velocity[begin] > 0


def test_rlfm_weights_are_group_normalized_and_reward_monotone():
    reward = torch.tensor([-1.0, 0.0, 1.0, 0.2, 0.2, 0.2])
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    weighted = grouped_exponential_reward_weights(reward, group, alpha=2.0, max_weight=20.0)
    control = grouped_exponential_reward_weights(reward, group, alpha=0.0, max_weight=20.0)

    assert torch.allclose(control, torch.ones_like(control))
    assert torch.allclose(weighted[:3].mean(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(weighted[3:].mean(), torch.tensor(1.0), atol=1e-6)
    assert weighted[2] > weighted[1] > weighted[0]


def test_risk_seeking_weights_zero_non_top_and_handle_ties():
    reward = torch.tensor([-1.0, 0.0, 0.5, 1.0, 0.2, 0.2, 0.2, 0.2])
    group = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    weights = grouped_risk_seeking_weights(reward, group, top_fraction=0.25)

    assert torch.equal(weights[:3], torch.zeros(3))
    assert weights[3] == 4.0
    assert torch.allclose(weights[4:], torch.ones(4))
    assert torch.allclose(weights[:4].mean(), torch.tensor(1.0))


def test_complete_graph_posterior_uses_full_top_set_without_block_marginals():
    reward = torch.tensor([-1.0, -0.2, 0.1, 0.6, 0.9])
    posterior = complete_graph_posterior(reward, top_fraction=0.4, temperature=0.1)
    samples = sample_complete_graph_targets(
        reward, 2, torch.Generator().manual_seed(9), top_fraction=0.4, temperature=0.1,
    )

    assert torch.equal(posterior[:3], torch.zeros(3))
    assert torch.allclose(posterior.sum(), torch.tensor(1.0))
    assert set(samples.tolist()).issubset({3, 4})
    assert len(set(samples.tolist())) == 2

    unsupported = complete_graph_posterior(reward, minimum_reward=0.95)
    empty = sample_complete_graph_targets(
        reward, 2, torch.Generator().manual_seed(9), minimum_reward=0.95,
    )
    assert torch.equal(unsupported, torch.zeros_like(unsupported))
    assert empty.numel() == 0


def test_train_only_bootstrap_compiles_one_complete_gt_dag():
    spec = build_graph_spec(2, num_layers=5)
    x = torch.randn(64, 2)
    expression = parse_formula("x0 + x1**2", ["x0", "x1"])
    y = eval_expr(expression, x)
    candidate = compile_bootstrap_candidate(spec, expression, x, y)

    assert candidate is not None
    assert candidate.valid
    assert candidate.fitted_r2 > 0.999
    assert spec.root_row in candidate.active_rows


def test_test_cache_does_not_construct_gt_bootstrap(tmp_path):
    x = np.linspace(-1.0, 1.0, 40, dtype=np.float32)[:, None]
    y = x[:, 0] ** 2
    task = SRTask("square", x, y, x, y, "x0**2", ["x0"])
    reference = {
        "candidate_count": 4,
        "shared_bank_size": 4,
        "shared_bank_seed": 7,
        "candidate_sampler": "structured",
    }
    graph = {"num_layers": 5}
    train = _load_or_build_caches(
        [task], "train", tmp_path, reference, graph, 1, allow_gt_bootstrap=True,
    )[0]
    test = _load_or_build_caches(
        [task], "test", tmp_path, reference, graph, 1, allow_gt_bootstrap=False,
    )[0]

    assert train.bootstrap_candidate is not None
    assert test.bootstrap_candidate is None


def test_algorithm_entries_reject_cross_branch_configs():
    assert _algorithm_config({"objective": {"name": "rlfm"}}, RLFM_ALGORITHM)["algorithm"] == RLFM_ALGORITHM
    direct = _algorithm_config(
        {"objective": {"name": "direct_fisher_fm"}},
        DIRECT_FISHER_FM_ALGORITHM,
    )
    assert direct["algorithm"] == DIRECT_FISHER_FM_ALGORITHM
    with pytest.raises(ValueError):
        _algorithm_config({"objective": {"name": "semantic_annealing"}}, RLFM_ALGORITHM)
    with pytest.raises(ValueError):
        _algorithm_config({"objective": {"name": "rlfm"}}, DIRECT_FISHER_FM_ALGORITHM)


def test_task_adaptation_changes_only_condition_tokens():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
    y = x[:, 0].square()
    candidates = []
    for formula in ("x0**2", "sin(x0)", "x0**3"):
        expression = parse_formula(formula, ["x0"])
        compiled = compile_expression(spec, expression)
        assert compiled is not None
        decoded = decode_graph(state_from_choices(spec, compiled.choices))
        candidates.append(evaluate_candidate(decoded, spec, x, y))
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4))
    torch.nn.init.normal_(model.edge_head[-1].weight, std=0.05)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    context, diagnostics = adapt_task_context(
        model,
        spec,
        x,
        y,
        candidates,
        probe_count=4,
        config=TaskAdaptationConfig(steps=2, sources=2, top_fraction=0.67, lr=0.02),
        device=torch.device("cpu"),
        seed=11,
    )

    assert diagnostics["skipped"] == 0.0
    assert diagnostics["task_token_shift"] > 0.0
    assert context.task_token is not None and context.variable_token is not None
    assert all(torch.equal(old, new.detach()) for old, new in zip(before, model.parameters()))


def test_velocity_adaptation_changes_only_task_local_model_copy():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
    y = x[:, 0].square()
    candidates = []
    for formula in ("x0**2", "sin(x0)", "x0**3"):
        compiled = compile_expression(spec, parse_formula(formula, ["x0"]))
        assert compiled is not None
        candidates.append(evaluate_candidate(
            decode_graph(state_from_choices(spec, compiled.choices)), spec, x, y,
        ))
    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4))
    torch.nn.init.normal_(model.edge_head[-1].weight, std=0.05)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    with torch.no_grad():
        adapted, context, diagnostics = adapt_task_velocity(
            model,
            spec,
            x,
            y,
            candidates,
            probe_count=4,
            config=TaskAdaptationConfig(
                steps=2, sources=2, top_fraction=0.67, lr=1.0e-3,
                inactive_anchor_weight=1.0,
            ),
            device=torch.device("cpu"),
            seed=13,
        )

    assert adapted is not model
    assert diagnostics["skipped"] == 0.0
    assert diagnostics["relative_parameter_shift"] > 0.0
    assert context.task_token is not None and context.variable_token is not None
    assert all(torch.equal(old, new.detach()) for old, new in zip(before, model.parameters()))
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, adapted.parameters())
    )


def test_residual_adaptation_preserves_reference_velocity_on_inactive_rows():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    active = torch.zeros(batch.num_rows, dtype=torch.bool)
    active[0] = True
    prediction = torch.zeros(batch.num_edges, requires_grad=True)
    corrected = torch.ones(batch.num_edges)
    reference = torch.full((batch.num_edges,), 0.25)

    loss, metrics = trace_coherent_residual_sphere_flow_loss(
        batch, prediction, corrected, reference, active,
        inactive_anchor_weight=1.0,
    )
    loss.backward()

    inactive_edges = ~active[batch.edge_row]
    assert torch.all(prediction.grad[inactive_edges] < 0)
    assert metrics["inactive_loss"] > 0.0


def test_adaptation_times_include_initial_rk2_query():
    assert _adaptation_times(8) == pytest.approx([index / 8 for index in range(8)])


def test_bridge_and_velocity_accept_one_time_per_packed_graph():
    spec = build_graph_spec(1, num_layers=2)
    sources = list(sample_sources(spec, 2, torch.Generator().manual_seed(19)))
    batch = pack_graphs([spec, spec])
    p0 = torch.cat(sources)
    p1 = torch.cat([sources[1], sources[0]])
    times = torch.tensor([0.125, 0.625])
    sphere, bridge_velocity = sphere_bridge(batch, p0, p1, times)

    model = GraphVelocity(GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4))
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = x[:, 0].square()
    context = GraphTaskContext.from_tasks([x, x], [y, y], probe_count=4)
    packed_velocity = model.forward_sphere(batch, sphere, context, times)

    spheres = []
    bridges = []
    velocities = []
    for index, time in enumerate(times.tolist()):
        local_batch = pack_graphs([spec])
        local_sphere, local_bridge = sphere_bridge(
            local_batch, sources[index], sources[1 - index], time,
        )
        local_context = GraphTaskContext.from_tasks([x], [y], probe_count=4)
        spheres.append(local_sphere)
        bridges.append(local_bridge)
        velocities.append(model.forward_sphere(local_batch, local_sphere, local_context, time))
    assert torch.allclose(sphere, torch.cat(spheres), atol=1.0e-6)
    assert torch.allclose(bridge_velocity, torch.cat(bridges), atol=1.0e-6)
    assert torch.allclose(packed_velocity, torch.cat(velocities), atol=1.0e-5)


def test_causal_bridge_moves_root_then_active_layers_and_holds_inactive_rows():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
    expression = parse_formula("sin(x0**2)", ["x0"])
    y = eval_expr(expression, x)
    candidate = compile_bootstrap_candidate(spec, expression, x, y)
    assert candidate is not None
    source = sample_sources(spec, 1, torch.Generator().manual_seed(31))[0]
    endpoint, active = endpoint_for_candidate(spec, source, candidate, epsilon=0.2)
    batch = pack_graphs([spec])

    source_sphere, source_velocity, source_frontier, source_progress = causal_sphere_bridge(
        batch, source, endpoint, active, 0.0, order="top_down",
    )
    assert torch.allclose(source_sphere, probability_to_sphere(batch, source), atol=1.0e-6)
    assert source_frontier[spec.root_row]
    assert int(source_frontier.sum()) == 1
    assert torch.any(source_velocity[batch.edge_row == spec.root_row].abs() > 0)
    assert torch.all(source_velocity[~source_frontier[batch.edge_row]] == 0)
    assert source_progress[spec.root_row] == 0

    layers = sorted(
        {int(spec.row_layer[row]) for row in candidate.active_rows if row != spec.root_row},
        reverse=True,
    )
    stage_count = 1 + len(layers)
    middle_t = 0.5
    progress, derivative, frontier = causal_row_progress(
        batch, active, middle_t, order="top_down",
    )
    assert progress[spec.root_row] == pytest.approx(middle_t)
    assert frontier[spec.root_row]
    assert torch.all(frontier[active & (batch.row_layer == layers[0])])
    assert derivative[spec.root_row] == pytest.approx(1.0)
    assert torch.all(derivative[frontier] >= 1.0)

    terminal_sphere, terminal_velocity, terminal_frontier, terminal_progress = causal_sphere_bridge(
        batch, source, endpoint, active, 1.0, order="top_down",
    )
    assert torch.allclose(terminal_sphere, probability_to_sphere(batch, endpoint), atol=1.0e-6)
    assert torch.all(terminal_velocity == 0)
    assert not torch.any(terminal_frontier)
    assert torch.all(terminal_progress[active] == 1)
    radial = torch.zeros(batch.num_rows)
    radial.index_add_(0, batch.edge_row, terminal_sphere * terminal_velocity)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1.0e-6)


def test_bottom_up_causal_bridge_builds_node_semantics_before_root():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
    expression = parse_formula("sin(x0**2)", ["x0"])
    y = eval_expr(expression, x)
    candidate = compile_bootstrap_candidate(spec, expression, x, y)
    assert candidate is not None
    source = sample_sources(spec, 1, torch.Generator().manual_seed(37))[0]
    endpoint, active = endpoint_for_candidate(spec, source, candidate, epsilon=0.2)
    batch = pack_graphs([spec])

    _, velocity, frontier, _ = causal_sphere_bridge(
        batch, source, endpoint, active, 0.0, order="bottom_up",
    )
    lowest = min(
        int(spec.row_layer[row]) for row in candidate.active_rows
        if row != spec.root_row
    )
    assert not frontier[spec.root_row]
    assert torch.all(frontier[active & (batch.row_layer == lowest)])
    assert torch.all(velocity[batch.edge_row == spec.root_row] == 0)

    progress, _, later_frontier = causal_row_progress(
        batch, active, 0.75, order="bottom_up",
    )
    assert later_frontier[spec.root_row]
    assert progress[spec.root_row] > 0


def test_bidirectional_causal_bridge_starts_root_and_lowest_layer_together():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
    expression = parse_formula("sin(x0**2)", ["x0"])
    y = eval_expr(expression, x)
    candidate = compile_bootstrap_candidate(spec, expression, x, y)
    assert candidate is not None
    source = sample_sources(spec, 1, torch.Generator().manual_seed(41))[0]
    endpoint, active = endpoint_for_candidate(spec, source, candidate, epsilon=0.2)
    batch = pack_graphs([spec])
    _, _, frontier, _ = causal_sphere_bridge(
        batch, source, endpoint, active, 0.0, order="bidirectional",
    )
    lowest = min(
        int(spec.row_layer[row]) for row in candidate.active_rows
        if row != spec.root_row
    )
    assert frontier[spec.root_row]
    assert torch.all(frontier[active & (batch.row_layer == lowest)])


def test_canonical_causal_reference_step_uses_one_deterministic_gt_route():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
    expression = parse_formula("sin(x0**2)", ["x0"])
    y = eval_expr(expression, x)
    cache = build_task_candidate_cache(
        "canonical", spec, x, y, candidate_count=4,
        bootstrap_expression=expression, bootstrap_family_size=4, seed=5,
    )
    assert cache.bootstrap_candidate is cache.bootstrap_family[0]

    model_cfg = GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4)
    model = GraphVelocity(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    cfg = {
        "algorithm": RLFM_ALGORITHM,
        "graph": {"num_layers": 3},
        "reference": {
            "endpoint_epsilon": 0.2,
            "training_endpoint_law": "canonical_causal",
            "training_bridge": "causal_bidirectional",
            "shared_bank_size": 4,
        },
        "train": {
            "task_microbatch_size": 1,
            "source_time_mass": 1.0,
            "low_time_mass": 0.0,
            "active_risk": "layer_balanced",
            "inactive_weight": 1.0,
            "condition_diagnostic": False,
            "grad_clip": 1.0,
        },
    }
    _, metrics = _training_step(
        model, optimizer, [cache], model_cfg, cfg, torch.device("cpu"),
        random.Random(7), sources_per_task=2, phase="gt_warm_start",
    )
    assert metrics["causal_bridge"] == 1.0
    assert metrics["causal_bidirectional"] == 1.0
    assert metrics["family_mode_count"] == 1.0
    assert metrics["sampled_family_mode_count"] == 1.0
    assert metrics["frontier_row_fraction"] > 0.0


def test_direct_fisher_fm_step_is_gt_bridge_supervision_without_reward_posterior():
    spec = build_graph_spec(1, num_layers=3)
    x = torch.linspace(-1.0, 1.0, 48).unsqueeze(1)
    expression = parse_formula("sin(x0**2)", ["x0"])
    y = eval_expr(expression, x)
    cache = build_task_candidate_cache(
        "direct_fm", spec, x, y, candidate_count=4,
        bootstrap_expression=expression, bootstrap_family_size=4, seed=17,
    )
    model_cfg = GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4)
    model = GraphVelocity(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    cfg = {
        "algorithm": DIRECT_FISHER_FM_ALGORITHM,
        "graph": {"num_layers": 3},
        "reference": {
            "endpoint_epsilon": 0.2,
            "training_endpoint_law": "canonical_causal",
            "training_bridge": "fisher_geodesic",
            "shared_bank_size": 4,
        },
        "train": {
            "task_microbatch_size": 1,
            "source_time_mass": 1.0,
            "low_time_mass": 0.0,
            "active_risk": "layer_balanced",
            "inactive_weight": 1.0,
            "condition_diagnostic": False,
            "grad_clip": 1.0,
        },
    }
    loss, metrics = _training_step(
        model, optimizer, [cache], model_cfg, cfg, torch.device("cpu"),
        random.Random(19), sources_per_task=2, phase="gt_warm_start",
    )
    assert np.isfinite(loss)
    assert metrics["bootstrap_target_fraction"] == 1.0
    assert metrics["complete_posterior_target"] == 0.0
    assert metrics["sample_success_rate"] == 1.0


def test_stratified_bridge_time_cycles_through_source_and_full_trajectory():
    config = {
        "time_strata": [[0.0, 0.0], [0.1, 0.2], [0.7, 0.9]],
    }
    rng = random.Random(11)
    values = []
    for step in range(6):
        config["_current_step"] = step
        values.append(_sample_bridge_time(rng, config))
    assert values[0] == 0.0 and values[3] == 0.0
    assert 0.1 <= values[1] <= 0.2 and 0.1 <= values[4] <= 0.2
    assert 0.7 <= values[2] <= 0.9 and 0.7 <= values[5] <= 0.9



def test_reward_weighted_flow_loss_uses_one_detached_weight_per_graph():
    specs = [build_graph_spec(1, num_layers=2), build_graph_spec(1, num_layers=2)]
    batch = pack_graphs(specs)
    prediction = torch.zeros(batch.num_edges, requires_grad=True)
    target = torch.ones(batch.num_edges)
    active = torch.ones(batch.num_rows, dtype=torch.bool)
    weights = torch.tensor([0.0, 2.0], requires_grad=True)
    loss, metrics = reward_weighted_sphere_flow_loss(
        batch, prediction, target, active, weights, inactive_weight=0.0,
    )
    loss.backward()

    first_end = int(batch.graph_edge_ptr[1])
    assert torch.allclose(prediction.grad[:first_end], torch.zeros_like(prediction.grad[:first_end]))
    assert torch.any(prediction.grad[first_end:] != 0)
    assert weights.grad is None
    assert metrics["reward_weight_mean"] == 1.0


def test_trace_coherent_flow_loss_focuses_the_weakest_active_row():
    spec = build_graph_spec(1, num_layers=2)
    batch = pack_graphs([spec])
    prediction = torch.zeros(batch.num_edges, requires_grad=True)
    target = torch.zeros(batch.num_edges)
    active = torch.zeros(batch.num_rows, dtype=torch.bool)
    active[:2] = True
    row0 = torch.nonzero(batch.edge_row == 0, as_tuple=False).flatten()[0]
    row1 = torch.nonzero(batch.edge_row == 1, as_tuple=False).flatten()[0]
    with torch.no_grad():
        prediction[row0] = 1.0
        prediction[row1] = 0.2

    loss, metrics = trace_coherent_sphere_flow_loss(
        batch, prediction, target, active, risk_temperature=0.1, inactive_weight=0.0,
    )
    loss.backward()

    assert metrics["worst_active_row_loss"] == 1.0
    assert prediction.grad[row0].abs() > prediction.grad[row1].abs()


def test_rlfm_task_microbatch_matches_full_batch_update():
    spec = build_graph_spec(1, num_layers=2)
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
    caches = [
        build_task_candidate_cache("square", spec, x, x[:, 0].square(), candidate_count=4, seed=1),
        build_task_candidate_cache("sine", spec, x, torch.sin(x[:, 0]), candidate_count=4, seed=2),
    ]
    model_cfg = GraphVelocityConfig(hidden=24, probe_count=4, message_layers=1, max_layers=4)
    full_model = GraphVelocity(model_cfg)
    micro_model = copy.deepcopy(full_model)
    full_optimizer = torch.optim.AdamW(full_model.parameters(), lr=1.0e-3)
    micro_optimizer = torch.optim.AdamW(micro_model.parameters(), lr=1.0e-3)
    base_cfg = {
        "algorithm": RLFM_ALGORITHM,
        "graph": {"num_layers": 2},
        "reference": {"endpoint_epsilon": 0.1},
        "train": {
            "reward_alpha": 2.0,
            "reward_weight_max": 20.0,
            "inactive_weight": 1.0,
            "active_risk": "trace",
            "trace_risk_temperature": 0.1,
            "target_mode": "complete_posterior",
            "posterior_top_fraction": 0.5,
            "posterior_temperature": 0.1,
            "grad_clip": 1.0e9,
        },
    }
    full_cfg = copy.deepcopy(base_cfg)
    micro_cfg = copy.deepcopy(base_cfg)
    full_cfg["train"]["task_microbatch_size"] = 2
    micro_cfg["train"]["task_microbatch_size"] = 1

    full_loss, _ = _training_step(
        full_model, full_optimizer, caches, model_cfg, full_cfg, torch.device("cpu"),
        random.Random(123), sources_per_task=2,
    )
    micro_loss, _ = _training_step(
        micro_model, micro_optimizer, caches, model_cfg, micro_cfg, torch.device("cpu"),
        random.Random(123), sources_per_task=2,
    )

    assert abs(full_loss - micro_loss) < 1.0e-6
    for full, micro in zip(full_model.parameters(), micro_model.parameters()):
        # Packed scatter reductions accumulate in a different floating-point
        # order after task microbatching. The scalar objective is required to
        # match exactly above; optimizer parameters are numerically equivalent.
        assert torch.allclose(full, micro, atol=1.0e-5, rtol=1.0e-4)


def test_reference_epoch_checkpoint_contains_resume_state(tmp_path: Path):
    model_cfg = GraphVelocityConfig(hidden=8, probe_count=4, message_layers=1)
    model = GraphVelocity(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    cfg = {
        "graph": {"num_layers": 2},
        "reference": {"training_endpoint_law": "family_marginal"},
        "train": {"warm_start_epochs": 2},
        "objective": {"name": "rlfm"},
    }
    payload = _reference_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        model_cfg=model_cfg,
        cfg=cfg,
        objective_name=RLFM_ALGORITHM,
        cache_cfg=cfg["reference"],
        run_tag="checkpoint_test",
        initial_checkpoint="",
        epoch=3,
        curve=[{"epoch": 3, "relative_fisher_loss": 0.4}],
    )
    path = tmp_path / "checkpoints" / "epoch_003.pt"
    _atomic_torch_save(payload, path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    assert restored["epoch"] == 3
    assert "optimizer" in restored
    assert restored["train_curve"][-1]["relative_fisher_loss"] == 0.4
    assert not path.with_suffix(".pt.tmp").exists()


def test_source_keyed_family_assignment_is_deterministic_and_multibasin():
    spec = build_graph_spec(2, num_layers=2)
    sources = sample_sources(spec, 32, torch.Generator().manual_seed(17))
    family = tuple(
        type("Candidate", (), {"fitted_r2": 1.0, "name": str(index)})()
        for index in range(3)
    )
    first, probability = _assign_source_keyed_family_modes(family, sources, spec)
    second, _ = _assign_source_keyed_family_modes(family, sources, spec)
    assert [item.name for item in first] == [item.name for item in second]
    assert len({item.name for item in first}) >= 2
    assert torch.allclose(probability, torch.full((3,), 1.0 / 3, dtype=torch.float64))


def test_reference_endpoint_merge_keeps_anchors_and_deduplicates_routes():
    def candidate(name, choice):
        return type("Candidate", (), {
            "name": name,
            "active_rows": (0, 1),
            "choices": (choice, choice),
        })()

    anchor = candidate("anchor", 0)
    duplicate_expansion = candidate("duplicate", 0)
    novel_expansion = candidate("novel", 1)
    merged = _merge_reference_endpoint_families(
        (anchor,), (duplicate_expansion, novel_expansion), maximum_modes=4,
    )
    assert [item.name for item in merged] == ["anchor", "novel"]


def test_reference_endpoint_merge_accepts_single_anchor_family():
    anchor = type("Candidate", (), {
        "active_rows": (0,), "choices": (0,), "name": "anchor",
    })()
    assert _merge_reference_endpoint_families(
        (anchor,), (), maximum_modes=6,
    ) == (anchor,)
