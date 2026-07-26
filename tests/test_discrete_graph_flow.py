from __future__ import annotations

import pytest
import torch

from semflow_sr.graph_flow.experimental.discrete_flow import (
    CompleteGraphChoices,
    ConvexPathScheduler,
    conditional_path_probabilities,
    enumerate_complete_graph_states,
    eq24_probability_velocity,
    finite_coupling_ctmc_generator,
    finite_coupling_semantic_velocity,
    exact_conditional_path_diagnostic,
    posterior_denoising_cross_entropy,
    safe_tau_leap,
    sample_conditional_path,
    semantic_generator_pushforward,
    DiscreteGraphDenoiser,
    choices_to_smoothed_probability,
)
from semflow_sr.graph_flow.mainline.semantic_endpoint_law import maximal_diagonal_coupling
from semflow_sr.graph_flow.executor import execute_hard_choice_batch
from semflow_sr.graph_flow.model import GraphTaskContext, GraphVelocityConfig
from semflow_sr.graph_flow.spec import build_graph_spec, pack_graphs, segment_sum

pytestmark = pytest.mark.legacy


def test_reward_temperature_coupling_has_exact_ctmc_and_semantic_pushforward():
    source = torch.tensor([0.5, 0.3, 0.2])
    target = torch.tensor([0.2, 0.3, 0.5])
    coupling = maximal_diagonal_coupling(source, target)
    generator = finite_coupling_ctmc_generator(coupling.matrix, source, duration=0.25)
    assert torch.allclose(generator.sum(dim=1), torch.zeros(3), atol=1.0e-6)
    assert torch.allclose(source @ generator, (target - source) / 0.25, atol=1.0e-6)
    feature = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5]])
    semantic_velocity = finite_coupling_semantic_velocity(generator, feature)
    assert torch.allclose(
        source @ semantic_velocity,
        (target @ feature - source @ feature) / 0.25,
        atol=1.0e-6,
    )


def _tiny_spec():
    return build_graph_spec(
        1, num_layers=1, primitives=("identity", "square"),
    )


def _choices(spec, offset=0):
    widths = spec.row_ptr[1:] - spec.row_ptr[:-1]
    return torch.tensor([(offset + row) % int(width) for row, width in enumerate(widths)])


def test_complete_choices_validate_local_row_alphabets():
    spec = _tiny_spec()
    state = CompleteGraphChoices(spec, _choices(spec))
    assert state.values.shape == (1, spec.num_rows)
    invalid = _choices(spec)
    invalid[0] = int(spec.row_ptr[1] - spec.row_ptr[0])
    with pytest.raises(ValueError, match="outside"):
        CompleteGraphChoices(spec, invalid)


def test_hard_choices_form_valid_smoothed_simplex_features():
    first = _tiny_spec()
    second = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs((first, second))
    choices = torch.cat([_choices(first), _choices(second)])
    probability = choices_to_smoothed_probability(batch, choices, epsilon=1.0e-3)
    assert torch.allclose(
        segment_sum(probability, batch.edge_row, batch.num_rows),
        torch.ones(batch.num_rows), atol=1.0e-6,
    )
    assert bool((probability > 0).all())


def test_discrete_denoiser_reads_full_hard_graph_and_task_condition():
    spec = build_graph_spec(2, num_layers=1, primitives=("identity", "square"))
    batch = pack_graphs((spec, spec))
    choices = torch.cat([_choices(spec, 0), _choices(spec, 1)])
    x = torch.stack([torch.linspace(-1.0, 1.0, 6), torch.linspace(0.2, 1.2, 6)], dim=1)
    context = GraphTaskContext.from_tasks(
        [x, x], [x[:, 0].square(), x[:, 1]], probe_count=6,
    )
    model = DiscreteGraphDenoiser(GraphVelocityConfig(
        hidden=16, probe_count=6, message_layers=1, max_layers=3,
    ))
    logits = model.forward_logits(batch, choices, context, 0.4)
    assert logits.shape == (batch.num_edges,)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("kind", ["linear", "quadratic", "cubic", "cosine"])
def test_convex_scheduler_has_valid_endpoints_and_nonnegative_derivative(kind):
    scheduler = ConvexPathScheduler(kind)
    assert scheduler.value(0.0).item() == pytest.approx(0.0, abs=1e-12)
    assert scheduler.value(1.0).item() == pytest.approx(1.0, abs=1e-12)
    grid = torch.linspace(0.0, 1.0, 21)
    assert bool((scheduler.derivative(grid) >= -1e-12).all())


def test_convex_path_is_row_normalized_and_sampling_respects_mask():
    spec = _tiny_spec()
    source = _choices(spec, 0)
    target = _choices(spec, 1)
    scheduler = ConvexPathScheduler("linear")
    probability = conditional_path_probabilities(spec, source, target, 0.25, scheduler)
    assert torch.allclose(
        segment_sum(probability, spec.edge_row, spec.num_rows),
        torch.ones(spec.num_rows),
    )
    held = conditional_path_probabilities(
        spec, source, target, 0.25, scheduler,
        row_mask=torch.zeros(spec.num_rows, dtype=torch.bool),
    )
    assert torch.allclose(held[spec.row_ptr[:-1] + source], torch.ones(spec.num_rows))
    mask = torch.ones(spec.num_rows, dtype=torch.bool)
    mask[0] = False
    sampled = sample_conditional_path(
        spec, source, target, 1.0, scheduler,
        row_mask=mask, generator=torch.Generator().manual_seed(7),
    )
    assert int(sampled.state.values[0, 0]) == int(source[0])
    assert torch.equal(sampled.state.values[0, 1:], target[1:])


def test_denoising_cross_entropy_uses_local_targets_and_row_mask():
    first = _tiny_spec()
    second = build_graph_spec(2, num_layers=1, primitives=("identity",))
    batch = pack_graphs((first, second))
    target = torch.zeros(batch.num_rows, dtype=torch.long)
    logits = torch.zeros(batch.num_edges)
    for row in range(batch.num_rows):
        begin, end = int(batch.row_ptr[row]), int(batch.row_ptr[row + 1])
        logits[begin] = 4.0
        if end - begin > 1:
            logits[begin + 1:end] = -4.0
    mask = torch.zeros(batch.num_rows, dtype=torch.bool)
    mask[::2] = True
    loss = posterior_denoising_cross_entropy(batch, logits, target, row_mask=mask)
    per_row = posterior_denoising_cross_entropy(
        batch, logits, target, row_mask=mask, reduction="none",
    )
    assert loss.item() < 0.01
    assert torch.count_nonzero(per_row[~mask]) == 0
    assert torch.allclose(loss, per_row[mask].mean())


def test_eq24_velocity_is_a_valid_ctmc_generator_row():
    specs = (_tiny_spec(), build_graph_spec(2, num_layers=1, primitives=("identity",)))
    batch = pack_graphs(specs)
    current = torch.zeros(batch.num_rows, dtype=torch.long)
    logits = torch.linspace(-1.0, 1.0, batch.num_edges)
    velocity = eq24_probability_velocity(
        batch, current, logits, 0.4, ConvexPathScheduler("cubic"),
    )
    assert torch.allclose(
        segment_sum(velocity, batch.edge_row, batch.num_rows),
        torch.zeros(batch.num_rows), atol=1e-6,
    )
    current_edge = batch.row_ptr[:-1] + current
    offdiag = torch.ones(batch.num_edges, dtype=torch.bool)
    offdiag[current_edge] = False
    assert bool((velocity[offdiag] >= 0).all())
    assert bool((velocity[current_edge] <= 0).all())


def test_eq24_row_mass_remains_exact_near_terminal_time():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "add", "square"))
    batch = pack_graphs((spec, spec))
    current = torch.zeros(batch.num_rows, dtype=torch.long)
    logits = torch.randn(batch.num_edges, generator=torch.Generator().manual_seed(91))
    velocity = eq24_probability_velocity(
        batch, current, logits, 0.99, ConvexPathScheduler("cubic"),
    )
    residual = segment_sum(velocity, batch.edge_row, batch.num_rows).abs()
    scale = segment_sum(velocity.abs(), batch.edge_row, batch.num_rows)
    assert float((residual / scale.clamp_min(1.0)).max()) < 1.0e-6


def test_eq24_probability_input_preserves_exact_zero_transition_rates():
    spec = _tiny_spec()
    batch = pack_graphs((spec,))
    current = _choices(spec, 0)
    target = _choices(spec, 1)
    posterior = torch.zeros(spec.num_edges)
    target_edge = spec.row_ptr[:-1] + target
    posterior[target_edge] = 1.0
    velocity = eq24_probability_velocity(
        batch, current, posterior, 0.5, ConvexPathScheduler(), posterior_is_logits=False,
    )
    current_edge = spec.row_ptr[:-1] + current
    expected_nonzero = torch.zeros(spec.num_edges, dtype=torch.bool)
    expected_nonzero[target_edge] = target != current
    expected_nonzero[current_edge] |= target != current
    assert torch.count_nonzero(velocity[~expected_nonzero]) == 0


def test_safe_tau_leap_adapts_step_and_returns_row_probabilities():
    spec = _tiny_spec()
    batch = pack_graphs((spec,))
    current = _choices(spec, 0)
    target = _choices(spec, 1)
    posterior = torch.zeros(spec.num_edges)
    posterior[spec.row_ptr[:-1] + target] = 1.0
    scheduler = ConvexPathScheduler("linear")
    velocity = eq24_probability_velocity(
        batch, current, posterior, 0.75, scheduler, posterior_is_logits=False,
    )
    result = safe_tau_leap(
        batch, current, velocity, 1.0, generator=torch.Generator().manual_seed(2),
    )
    assert 0.0 < result.step_size <= 0.25
    assert torch.allclose(
        segment_sum(result.transition_probability, batch.edge_row, batch.num_rows),
        torch.ones(batch.num_rows), atol=1e-6,
    )
    assert bool((result.transition_probability >= 0).all())


def test_semantic_generator_pushforward_matches_manual_single_jump_sum():
    spec = _tiny_spec()
    batch = pack_graphs((spec,))
    current = _choices(spec, 0)
    target = _choices(spec, 1)
    posterior = torch.zeros(spec.num_edges)
    posterior[spec.row_ptr[:-1] + target] = 1.0
    velocity = eq24_probability_velocity(
        batch, current, posterior, 0.5, ConvexPathScheduler(), posterior_is_logits=False,
    )

    weights = torch.arange(1, spec.num_rows + 1, dtype=torch.float32)

    def semantic(states):
        return torch.stack(
            [(states.float() * weights).sum(dim=1), states.float().square().sum(dim=1)], dim=1,
        )

    pushforward = semantic_generator_pushforward(spec, current, velocity, semantic)
    manual = torch.zeros(2)
    base = semantic(current.unsqueeze(0))[0]
    for row in range(spec.num_rows):
        begin, end = int(spec.row_ptr[row]), int(spec.row_ptr[row + 1])
        for action in range(end - begin):
            if action == int(current[row]):
                continue
            changed = current.clone(); changed[row] = action
            manual += velocity[begin + action] * (semantic(changed.unsqueeze(0))[0] - base)
    assert torch.allclose(pushforward, manual)


def test_semantic_generator_can_push_forward_the_shared_hard_executor():
    spec = _tiny_spec()
    batch = pack_graphs((spec,))
    current = _choices(spec, 0)
    target = _choices(spec, 1)
    posterior = torch.zeros(spec.num_edges)
    posterior[spec.row_ptr[:-1] + target] = 1.0
    velocity = eq24_probability_velocity(
        batch, current, posterior, 0.5, ConvexPathScheduler(), posterior_is_logits=False,
    )
    x = torch.linspace(-1.0, 1.0, 7).unsqueeze(1)

    def semantic(states):
        return execute_hard_choice_batch(spec, states, x)

    pushed = semantic_generator_pushforward(spec, current, velocity, semantic)
    assert pushed.shape == (7,)
    assert torch.isfinite(pushed).all()


def test_exact_tiny_state_diagnostic_satisfies_continuity_equation():
    spec = _tiny_spec()
    source = _choices(spec, 0)
    target = _choices(spec, 1)
    diagnostic = exact_conditional_path_diagnostic(
        spec, source, target, 0.37, ConvexPathScheduler("cubic"), max_states=4096,
    )
    assert diagnostic.path_mass == pytest.approx(1.0, abs=1e-10)
    assert diagnostic.derivative_mass == pytest.approx(0.0, abs=1e-10)
    assert diagnostic.generator_mass == pytest.approx(0.0, abs=1e-10)
    assert diagnostic.max_abs_residual < 1e-10
    assert diagnostic.l1_residual < 1e-9


def test_exact_enumeration_refuses_unbounded_graphs():
    spec = build_graph_spec(2, num_layers=2, primitives=("identity", "add", "mul"))
    with pytest.raises(ValueError, match="above max_states"):
        enumerate_complete_graph_states(spec, max_states=2)
