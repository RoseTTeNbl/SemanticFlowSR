from __future__ import annotations

import inspect

import pytest
from types import SimpleNamespace

import torch

from semflow_sr.graph_flow.experimental.register_dfm import (
    RegisterDFMConfig,
    RegisterDFMDenoiser,
    RegisterPathScheduler,
    RegisterProgramSpec,
    all_mask_state,
    compile_expression_to_registers,
    compile_expression_family_to_registers,
    corrupt_register_program,
    causal_frontier_mask,
    causal_state_time,
    decode_register_program,
    eq24_block_probability_velocity,
    evaluate_register_program,
    execute_register_program,
    fit_reward_tilt_adapter,
    register_denoising_cross_entropy,
    reward_tilt_weights,
    safe_register_tau_leap,
)
from semflow_sr.graph_flow.experimental.register_dfm.program import clean_slot_mask
from semflow_sr.graph_flow.experimental.register_dfm.runner import (
    compile_reward_weighted_programs,
    rollout_register_population,
)
from semflow_sr.sr.ast import eval_expr
from semflow_sr.sr.parser import parse_formula

pytestmark = pytest.mark.legacy


def _spec(blocks=6):
    return RegisterProgramSpec(
        1, blocks=blocks,
        operator_names=("identity", "add", "mul", "sin", "square"),
    )


def _compile(spec, formula="sin(x0) + x0**2"):
    expression = parse_formula(formula, ["x0"])
    compiled = compile_expression_to_registers(spec, expression)
    assert compiled is not None
    return expression, compiled


def test_register_compiler_and_executor_reproduce_ast_semantics():
    spec = _spec(7)
    expression, compiled = _compile(spec)
    decoded = decode_register_program(spec, compiled.tokens)
    assert decoded.valid
    assert decoded.operation_count >= 3
    assert compiled.event_mask.sum().item() == decoded.operation_count + 1
    x = torch.linspace(-1.5, 1.5, 19).unsqueeze(1)
    execution = execute_register_program(spec, compiled.tokens, x)
    assert execution.valid.item()
    assert torch.allclose(execution.root_values[0], eval_expr(expression, x), atol=1e-6)


def test_register_family_preserves_semantics_and_varies_commutative_prefix():
    spec = _spec(7)
    expression = parse_formula("sin(x0) + x0**2", ["x0"])
    family = compile_expression_family_to_registers(spec, expression, max_variants=8)
    assert len(family) >= 2
    assert len({tuple(map(tuple, item.tokens.tolist())) for item in family}) == len(family)
    first_ops = {int(item.tokens[0, 0]) for item in family}
    assert spec.operator_names.index("sin") in first_ops
    assert spec.operator_names.index("square") in first_ops
    x = torch.linspace(-1.0, 1.0, 17).unsqueeze(1)
    expected = eval_expr(expression, x)
    for item in family:
        execution = execute_register_program(spec, item.tokens, x)
        assert execution.valid.item()
        assert torch.allclose(execution.root_values[0], expected, atol=1e-6)


def test_leaf_expression_gets_identity_and_stop():
    spec = _spec(4)
    _, compiled = _compile(spec, "x0")
    assert int(compiled.tokens[0, 0]) == spec.operator_names.index("identity")
    assert int(compiled.tokens[1, 0]) == spec.stop_token
    assert decode_register_program(spec, compiled.tokens).valid


def test_affine_fit_is_stable_when_variable_is_constant_on_support():
    spec = _spec(4)
    _, compiled = _compile(spec, "x0")
    x = torch.zeros(12, 1)
    y = torch.linspace(-1.0, 1.0, 12)
    evaluation = evaluate_register_program(spec, compiled.tokens, x, y)
    assert evaluation.valid
    assert torch.isfinite(torch.tensor(evaluation.affine_scale))
    assert torch.isfinite(torch.tensor(evaluation.affine_bias))
    assert -1.0 <= evaluation.fitted_r2 <= 1.0


def test_slot_mask_is_batched_for_batch_size_one_and_is_arity_aware():
    spec = _spec(7)
    _, compiled = _compile(spec)
    single = clean_slot_mask(spec, compiled.tokens)
    batched = clean_slot_mask(spec, compiled.tokens.unsqueeze(0))
    repeated = clean_slot_mask(
        spec, compiled.tokens.unsqueeze(0).expand(2, -1, -1), compiled.event_mask,
    )
    assert single.shape == (spec.blocks, 3)
    assert batched.shape == (1, spec.blocks, 3)
    assert torch.equal(single, batched[0])
    assert repeated.shape == (2, spec.blocks, 3)
    assert torch.equal(repeated[0], repeated[1])
    stop = int(torch.nonzero(compiled.tokens[:, 0] == spec.stop_token)[0])
    assert single[stop].tolist() == [True, False, False]
    for block in range(stop):
        arity = spec.operator_arity(int(compiled.tokens[block, 0]))
        assert bool(single[block, 1])
        assert bool(single[block, 2]) == (arity == 2)


def test_stop_aware_corruption_masks_whole_blocks_and_preserves_suffix():
    spec = _spec(7)
    _, compiled = _compile(spec)
    scheduler = RegisterPathScheduler("linear")
    at_zero = corrupt_register_program(
        spec, compiled.tokens, 0.0, scheduler,
        generator=torch.Generator().manual_seed(3), event_mask=compiled.event_mask,
    )
    for block in torch.nonzero(compiled.event_mask, as_tuple=False).flatten().tolist():
        assert at_zero.tokens[0, block].tolist() == [spec.mask_token, spec.mask_arg, spec.mask_arg]
    suffix = ~compiled.event_mask
    assert torch.equal(at_zero.tokens[0, suffix], compiled.tokens[suffix])
    at_one = corrupt_register_program(
        spec, compiled.tokens, 1.0, scheduler,
        generator=torch.Generator().manual_seed(3), event_mask=compiled.event_mask,
    )
    assert torch.equal(at_one.tokens[0], compiled.tokens)


def test_corruption_is_a_causal_prefix_and_exposes_only_one_frontier():
    spec = _spec(7)
    _, compiled = _compile(spec, "sin(x0) + x0**2")
    corrupted = corrupt_register_program(
        spec, compiled.tokens, 0.5, RegisterPathScheduler("linear"),
        generator=torch.Generator().manual_seed(17), event_mask=compiled.event_mask,
    )
    event = compiled.event_mask
    revealed = corrupted.clean_block[0]
    frontier = corrupted.frontier_mask[0]
    revealed_indices = torch.nonzero(revealed, as_tuple=False).flatten()
    hidden_indices = torch.nonzero(event & ~revealed, as_tuple=False).flatten()
    if revealed_indices.numel() and hidden_indices.numel():
        assert int(revealed_indices.max()) < int(hidden_indices.min())
    assert int(frontier.sum()) <= 1
    if hidden_indices.numel():
        assert int(torch.nonzero(frontier, as_tuple=False)[0]) == int(hidden_indices.min())
    assert torch.equal(corrupted.tokens[0, ~event], compiled.tokens[~event])


def test_frontier_mask_advances_one_register_block_at_a_time():
    spec = _spec(5)
    _, compiled = _compile(spec, "sin(x0)")
    state = all_mask_state(spec)
    first = causal_frontier_mask(spec, state)
    assert first[0, 0]
    assert int(first.sum()) == 1
    state[0, 0] = compiled.tokens[0]
    second = causal_frontier_mask(spec, state)
    assert second[0, 1]
    assert int(second.sum()) == 1
    assert torch.isclose(
        causal_state_time(spec, state), torch.tensor([1.0 / spec.blocks]),
    ).all()


def test_explicit_stop_frontier_reveals_operations_and_masks_stop():
    spec = _spec(7)
    _, compiled = _compile(spec, "sin(x0) + x0**2")
    event_length = int(compiled.event_mask.sum())
    corrupted = corrupt_register_program(
        spec, compiled.tokens, 0.9, RegisterPathScheduler(),
        event_mask=compiled.event_mask, prefix_length=event_length - 1,
    )
    frontier = int(torch.nonzero(corrupted.frontier_mask[0], as_tuple=False)[0])
    assert frontier == event_length - 1
    assert int(compiled.tokens[frontier, 0]) == spec.stop_token
    assert bool(corrupted.clean_block[0, :frontier].all())
    assert int(corrupted.tokens[0, frontier, 0]) == spec.mask_token


def test_arity_aware_denoising_ce_batch_one_has_near_zero_perfect_loss():
    spec = _spec(7)
    _, compiled = _compile(spec)
    op = torch.full((1, spec.blocks, spec.clean_op_vocab_size), -12.0)
    arg0 = torch.full((1, spec.blocks, spec.clean_arg_vocab_size), -12.0)
    arg1 = torch.full_like(arg0, -12.0)
    for block in range(spec.blocks):
        op[0, block, compiled.tokens[block, 0]] = 12.0
        arg0[0, block, compiled.tokens[block, 1]] = 12.0
        arg1[0, block, compiled.tokens[block, 2]] = 12.0
    loss = register_denoising_cross_entropy(
        spec, op, arg0, arg1, compiled.tokens,
        event_mask=compiled.event_mask,
    )
    assert loss.total.item() < 1e-6
    expected_arguments = int(compiled.slot_mask[:, 1:].sum())
    assert loss.supervised_arguments == expected_arguments


def test_denoiser_reads_task_and_current_register_semantics():
    spec = _spec(6)
    _, compiled = _compile(spec, "square(x0)")
    cfg = RegisterDFMConfig(
        blocks=6, max_vars=2, hidden=32, point_hidden=32, embedding=16,
        transformer_layers=1, attention_heads=4,
    )
    model = RegisterDFMDenoiser(cfg, len(spec.operator_names)).eval()
    x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    state = corrupt_register_program(
        spec, compiled.tokens, 0.4, RegisterPathScheduler(),
        generator=torch.Generator().manual_seed(8),
    ).tokens
    first = model(spec, state, x, x[:, 0].square(), 0.4)
    second = model(spec, state, x, torch.sin(x[:, 0]), 0.4)
    assert first.op_logits.shape == (1, spec.blocks, spec.clean_op_vocab_size)
    assert first.arg0_logits.shape == (1, spec.blocks, spec.clean_arg_vocab_size)
    assert first.register_token.shape == (1, spec.max_registers, cfg.hidden)
    assert not torch.allclose(first.task_token, second.task_token)
    # Future registers are structurally unavailable for early arguments.
    assert bool((first.arg0_logits[0, 0, spec.available_registers(0):spec.max_registers] < -1e8).all())
    assert bool((first.arg0_logits[0, :, spec.num_vars:spec.base_registers] < -1e8).all())


def test_denoiser_shapes_are_correct_below_configured_max_variables():
    cfg = RegisterDFMConfig(
        blocks=5, max_vars=3, hidden=32, point_hidden=32, embedding=16,
        transformer_layers=1, attention_heads=4,
    )
    for num_vars in (1, 2, 3):
        spec = RegisterProgramSpec(
            num_vars, blocks=5,
            operator_names=("identity", "add", "mul", "square"),
        )
        model = RegisterDFMDenoiser(cfg, len(spec.operator_names)).eval()
        state = all_mask_state(spec)
        x = torch.randn(1, 12, num_vars)
        y = x.sum(dim=2)
        output = model(spec, state, x, y, 0.25)
        assert output.arg0_logits.shape[-1] == spec.clean_arg_vocab_size
        target = torch.empty_like(state)
        target[:, :, 0] = spec.stop_token
        target[:, :, 1:] = spec.unused_arg
        loss = register_denoising_cross_entropy(
            spec, output.op_logits, output.arg0_logits, output.arg1_logits, target,
        )
        assert torch.isfinite(loss.total)


def test_eq24_tau_leap_refreshes_only_complete_arity_valid_blocks():
    spec = _spec(5)
    state = all_mask_state(spec, 2)
    op = torch.full((2, spec.blocks, spec.clean_op_vocab_size), -20.0)
    arg0 = torch.full((2, spec.blocks, spec.clean_arg_vocab_size), -20.0)
    arg1 = torch.full_like(arg0, -20.0)
    identity = spec.operator_names.index("identity")
    op[:, :, identity] = 20.0
    arg0[:, :, 0] = 20.0
    arg1[:, :, 0] = 20.0
    result = safe_register_tau_leap(
        spec, state, op, arg0, arg1, 0.5, 0.5,
        RegisterPathScheduler("linear"),
        generator=torch.Generator().manual_seed(5),
        block_mask=torch.ones((2, spec.blocks), dtype=torch.bool),
    )
    assert result.refresh_probability > 0.999
    assert bool(result.refreshed_blocks.all())
    assert bool((result.tokens[:, :-1, 0] == identity).all())
    assert bool((result.tokens[:, -1, 0] == spec.stop_token).all())
    assert bool((result.tokens[:, :-1, 1] == 0).all())
    assert bool((result.tokens[:, :-1, 2] == spec.unused_arg).all())
    assert bool((result.tokens[:, -1, 1:] == spec.unused_arg).all())


def test_default_tau_leap_only_refreshes_the_causal_frontier():
    spec = _spec(5)
    state = all_mask_state(spec, 1)
    op = torch.full((1, spec.blocks, spec.clean_op_vocab_size), -20.0)
    arg0 = torch.full((1, spec.blocks, spec.clean_arg_vocab_size), -20.0)
    arg1 = torch.full_like(arg0, -20.0)
    identity = spec.operator_names.index("identity")
    op[:, :, identity] = 20.0
    arg0[:, :, 0] = 20.0
    result = safe_register_tau_leap(
        spec, state, op, arg0, arg1, 0.5, 0.5, RegisterPathScheduler("linear"),
        generator=torch.Generator().manual_seed(5),
    )
    assert bool(result.refreshed_blocks[0, 0])
    assert int(result.refreshed_blocks.sum()) == 1
    assert bool((result.tokens[0, 1:, 0] == spec.mask_token).all())


def test_eq24_complete_block_generator_has_nonnegative_offdiagonal_and_zero_row_sum():
    spec = _spec(5)
    state = all_mask_state(spec, 2)
    op = torch.randn(2, spec.blocks, spec.clean_op_vocab_size)
    arg0 = torch.randn(2, spec.blocks, spec.clean_arg_vocab_size)
    arg1 = torch.randn_like(arg0)
    velocity = eq24_block_probability_velocity(
        spec, state, op, arg0, arg1, 0.4, RegisterPathScheduler("cubic"),
    )
    assert bool((velocity.off_diagonal_mass >= 0).all())
    assert bool((velocity.diagonal_rate <= 0).all())
    assert torch.allclose(
        velocity.diagonal_rate + velocity.off_diagonal_mass,
        torch.zeros_like(velocity.diagonal_rate),
    )
    # MASK is not a clean endpoint category, so p_1|t(current MASK)=0.
    assert torch.count_nonzero(velocity.current_probability) == 0


def test_coherent_sampling_enforces_typed_constant_legality():
    spec = _spec(5)
    state = all_mask_state(spec)
    op = torch.full((1, spec.blocks, spec.clean_op_vocab_size), -20.0)
    arg0 = torch.full((1, spec.blocks, spec.clean_arg_vocab_size), -20.0)
    arg1 = torch.full_like(arg0, -20.0)
    identity = spec.operator_names.index("identity")
    add = spec.operator_names.index("add")
    op[:, ::2, identity] = 20.0
    op[:, 1::2, add] = 20.0
    # Deliberately make typed constants the unconstrained favorite everywhere.
    arg0[:, :, spec.num_vars] = 30.0
    arg0[:, :, 0] = 10.0
    arg1[:, :, spec.num_vars + 1] = 30.0
    result = safe_register_tau_leap(
        spec, state, op, arg0, arg1, 0.5, 0.5,
        RegisterPathScheduler("linear"),
        generator=torch.Generator().manual_seed(22),
        block_mask=torch.ones((1, spec.blocks), dtype=torch.bool),
    )
    for block in range(spec.blocks):
        token, first, second = (int(v) for v in result.tokens[0, block])
        if token == spec.stop_token:
            continue
        assert first not in (spec.num_vars, spec.num_vars + 1)
        if spec.operator_arity(token) == 1:
            assert second == spec.unused_arg
        else:
            assert second == spec.num_vars + 1


def test_reward_tilt_is_strictly_top_risk():
    weights = reward_tilt_weights(
        torch.tensor([-1.0, 0.1, 0.7, 0.9]), top_quantile=0.5, temperature=0.2,
    )
    assert weights[:2].sum().item() == 0.0
    assert weights[3] > weights[2] > 0
    assert weights.sum().item() == 1.0


def test_task_adapter_uses_rewards_without_modifying_shared_model():
    spec = _spec(5)
    _, first = _compile(spec, "x0")
    _, second = _compile(spec, "square(x0)")
    model = RegisterDFMDenoiser(RegisterDFMConfig(
        blocks=5, max_vars=1, hidden=32, point_hidden=32, embedding=16,
        transformer_layers=1, attention_heads=4,
    ), len(spec.operator_names))
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    result = fit_reward_tilt_adapter(
        model, spec, torch.stack((first.tokens, second.tokens)),
        torch.tensor([0.1, 1.0]), x, x[:, 0].square(),
        scheduler=RegisterPathScheduler(), steps=1, top_quantile=0.5, seed=4,
    )
    assert result.weights.tolist() == [0.0, 1.0]
    assert len(result.curve) == 1
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert sum(parameter.abs().sum() for parameter in result.adapter.parameters()) > 0


def test_train_reward_cache_programs_are_top_risk_weighted_not_gt_only():
    spec = _spec(6)
    candidates = [
        SimpleNamespace(valid=True, expression="x0", fitted_r2=0.2),
        SimpleNamespace(valid=True, expression="square(x0)", fitted_r2=0.95),
        SimpleNamespace(valid=True, expression="sin(x0)", fitted_r2=0.8),
        SimpleNamespace(valid=True, expression="mul(x0, x0)", fitted_r2=0.7),
    ]
    programs, weights = compile_reward_weighted_programs(
        spec, candidates, candidate_limit=4, top_quantile=0.5, temperature=0.2,
        minimum_fitted_r2=-1.0,
    )
    assert len(programs) == 2
    assert weights.shape == (2,)
    assert weights[0] > weights[1] > 0
    assert weights.sum().item() == 1.0


def test_eval_rollout_interface_has_no_gt_or_expression_argument():
    parameters = inspect.signature(rollout_register_population).parameters
    assert "gt" not in parameters
    assert "expression" not in parameters
    assert set(("x", "y", "model", "spec")).issubset(parameters)
