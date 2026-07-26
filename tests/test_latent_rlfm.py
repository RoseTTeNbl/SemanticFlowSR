from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from semflow_sr.graph_flow.data import GraphCandidate
from semflow_sr.graph_flow.experimental.latent_rlfm.core import (
    LatentEndpointBank,
    gibbs_inverse_cdf_indices,
    linear_cfm_state,
    nearest_bank_indices,
    sample_empirical_cfm_pairs,
    velocity_matching_loss,
)
from semflow_sr.graph_flow.experimental.latent_rlfm.model import (
    LatentVelocityConfig,
    LatentVelocityField,
)
from semflow_sr.graph_flow.experimental.latent_rlfm.runner import (
    _evaluate_from_config,
    collect_candidate_records,
    refine_task_token,
)
from semflow_sr.graph_flow.model import GraphTaskContext
from semflow_sr.graph_flow.spec import build_graph_spec

pytestmark = pytest.mark.legacy


def _candidate(spec, choice: int, reward: float, expression: str):
    values = tuple(choice % int(spec.row_ptr[row + 1] - spec.row_ptr[row]) for row in range(spec.num_rows))
    return GraphCandidate(
        choices=values,
        active_rows=(spec.root_row,),
        expression=expression,
        fitted_r2=reward,
        raw_r2=reward,
        energy=1.0 - reward,
        valid=True,
    )


def _bank():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    candidates = tuple(_candidate(spec, index, reward, f"c{index}") for index, reward in enumerate((-1.0, 0.0, 1.0)))
    return LatentEndpointBank(
        task_id="toy",
        cache=SimpleNamespace(x=torch.zeros(8, 1), y=torch.zeros(8)),
        spec=spec,
        candidates=candidates,
        features=torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        rewards=torch.tensor([-1.0, 0.0, 1.0]),
        provenance=("cache", "cache", "cache"),
    )


def test_empirical_cfm_pairs_use_uniform_source_and_gibbs_target():
    bank = _bank()
    pair = sample_empirical_cfm_pairs(
        bank, 6000, beta=3.0, generator=torch.Generator().manual_seed(7),
    )
    source_frequency = torch.bincount(pair.source_index, minlength=3).float() / 6000
    target_frequency = torch.bincount(pair.target_index, minlength=3).float() / 6000
    assert torch.allclose(source_frequency, torch.full((3,), 1.0 / 3.0), atol=0.025)
    assert target_frequency[2] > 0.94
    assert target_frequency[2] > target_frequency[1] > target_frequency[0]
    assert bool(((pair.transport_key >= 0.0) & (pair.transport_key < 1.0)).all())


def test_uniform_key_splits_repeated_source_atom_across_gibbs_targets():
    bank = _bank()
    repeated_source = bank.features[torch.tensor([1, 1])]
    keys = torch.tensor([0.0001, 0.9999])
    target_indices = gibbs_inverse_cdf_indices(bank.gibbs_law(3.0).weights, keys)
    assert torch.equal(repeated_source[0], repeated_source[1])
    assert int(target_indices[0]) != int(target_indices[1])
    assert not torch.equal(
        bank.features[target_indices[0]], bank.features[target_indices[1]],
    )


def test_same_latent_state_with_different_keys_changes_field_output():
    torch.manual_seed(19)
    model = LatentVelocityField(LatentVelocityConfig(
        latent_dim=2, hidden=8, probe_count=4, depth=2,
    ))
    latent = torch.tensor([[0.5, -0.25], [0.5, -0.25]])
    token = torch.zeros(2, 8)
    output = model.forward_with_token(
        latent,
        token,
        torch.full((2,), 0.4),
        transport_key=torch.tensor([0.1, 0.9]),
    )
    assert not torch.allclose(output[0], output[1])


def test_checkpoint_graph_mismatch_is_rejected_before_cache_loading():
    with pytest.raises(ValueError, match="exactly match"):
        _evaluate_from_config(
            None,
            None,
            {"graph": {"num_layers": 1}},
            {
                "graph": {"num_layers": 2},
                "latent_rlfm": {"eval": {"split": "test"}},
            },
            torch.device("cpu"),
            seed=3,
        )


def test_linear_cfm_state_and_velocity_loss_are_exact():
    source = torch.tensor([[0.0, 2.0], [1.0, -1.0]])
    target = torch.tensor([[2.0, 0.0], [3.0, 1.0]])
    state, velocity = linear_cfm_state(source, target, torch.tensor([0.25, 0.75]))
    assert torch.allclose(state[0], torch.tensor([0.5, 1.5]))
    assert torch.allclose(state[1], torch.tensor([2.5, 0.5]))
    assert torch.equal(velocity, target - source)
    assert velocity_matching_loss(velocity, velocity) == 0.0


def test_nearest_bank_decode_is_task_local_and_deterministic():
    bank = torch.tensor([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])
    latent = torch.tensor([[0.1, -0.1], [2.8, 3.1]])
    assert torch.equal(nearest_bank_indices(latent, bank), torch.tensor([0, 2]))


def test_local_task_encoder_is_point_permutation_invariant():
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(20, 3, generator=generator)
    y = x[:, 0].square() + x[:, 2]
    permutation = torch.randperm(20, generator=generator)
    model = LatentVelocityField(LatentVelocityConfig(
        latent_dim=4, hidden=12, probe_count=4, depth=2,
    ))
    first = model.encode_task(GraphTaskContext.from_tasks([x], [y], probe_count=4))
    second = model.encode_task(GraphTaskContext.from_tasks(
        [x[permutation]], [y[permutation]], probe_count=4,
    ))
    assert torch.allclose(first, second, atol=1.0e-5)


def test_candidate_collection_falls_back_to_task_cache_when_solver_bank_is_small():
    spec = build_graph_spec(1, num_layers=1, primitives=("identity", "square"))
    cache = SimpleNamespace(
        task_id="toy",
        num_vars=1,
        x=torch.linspace(-1.0, 1.0, 8)[:, None],
        y=torch.linspace(-1.0, 1.0, 8).square(),
        candidates=(
            _candidate(spec, 0, 0.2, "left"),
            _candidate(spec, 1, 0.8, "right"),
        ),
        on_policy_candidates=(),
        bootstrap_family=(),
    )
    candidates, provenance, diagnostics = collect_candidate_records(
        cache,
        spec,
        (),
        {"minimum_modes": 2, "maximum_modes": 8},
        allowed_solver_roles=("reaction_train",),
    )
    assert len(candidates) == 2
    assert provenance == ("task_candidate_cache", "task_candidate_cache")
    assert diagnostics["status"] == "supported"


def test_reward_refinement_is_task_local_and_preserves_global_model():
    bank = _bank()
    model = LatentVelocityField(LatentVelocityConfig(
        latent_dim=2, hidden=8, probe_count=4, depth=2,
    ))
    for index, parameter in enumerate(model.parameters()):
        parameter.grad = torch.full_like(parameter, float(index + 1))
    before = copy.deepcopy(model.state_dict())
    gradients_before = [parameter.grad.clone() for parameter in model.parameters()]
    flags_before = [parameter.requires_grad for parameter in model.parameters()]
    token = torch.zeros(1, 8)
    adapted, diagnostics = refine_task_token(
        model,
        bank,
        token,
        torch.tensor([0, 1, 2, 2]),
        torch.tensor([-1.0, 0.0, 1.0, 1.0]),
        {"steps": 2, "pairs": 6, "beta": 2.0, "lr": 0.02, "minimum_reward_std": 0.0},
        generator=torch.Generator().manual_seed(13),
        device=torch.device("cpu"),
    )
    assert diagnostics["attempted"]
    assert diagnostics["token_shift_norm"] > 0.0
    assert not torch.equal(adapted, token)
    assert all(torch.equal(before[key], model.state_dict()[key]) for key in before)
    assert all(
        torch.equal(expected, parameter.grad)
        for expected, parameter in zip(gradients_before, model.parameters())
    )
    assert flags_before == [parameter.requires_grad for parameter in model.parameters()]
