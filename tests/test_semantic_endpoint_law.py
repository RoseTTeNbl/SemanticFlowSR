import pytest
import torch

from semflow_sr.graph_flow.mainline.semantic_endpoint_law import SemanticEndpointBank

pytestmark = pytest.mark.legacy


def test_external_bank_requires_explicit_measure_contract():
    bank = SemanticEndpointBank.from_tensors(
        torch.eye(3), torch.tensor([0.0, 1.0, 2.0]), provenance="solver",
    )
    with pytest.raises(ValueError, match="empirical_base"):
        bank.tilt(1.0)
    law = bank.tilt(1.0, empirical_base=True)
    assert law.base_measure == "solver_augmented_empirical"
    assert int(torch.argmax(law.weights)) == 2
    assert 0.0 < law.ess_ratio <= 1.0


def test_importance_correction_recovers_reference_tilt_weights():
    feature = torch.tensor([[0.0], [1.0], [2.0]])
    reward = torch.tensor([0.0, 0.5, 1.0])
    proposal = torch.tensor([0.6, 0.3, 0.1])
    reference = torch.tensor([0.2, 0.3, 0.5])
    bank = SemanticEndpointBank.from_tensors(
        feature,
        reward,
        provenance=("grammar", "reference", "solver"),
        proposal_log_prob=proposal.log(),
        reference_log_prob=reference.log(),
    )
    law = bank.tilt(0.7, max_log_weight_span=None)
    expected = reference / proposal * torch.exp(0.7 * reward)
    expected = expected / expected.sum()
    assert torch.allclose(law.weights, expected, atol=1.0e-6)
    assert law.base_measure == "importance_corrected_reference"


def test_tilt_reports_weighted_moments_and_provenance():
    bank = SemanticEndpointBank.from_tensors(
        torch.tensor([[0.0, 0.0], [2.0, 0.0]]),
        torch.tensor([0.0, 2.0]),
        provenance=("reference", "solver"),
    )
    law = bank.tilt(2.0, empirical_base=True)
    assert law.mean[0] > 1.9
    assert law.covariance.shape == (2, 2)
    assert law.provenance == ("reference", "solver")
