import pytest

from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import DesignRequest, TargetBeta
from agentic_accelerator_design.simulation import (
    FodoSimulation,
    beta_loss,
    build_simulation_spec,
)


def test_beta_loss_is_zero_at_target():
    target = TargetBeta(beta_x_m=3.0, beta_y_m=4.0)

    assert beta_loss(3.0, 4.0, target) == 0.0


def test_build_simulation_spec_has_fodo_elements(sample_request):
    spec = build_simulation_spec(sample_request)

    assert [element["name"] for element in spec.lattice_metadata["elements"]] == [
        "D1",
        "QF",
        "D2",
        "QD",
        "D3",
    ]


def test_cheetah_evaluation_is_finite(sample_request):
    pytest.importorskip("cheetah")
    result = FodoSimulation(sample_request).evaluate(sample_request.initial_parameters)

    assert result.beta_x_m > 0
    assert result.beta_y_m > 0
    assert result.beta_loss >= 0


@pytest.fixture
def sample_request():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    return DesignRequest.model_validate(data)
