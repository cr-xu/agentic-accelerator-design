import pytest

from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import DesignRequest


def test_sample_request_validates():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))

    request = DesignRequest.model_validate(data)

    assert request.template.name == "fixed_fodo"
    assert set(request.variables) == {"qf_k1", "qd_k1"}
    assert request.initial_parameters == {"qf_k1": 2.0, "qd_k1": -2.0}


def test_rejects_invalid_fodo_polarity(sample_data):
    sample_data["variables"]["qd_k1"]["upper"] = 1.0

    with pytest.raises(ValueError, match="defocusing polarity"):
        DesignRequest.model_validate(sample_data)


def test_rejects_nonpositive_beta_target(sample_data):
    sample_data["target"]["beta_x_m"] = 0.0

    with pytest.raises(ValueError):
        DesignRequest.model_validate(sample_data)


@pytest.fixture
def sample_data():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    return data
