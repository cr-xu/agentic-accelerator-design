import pytest

from agentic_accelerator_design.agents import validate_v1_agent_types
from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import DesignRequest


def test_v1_agent_type_validation_accepts_sample_config():
    request = DesignRequest.model_validate(
        load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    )

    validate_v1_agent_types(request)


def test_v1_agent_type_validation_rejects_unimplemented_switch(sample_data):
    sample_data["agents"]["planner"]["type"] = "llm"
    request = DesignRequest.model_validate(sample_data)

    with pytest.raises(ValueError, match="Unsupported v1 agent type"):
        validate_v1_agent_types(request)


@pytest.fixture
def sample_data():
    return load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
