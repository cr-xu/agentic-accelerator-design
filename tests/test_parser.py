import json

import pytest

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import ParsedRequirements
from agentic_accelerator_design.parser import _extract_json, parse_requirements

CONFIG = LLMRuntimeConfig(
    model="provider/model",
    provider=None,
    api_key="secret",
    api_base="https://llm.example.test/v1",
)


def _valid_payload() -> dict:
    return {
        "summary": "Match a 100 MeV proton beam to beta=3m in both planes.",
        "beam": {
            "particle": "proton",
            "energy_eV": 1.0e8,
            "twiss_x": {"beta_m": 2.0, "alpha": 0.0},
            "twiss_y": {"beta_m": 2.0, "alpha": 0.0},
            "emittance_x_normalized_m_rad": 1.0e-6,
            "emittance_y_normalized_m_rad": 1.0e-6,
        },
        "target": {"beta_x_m": 3.0, "beta_y_m": 3.0},
        "lattice": {"type": "fodo"},
    }


def test_parse_requirements_returns_validated_model():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        return {"choices": [{"message": {"content": json.dumps(_valid_payload())}}]}

    reqs = parse_requirements("100 MeV proton, beta=3m", CONFIG, fake_completion)

    assert isinstance(reqs, ParsedRequirements)
    assert reqs.beam.energy_eV == 1.0e8
    assert reqs.target.beta_x_m == 3.0
    assert reqs.lattice.type == "fodo"


def test_parse_requirements_strips_markdown_fences():
    payload = json.dumps(_valid_payload())

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert reqs.beam.particle == "proton"


def test_parse_requirements_raises_on_invalid_payload():
    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": '{"summary": "missing fields"}'}}]}

    with pytest.raises(Exception):
        parse_requirements("anything", CONFIG, fake_completion)


def test_extract_json_plain_text():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_json_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_bare_fences():
    assert _extract_json('```\n{"a": 1}\n```') == {"a": 1}
