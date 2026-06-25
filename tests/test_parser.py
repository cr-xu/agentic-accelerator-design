import json

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import ParsedRequirements
from agentic_accelerator_design.parser import (
    _extract_json,
    infer_lattice_topology,
    parse_requirements,
)
from agentic_accelerator_design.server import _format_validation_error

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
        "objective": "match_target_twiss",
        "notes": {"lattice": "fodo cell"},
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
    assert reqs.notes.lattice == "fodo cell"


def test_parse_requirements_threads_optimization_budget():
    payload = _valid_payload()
    payload["optimization_budget"] = 50

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("run 50 trials", CONFIG, fake_completion)

    assert reqs.optimization_budget == 50


def test_parse_requirements_budget_defaults_to_none():
    payload = _valid_payload()

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert reqs.optimization_budget is None


def test_parse_requirements_target_is_optional():
    payload = _valid_payload()
    payload.pop("target")
    payload["objective"] = "minimize horizontal emittance growth"
    payload["notes"] = {"goal": "keep ε_x as small as possible at the exit"}

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("minimize ε_x", CONFIG, fake_completion)

    assert reqs.target is None
    assert reqs.objective == "minimize horizontal emittance growth"
    assert reqs.notes.goal == "keep ε_x as small as possible at the exit"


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


def test_format_validation_error_uses_friendly_labels_and_phrases():
    bad = {
        "summary": "x",
        "beam": {
            "particle": "neutron",
            "energy_eV": -1,
            "twiss_x": {"beta_m": 2.0},
            "twiss_y": {"beta_m": 2.0},
            "emittance_x_normalized_m_rad": 1e-6,
            "emittance_y_normalized_m_rad": 1e-6,
        },
    }
    with pytest.raises(ValidationError) as exc_info:
        ParsedRequirements.model_validate(bad)

    msg = _format_validation_error(exc_info.value)

    assert "Beam · Particle" in msg
    assert "Beam · Energy" in msg
    assert "must be" in msg
    assert "https://" not in msg
    assert "type=" not in msg


def test_format_validation_error_required_fields():
    with pytest.raises(ValidationError) as exc_info:
        ParsedRequirements.model_validate({"summary": "x"})

    msg = _format_validation_error(exc_info.value)

    assert "is required" in msg


def test_parse_requirements_preserves_explicit_ring_topology():
    payload = _valid_payload()
    payload["lattice_topology"] = "ring"

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("design a storage ring", CONFIG, fake_completion)

    assert reqs.lattice_topology == "ring"


def test_parse_requirements_preserves_explicit_transport_topology():
    payload = _valid_payload()
    payload["lattice_topology"] = "transport"

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("design a transfer line", CONFIG, fake_completion)

    assert reqs.lattice_topology == "transport"


def test_parse_requirements_unknown_topology_falls_back_via_keywords_to_ring():
    payload = _valid_payload()
    payload["lattice_topology"] = "unknown"
    payload["notes"] = {"lattice": "12-cell storage ring, periodic boundary"}

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert reqs.lattice_topology == "ring"


def test_parse_requirements_unknown_topology_defaults_to_transport_without_keywords():
    payload = _valid_payload()
    payload["lattice_topology"] = "unknown"
    payload["notes"] = {"lattice": "a few drifts and a couple of quads"}
    payload["objective"] = "make beta nice"

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert reqs.lattice_topology == "transport"


def test_parse_requirements_picks_up_chromaticity_target():
    payload = _valid_payload()
    payload["target"] = {
        "beta_x_m": 3.0,
        "beta_y_m": 3.0,
        "chromaticity_x": 0.0,
        "chromaticity_y": 0.0,
    }

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("correct chromaticity to zero", CONFIG, fake_completion)

    assert reqs.target.chromaticity_x == 0.0
    assert reqs.target.chromaticity_y == 0.0


def test_infer_lattice_topology_transport_keywords_beat_ring():
    payload = _valid_payload()
    reqs = ParsedRequirements.model_validate(
        {
            **payload,
            "notes": {"lattice": "Linac transfer line for injection, one-pass beam"},
            "objective": "deliver beam to dump",
            "lattice_topology": "unknown",
        }
    )

    assert infer_lattice_topology(reqs) == "transport"
