import json

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import ParsedRequirements
from agentic_accelerator_design.parser import (
    _MAX_RESPONSE_TOKENS,
    _SYSTEM_PROMPT,
    _extract_json,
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
        "goal": "Match a 100 MeV proton beam to beta=3m in both planes.",
        "incoming": {
            "kind": "described",
            "beam": {
                "particle": "proton",
                "energy_eV": 1.0e8,
                "twiss_x": {"beta_m": 2.0, "alpha": 0.0},
                "twiss_y": {"beta_m": 2.0, "alpha": 0.0},
                "emittance_x_normalized_m_rad": 1.0e-6,
                "emittance_y_normalized_m_rad": 1.0e-6,
            },
        },
        "objectives": ["match beta_x = 3.0 m and beta_y = 3.0 m"],
        "constraints": ["fodo cell"],
    }


def test_parse_requirements_returns_validated_model():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        assert kwargs["max_tokens"] == _MAX_RESPONSE_TOKENS
        return {"choices": [{"message": {"content": json.dumps(_valid_payload())}}]}

    reqs = parse_requirements("100 MeV proton, beta=3m", CONFIG, fake_completion)

    assert isinstance(reqs, ParsedRequirements)
    assert reqs.incoming.beam.energy_eV == 1.0e8
    assert "beta_x = 3.0" in reqs.objectives[0]
    assert reqs.constraints == ["fodo cell"]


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


def test_parse_requirements_objectives_can_be_empty():
    """Empty objectives is a valid loose parse — the downstream
    derive_bo_objectives falls back to MinimizeFinalBeta."""
    payload = _valid_payload()
    payload["objectives"] = []
    payload["notes"] = {"goal": "keep ε_x as small as possible at the exit"}

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("minimize ε_x", CONFIG, fake_completion)

    assert reqs.objectives == []
    assert reqs.notes.goal == "keep ε_x as small as possible at the exit"


def test_parse_requirements_strips_markdown_fences():
    payload = json.dumps(_valid_payload())

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert reqs.incoming.beam.particle == "proton"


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
        "goal": "x",
        "incoming": {
            "kind": "described",
            "beam": {
                "particle": "neutron",
                "energy_eV": -1,
                "twiss_x": {"beta_m": 2.0},
                "twiss_y": {"beta_m": 2.0},
                "emittance_x_normalized_m_rad": 1e-6,
                "emittance_y_normalized_m_rad": 1e-6,
            },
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
        ParsedRequirements.model_validate({"goal": "x"})

    msg = _format_validation_error(exc_info.value)

    assert "is required" in msg


def test_parse_requirements_ignores_legacy_lattice_topology_field():
    """Old persisted payloads may still carry lattice_topology; Pydantic's default
    extra='ignore' must drop the field cleanly so old artifacts still parse."""
    payload = _valid_payload()
    payload["lattice_topology"] = "ring"

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("anything", CONFIG, fake_completion)

    assert not hasattr(reqs, "lattice_topology")


def test_parse_requirements_picks_up_chromaticity_in_objective_text():
    """Chromaticity requests come through as free-text objective strings —
    derive_bo_objectives regex-parses them into typed BO objectives."""
    payload = _valid_payload()
    payload["objectives"] = [
        "match beta_x = 3.0 m and beta_y = 3.0 m",
        "correct chromaticity_x = 0.0 and chromaticity_y = 0.0",
    ]

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    reqs = parse_requirements("correct chromaticity to zero", CONFIG, fake_completion)

    assert any("chromaticity" in obj for obj in reqs.objectives)


def test_parse_requirements_accepts_loose_new_shape_payload():
    """The new schema — free-text goal + loose objectives/constraints lists +
    a described BeamSource — round-trips through the parser without any of
    the legacy fields."""
    new_shape_payload = {
        "goal": "design a FODO cell matching beta=3m at the exit",
        "incoming": {
            "kind": "described",
            "beam": {
                "particle": "electron",
                "energy_eV": 1.0e9,
                "twiss_x": {"beta_m": 5.0, "alpha": 0.0},
                "twiss_y": {"beta_m": 5.0, "alpha": 0.0},
                "emittance_x_normalized_m_rad": 1.0e-6,
                "emittance_y_normalized_m_rad": 1.0e-6,
            },
        },
        "objectives": [
            "match beta_x = 3.0 m at exit",
            "correct chromaticity_x = 0.0",
        ],
        "constraints": ["exactly 2 quadrupoles", "no dipoles"],
        "available_elements": ["quadrupole", "drift"],
    }

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(new_shape_payload)}}]}

    reqs = parse_requirements("design a FODO cell", CONFIG, fake_completion)

    assert reqs.goal.startswith("design a FODO")
    assert reqs.incoming.beam.energy_eV == 1.0e9
    assert reqs.objectives == [
        "match beta_x = 3.0 m at exit",
        "correct chromaticity_x = 0.0",
    ]
    assert reqs.constraints == ["exactly 2 quadrupoles", "no dipoles"]
    assert reqs.available_elements == ["quadrupole", "drift"]


def test_system_prompt_describes_new_loose_fields():
    """The system prompt is what teaches the LLM to emit the new shape;
    a regression here (e.g. someone reverts to describing target/objective)
    silently produces old-shape output the pipeline can still handle via
    the shim but shouldn't be encouraged. Keep the prompt honest."""
    for key in ("goal", "incoming", "objectives", "constraints", "available_elements"):
        assert key in _SYSTEM_PROMPT, f"parser prompt should mention '{key}'"
    for kind in ("described", "file", "periodic"):
        assert (
            f'"{kind}"' in _SYSTEM_PROMPT
        ), f"parser prompt should teach the incoming kind '{kind}'"
