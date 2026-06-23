import json

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamInput,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    RetryAttempt,
    TargetTwiss,
    TwissPlane,
)
from agentic_accelerator_design.planner import _extract_json, design_lattice

CONFIG = LLMRuntimeConfig(
    model="provider/model",
    provider=None,
    api_key="secret",
    api_base="https://llm.example.test/v1",
)


def _requirements() -> ParsedRequirements:
    return ParsedRequirements(
        summary="Match a 100 MeV proton beam to beta=3m in both planes.",
        beam=BeamInput(
            particle="proton",
            energy_eV=1.0e8,
            twiss_x=TwissPlane(beta_m=2.0),
            twiss_y=TwissPlane(beta_m=2.0),
            emittance_x_normalized_m_rad=1.0e-6,
            emittance_y_normalized_m_rad=1.0e-6,
        ),
        target=TargetTwiss(beta_x_m=3.0, beta_y_m=3.0),
        objective="match_target_twiss",
        notes=NotesBundle(lattice="fodo cell, total ~4 m"),
    )


def _valid_design() -> dict:
    return {
        "name": "FODO cell",
        "description": "Single FODO cell matched to beta=3m.",
        "elements": [
            {"kind": "drift", "name": "D1", "length_m": 0.5},
            {
                "kind": "quadrupole",
                "name": "QF",
                "length_m": 0.3,
                "k1_1_per_m2": 2.0,
            },
            {"kind": "drift", "name": "D2", "length_m": 1.4},
            {
                "kind": "quadrupole",
                "name": "QD",
                "length_m": 0.3,
                "k1_1_per_m2": -2.0,
            },
            {"kind": "drift", "name": "D3", "length_m": 0.5},
        ],
    }


def test_design_lattice_returns_validated_model():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design = design_lattice(_requirements(), CONFIG, fake_completion)

    assert isinstance(design, LatticeDesign)
    assert design.name == "FODO cell"
    assert len(design.elements) == 5
    assert design.elements[1].kind == "quadrupole"
    assert design.elements[1].k1_1_per_m2 == 2.0
    assert design.total_length_m == pytest.approx(3.0)


def test_design_lattice_strips_markdown_fences():
    payload = json.dumps(_valid_design())

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    design = design_lattice(_requirements(), CONFIG, fake_completion)

    assert design.elements[0].kind == "drift"


def test_design_lattice_raises_on_unknown_element_kind():
    bad = _valid_design()
    bad["elements"].append({"kind": "wiggler", "name": "W1", "length_m": 1.0})

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad)}}]}

    with pytest.raises(ValidationError):
        design_lattice(_requirements(), CONFIG, fake_completion)


def test_design_lattice_raises_on_missing_kind():
    bad = _valid_design()
    bad["elements"][0] = {"name": "D1", "length_m": 0.5}

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad)}}]}

    with pytest.raises(ValidationError):
        design_lattice(_requirements(), CONFIG, fake_completion)


def test_design_lattice_retry_prompt_carries_prior_attempt_and_reason():
    prior = RetryAttempt(
        attempt_index=1,
        lattice=LatticeDesign(
            name="failed FODO",
            elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0)],
        ),
        sim_status="ok",
        verdict_reason="Loss stuck at 12 — single quad cannot match both planes.",
        verdict_confidence="high",
    )
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=[prior])

    user_msg = captured["messages"][1]["content"]
    assert "PRIOR ATTEMPTS THAT FAILED" in user_msg
    assert "Attempt 1" in user_msg
    assert "single quad cannot match" in user_msg
    assert "meaningful topology changes" in user_msg


def test_design_lattice_omits_retry_block_when_no_prior_attempts():
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_requirements(), CONFIG, fake_completion)

    assert "PRIOR ATTEMPTS" not in captured["messages"][1]["content"]


def test_extract_json_plain_text():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_json_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_bare_fences():
    assert _extract_json('```\n{"a": 1}\n```') == {"a": 1}
