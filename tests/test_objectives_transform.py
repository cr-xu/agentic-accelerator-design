"""LLM-driven transform_objectives + its fallback to the regex path."""

from __future__ import annotations

import json

from pydantic import AnyUrl

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    NotesBundle,
    ParsedRequirements,
    TwissPlane,
)
from agentic_accelerator_design.objectives_transform import (
    ChromaticityMatch,
    FreeTextObjective,
    MinimizeFinalBeta,
    TwissMatch,
    transform_objectives,
    transform_objectives_regex,
)


def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(objectives: list[str] | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        goal="test goal",
        incoming=BeamDescription(beam=_beam()),
        objectives=objectives or [],
        notes=NotesBundle(),
    )


def _config() -> LLMRuntimeConfig:
    return LLMRuntimeConfig(
        model="fake-model",
        provider="openai",
        api_key="sk-fake",
        api_base=AnyUrl("https://fake.example.com/v1"),
    )


def _fake_client(payload: object):
    def _client(**kwargs):
        return {
            "choices": [
                {"message": {"content": json.dumps(payload)}},
            ]
        }

    return _client


def test_transform_objectives_maps_twiss_and_chromaticity_from_llm_response():
    """A well-formed LLM response of a compound objective produces one
    TwissMatch + one ChromaticityMatch — the same shape the regex path
    produces on the same input, but sourced from the LLM."""
    llm_output = [
        {"kind": "twiss_match", "beta_x_m": 3.0, "beta_y_m": 3.0},
        {"kind": "chromaticity_match", "chromaticity_x": 0.0},
    ]
    typed = transform_objectives(
        _reqs(objectives=["match beta=3 in both planes and correct chromaticity_x"]),
        _config(),
        completion_client=_fake_client(llm_output),
    )

    kinds = [o.kind for o in typed]
    assert kinds == ["twiss_match", "chromaticity_match"]
    assert isinstance(typed[0], TwissMatch)
    assert typed[0].beta_x_m == 3.0 and typed[0].beta_y_m == 3.0
    assert isinstance(typed[1], ChromaticityMatch)
    assert typed[1].chromaticity_x == 0.0


def test_transform_objectives_injects_minimize_final_beta_when_llm_returns_only_free_text():
    """LLM returns only free-text (nothing scorable) → the safety net injects
    MinimizeFinalBeta so BO always has a scalar surface, mirroring the regex
    path."""
    llm_output = [
        {"kind": "free_text", "description": "preserve emittance"},
    ]
    typed = transform_objectives(
        _reqs(objectives=["preserve emittance"]),
        _config(),
        completion_client=_fake_client(llm_output),
    )

    assert any(isinstance(o, FreeTextObjective) for o in typed)
    assert any(isinstance(o, MinimizeFinalBeta) for o in typed)


def test_transform_objectives_falls_back_to_regex_when_llm_raises():
    """LLM client raises → transform must silently fall back to the regex
    path and produce the deterministic typed output. A broken model must not
    fail the pipeline."""

    def _boom(**kwargs):
        raise RuntimeError("model went away")

    reqs = _reqs(objectives=["match beta_x = 5.0 m"])
    typed = transform_objectives(reqs, _config(), completion_client=_boom)

    regex_typed = transform_objectives_regex(reqs)
    assert [o.model_dump() for o in typed] == [o.model_dump() for o in regex_typed]


def test_transform_objectives_falls_back_to_regex_on_malformed_json():
    """LLM returns non-JSON text → fall back to regex."""

    def _garbage(**kwargs):
        return {"choices": [{"message": {"content": "not json at all {[}"}}]}

    reqs = _reqs(objectives=["match beta_x = 5.0 m"])
    typed = transform_objectives(reqs, _config(), completion_client=_garbage)

    assert any(isinstance(o, TwissMatch) for o in typed)


def test_transform_objectives_falls_back_to_regex_on_unknown_kind():
    """LLM invents a kind the discriminated union doesn't know → pydantic
    ValidationError → fall back to regex."""
    llm_output = [{"kind": "invented_kind", "value": 42}]
    reqs = _reqs(objectives=["match beta_x = 5.0 m"])
    typed = transform_objectives(
        reqs, _config(), completion_client=_fake_client(llm_output)
    )

    assert any(isinstance(o, TwissMatch) for o in typed)


def test_transform_objectives_short_circuits_to_regex_when_objectives_empty():
    """No user objectives → skip the LLM call entirely (it has nothing to
    transform) and let the regex path inject the default focus objective."""
    calls: list[dict] = []

    def _sentinel(**kwargs):
        calls.append(kwargs)
        raise AssertionError("LLM must not be called when objectives is empty")

    typed = transform_objectives(
        _reqs(objectives=[]),
        _config(),
        completion_client=_sentinel,
    )

    assert calls == []
    assert any(isinstance(o, MinimizeFinalBeta) for o in typed)


def test_transform_objectives_strips_markdown_fences_around_llm_json():
    """LLM wraps its JSON in ```json … ``` fences — extractor must strip
    them, matching the parser's behavior."""

    def _fenced(**kwargs):
        content = (
            "```json\n"
            + json.dumps([{"kind": "twiss_match", "beta_x_m": 2.5}])
            + "\n```"
        )
        return {"choices": [{"message": {"content": content}}]}

    typed = transform_objectives(
        _reqs(objectives=["match beta_x = 2.5 m"]),
        _config(),
        completion_client=_fenced,
    )

    assert len(typed) == 1
    assert isinstance(typed[0], TwissMatch) and typed[0].beta_x_m == 2.5
