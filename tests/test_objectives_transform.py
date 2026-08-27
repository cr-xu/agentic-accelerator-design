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
    ObjectiveProgram,
    TwissMatch,
    synthesize_free_text_from_typed,
    transform_objectives,
    transform_objectives_regex,
    transform_stage_typed_to_program,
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


# ---------------------------------------------------------------------------
# synthesize_free_text_from_typed: round-trip through the regex re-parser
# ---------------------------------------------------------------------------


def test_synthesize_round_trips_through_transform_objectives_regex():
    """The synthesizer must emit strings the regex parser can re-parse into
    the same typed classes — that's what makes the per-stage transform's
    substituted objectives compatible with both the LLM prompt path and the
    regex fallback."""
    original = [
        TwissMatch(beta_x_m=3.0, beta_y_m=5.0),
        ChromaticityMatch(chromaticity_x=0.0, chromaticity_y=0.0),
        MinimizeFinalBeta(planes=["x", "y"]),
    ]
    text = synthesize_free_text_from_typed(original)
    round_tripped = transform_objectives_regex(_reqs(objectives=text))

    # regex parser splits TwissMatch back into single-field entries per
    # objective line, so compare the set of (kind, sorted-field-tuple)
    # signatures rather than exact list identity.
    def _sig(o):
        if isinstance(o, TwissMatch):
            return (
                "twiss",
                o.beta_x_m,
                o.beta_y_m,
                o.alpha_x,
                o.alpha_y,
            )
        if isinstance(o, ChromaticityMatch):
            return ("chrom", o.chromaticity_x, o.chromaticity_y)
        if isinstance(o, MinimizeFinalBeta):
            return ("minβ", tuple(o.planes))
        return ("other",)

    # Chromaticity + β targets should be preserved verbatim; MinimizeFinalBeta
    # may or may not survive the regex re-parse (it's added as a default when
    # no other scorable is present, not from an explicit line). Just check
    # the informative content:
    got_chrom = [_sig(o) for o in round_tripped if isinstance(o, ChromaticityMatch)]
    assert ("chrom", 0.0, 0.0) in got_chrom
    got_twiss = [_sig(o) for o in round_tripped if isinstance(o, TwissMatch)]
    # Regex reparse emits one TwissMatch per field or one combined — either
    # way both target values must appear in the aggregate.
    all_beta_x = [t[1] for t in got_twiss if t[1] is not None]
    all_beta_y = [t[2] for t in got_twiss if t[2] is not None]
    assert 3.0 in all_beta_x
    assert 5.0 in all_beta_y


def test_synthesize_round_trip_preserves_scientific_notation_values():
    """Regression: :g formatting produces sci notation for |x| >= 1e6 or
    |x| <= 1e-4 (e.g. beta_x=1e7 → 'match beta_x = 1e+07 m'). Before the
    _NUMBER_VALUE regex widening, the value group `-?[\\d.]+` captured only
    the mantissa ('1' from '1e+07'), silently planting the wrong target
    value in transform_stage_typed_to_program's regex fallback. This test
    fails loudly (round-tripped value ≠ input) if the regex ever narrows
    back to plain decimals."""
    from agentic_accelerator_design.objectives_transform import (
        transform_objectives_regex,
    )

    cases = [
        ("beta_x_m", 1.0e7),  # sci-notation, large
        ("beta_x_m", 1.0e-5),  # sci-notation, small
        ("beta_x_m", -2.5e-3),  # sci-notation, small + signed
        ("beta_x_m", 3.14),  # plain decimal (unchanged)
        ("beta_x_m", 1_000_000.0),  # boundary — :g emits '1e+06'
        ("alpha_x", -1e-6),  # alpha field, sci-notation, signed
    ]
    for field, value in cases:
        typed_in = TwissMatch(**{field: value})
        text_lines = synthesize_free_text_from_typed([typed_in])
        assert text_lines, f"synth produced empty list for {field}={value!r}"
        round_tripped = transform_objectives_regex(_reqs(objectives=text_lines))
        got = next(
            (getattr(o, field) for o in round_tripped if isinstance(o, TwissMatch)),
            None,
        )
        assert got == value, (
            f"round-trip lost precision for {field}={value!r}: "
            f"emitted {text_lines!r}, parsed back {got!r}"
        )

    # Chromaticity path — same regression risk, different regex.
    for value in (1.0e-5, -1.0e-5, 1.5e6):
        typed_in = ChromaticityMatch(chromaticity_x=value)
        text_lines = synthesize_free_text_from_typed([typed_in])
        round_tripped = transform_objectives_regex(_reqs(objectives=text_lines))
        got = next(
            (
                o.chromaticity_x
                for o in round_tripped
                if isinstance(o, ChromaticityMatch)
            ),
            None,
        )
        assert got == value, (
            f"chromaticity_x round-trip lost precision for {value!r}: "
            f"emitted {text_lines!r}, parsed back {got!r}"
        )


def test_synthesize_preserves_free_text_verbatim():
    """FreeTextObjective descriptions should pass through untouched — they
    have no structured target to encode."""
    text = synthesize_free_text_from_typed(
        [FreeTextObjective(description="minimize dynamic aperture loss")]
    )
    assert text == ["minimize dynamic aperture loss"]


# ---------------------------------------------------------------------------
# transform_stage_typed_to_program: per-stage program generation
# ---------------------------------------------------------------------------


def test_transform_stage_typed_to_program_scopes_llm_prompt_to_stage_subset():
    """The prompt the LLM sees must contain only the stage subset's targets,
    not the whole run's objectives — that's the whole point of the per-stage
    transform. We inspect the captured user prompt to confirm."""
    captured = {}

    def _capture(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '"""fake"""\n'
                            "def objective(sim_output):\n"
                            "    return {'beta_x_match': 0.0}\n"
                        )
                    }
                }
            ]
        }

    base = _reqs(
        objectives=[
            "match beta_x = 3.0 m and beta_y = 5.0 m",
            "correct chromaticity_x = 0.0",
        ]
    )
    program = transform_stage_typed_to_program(
        [TwissMatch(beta_x_m=3.0)],  # ONLY the β_x sub-goal, not chromaticity
        base,
        _config(),
        completion_client=_capture,
    )

    user_prompt = captured["messages"][-1]["content"]
    assert "beta_x = 3" in user_prompt
    # Whole-run chromaticity should NOT leak into the stage-scoped prompt.
    assert "chromaticity" not in user_prompt.lower()
    assert isinstance(program, ObjectiveProgram)


def test_transform_stage_typed_to_program_falls_back_to_regex_on_llm_failure():
    """LLM outage during per-stage transform must land the deterministic
    regex-fallback program built from the stage subset — same fail-open
    contract as the whole-run transform."""

    def _blow_up(**kwargs):
        raise RuntimeError("LLM unavailable")

    program = transform_stage_typed_to_program(
        [TwissMatch(beta_x_m=3.0)],
        _reqs(objectives=["match beta_x = 3.0 m"]),
        _config(),
        completion_client=_blow_up,
    )
    assert program.name == "regex_fallback"
    assert "beta_x_match" in program.source
