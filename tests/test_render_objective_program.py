"""Tests for :func:`render_objective_program`, :func:`verify_program_sign_convention`,
and :class:`ObjectivesUnprocessable`.

These tests cover commit B of the typed-objectives-removal refactor: the new
routing entry point that replaces the four legacy transforms. The load-bearing
invariants under test are the ones the adversarial verify pass flagged as
"broken today" — silent β-minimization when the LLM is unavailable, mixed-match
silent-loss, silent constraint drop.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentic_accelerator_design.objectives_transform import (
    ObjectiveProgram,
    ObjectivesUnprocessable,
    render_objective_program,
    verify_program_sign_convention,
)


# ---------------------------------------------------------------------------
# Rule 1: empty input → final-β fallback (deterministic, no LLM call)
# ---------------------------------------------------------------------------


def test_render_empty_objectives_returns_final_beta_fallback():
    program = render_objective_program([], goal=None, config=None)
    assert program.name == "template_library"
    assert program.expected_keys == ["final_beta_x", "final_beta_y"]
    assert program.expected_targets == {}
    assert "minimizing final β" in program.rationale
    assert 'losses["final_beta_x"]' in program.source


def test_render_all_whitespace_objectives_returns_final_beta_fallback():
    program = render_objective_program(["", "   ", "\n"], goal=None, config=None)
    assert program.name == "template_library"
    assert program.expected_keys == ["final_beta_x", "final_beta_y"]


# ---------------------------------------------------------------------------
# Rule 2: full-coverage template composition (deterministic, no LLM call)
# ---------------------------------------------------------------------------


def test_render_all_matched_uses_template_composition_no_llm():
    """Even with an LLM config, if every string matches a template we take
    the deterministic path — verified by using a completion_client that
    would explode if called."""

    def _boom(**_):
        raise AssertionError("LLM must not be called when all templates match")

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    program = render_objective_program(
        ["match beta_x = 3 m", "match beta_y = 4 m"],
        goal="test",
        config=config,
        completion_client=_boom,
    )
    assert program.name == "template_library"
    assert program.expected_keys == ["beta_x_match", "beta_y_match"]
    assert program.expected_targets == {"beta_x_match": 3.0, "beta_y_match": 4.0}


def test_render_rationale_summarizes_matched_residuals():
    program = render_objective_program(
        ["match beta_x = 3 m and beta_y = 4 m"], goal=None, config=None
    )
    # Rationale mentions both residual keys with their targets.
    assert "beta_x_match" in program.rationale
    assert "beta_y_match" in program.rationale
    assert "3" in program.rationale
    assert "4" in program.rationale


# ---------------------------------------------------------------------------
# Rule 3: constraint token → LLM mandatory
# ---------------------------------------------------------------------------


def test_render_constraint_token_forces_llm_even_with_template_match():
    """The user's motivating prompt shape: β target AND a survival constraint.
    Even though "beta_x = 3" matches a template, the ">=40%" clause routes
    the whole thing through the LLM so the constraint isn't dropped."""

    called = {"count": 0}

    def _stub_llm(**_):
        called["count"] += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "def objective(sim_output):\n"
                            '    """test"""\n'
                            "    return {'loss': 0.0}\n"
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    program = render_objective_program(
        ["match beta_x = 3 m and survival >= 40%"],
        goal="test",
        config=config,
        completion_client=_stub_llm,
    )
    assert called["count"] == 1
    assert program.name == "llm_generated"


@pytest.mark.parametrize(
    "prompt",
    [
        "keep survival above 0.4",
        "beam size < 1e-3",
        "emittance < 1e-6",
        "transmission >= 0.5",
        "beta_x = 3 and >= 0.4",
    ],
)
def test_render_various_constraint_tokens_route_to_llm(prompt):
    """Each of these phrases mentions a constraint the template library
    cannot score. All must refuse rather than silently drop the constraint."""
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        render_objective_program([prompt], goal=None, config=None)
    assert "inequality constraint" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Rule 4: mixed match (some templates, some prose) → LLM mandatory
# ---------------------------------------------------------------------------


def test_render_mixed_match_without_llm_refuses_loudly():
    """The mixed-match silent-loss fix: β + prose must not silently drop
    the prose onto a rationale note."""
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        render_objective_program(
            ["match beta_x = 3 m", "maximize momentum resolution at YAGBEND"],
            goal=None,
            config=None,
        )
    assert "free-text" in str(excinfo.value)
    assert "maximize momentum resolution at YAGBEND" in str(
        excinfo.value.untemplated
    )
    # The un-templated string is the one flagged; the matched one is not.
    assert "match beta_x = 3 m" not in excinfo.value.untemplated


def test_render_mixed_match_with_llm_routes_through_llm():
    called = {"count": 0}

    def _stub_llm(**_):
        called["count"] += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "def objective(sim_output):\n"
                            '    """mixed"""\n'
                            "    return {'total': 0.0}\n"
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    program = render_objective_program(
        ["match beta_x = 3 m", "keep the beam through"],
        goal="test",
        config=config,
        completion_client=_stub_llm,
    )
    assert called["count"] == 1
    assert program.name == "llm_generated"


# ---------------------------------------------------------------------------
# Rules 5-6: no template match, LLM present or absent
# ---------------------------------------------------------------------------


def test_render_prose_without_llm_refuses_loudly():
    """The load-bearing fix: prose that no template matches AND no LLM
    available MUST raise, not silently degrade to β minimization."""
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        render_objective_program(
            ["maximize momentum resolution at YAGBEND"], goal=None, config=None
        )
    assert (
        "does not match any template" in str(excinfo.value)
        or "cannot render" in str(excinfo.value)
    )
    assert "AAD_MODEL" in str(excinfo.value)  # user-facing hint
    assert excinfo.value.untemplated == [
        "maximize momentum resolution at YAGBEND"
    ]


def test_render_prose_with_llm_writes_python():
    called = {"count": 0, "messages": None}

    def _stub_llm(**kwargs):
        called["count"] += 1
        called["messages"] = kwargs["messages"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '"""maximize momentum resolution at spectrometer"""\n'
                            "def objective(sim_output):\n"
                            "    return {'neg_mom_res': 0.0}\n"
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    program = render_objective_program(
        ["maximize momentum resolution at YAGBEND"],
        goal="spectrometer tune",
        config=config,
        completion_client=_stub_llm,
    )
    assert called["count"] == 1
    assert program.name == "llm_generated"
    # Rationale comes from the module-level docstring the LLM is told to write.
    assert "momentum resolution" in program.rationale
    # Confirm the user's prompt reached the LLM verbatim.
    user_msg = called["messages"][1]["content"]
    assert "maximize momentum resolution at YAGBEND" in user_msg
    assert "spectrometer tune" in user_msg


def test_render_llm_call_failure_refuses_loudly():
    """LLM was reachable in principle but the actual call failed. Must NOT
    silently fall back to templates or final-β."""

    def _bomb(**_):
        raise RuntimeError("network unreachable")

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        render_objective_program(
            ["maximize momentum resolution"],
            goal=None,
            config=config,
            completion_client=_bomb,
        )
    assert "LLM objective-program generation failed" in str(excinfo.value)
    assert "network unreachable" in str(excinfo.value)
    assert "silently fall back" in str(excinfo.value)


def test_render_llm_returns_malformed_source_refuses_loudly():
    def _bad_source(**_):
        return {
            "choices": [
                {"message": {"content": "this is not valid python syntax [[[\n"}}
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    with pytest.raises(ObjectivesUnprocessable):
        render_objective_program(
            ["something"], goal=None, config=config, completion_client=_bad_source
        )


# ---------------------------------------------------------------------------
# expected_targets — populated on template path, None on LLM path
# ---------------------------------------------------------------------------


def test_expected_targets_populated_on_template_path():
    program = render_objective_program(
        ["match beta_x = 3 m and correct chromaticity_x = 0.5"],
        goal=None,
        config=None,
    )
    assert program.expected_targets == {
        "beta_x_match": 3.0,
        "chrom_x_match": 0.5,
    }


def test_expected_targets_none_on_llm_path():
    def _stub_llm(**_):
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "def objective(sim_output):\n"
                            '    """test"""\n'
                            "    return {'loss': 0.0}\n"
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    program = render_objective_program(
        ["free text no template match"],
        goal=None,
        config=config,
        completion_client=_stub_llm,
    )
    assert program.expected_targets is None


# ---------------------------------------------------------------------------
# ObjectivesUnprocessable — attributes
# ---------------------------------------------------------------------------


def test_unprocessable_untemplated_is_a_list():
    e = ObjectivesUnprocessable("msg", untemplated=["a", "b"])
    assert e.untemplated == ["a", "b"]
    assert str(e) == "msg"


def test_unprocessable_default_untemplated_is_empty_list():
    e = ObjectivesUnprocessable("msg")
    assert e.untemplated == []


# ---------------------------------------------------------------------------
# verify_program_sign_convention — shape check tier
# ---------------------------------------------------------------------------


class _StubOutgoing:
    def __init__(self, beta_x_m=1.0, beta_y_m=1.0, alpha_x=0.0, alpha_y=0.0):
        self.beta_x_m = beta_x_m
        self.beta_y_m = beta_y_m
        self.alpha_x = alpha_x
        self.alpha_y = alpha_y


class _StubResult:
    def __init__(self, outgoing):
        self.outgoing = outgoing


class _StubSimOutput:
    def __init__(self, outgoing, chromaticity=None):
        self.result = _StubResult(outgoing)
        self.chromaticity = chromaticity


def _make_program(source: str, name: str = "test") -> ObjectiveProgram:
    return ObjectiveProgram(name=name, source=source, rationale="")


def test_verify_accepts_valid_program():
    program = _make_program(
        "def objective(sim_output):\n"
        "    return {'beta_x_match': 0.04}\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    # Must not raise.
    verify_program_sign_convention(program, sim)


def test_verify_rejects_program_returning_none_on_seed():
    program = _make_program(
        "def objective(sim_output):\n"
        "    return None\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        verify_program_sign_convention(program, sim)
    assert "returned None on the seed" in str(excinfo.value)


def test_verify_rejects_program_returning_empty_dict():
    program = _make_program(
        "def objective(sim_output):\n"
        "    return {}\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        verify_program_sign_convention(program, sim)
    assert "empty dict" in str(excinfo.value)


def test_verify_rejects_program_returning_non_finite():
    program = _make_program(
        "def objective(sim_output):\n"
        "    return {'loss': float('nan')}\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    # run_objective_program returns None on non-finite values, and verify
    # treats None as infeasible.
    with pytest.raises(ObjectivesUnprocessable):
        verify_program_sign_convention(program, sim)


def test_verify_rejects_program_that_crashes_at_runtime():
    program = _make_program(
        "def objective(sim_output):\n"
        "    return {'loss': 1 / 0}\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    with pytest.raises(ObjectivesUnprocessable):
        verify_program_sign_convention(program, sim)


def test_verify_rejects_program_with_syntax_error():
    program = _make_program(
        "def objective(sim_output):\n"
        "    this is not valid python\n",
        name="broken",
    )
    sim = _StubSimOutput(_StubOutgoing())
    with pytest.raises(ObjectivesUnprocessable) as excinfo:
        verify_program_sign_convention(program, sim)
    assert "failed to compile" in str(excinfo.value)


def test_verify_rejects_program_that_reads_missing_field():
    """A program that reads a field the sim output doesn't populate should
    fail the shape check (attribute-error → None → refuse)."""
    program = _make_program(
        "def objective(sim_output):\n"
        "    return {'nope': sim_output.result.outgoing.nonexistent_field}\n"
    )
    sim = _StubSimOutput(_StubOutgoing())
    with pytest.raises(ObjectivesUnprocessable):
        verify_program_sign_convention(program, sim)
