"""_populate_typed_objectives caches the loose→typed transform on Run and
emits the step-objectives SSE event."""

from __future__ import annotations

import asyncio
import threading
import time

from pydantic import AnyUrl

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    NotesBundle,
    ParsedRequirements,
    TwissPlane,
)
from agentic_accelerator_design.objectives_transform import (
    MinimizeFinalBeta,
    ObjectiveProgram,
    TwissMatch,
)
from agentic_accelerator_design.models import (
    DesignVariable,
    OptimizationProblem,
    SimulationResult,
    TwissPoint,
)
from agentic_accelerator_design.server import (
    Run,
    _populate_typed_objectives,
    _program_kwarg_for,
)


def _run(objectives: list[str] | None = None) -> Run:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    r = Run(run_id="typed-obj", loop=loop, prompt="p")
    r.confirmed_requirements = ParsedRequirements(
        goal="test",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=10.0),
                twiss_y=TwissPlane(beta_m=10.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=objectives or [],
        notes=NotesBundle(),
    )
    return r


def _step_events(run: Run, step: str) -> list[dict]:
    # Run.push uses call_soon_threadsafe → the delivery runs on the loop
    # thread. Give it a beat so the history is populated before we inspect.
    for _ in range(20):
        events = [
            e["data"]
            for e in run._history
            if e.get("event") == "step" and e["data"].get("step") == step
        ]
        if events:
            return events
        time.sleep(0.01)
    return []


def test_populates_via_regex_when_llm_config_unavailable(monkeypatch):
    """resolve_report_llm_config raises → fall back to regex, emit
    step-objectives status=done deterministic=True."""

    def _no_config(*_a, **_kw):
        raise RuntimeError("no env vars set")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)

    run = _run(objectives=["match beta_x = 3.0 m"])
    _populate_typed_objectives(run)

    assert run.typed_objectives is not None
    assert any(isinstance(o, TwissMatch) for o in run.typed_objectives)

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["status"] == "done"
    assert events[0]["deterministic"] is True


def test_populates_via_llm_when_prose_objective_needs_llm(monkeypatch):
    """resolve_report_llm_config returns AND the input is prose that doesn't
    match any template → LLM path runs → event carries deterministic=False.

    Post-refactor the LLM only fires when the input is prose / mixed /
    constraint (routing rules 3/4/5). β-target strings take the template
    path deterministically. So we probe the LLM path with a prose objective.
    """

    def _ok_config(*_a, **_kw):
        return LLMRuntimeConfig(
            model="fake",
            provider="openai",
            api_key="sk-fake",
            api_base=AnyUrl("https://fake.example.com/v1"),
        )

    llm_calls: list[dict] = []

    def _fake_llm(**kwargs):
        llm_calls.append({"messages": kwargs["messages"]})
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '"""maximize momentum resolution"""\n'
                            "def objective(sim_output):\n"
                            "    return {'neg_mom_res': 0.0}\n"
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _ok_config)
    # Patch the litellm loader at its ONE callsite in objectives_transform
    # so render_objective_program's LLM branch uses our stub.
    from agentic_accelerator_design import objectives_transform as ot_module

    monkeypatch.setattr(ot_module, "_load_litellm_completion", lambda: _fake_llm)

    run = _run(objectives=["maximize momentum resolution at YAGBEND"])
    _populate_typed_objectives(run)

    assert len(llm_calls) == 1
    # Compat shim: typed_objectives is still populated via transform_objectives_regex.
    # Prose gets no scorable match, so the regex default-inject adds MinimizeFinalBeta.
    assert run.typed_objectives is not None
    assert any(isinstance(o, MinimizeFinalBeta) for o in run.typed_objectives)
    # The real check: objective_program comes from the LLM path.
    assert run.objective_program is not None
    assert run.objective_program.name == "llm_generated"

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["status"] == "done"
    assert events[0]["deterministic"] is False


def test_populates_via_template_when_beta_target_matches(monkeypatch):
    """β-target objectives take the deterministic template path even when the
    LLM is available — templates are cheaper and don't need a network call.
    """

    def _ok_config(*_a, **_kw):
        return LLMRuntimeConfig(
            model="fake",
            provider="openai",
            api_key="sk-fake",
            api_base=AnyUrl("https://fake.example.com/v1"),
        )

    def _bomb_llm(**_):
        raise AssertionError("LLM must not be called on the template path")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _ok_config)
    from agentic_accelerator_design import objectives_transform as ot_module

    monkeypatch.setattr(ot_module, "_load_litellm_completion", lambda: _bomb_llm)

    run = _run(objectives=["match beta_x = 3.0 m"])
    _populate_typed_objectives(run)

    assert run.objective_program is not None
    assert run.objective_program.name == "template_library"
    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["deterministic"] is True


def test_populates_refuses_on_unprocessable_prose_without_llm(monkeypatch):
    """Load-bearing negative: prose input + no LLM must push a
    step-objectives status=error event and raise, so ``_run_pipeline``
    finalizes without launching BO. No silent β-minimization fallback."""
    from agentic_accelerator_design.objectives_transform import (
        ObjectivesUnprocessable,
    )

    def _no_config(*_a, **_kw):
        raise RuntimeError("no env vars")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)

    run = _run(objectives=["maximize momentum resolution at YAGBEND"])
    import pytest as _pytest

    with _pytest.raises(ObjectivesUnprocessable):
        _populate_typed_objectives(run)

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["refused"] is True
    assert "maximize momentum resolution at YAGBEND" in events[0]["untemplated"]


def test_populates_deterministic_true_when_objectives_empty_even_with_config(
    monkeypatch,
):
    """Empty objectives → transform_objectives short-circuits internally, so
    the deterministic flag stays True even when the LLM config is available."""

    def _ok_config(*_a, **_kw):
        return LLMRuntimeConfig(
            model="fake",
            provider="openai",
            api_key="sk-fake",
            api_base=AnyUrl("https://fake.example.com/v1"),
        )

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _ok_config)

    run = _run(objectives=[])
    _populate_typed_objectives(run)

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["deterministic"] is True
    # The regex fallback injected MinimizeFinalBeta so BO always has a
    # scalar surface.
    assert any(isinstance(o, MinimizeFinalBeta) for o in run.typed_objectives)


def test_populates_objective_program_alongside_typed_objectives(monkeypatch, tmp_path):
    """M2 seam: run.objective_program is populated on the same call as
    run.typed_objectives (compat shim), and the source is persisted to
    runs/<id>/objective_program.json so past-run replay + the reporter can
    surface the translation. Post-refactor the deterministic path is named
    ``template_library``, not ``regex_fallback``."""

    def _no_config(*_a, **_kw):
        raise RuntimeError("no env vars set")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _run(objectives=["match beta_x = 3.0 m"])
    _populate_typed_objectives(run)

    assert run.objective_program is not None
    assert run.objective_program.name == "template_library"
    assert "beta_x_match" in run.objective_program.source
    # Artifact was written next to requirements.json / stage_plan.json etc.
    artifact_path = tmp_path / run.run_id / "objective_program.json"
    assert artifact_path.exists()
    import json

    payload = json.loads(artifact_path.read_text())
    assert payload["name"] == "template_library"
    assert "def objective(sim_output)" in payload["source"]
    assert isinstance(payload["rationale"], str)
    # New: expected_targets populated on the template path.
    assert payload["expected_targets"] == {"beta_x_match": 3.0}


# --- _program_kwarg_for: the caller-side gate that supplies a covering
# ObjectiveProgram to run_optimization. Post-consumer-swap it always returns
# a program (never None) — it swaps in the deterministic regex fallback when
# the LLM-generated program on Run doesn't cover the current problem's key
# set (rare in practice, but possible when the LLM invents residual names
# that don't match _select_objectives' canonical keys).


def _twiss(beta_x: float = 1.0, beta_y: float = 1.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta_x,
        alpha_x=0.0,
        beta_y_m=beta_y,
        alpha_y=0.0,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )


def _problem(*obj_names: str) -> OptimizationProblem:
    """Minimal OptimizationProblem with the given objective names."""
    return OptimizationProblem(
        variables={
            "el.field": DesignVariable(
                initial=0.0, lower=-1.0, upper=1.0, bound_source="user"
            )
        },
        objectives={name: "MINIMIZE" for name in obj_names},
        reference_point={name: 1.0 for name in obj_names},
        objective_description="test",
        single_objective_fallback=len(obj_names) <= 1,
    )


def test_program_kwarg_for_builds_regex_fallback_when_program_absent():
    """_populate_typed_objectives normally sets run.objective_program before
    any caller reaches _program_kwarg_for; when a test / partial fixture
    skips that step the gate builds the deterministic regex fallback from
    confirmed_requirements so downstream run_optimization is never handed
    None."""
    run = _run(objectives=["match beta_x = 3.0 m"])
    assert run.objective_program is None
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(),
        per_element=[_twiss()],
        total_length_m=1.0,
    )
    got = _program_kwarg_for(run, _problem("beta_x_match"))
    assert got is not None
    assert got.name == "regex_fallback"
    assert "beta_x_match" in got.source


def test_program_kwarg_for_returns_program_unchecked_when_sim_result_absent():
    """Program on Run but no simulation_result yet → coverage can't be dry-run,
    return the program as-is. In practice the initial simulation always runs
    before any optimization step, so this path is defensive."""
    run = _run()
    run.objective_program = ObjectiveProgram(
        name="test",
        source="def objective(sim_output):\n    return {'beta_x_match': 0.0}\n",
    )
    assert run.simulation_result is None
    assert (
        _program_kwarg_for(run, _problem("beta_x_match")) is run.objective_program
    )


def test_program_kwarg_for_returns_program_when_coverage_matches():
    """Program produces every key the problem needs → gate approves and the
    program flows into run_optimization."""
    run = _run()
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )
    run.objective_program = ObjectiveProgram(
        name="test",
        source=(
            "def objective(sim_output):\n"
            "    out = sim_output.result.outgoing\n"
            "    return {'beta_x_match': float(out.beta_x_m), 'beta_y_match': float(out.beta_y_m)}\n"
        ),
    )
    got = _program_kwarg_for(run, _problem("beta_x_match", "beta_y_match"))
    assert got is run.objective_program


def test_program_kwarg_for_swaps_in_regex_fallback_when_coverage_incomplete():
    """Problem needs chrom_x_match but the run's program only produces
    beta_x_match — the gate swaps in the deterministic regex-fallback program
    (built from run.confirmed_requirements) so BO gets a full residual set on
    every iteration instead of being starved by per-iteration Nones."""
    run = _run(objectives=["match beta_x = 3.0 m", "correct chromaticity_x = 0.0"])
    run.confirmed_requirements = run.confirmed_requirements  # (already set by _run)
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )
    run.objective_program = ObjectiveProgram(
        name="test",
        source=(
            "def objective(sim_output):\n"
            "    return {'beta_x_match': 0.0}\n"
        ),
    )
    got = _program_kwarg_for(run, _problem("beta_x_match", "chrom_x_match"))
    assert got is not None
    assert got is not run.objective_program
    assert got.name == "regex_fallback"
    assert "chrom_x_match" in got.source


def test_program_kwarg_for_accepts_chromaticity_reading_llm_program():
    """Regression from verify workflow (consumer-swap-0): before this fix,
    an LLM program that read `sim_output.chromaticity` (per the canonical
    ξ-objective pattern the system prompt teaches) got the coverage-check
    sample as a bare SimulationOutput WITHOUT chromaticity, hit the
    `if chrom is None: return None` guard, and got silently discarded and
    replaced by the regex fallback. The fixed sample attaches a stub
    Chromaticity when the problem carries chrom_x_match / chrom_y_match
    keys, so the LLM program's ξ path executes on the dry run and passes
    coverage."""
    run = _run(objectives=["match beta_x = 3.0 m", "correct chromaticity_x = 0.0"])
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )
    # An LLM program that reads chromaticity via the canonical pattern from
    # _PROGRAM_SYSTEM_PROMPT. Before the sample-enrichment fix, this
    # program would return None on the dry run and get discarded.
    run.objective_program = ObjectiveProgram(
        name="llm_generated",
        source=(
            "def objective(sim_output):\n"
            "    chrom = getattr(sim_output, 'chromaticity', None)\n"
            "    if chrom is None or not chrom.well_defined:\n"
            "        return None\n"
            "    return {\n"
            "        'beta_x_match': float(sim_output.result.outgoing.beta_x_m),\n"
            "        'chrom_x_match': float(chrom.xi_x) ** 2,\n"
            "    }\n"
        ),
    )
    got = _program_kwarg_for(run, _problem("beta_x_match", "chrom_x_match"))
    assert got is run.objective_program, (
        "the LLM program that reads chromaticity was discarded; the fix "
        "should attach a stub Chromaticity to the dry-run sample so the "
        "program's ξ path executes"
    )


def test_program_kwarg_for_synthesizes_fallback_when_regex_from_text_misses():
    """Regression from verify workflow (consumer-swap-1): when both the LLM
    program AND the regex-fallback-from-text don't cover the problem's
    keys (user's free-text doesn't regex-parse to the same typed objectives
    that populated problem.objectives), the gate must synthesize a
    regex-fallback FROM typed_objectives (guaranteed to match
    _select_objectives' canonical key set) instead of returning a
    still-missing-keys program that would starve BO."""
    # User goal names "chromatic footprint" (no ξ / chromaticity / xi token)
    # but the LLM parser inferred a ChromaticityMatch anyway — this exact
    # mismatch happens in production when the LLM over-classifies prose.
    run = _run(objectives=["stabilize the chromatic footprint"])
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )
    # typed_objectives carries a chromaticity target (LLM path produced it
    # even though the text doesn't regex-parse to one).
    from agentic_accelerator_design.objectives_transform import ChromaticityMatch

    run.typed_objectives = [ChromaticityMatch(chromaticity_x=0.0)]
    # LLM program covers only β (doesn't cover chrom_x_match).
    run.objective_program = ObjectiveProgram(
        name="llm_generated",
        source=(
            "def objective(sim_output):\n"
            "    return {'beta_x_match': 0.0}\n"
        ),
    )
    got = _program_kwarg_for(run, _problem("beta_x_match", "chrom_x_match"))
    # The gate must have synthesized a fallback from typed_objectives —
    # the regex-from-text path would have failed too (no chromaticity
    # keyword in the free-text), so we know the synthesized-from-typed
    # branch fired.
    assert got is not None
    assert got is not run.objective_program
    assert "chrom_x_match" in got.source, (
        "gate returned a program that doesn't cover chrom_x_match; the "
        "synthesized-from-typed fallback should have kicked in"
    )
