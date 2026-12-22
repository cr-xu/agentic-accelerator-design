"""_populate_objective_program caches the loose→typed transform on Run and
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
    DesignVariable,
    NotesBundle,
    OptimizationProblem,
    ParsedRequirements,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import ObjectiveProgram
from agentic_accelerator_design.server import (
    Run,
    _populate_objective_program,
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
    _populate_objective_program(run)

    assert run.objective_program.expected_keys == ["beta_x_match"]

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
    _populate_objective_program(run)

    assert len(llm_calls) == 1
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
    _populate_objective_program(run)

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
        _populate_objective_program(run)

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
    _populate_objective_program(run)

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["deterministic"] is True
    # The regex fallback injected MinimizeFinalBeta so BO always has a
    # scalar surface.
    assert run.objective_program.expected_keys == ["final_beta_x", "final_beta_y"]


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
    _populate_objective_program(run)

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


def test_program_kwarg_for_requires_prepared_program():
    import pytest

    with pytest.raises(ValueError, match="No objective program"):
        _program_kwarg_for(_run(), _problem("size"))


def test_program_kwarg_for_validates_all_requested_keys():
    import pytest

    from agentic_accelerator_design.simulation_backends.output import SimulationOutput

    run = _run()
    point = _twiss()
    run.simulation_output = SimulationOutput(
        SimulationResult(
            status="ok",
            incoming=point,
            outgoing=point,
            per_element=[point],
            total_length_m=0,
        )
    )
    run.objective_program = ObjectiveProgram(
        name="size",
        source=(
            "def objective(sim_output):\n    return {'size': sim_output.result.outgoing.sigma_x_m}"
        ),
    )
    assert _program_kwarg_for(run, _problem("size")) is run.objective_program
    with pytest.raises(ValueError, match="missing"):
        _program_kwarg_for(run, _problem("size", "missing"))
