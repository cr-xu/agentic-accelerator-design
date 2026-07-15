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
from agentic_accelerator_design.server import Run, _populate_typed_objectives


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


def test_populates_via_llm_when_config_available(monkeypatch):
    """resolve_report_llm_config returns → LLM path runs → event carries
    deterministic=False when the user's objectives were non-empty."""

    def _ok_config(*_a, **_kw):
        return LLMRuntimeConfig(
            model="fake",
            provider="openai",
            api_key="sk-fake",
            api_base=AnyUrl("https://fake.example.com/v1"),
        )

    calls: list[dict] = []

    def _fake_transform(requirements, config):
        calls.append({"n_obj": len(requirements.objectives)})
        return [TwissMatch(beta_x_m=3.0)]

    def _fake_program_transform(requirements, config):
        # Mirror _fake_transform for the ObjectiveProgram path so the test
        # doesn't make a real HTTP call to LiteLLM.
        return ObjectiveProgram(
            name="test", source="def objective(sim_output):\n    return {}\n"
        )

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _ok_config)
    monkeypatch.setattr(server_module, "transform_objectives", _fake_transform)
    monkeypatch.setattr(
        server_module, "transform_objectives_to_program", _fake_program_transform
    )

    run = _run(objectives=["match beta_x = 3.0 m"])
    _populate_typed_objectives(run)

    assert calls == [{"n_obj": 1}]
    assert run.typed_objectives is not None
    assert len(run.typed_objectives) == 1
    assert isinstance(run.typed_objectives[0], TwissMatch)
    assert run.objective_program is not None
    assert run.objective_program.name == "test"

    events = _step_events(run, "step-objectives")
    assert len(events) == 1
    assert events[0]["status"] == "done"
    assert events[0]["deterministic"] is False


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
    run.typed_objectives, and the source is persisted to
    runs/<id>/objective_program.json so past-run replay + the reporter can
    surface the LLM's translation."""

    def _no_config(*_a, **_kw):
        raise RuntimeError("no env vars set")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _run(objectives=["match beta_x = 3.0 m"])
    _populate_typed_objectives(run)

    assert run.objective_program is not None
    assert run.objective_program.name == "regex_fallback"
    assert "beta_x_match" in run.objective_program.source
    # Artifact was written next to requirements.json / stage_plan.json etc.
    artifact_path = tmp_path / run.run_id / "objective_program.json"
    assert artifact_path.exists()
    import json

    payload = json.loads(artifact_path.read_text())
    assert payload["name"] == "regex_fallback"
    assert "def objective(sim_output)" in payload["source"]
    assert isinstance(payload["rationale"], str)
