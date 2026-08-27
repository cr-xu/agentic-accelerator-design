"""Unified parser tests (Commit 0 of the HPC-completion arc).

Post-D the parser LLM ALWAYS runs on ingestion — the pre-D fast-path skip
that bypassed the LLM when a beam file was supplied is gone. The parser
receives whatever combination of typed prompt + beam file summary +
lattice file summary the user provided, synthesizes a coherent
ParsedRequirements, and (when a beam file is supplied) has its ``incoming``
field overlaid with the file-authoritative BeamInput regardless of what
the LLM emitted.

When the LLM path is unavailable (env unset, monkey-patched to raise,
API error, JSON parse error), ``_parse_step`` falls back to a
deterministic ParsedRequirements built from the file contexts alone —
preserving the "CI/tests never need network" story as a specific
corner rather than as the default behavior.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    TwissPlane,
)
from agentic_accelerator_design.parser import (
    build_beam_summary,
    build_lattice_summary,
    parse_requirements,
)
from agentic_accelerator_design.server import Run, _parse_step


@pytest.fixture
def make_run():
    """Fixture that creates Run objects with a properly-managed event loop.

    Every loop created inside a test gets closed at teardown so a stray
    daemon thread from a later test file can't trigger an "Event loop is
    closed" warning that pytest attributes to whatever test is running
    when the warning fires.
    """
    created: list[tuple[asyncio.AbstractEventLoop, threading.Thread]] = []

    def _factory(prompt: str = "") -> Run:
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        created.append((loop, thread))
        return Run(run_id="r-unified", loop=loop, prompt=prompt)

    yield _factory

    for loop, _thread in created:
        loop.call_soon_threadsafe(loop.stop)
    for loop, thread in created:
        thread.join(timeout=1.0)
        if not loop.is_closed():
            loop.close()


def _flush_events(run: Run) -> None:
    """Barrier: wait for all queued run.push callbacks to actually run.

    Run.push schedules a _deliver call via loop.call_soon_threadsafe; the
    entry only lands on _history once _deliver executes on the loop
    thread. Assertions on _history immediately after _parse_step returns
    are racy without a barrier. Round-tripping a zero-sleep coroutine
    through the same loop guarantees all previously-scheduled callbacks
    have run.
    """
    fut = asyncio.run_coroutine_threadsafe(asyncio.sleep(0), run._loop)
    fut.result(timeout=1.0)


def _beam(beta_x: float = 5.0, beta_y: float = 3.0) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=beta_x),
        twiss_y=TwissPlane(beta_m=beta_y),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


# ---------------------------------------------------------------------------
# build_beam_summary / build_lattice_summary — the physicist-readable
# digests the parser LLM sees as context.
# ---------------------------------------------------------------------------


def test_build_beam_summary_captures_particle_energy_twiss_emittance():
    """The summary must include every field the LLM needs to reason
    about matching goals — particle, energy in both eV and GeV, β/α/η
    per plane, normalized emittances."""
    beam = _beam(beta_x=7.5, beta_y=4.2)
    summary = build_beam_summary(beam)

    assert "electron" in summary
    assert (
        "1e+09" in summary
        or "1.0e+09" in summary
        or "1 GeV" in summary
        or "1 " in summary
    )
    assert "7.5" in summary  # beta_x
    assert "4.2" in summary  # beta_y
    assert "1e-06" in summary or "1e-6" in summary  # emittance


def test_build_lattice_summary_captures_element_counts_and_topology_marker():
    """The summary names element kinds + counts + total length + a
    topology hint keyed on bend geometry (chicane / achromat / ring /
    spectrometer / linear-transport)."""
    linear = LatticeDesign(
        name="LINEAR",
        elements=[
            Drift(name="d1", length_m=1.0),
            Quadrupole(name="qf", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="d2", length_m=1.0),
            Quadrupole(name="qd", length_m=0.2, k1_1_per_m2=-1.0),
        ],
    )
    summary = build_lattice_summary(linear)
    assert "LINEAR" in summary
    assert "4 elements" in summary
    assert "2 drifts" in summary
    assert "2 quadrupoles" in summary
    assert "no dipoles" in summary
    assert "linear transport" in summary.lower()


def test_build_lattice_summary_flags_chicane_topology():
    """A 4-dipole (+θ, −θ, −θ, +θ) sequence gets flagged as chicane so
    the LLM can synthesize an R_56 bunch-compression goal."""
    theta = 0.05
    lattice = LatticeDesign(
        name="CHICANE",
        elements=[
            Dipole(name="b1", length_m=0.5, bend_angle_rad=+theta),
            Drift(name="d1", length_m=1.0),
            Dipole(name="b2", length_m=0.5, bend_angle_rad=-theta),
            Drift(name="d2", length_m=1.0),
            Dipole(name="b3", length_m=0.5, bend_angle_rad=-theta),
            Drift(name="d3", length_m=1.0),
            Dipole(name="b4", length_m=0.5, bend_angle_rad=+theta),
        ],
    )
    summary = build_lattice_summary(lattice)
    assert "chicane" in summary.lower()
    assert "R_56" in summary or "compression" in summary.lower()


def test_build_lattice_summary_flags_ring_topology():
    """A closed cell whose bend sum ≈ 2π gets flagged as ring so the LLM
    can synthesize a periodic-Twiss / chromaticity goal."""
    per_cell = 2 * 3.141592653589793
    lattice = LatticeDesign(
        name="RING",
        elements=[
            Dipole(name=f"b{i}", length_m=1.0, bend_angle_rad=per_cell / 4)
            for i in range(4)
        ],
    )
    summary = build_lattice_summary(lattice)
    assert "ring" in summary.lower() or "closed" in summary.lower() or "2π" in summary


# ---------------------------------------------------------------------------
# parse_requirements — LLM path with beam/lattice summary kwargs
# ---------------------------------------------------------------------------


def _stub_llm_response(payload: dict):
    """Build a fake LiteLLM completion response with the given JSON body."""

    def _completion(**_kwargs):
        import json as _json

        return {"choices": [{"message": {"content": _json.dumps(payload)}}]}

    return _completion


def test_parse_requirements_threads_beam_summary_into_user_prompt():
    """The beam_summary kwarg must reach the LLM user prompt so the
    model can synthesize an incoming-beam-aware goal. Capture the messages
    the completion client received and verify the summary text is there."""
    captured: dict = {}

    def _capture_completion(**kwargs):
        captured.update(kwargs)
        import json as _json

        return {
            "choices": [
                {
                    "message": {
                        "content": _json.dumps(
                            {
                                "goal": "match β at exit",
                                "incoming": {
                                    "kind": "described",
                                    "beam": _beam().model_dump(mode="json"),
                                },
                                "objectives": ["beta_x = 3.0 m at exit"],
                            }
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub-model", api_key="stub", api_base="http://stub"
    )
    parse_requirements(
        prompt="",
        config=config,
        completion_client=_capture_completion,
        beam_summary="Particle: electron at 1.9e6 eV; β_x=0.1 m β_y=0.1 m.",
        lattice_summary="Lattice `USER`: 3 elements — 2 quadrupoles, 1 drift.",
    )

    user_msg = captured["messages"][1]["content"]
    assert "Incoming beam (from uploaded file):" in user_msg
    assert "β_x=0.1 m" in user_msg
    assert "Lattice (from uploaded file):" in user_msg
    assert "2 quadrupoles" in user_msg


def test_parse_requirements_signals_empty_prompt_when_only_files_given():
    """When the user typed no prompt but files are supplied, the user-
    message payload must include a clear "no typed prompt — synthesize
    from files" marker so the LLM knows to fall back to the FILE CONTEXT
    guidance in the system prompt."""
    captured: dict = {}

    def _capture(**kwargs):
        captured.update(kwargs)
        import json as _json

        return {
            "choices": [
                {
                    "message": {
                        "content": _json.dumps(
                            {"goal": "g", "incoming": {"kind": "periodic"}}
                        )
                    }
                }
            ]
        }

    config = SimpleNamespace(
        litellm_model="stub", api_key="stub", api_base="http://stub"
    )
    parse_requirements(
        prompt="",
        config=config,
        completion_client=_capture,
        beam_summary="Particle: electron at 1 GeV.",
    )
    user_msg = captured["messages"][1]["content"]
    assert "no typed prompt" in user_msg.lower()


# ---------------------------------------------------------------------------
# _parse_step — the pipeline entry point that runs LLM or deterministic
# fallback and (when a beam file was loaded) overlays the file-derived
# beam onto incoming.
# ---------------------------------------------------------------------------


def test_parse_step_uses_llm_when_config_resolves(monkeypatch, tmp_path, make_run):
    """Green-path: resolve_report_llm_config returns a config, LLM
    returns a valid ParsedRequirements, parser emits done with
    mode=llm."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(
        server_module,
        "resolve_report_llm_config",
        lambda: SimpleNamespace(
            litellm_model="stub", api_key="stub", api_base="http://stub"
        ),
    )

    def _stub_parser(prompt, config, beam_summary=None, lattice_summary=None):
        # Confirm the summaries got threaded through.
        assert beam_summary is not None
        assert "electron" in beam_summary
        return ParsedRequirements(
            goal="match β at exit",
            incoming=BeamDescription(beam=_beam()),
            objectives=["beta_x = 3.0 m at exit"],
            notes=NotesBundle(),
        )

    monkeypatch.setattr(server_module, "parse_requirements", _stub_parser)

    run = make_run(prompt="")
    beam = _beam()
    _parse_step(run, beam=beam, beam_summary=build_beam_summary(beam))
    _flush_events(run)

    assert run.parsed_requirements is not None
    assert run.parsed_requirements.goal == "match β at exit"
    step_events = [
        e["data"]
        for e in run._history
        if e.get("event") == "step" and e["data"].get("step") == "step-parser"
    ]
    done = next(d for d in step_events if d["status"] == "done")
    assert done["mode"] == "llm"


def test_parse_step_falls_back_deterministically_when_config_unavailable(
    monkeypatch, tmp_path, make_run
):
    """When resolve_report_llm_config raises, _parse_step must NOT
    propagate the exception — it must degrade to the deterministic
    fallback and emit done with mode=deterministic + fallback_reason.
    This is the load-bearing invariant that lets fast-path E2E tests
    monkey-patch the resolver to raise without breaking the pipeline."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _no_config():
        raise RuntimeError("LLM env vars unset")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)

    def _fail_if_called(*_a, **_kw):
        raise AssertionError("parser must NOT be called when config unavailable")

    monkeypatch.setattr(server_module, "parse_requirements", _fail_if_called)

    run = make_run(prompt="hello world")
    run.beam_file_path = "/tmp/synthetic-beam-path.pkl"
    beam = _beam()
    _parse_step(run, beam=beam, beam_summary=build_beam_summary(beam))
    _flush_events(run)

    assert run.parsed_requirements is not None
    step_events = [
        e["data"]
        for e in run._history
        if e.get("event") == "step" and e["data"].get("step") == "step-parser"
    ]
    done = next(d for d in step_events if d["status"] == "done")
    assert done["mode"] == "deterministic"
    assert "LLM config unavailable" in done["fallback_reason"]


def test_parse_step_falls_back_when_llm_call_raises(monkeypatch, tmp_path, make_run):
    """When resolve_report_llm_config succeeds but the LLM call itself
    raises (network error, API rate limit, JSON parse error), the same
    deterministic-fallback branch fires and the pipeline continues."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(
        server_module,
        "resolve_report_llm_config",
        lambda: SimpleNamespace(
            litellm_model="stub", api_key="stub", api_base="http://stub"
        ),
    )

    def _llm_boom(*_a, **_kw):
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(server_module, "parse_requirements", _llm_boom)

    run = make_run(prompt="tune it")
    run.beam_file_path = "/tmp/synthetic.pkl"
    beam = _beam()
    _parse_step(run, beam=beam, beam_summary=build_beam_summary(beam))
    _flush_events(run)

    step_events = [
        e["data"]
        for e in run._history
        if e.get("event") == "step" and e["data"].get("step") == "step-parser"
    ]
    done = next(d for d in step_events if d["status"] == "done")
    assert done["mode"] == "deterministic"
    assert "LLM parser failed" in done["fallback_reason"]


def test_parse_step_overlays_file_beam_onto_incoming(monkeypatch, tmp_path, make_run):
    """File-derived beam is authoritative — even if the LLM emitted a
    different (or placeholder / hallucinated) incoming beam, the file's
    beam data must overlay it. Downstream BO simulates against the file
    beam; anything else would mean the run's requirements display disagrees
    with what actually optimized."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(
        server_module,
        "resolve_report_llm_config",
        lambda: SimpleNamespace(
            litellm_model="stub", api_key="stub", api_base="http://stub"
        ),
    )

    # LLM invents a completely different beam (proton at 100 MeV) — the
    # overlay must throw it away in favor of the file's electron @ 1 GeV.
    llm_beam = BeamInput(
        particle="proton",
        energy_eV=1.0e8,
        twiss_x=TwissPlane(beta_m=99.0),
        twiss_y=TwissPlane(beta_m=99.0),
        emittance_x_normalized_m_rad=1e-3,
        emittance_y_normalized_m_rad=1e-3,
    )

    def _hallucinating_parser(prompt, config, beam_summary=None, lattice_summary=None):
        return ParsedRequirements(
            goal="do stuff",
            incoming=BeamDescription(beam=llm_beam),
            objectives=[],
            notes=NotesBundle(),
        )

    monkeypatch.setattr(server_module, "parse_requirements", _hallucinating_parser)

    run = make_run(prompt="whatever")
    run.beam_file_path = "/tmp/synthetic.pkl"
    file_beam = _beam()  # electron at 1 GeV, β=5m/3m
    _parse_step(run, beam=file_beam, beam_summary=build_beam_summary(file_beam))

    from agentic_accelerator_design.models import resolved_beam

    resolved = resolved_beam(run.parsed_requirements)
    # File wins: electron, not proton; β=5m not 99m.
    assert resolved.particle == "electron"
    assert resolved.energy_eV == pytest.approx(1.0e9)
    assert resolved.twiss_x.beta_m == pytest.approx(5.0)


def test_parse_step_persists_requirements_artifact(monkeypatch, tmp_path, make_run):
    """The artifact file is what /api/runs shows and what F1c
    checkpointing will read — must be written on both the LLM and
    deterministic paths."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _no_config():
        raise RuntimeError("no llm")

    monkeypatch.setattr(server_module, "resolve_report_llm_config", _no_config)

    run = make_run(prompt="")
    run.beam_file_path = "/tmp/whatever.pkl"
    beam = _beam()
    _parse_step(run, beam=beam, beam_summary=build_beam_summary(beam))

    artifact = tmp_path / "r-unified" / "requirements.json"
    assert artifact.exists()
    import json as _json

    payload = _json.loads(artifact.read_text())
    assert payload["incoming"]["kind"] == "described"
    assert payload["incoming"]["beam"]["particle"] == "electron"


def test_regex_transform_warns_before_injecting_default_minimize_beta(caplog):
    """The silent-inject bug is fixed with a WARNING log — future callers
    that ship with a real logging config will see it. This test just
    ensures the log fires when the injection branch is taken."""
    import logging as _logging

    from agentic_accelerator_design.models import NotesBundle, ParsedRequirements
    from agentic_accelerator_design.objectives_transform import (
        transform_objectives_regex,
    )

    reqs = ParsedRequirements(
        goal="do something",
        incoming=BeamDescription(beam=_beam()),
        # A prose objective the regex won't recognize as scorable.
        objectives=["make the beam very small at the fodo exit"],
        notes=NotesBundle(),
    )

    with caplog.at_level(
        _logging.WARNING, logger="agentic_accelerator_design.objectives_transform"
    ):
        typed = transform_objectives_regex(reqs)

    # Default MinimizeFinalBeta was injected.
    from agentic_accelerator_design.objectives_transform import MinimizeFinalBeta

    assert any(isinstance(o, MinimizeFinalBeta) for o in typed)
    # And the warning fired.
    assert any(
        "No scorable objective recognized" in record.message
        for record in caplog.records
    )
