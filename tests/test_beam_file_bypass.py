"""Integration tests for the beam-file ingestion path in _run_pipeline.

Post-D unified parser: what used to be ``_requirements_from_beam_file``
(a full ParsedRequirements builder that bypassed the LLM parser) is now
split into a ``_load_beam_file_context`` loader that produces the
(beam, summary) pair the parser LLM consumes, plus a
``_deterministic_requirements_from_context`` fallback used only when the
LLM path is unavailable. These tests exercise both halves in isolation.
"""

import asyncio
import pickle
import threading

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.server import (
    Run,
    _deterministic_requirements_from_context,
    _load_beam_file_context,
)


def _pickle_beam(tmp_path):
    """Save a Cheetah ParticleBeam pickle with known Twiss for reuse."""
    import cheetah
    import torch

    beam = cheetah.ParticleBeam.from_twiss(
        num_particles=2000,
        beta_x=torch.tensor(5.0),
        alpha_x=torch.tensor(0.0),
        emittance_x=torch.tensor(1e-9),
        beta_y=torch.tensor(3.0),
        alpha_y=torch.tensor(0.5),
        emittance_y=torch.tensor(2e-9),
        sigma_p=torch.tensor(1e-4),
        energy=torch.tensor(1e9),
        species=cheetah.Species("electron"),
    )
    path = tmp_path / "beam.pkl"
    with path.open("wb") as f:
        pickle.dump(beam, f)
    return path


def _make_run() -> Run:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return Run(run_id="r-beamfile", loop=loop, prompt="ingest my beam please")


def test_load_beam_file_context_returns_beam_and_summary(tmp_path):
    """The loader produces (BeamInput, summary_text) tuples the unified
    parser consumes. Both slots are load-bearing: beam is the authoritative
    incoming beam that overlays whatever the LLM emitted; summary is the
    physicist-readable text handed to the LLM as file context."""
    run = _make_run()
    run.beam_file_path = str(_pickle_beam(tmp_path))

    result = _load_beam_file_context(run)

    assert result is not None
    beam, summary = result
    assert beam.particle == "electron"
    assert beam.twiss_x.beta_m > 0
    # Summary is a physicist-readable one-paragraph digest that names the
    # key physics fields the LLM needs to reason about matching goals.
    assert "electron" in summary
    assert "eV" in summary
    assert "β_x" in summary or "beta" in summary.lower()


def test_load_beam_file_context_returns_none_on_bad_file(tmp_path):
    """A malformed beam file makes the loader push an error event and
    return None — the caller (``_run_pipeline``) bails cleanly rather than
    propagating a torch/cheetah traceback."""
    run = _make_run()
    bad = tmp_path / "not_a_beam.pkl"
    bad.write_bytes(b"garbage that isnt any format")
    run.beam_file_path = str(bad)

    result = _load_beam_file_context(run)

    assert result is None


def test_deterministic_fallback_produces_parsed_requirements(tmp_path):
    """The deterministic-fallback builder used when the LLM path is
    unavailable: given the beam loaded from file, construct the
    minimal ParsedRequirements today's pre-D fast path would have built.
    The user's typed prompt lands in objectives verbatim (pre-D behavior)."""
    from agentic_accelerator_design.models import resolved_beam

    run = _make_run()
    run.beam_file_path = str(_pickle_beam(tmp_path))
    beam, _summary = _load_beam_file_context(run)

    req = _deterministic_requirements_from_context(run, beam, lattice=None)

    resolved = resolved_beam(req)
    assert resolved.particle == "electron"
    assert resolved.twiss_x.beta_m > 0
    assert "Beam file:" in req.notes.beam
    assert req.objectives == ["ingest my beam please"]
    # Goal string carries the beam file name so the user (and downstream
    # LLM judges) can trace what physics went into the run.
    assert "beam" in req.goal.lower()
