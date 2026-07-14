"""Integration tests for the beam-file fast path in _run_pipeline."""

import asyncio
import pickle
import threading

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.server import Run, _requirements_from_beam_file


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


def test_requirements_from_beam_file_produces_parsed_requirements(tmp_path):
    from agentic_accelerator_design.models import resolved_beam

    run = _make_run()
    run.beam_file_path = str(_pickle_beam(tmp_path))

    req = _requirements_from_beam_file(run)

    assert req is not None
    beam = resolved_beam(req)
    assert beam.particle == "electron"
    assert beam.twiss_x.beta_m > 0
    assert "Beam file:" in req.notes.beam
    # The prompt is stashed as an entry in the loose objectives list so
    # derive_bo_objectives / the LLM reporter still see the user's intent.
    assert req.objectives == ["ingest my beam please"]


def test_requirements_from_beam_file_returns_none_on_bad_file(tmp_path):
    run = _make_run()
    bad = tmp_path / "not_a_beam.pkl"
    bad.write_bytes(b"garbage that isnt any format")
    run.beam_file_path = str(bad)

    req = _requirements_from_beam_file(run)

    assert req is None


def test_pipeline_promotes_beam_file_to_prefilled_requirements(tmp_path, monkeypatch):
    """When beam_file_path is set and no requirements are given, the
    pipeline should build ParsedRequirements from the file so the design
    loop (LLM or lattice-file bypass) can then run against a real beam."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    run.beam_file_path = str(_pickle_beam(tmp_path))

    # We can't run the whole pipeline (it would call the LLM planner);
    # instead verify the requirements-building step in isolation.
    from agentic_accelerator_design.models import resolved_beam

    req = _requirements_from_beam_file(run)
    assert req is not None
    assert resolved_beam(req).energy_eV > 0
