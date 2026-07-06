"""Tests for beam-distribution file readers."""

import pickle
from pathlib import Path

import pytest

from agentic_accelerator_design.ingest import (
    BeamFormatError,
    read_beam_file,
    supported_beam_extensions,
)


@pytest.fixture
def cheetah_beam():
    """A modest ParticleBeam with easily-checkable Twiss for round-trip tests."""
    import cheetah
    import torch

    return cheetah.ParticleBeam.from_twiss(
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


def test_supported_extensions_covers_openpmd_sdds_pickle():
    exts = supported_beam_extensions()
    for e in (".h5", ".hdf5", ".sdds", ".out", ".bun", ".beam", ".pkl", ".pickle"):
        assert e in exts


def test_read_beam_file_rejects_missing_path(tmp_path):
    with pytest.raises(BeamFormatError, match="not found"):
        read_beam_file(tmp_path / "ghost.pkl")


def test_read_beam_file_rejects_unknown_extension(tmp_path):
    junk = tmp_path / "beam.junk"
    junk.write_text("nothing here")
    with pytest.raises(BeamFormatError, match="unsupported"):
        read_beam_file(junk)


def test_read_beam_file_rejects_directory(tmp_path):
    with pytest.raises(BeamFormatError, match="not a file"):
        read_beam_file(tmp_path)


def test_read_cheetah_pickle_roundtrips(cheetah_beam, tmp_path):
    path = tmp_path / "beam.pkl"
    with path.open("wb") as f:
        pickle.dump(cheetah_beam, f)
    loaded = read_beam_file(path)
    # Twiss survives the pickle round-trip.
    assert float(loaded.beta_x) == pytest.approx(5.0, rel=0.05)
    assert float(loaded.beta_y) == pytest.approx(3.0, rel=0.05)


def test_read_cheetah_pickle_rejects_non_beam_pickle(tmp_path):
    junk_path = tmp_path / "junk.pkl"
    with junk_path.open("wb") as f:
        pickle.dump({"not": "a beam"}, f)
    with pytest.raises(BeamFormatError, match="not a Cheetah beam"):
        read_beam_file(junk_path)


def test_read_cheetah_pickle_reports_load_error(tmp_path):
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"\x00\x01\x02\x03 not a pickle")
    with pytest.raises(BeamFormatError, match="failed to unpickle"):
        read_beam_file(corrupt)


def test_read_beam_file_hdf5_dispatch(cheetah_beam, tmp_path):
    """openPMD round-trip via Cheetah's own writer."""
    path = tmp_path / "beam.h5"
    try:
        cheetah_beam.save_as_openpmd_h5(str(path))
    except AttributeError:
        pytest.skip("this Cheetah version lacks save_as_openpmd_h5")
    loaded = read_beam_file(path)
    assert float(loaded.beta_x) == pytest.approx(5.0, rel=0.1)
