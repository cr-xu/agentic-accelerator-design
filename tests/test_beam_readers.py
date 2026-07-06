"""Tests for beam-distribution file readers (content sniffed, extension-agnostic)."""

import pickle
from pathlib import Path

import pytest

from agentic_accelerator_design.ingest import (
    BeamFormatError,
    read_beam_file,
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


def test_read_beam_file_rejects_missing_path(tmp_path):
    with pytest.raises(BeamFormatError, match="not found"):
        read_beam_file(tmp_path / "ghost.pkl")


def test_read_beam_file_rejects_directory(tmp_path):
    with pytest.raises(BeamFormatError, match="not a file"):
        read_beam_file(tmp_path)


def test_read_beam_file_rejects_unrecognized_content(tmp_path):
    junk = tmp_path / "beam.junk"
    junk.write_text("not any known beam format")
    with pytest.raises(BeamFormatError, match="unrecognized beam file"):
        read_beam_file(junk)


def test_read_cheetah_pickle_roundtrips_regardless_of_extension(cheetah_beam, tmp_path):
    # Deliberately use a wrong-looking extension to prove dispatch is
    # by content, not by name.
    path = tmp_path / "beam.junk"
    with path.open("wb") as f:
        pickle.dump(cheetah_beam, f)
    loaded = read_beam_file(path)
    assert float(loaded.beta_x) == pytest.approx(5.0, rel=0.05)
    assert float(loaded.beta_y) == pytest.approx(3.0, rel=0.05)


def test_read_cheetah_pickle_rejects_non_beam_pickle(tmp_path):
    junk_path = tmp_path / "junk.pkl"
    with junk_path.open("wb") as f:
        pickle.dump({"not": "a beam"}, f)
    with pytest.raises(BeamFormatError, match="not a Cheetah beam"):
        read_beam_file(junk_path)


def test_read_cheetah_pickle_reports_load_error(tmp_path):
    # Pickle-protocol-marker prefix so sniffing routes here, then load fails.
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"\x80\x04 not a pickle after the marker")
    with pytest.raises(BeamFormatError, match="failed to unpickle"):
        read_beam_file(corrupt)


def test_read_beam_file_hdf5_content_dispatch_ignores_extension(cheetah_beam, tmp_path):
    """Save HDF5 with a wrong-looking extension; content sniffing still routes it."""
    path = tmp_path / "beam.notreally"  # NOT .h5
    try:
        cheetah_beam.save_as_openpmd_h5(str(path))
    except AttributeError:
        pytest.skip("this Cheetah version lacks save_as_openpmd_h5")
    loaded = read_beam_file(path)
    assert float(loaded.beta_x) == pytest.approx(5.0, rel=0.1)


def test_read_beam_file_sdds_header_routes_to_sdds_reader(tmp_path):
    """A file whose first bytes look like SDDS is routed to the SDDS reader
    even though its extension is arbitrary and its body isn't a real SDDS."""
    sdds_ish = tmp_path / "beam.arbitrary"
    sdds_ish.write_bytes(b"SDDS1\n! garbage after the header\n")
    with pytest.raises(BeamFormatError, match="failed to load SDDS beam"):
        read_beam_file(sdds_ish)


def test_read_beam_file_empty_file(tmp_path):
    empty = tmp_path / "empty.dat"
    empty.write_bytes(b"")
    with pytest.raises(BeamFormatError, match="unrecognized beam file"):
        read_beam_file(empty)
