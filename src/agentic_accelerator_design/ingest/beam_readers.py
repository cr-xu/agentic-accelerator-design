"""Readers for user-supplied particle-beam distribution files.

Every reader returns a Cheetah ``ParticleBeam`` — the framework's native
particle representation, which already exposes ``beta_x``, ``alpha_x``,
``emittance_x``, etc. as computed properties. Twiss extraction to our
``BeamInput`` happens in ``beam_twiss.py``.

Dispatch is by **file contents**, not extension: SDDS in particular can
ship with arbitrary extensions, and users shouldn't have to rename
their files. The first 16 bytes tell us which reader to call:

    - openPMD HDF5:   ``\x89HDF\r\n\x1a\n`` (HDF5 standard magic)
    - Elegant SDDS:   ASCII ``SDDS`` followed by a version digit (SDDS1
      through the current SDDS5, with room for future bumps) — soliday.sdds
      writes newer version headers than the pre-2020 tools expected.
    - Cheetah pickle: ``\x80`` (pickle protocol marker) + protocol byte

If the header matches none of those we raise BeamFormatError with a
message that lists the recognized formats.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

# HDF5 files always start with these 8 bytes (spec: "HDF5 Format
# Specification § File Signature").
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
# SDDS uses an ASCII header line: ``SDDS`` followed by a version digit
# (1..9 today; version currently ranges up to 5 in soliday.sdds
# 5.7.6). The rest of the file may be ASCII or binary; the header
# prefix is always ASCII. We accept any 1-digit version so a future
# writer bumping to SDDS6+ doesn't silently break the sniffer.
_SDDS_PREFIX = b"SDDS"
# Python pickle protocols 2-5 all start with the PROTO opcode 0x80
# followed by a single byte in {0x02..0x05}. Protocol 0/1 pickles are
# essentially unused today, so we don't sniff for them.
_PICKLE_PROTO = 0x80


class BeamFormatError(ValueError):
    """Raised when a beam file's contents can't be interpreted."""


def read_beam_file(path: str | Path) -> Any:
    """Load a beam-distribution file and return a Cheetah ``ParticleBeam``.

    Dispatch is by content sniffing on the first 16 bytes, not by file
    extension — SDDS is often stored with arbitrary extensions, and we
    don't want users renaming files just to satisfy us.
    """
    p = Path(path)
    if not p.exists():
        raise BeamFormatError(f"beam file not found: {p!s}")
    if not p.is_file():
        raise BeamFormatError(f"beam path is not a file: {p!s}")

    with p.open("rb") as f:
        header = f.read(16)

    if header.startswith(_HDF5_MAGIC):
        return _read_openpmd_hdf5(p)
    if (
        header.startswith(_SDDS_PREFIX)
        and len(header) > len(_SDDS_PREFIX)
        and chr(header[len(_SDDS_PREFIX)]).isdigit()
    ):
        return _read_sdds_beam(p)
    if len(header) >= 2 and header[0] == _PICKLE_PROTO and 2 <= header[1] <= 5:
        return _read_cheetah_pickle(p)

    raise BeamFormatError(
        f"unrecognized beam file {p!s}: first 16 bytes {header!r} match "
        f"no known format (openPMD HDF5, Elegant SDDS, or Cheetah pickle)."
    )


# ---------- format-specific readers ----------


def _read_openpmd_hdf5(path: Path):
    try:
        import cheetah
        import pmd_beamphysics
        import torch
    except ImportError as exc:  # pragma: no cover
        raise BeamFormatError(
            f"reading openPMD HDF5 requires cheetah-accelerator + "
            f"openpmd-beamphysics: {exc}"
        ) from exc
    try:
        # Load once so we can pull the mean per-particle energy as our
        # reference energy; Cheetah's from_openpmd_file requires it as an
        # explicit arg because openPMD doesn't standardize a "reference
        # energy" field across generators.
        pg = pmd_beamphysics.ParticleGroup(str(path))
        ref_energy = float(pg.energy.mean())
        return cheetah.ParticleBeam.from_openpmd_particlegroup(
            pg, energy=torch.tensor(ref_energy)
        )
    except Exception as exc:
        raise BeamFormatError(
            f"failed to load openPMD HDF5 from {path!s}: {exc}"
        ) from exc


def _read_sdds_beam(path: Path):
    try:
        import cheetah
    except ImportError as exc:  # pragma: no cover
        raise BeamFormatError(
            f"reading SDDS beam requires cheetah-accelerator: {exc}"
        ) from exc
    try:
        return cheetah.ParticleBeam.from_elegant(str(path))
    except Exception as exc:
        raise BeamFormatError(f"failed to load SDDS beam from {path!s}: {exc}") from exc


def _read_cheetah_pickle(path: Path):
    try:
        import cheetah  # noqa: F401  needed so pickle can resolve ParticleBeam
    except ImportError as exc:  # pragma: no cover
        raise BeamFormatError(
            f"reading a Cheetah pickle requires cheetah-accelerator: {exc}"
        ) from exc
    try:
        with path.open("rb") as f:
            obj = pickle.load(f)
    except Exception as exc:
        raise BeamFormatError(f"failed to unpickle beam from {path!s}: {exc}") from exc
    # Sanity-check: pickles can hold anything, so reject anything that
    # doesn't look like a Cheetah beam. Duck-type on the properties we'll
    # need in beam_twiss rather than importing ParticleBeam for isinstance.
    required_attrs = ("beta_x", "alpha_x", "emittance_x", "energy")
    missing = [a for a in required_attrs if not hasattr(obj, a)]
    if missing:
        raise BeamFormatError(
            f"pickle at {path!s} is not a Cheetah beam "
            f"(missing attributes: {missing})"
        )
    return obj
