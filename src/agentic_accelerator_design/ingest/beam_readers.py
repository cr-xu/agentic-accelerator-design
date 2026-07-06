"""Readers for user-supplied particle-beam distribution files.

Every reader returns a Cheetah ``ParticleBeam`` — the framework's native
particle representation, which already exposes ``beta_x``, ``alpha_x``,
``emittance_x``, etc. as computed properties. Twiss extraction to our
``BeamInput`` happens in ``beam_twiss.py``.

Supported file extensions:
    - ``.h5`` / ``.hdf5``: openPMD-beamphysics HDF5 (via Cheetah's
      ``from_openpmd_file``, which uses ``pmd_beamphysics`` under the hood)
    - ``.sdds`` / ``.out`` / ``.bun`` / ``.beam``: Elegant SDDS particle
      output (via Cheetah's ``from_elegant``, which uses ``soliday.sdds``)
    - ``.pkl`` / ``.pickle``: Cheetah ``ParticleBeam`` pickle (stdlib
      ``pickle.load`` — the object round-trips because ParticleBeam is a
      ``torch.nn.Module`` and its buffers pickle natively)
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

_OPENPMD_SUFFIXES = frozenset({".h5", ".hdf5"})
_SDDS_SUFFIXES = frozenset({".sdds", ".out", ".bun", ".beam"})
_PICKLE_SUFFIXES = frozenset({".pkl", ".pickle"})


class BeamFormatError(ValueError):
    """Raised when a beam file's extension or contents can't be interpreted."""


def read_beam_file(path: str | Path) -> Any:
    """Load a beam-distribution file and return a Cheetah ``ParticleBeam``.

    Dispatch is by file extension only; contents aren't sniffed. Fails
    with a helpful message when the extension isn't in the supported
    set or when the reader raises.
    """
    p = Path(path)
    if not p.exists():
        raise BeamFormatError(f"beam file not found: {p!s}")
    if not p.is_file():
        raise BeamFormatError(f"beam path is not a file: {p!s}")

    suffix = p.suffix.lower()
    if suffix in _OPENPMD_SUFFIXES:
        return _read_openpmd_hdf5(p)
    if suffix in _SDDS_SUFFIXES:
        return _read_sdds_beam(p)
    if suffix in _PICKLE_SUFFIXES:
        return _read_cheetah_pickle(p)
    raise BeamFormatError(
        f"unsupported beam file extension {suffix!r}; supported: "
        f"{sorted(_OPENPMD_SUFFIXES | _SDDS_SUFFIXES | _PICKLE_SUFFIXES)}"
    )


def supported_beam_extensions() -> frozenset[str]:
    """Return the union of every extension `read_beam_file` handles."""
    return _OPENPMD_SUFFIXES | _SDDS_SUFFIXES | _PICKLE_SUFFIXES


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
