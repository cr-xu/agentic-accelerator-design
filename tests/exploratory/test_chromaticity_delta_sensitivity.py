"""Exploratory tests covering chromaticity behavior on a dispersive sextupole cell.

Earlier revisions of this file probed seed/delta/num_particles sensitivity. Since
the metric is now an analytical line-integral (those kwargs are accepted but
discarded), those tests collapsed to tautologies and were dropped. What remains
exercises the physics: chromatic-shift direction in a dispersive region, the
unstable-lattice precondition, and mode-label preservation under failure.
"""

from __future__ import annotations

import pytest

from agentic_accelerator_design.chromaticity import compute_chromaticity
from agentic_accelerator_design.models import (
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    TwissPlane,
)


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        energy_spread=0.0,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(topology: str = "ring", beam: BeamInput | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        summary="exploratory",
        beam=beam or _beam(),
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def _dispersive_sextupole_fodo(k2: float = 5000.0) -> LatticeDesign:
    """Ring-mode FODO with a sextupole in the dispersive region downstream of a bend."""
    return LatticeDesign(
        name="fodo_sext",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=k2),
            Drift(name="D3", length_m=0.3),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D4", length_m=0.5),
        ],
    )


def test_xi_sign_shifts_with_positive_k2_in_dispersive_region():
    """Positive k2 with positive η_x: Δξ_x>0 and Δξ_y<0 per the line-integral
    formula. A regression that flipped the y-plane sign or dropped one of the
    planes would fail this directional check."""
    pytest.importorskip("cheetah")
    reqs = _reqs("ring")
    baseline = compute_chromaticity(reqs, _dispersive_sextupole_fodo(k2=0.0))
    with_sext = compute_chromaticity(reqs, _dispersive_sextupole_fodo(k2=5000.0))

    assert baseline.well_defined and with_sext.well_defined
    shift_x = with_sext.xi_x - baseline.xi_x
    shift_y = with_sext.xi_y - baseline.xi_y
    assert shift_x > 0
    assert shift_y < 0
    assert abs(shift_x) > 1.0
    assert abs(shift_y) > 1.0


def test_mode_field_preserved_for_unstable_lattice():
    """An unstable lattice must surface well_defined=False with the requested
    mode label still attached — reporter.py keys off `.mode` even on the failure
    branch."""
    pytest.importorskip("cheetah")
    bad_lattice = LatticeDesign(
        name="unstable",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    ring_result = compute_chromaticity(_reqs("ring"), bad_lattice)
    transport_result = compute_chromaticity(_reqs("transport"), bad_lattice)

    # Precondition: fixture must actually produce an unstable lattice so the
    # mode-preservation assert below is meaningful. Fail loudly if the fixture
    # drifts and starts producing a well-defined result.
    assert ring_result.well_defined is False, "fixture must produce unstable lattice"
    assert transport_result.well_defined is False
    assert ring_result.xi_x is None and transport_result.xi_x is None
    assert ring_result.mode == "ring"
    assert transport_result.mode == "transport"
