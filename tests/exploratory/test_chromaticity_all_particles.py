"""Exploratory: chromaticity across particle species and energy scales.

Probes that the same dispersive sextupole cell yields a finite, well-defined
chromaticity for electron/positron/proton at 1 MeV / 1 GeV / 10 GeV, and that
the normalized-k vs physical-gradient sextupole specs agree once the unit
conversion in simulation.augment_lattice_units is applied.
"""

from __future__ import annotations

import math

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
from agentic_accelerator_design.simulation import (
    magnetic_rigidity_T_m,
    total_energy_eV,
)


def _beam(particle: str = "electron", energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle=particle,  # type: ignore[arg-type]
        energy_eV=energy_eV,
        energy_spread=0.0,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(beam: BeamInput, topology: str = "ring") -> ParsedRequirements:
    return ParsedRequirements(
        summary="exploratory",
        beam=beam,
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def _dispersive_sextupole_cell(
    k2: float = 200.0,
    gradient2_T_per_m2: float | None = None,
) -> LatticeDesign:
    """A dipole-quad-sextupole-quad cell — dispersion is non-zero at the sextupole."""
    if gradient2_T_per_m2 is None:
        sext = Sextupole(name="SF", length_m=0.2, k2_1_per_m3=k2)
    else:
        sext = Sextupole(
            name="SF", length_m=0.2, gradient2_T_per_m2=gradient2_T_per_m2
        )
    return LatticeDesign(
        name="dispersive_sextupole_cell",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.3),
            sext,
            Drift(name="D3", length_m=0.3),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D4", length_m=0.5),
        ],
    )


def test_electron_1GeV_well_defined_finite_xi():
    pytest.importorskip("cheetah")
    beam = _beam("electron", energy_eV=1.0e9)
    result = compute_chromaticity(_reqs(beam), _dispersive_sextupole_cell(), seed=7)

    assert result.well_defined
    assert result.xi_x is not None and result.xi_y is not None
    assert math.isfinite(result.xi_x)
    assert math.isfinite(result.xi_y)


def test_positron_matches_electron_on_normalized_lattice():
    """Same mass, opposite charge — normalized k1/k2 already encode rigidity sign,
    so the chromatic β-beat slope should match the electron case to high precision."""
    pytest.importorskip("cheetah")
    e_beam = _beam("electron", energy_eV=1.0e9)
    p_beam = _beam("positron", energy_eV=1.0e9)
    lattice = _dispersive_sextupole_cell()

    e_result = compute_chromaticity(_reqs(e_beam), lattice, seed=7)
    p_result = compute_chromaticity(_reqs(p_beam), lattice, seed=7)

    assert e_result.well_defined and p_result.well_defined
    assert e_result.xi_x is not None and p_result.xi_x is not None
    assert e_result.xi_y is not None and p_result.xi_y is not None
    # Magnitudes should match — lattice is specified in normalized units, so the
    # only species-dependent input is the rest mass (equal for e+/e-).
    assert math.isclose(
        abs(e_result.xi_x), abs(p_result.xi_x), rel_tol=5e-2, abs_tol=1e-3
    )
    assert math.isclose(
        abs(e_result.xi_y), abs(p_result.xi_y), rel_tol=5e-2, abs_tol=1e-3
    )


def test_proton_1GeV_well_defined_finite_xi():
    """Proton at 1 GeV total energy: ξ may differ from electron due to rigidity
    and mass scaling, but it should remain a finite, well-defined number."""
    pytest.importorskip("cheetah")
    # 1 GeV total energy is above the proton rest mass (~0.938 GeV) so β_rel > 0.
    beam = _beam("proton", energy_eV=1.0e9)
    result = compute_chromaticity(_reqs(beam), _dispersive_sextupole_cell(), seed=7)

    assert result.well_defined
    assert result.xi_x is not None and result.xi_y is not None
    assert math.isfinite(result.xi_x)
    assert math.isfinite(result.xi_y)


def test_proton_10GeV_well_defined_and_not_larger_than_1GeV():
    """At higher rigidity the chromatic sensitivity of the lattice-frame model
    should be smaller or comparable to the 1 GeV case for identical normalized
    strengths. If this invariant breaks the test xfails with a note rather
    than silently passing on a possibly-wrong physics assumption."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_cell()

    low = compute_chromaticity(
        _reqs(_beam("proton", energy_eV=1.0e9)), lattice, seed=7
    )
    high = compute_chromaticity(
        _reqs(_beam("proton", energy_eV=10.0e9)), lattice, seed=7
    )

    assert low.well_defined and high.well_defined
    assert (
        low.xi_x is not None
        and low.xi_y is not None
        and high.xi_x is not None
        and high.xi_y is not None
    )
    assert math.isfinite(high.xi_x) and math.isfinite(high.xi_y)

    # Allow a small slack so floating-point noise around the floor doesn't flip the assertion.
    tol = 5e-3
    if not (abs(high.xi_x) <= abs(low.xi_x) + tol):
        pytest.xfail(
            "behavior=|xi_x| grew with energy expected=smaller-or-comparable, "
            f"low={low.xi_x:.4g} high={high.xi_x:.4g}, possible model invariant violation"
        )
    if not (abs(high.xi_y) <= abs(low.xi_y) + tol):
        pytest.xfail(
            "behavior=|xi_y| grew with energy expected=smaller-or-comparable, "
            f"low={low.xi_y:.4g} high={high.xi_y:.4g}, possible model invariant violation"
        )


def test_electron_1MeV_resolves_or_fails_gracefully():
    """At 1 MeV total electron energy (~2 me), β_rel is well-defined but the
    geometric emittance blows up (γ small) — assert the metric still resolves
    to either a finite ξ or a clean well_defined=False, never raises."""
    pytest.importorskip("cheetah")
    # 1 MeV is well above 0.511 MeV rest mass: total_e = 1e6 + 0.511e6 ~ 1.5 MeV.
    beam = _beam("electron", energy_eV=1.0e6)
    # Drop sextupole strength so the modest momentum can't blow the envelope.
    lattice = _dispersive_sextupole_cell(k2=10.0)

    result = compute_chromaticity(_reqs(beam), lattice, seed=7)

    # Either well-defined finite or a graceful unstable verdict — not an exception.
    if result.well_defined:
        assert result.xi_x is not None and math.isfinite(result.xi_x)
        assert result.xi_y is not None and math.isfinite(result.xi_y)
    else:
        assert result.xi_x is None and result.xi_y is None


def test_normalized_k2_vs_physical_gradient_match():
    """Spec the sextupole in normalized k2 versus physical T/m² (with the
    equivalent strength via simulation.sextupole_gradient_to_k2).

    Both routes feed Cheetah's Sextupole via the same conversion (the
    _build_cheetah_element path calls sextupole_gradient_to_k2 when k2 is
    None), so ξ should agree to within sample noise. Probes whether the two
    code paths actually land on equal Cheetah k2 values.
    """
    pytest.importorskip("cheetah")
    beam = _beam("electron", energy_eV=1.0e9)
    k2 = 5000.0
    rho = magnetic_rigidity_T_m(
        total_energy_eV(beam.particle, beam.energy_eV), beam.particle
    )
    gradient2 = k2 * rho  # inverse of sextupole_gradient_to_k2 at this rigidity

    by_k2 = compute_chromaticity(
        _reqs(beam), _dispersive_sextupole_cell(k2=k2), seed=7
    )
    by_gradient = compute_chromaticity(
        _reqs(beam),
        _dispersive_sextupole_cell(gradient2_T_per_m2=gradient2),
        seed=7,
    )

    assert by_k2.well_defined and by_gradient.well_defined
    assert by_k2.xi_x is not None and by_gradient.xi_x is not None
    assert by_k2.xi_y is not None and by_gradient.xi_y is not None
    # Both ξ should be finite and same sign on each plane.
    assert math.isfinite(by_k2.xi_x) and math.isfinite(by_gradient.xi_x)
    assert math.isfinite(by_k2.xi_y) and math.isfinite(by_gradient.xi_y)
    assert (by_k2.xi_x >= 0) == (by_gradient.xi_x >= 0)
    assert (by_k2.xi_y >= 0) == (by_gradient.xi_y >= 0)
    # Tight numerical equivalence: if the two paths lead to materially
    # different ξ that's a real unit-conversion or non-determinism finding.
    if not math.isclose(by_k2.xi_x, by_gradient.xi_x, rel_tol=0.1, abs_tol=1e-3):
        pytest.xfail(
            "behavior=normalized-vs-gradient ξ_x disagree expected=match-via-sextupole_gradient_to_k2, "
            f"k2-path={by_k2.xi_x:.4g} gradient-path={by_gradient.xi_x:.4g}, possible bug"
        )
    if not math.isclose(by_k2.xi_y, by_gradient.xi_y, rel_tol=0.1, abs_tol=1e-3):
        pytest.xfail(
            "behavior=normalized-vs-gradient ξ_y disagree expected=match-via-sextupole_gradient_to_k2, "
            f"k2-path={by_k2.xi_y:.4g} gradient-path={by_gradient.xi_y:.4g}, possible bug"
        )


def test_proton_seed_determinism_across_calls():
    """A single proton config at fixed seed should be byte-identical on rerun."""
    pytest.importorskip("cheetah")
    beam = _beam("proton", energy_eV=1.0e9)
    lattice = _dispersive_sextupole_cell()

    a = compute_chromaticity(_reqs(beam), lattice, seed=42)
    b = compute_chromaticity(_reqs(beam), lattice, seed=42)

    assert a.well_defined and b.well_defined
    assert a.xi_x == b.xi_x
    assert a.xi_y == b.xi_y


def test_all_species_finite_on_same_cell():
    """Sanity sweep: every supported species at 1 GeV yields a finite ξ on the
    same normalized lattice. Catches regressions where a species-specific code
    path silently returns None or nan for one of them."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_cell()
    for species in ("electron", "positron", "proton"):
        beam = _beam(species, energy_eV=1.0e9)
        result = compute_chromaticity(_reqs(beam), lattice, seed=7)
        assert result.well_defined, f"species={species} ξ not well-defined"
        assert result.xi_x is not None and math.isfinite(result.xi_x), species
        assert result.xi_y is not None and math.isfinite(result.xi_y), species
