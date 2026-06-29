"""Exploratory: chromaticity across particle species and energy scales.

The line-integral formula uses Cheetah's ParameterBeam-tracked β and η. Both
respect the relativistic momentum of the species + energy, so ξ on a
fixed-normalized lattice differs across species/energy by a few percent (proton
@ 1 GeV vs electron @ 1 GeV) — the absolute pins below catch a regression where
that physics is silently dropped or scaled wrong.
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


def _dispersive_sextupole_cell(k2: float = 200.0) -> LatticeDesign:
    """A dipole-quad-sextupole-quad cell — dispersion is non-zero at the sextupole."""
    return LatticeDesign(
        name="dispersive_sextupole_cell",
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


def test_electron_1GeV_pins_xi_to_known_values():
    """Pin ξ on the standard cell at electron @ 1 GeV to absolute values.
    These are the reference values all other species/energy comparisons key
    off of. A wrong prefactor or wrong β/η would shift them."""
    pytest.importorskip("cheetah")
    result = compute_chromaticity(
        _reqs(_beam("electron", 1.0e9)), _dispersive_sextupole_cell()
    )

    assert result.well_defined
    assert result.xi_x == pytest.approx(+1.1966, abs=1e-3)
    assert result.xi_y == pytest.approx(-3.1405, abs=1e-3)


def test_positron_and_electron_yield_identical_xi():
    """e⁺ and e⁻ have equal mass; the only sign-flipping input is charge, which
    enters via Cheetah's Species object. With normalized k1/k2 the charge sign
    cancels in the transverse map → ξ must be exactly equal. A regression that
    leaked the charge sign into the chromaticity formula would fail this."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_cell()
    e_result = compute_chromaticity(_reqs(_beam("electron", 1.0e9)), lattice)
    p_result = compute_chromaticity(_reqs(_beam("positron", 1.0e9)), lattice)

    assert e_result.well_defined and p_result.well_defined
    # Exact equality — no abs(), no tolerance slack.
    assert e_result.xi_x == p_result.xi_x
    assert e_result.xi_y == p_result.xi_y


def test_proton_1GeV_pins_xi_to_known_values():
    """Proton @ 1 GeV total energy: β_rel ≈ 0.336, γ ≈ 1.066. The lower γβ
    factor shifts the relativistic momentum normalization vs electron,
    producing a measurably different ξ on the same normalized lattice. Pinning
    catches regressions that drop the γβ-dependent ParameterBeam emittance
    conversion."""
    pytest.importorskip("cheetah")
    # 1 GeV here is kinetic; with 0.938 GeV rest mass, total_e ≈ 1.938 GeV.
    result = compute_chromaticity(
        _reqs(_beam("proton", 1.0e9)), _dispersive_sextupole_cell()
    )

    assert result.well_defined
    assert result.xi_x == pytest.approx(+1.3804, abs=1e-3)
    assert result.xi_y == pytest.approx(-3.5651, abs=1e-3)


def test_proton_10GeV_pins_xi_closer_to_electron_limit():
    """At 10 GeV kinetic the proton is more relativistic (γβ ≈ 11.7), so the
    γβ-dependent emittance normalization brings ξ closer to the electron @
    1 GeV value. Pinning the specific number locks the rigidity scaling."""
    pytest.importorskip("cheetah")
    result = compute_chromaticity(
        _reqs(_beam("proton", 10.0e9)), _dispersive_sextupole_cell()
    )

    assert result.well_defined
    assert result.xi_x == pytest.approx(+1.2014, abs=1e-3)
    assert result.xi_y == pytest.approx(-3.1515, abs=1e-3)


def test_electron_1MeV_resolves_to_finite_xi():
    """At 1 MeV kinetic (total ≈ 1.51 MeV, γ ≈ 2.95, β_rel ≈ 0.94) the
    relativistic regime is still well-defined; ξ must resolve to a finite
    pinned value. A divide-by-zero in β_rel or γ would surface here."""
    pytest.importorskip("cheetah")
    result = compute_chromaticity(
        _reqs(_beam("electron", 1.0e6)), _dispersive_sextupole_cell()
    )

    assert result.well_defined
    assert result.xi_x == pytest.approx(+1.2772, abs=1e-3)
    assert result.xi_y == pytest.approx(-3.3267, abs=1e-3)


def test_overfocused_lattice_fails_for_any_species():
    """An over-strong quad drives β non-finite via ParameterBeam tracking; the
    failure branch must run regardless of species. Locks in the well_defined
    is False path so a future Cheetah change that quietly succeeds where it
    used to fail surfaces here."""
    pytest.importorskip("cheetah")
    overfocused = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )
    for species in ("electron", "positron", "proton"):
        result = compute_chromaticity(_reqs(_beam(species, 1.0e9)), overfocused)
        assert result.well_defined is False, f"species={species} should be unstable"
        assert result.xi_x is None and result.xi_y is None


def test_all_species_finite_on_same_cell():
    """Sanity sweep: every supported species at 1 GeV yields a finite ξ on the
    same normalized lattice. Catches regressions where a species-specific code
    path silently returns None or nan for one of them."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_cell()
    for species in ("electron", "positron", "proton"):
        result = compute_chromaticity(_reqs(_beam(species, 1.0e9)), lattice)
        assert result.well_defined, f"species={species} ξ not well-defined"
        assert result.xi_x is not None and math.isfinite(result.xi_x), species
        assert result.xi_y is not None and math.isfinite(result.xi_y), species
