"""Regression tests for the chromaticity metric."""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.chromaticity import (
    DEFAULT_DELTA,
    _propagate_twiss,
    compute_chromaticity,
)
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
        energy_spread=0.0,  # CRN: pure energy offset, no spread on each track
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(
    topology: str = "transport", beam: BeamInput | None = None
) -> ParsedRequirements:
    return ParsedRequirements(
        summary="x",
        beam=beam or _beam(),
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def test_drift_only_lattice_has_zero_chromaticity():
    """A pure-drift line has no magnets, so the line-integral is exactly zero."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=2.0)],
    )

    result = compute_chromaticity(_reqs(), lattice)

    assert result.well_defined
    assert result.xi_x == 0.0
    assert result.xi_y == 0.0


def test_pure_fodo_natural_chromaticity_matches_hand_calculation():
    """ξ on a 1.9m FODO (QF k1=+2, QD k1=-2, L=0.2 each, β_0=5) is pinned to
    absolute values derived from -(1/4π)·Σβ·k1·L. β at each quad midpoint comes
    from noise-free ParameterBeam Twiss propagation: β_x_QF≈4.876, β_x_QD≈2.998,
    β_y_QF≈5.283, β_y_QD≈8.334. A wrong prefactor (1/2π vs 1/4π), wrong sign
    convention, or β/k1/L swap would shift the pinned numbers below."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="fodo",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D3", length_m=0.5),
        ],
    )

    result = compute_chromaticity(_reqs("ring"), lattice)

    assert result.well_defined
    assert result.mode == "ring"
    assert result.xi_x == pytest.approx(-0.059775, abs=1e-4)
    assert result.xi_y == pytest.approx(-0.097122, abs=1e-4)


def test_sextupole_contribution_matches_textbook_prefactor():
    """Δξ from a single sextupole in a dispersive cell pins the (1/4π)·β·η·k2·L
    formula end-to-end. At k2=5000, β_x≈3.42, β_y≈7.90, η_x≈0.118 at the
    sextupole midpoint → Δξ_x≈+32.165, Δξ_y≈-74.317. A wrong prefactor would
    double these; swapping η_y for η_x would change them; wrong y-plane sign
    would flip Δξ_y."""
    pytest.importorskip("cheetah")

    def lattice(k2: float) -> LatticeDesign:
        return LatticeDesign(
            name="dispersive",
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

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, lattice(0.0))
    c5 = compute_chromaticity(reqs, lattice(5000.0))

    assert c0.well_defined and c5.well_defined
    assert c5.xi_x - c0.xi_x == pytest.approx(+32.165, abs=1e-2)
    assert c5.xi_y - c0.xi_y == pytest.approx(-74.317, abs=1e-2)


def test_natural_chromaticity_includes_dipole_term():
    """A pure dipole contributes -(1/4π)·β·θ²/L to ξ_x and zero to ξ_y. Here
    L=0.5m, θ=0.1rad, β_x_mid≈5.00 → ξ_x≈-0.00796. A missing dipole term would
    give ξ_x=0; omitting the 1/L denominator would shift the magnitude."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bend_only",
        elements=[Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1)],
    )

    result = compute_chromaticity(_reqs("ring"), lattice)

    assert result.well_defined
    assert result.xi_x == pytest.approx(-0.007958, abs=1e-5)
    assert result.xi_y == pytest.approx(0.0, abs=1e-9)


def test_unstable_cell_returns_well_defined_false():
    """Unstable optics must surface as well_defined=False rather than leak nan/inf into the loss path."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    result = compute_chromaticity(_reqs(), lattice)

    assert not result.well_defined
    assert result.xi_x is None
    assert result.xi_y is None


def test_back_compat_signature_keeps_seed_delta_num_particles():
    """The public signature still accepts seed/delta/num_particles for back-compat;
    compute_chromaticity discards them via `del` so values never reach the formula.
    An introspection check pins the kwarg names without asserting a tautology on
    return values."""
    import inspect

    params = inspect.signature(compute_chromaticity).parameters
    assert "seed" in params
    assert "delta" in params
    assert "num_particles" in params


def test_dispatch_records_mode_field():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=1.0)],
    )

    transport_result = compute_chromaticity(_reqs("transport"), lattice)
    ring_result = compute_chromaticity(_reqs("ring"), lattice)

    assert transport_result.mode == "transport"
    assert ring_result.mode == "ring"


def test_non_dispersive_sextupole_contributes_zero_to_chromaticity():
    """The line-integral formula gives β·η·k2·L; with η=0 at the sextupole, the contribution is exactly zero."""
    pytest.importorskip("cheetah")

    def lattice(k2: float) -> LatticeDesign:
        # No dipole → η = 0 everywhere → sextupole contributes nothing.
        return LatticeDesign(
            name="non_dispersive",
            elements=[
                Drift(name="D1", length_m=0.5),
                Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
                Drift(name="D2", length_m=0.3),
                Sextupole(name="SF", length_m=0.2, k2_1_per_m3=k2),
                Drift(name="D3", length_m=0.3),
                Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
                Drift(name="D4", length_m=0.5),
            ],
        )

    reqs = _reqs("transport")
    c0 = compute_chromaticity(reqs, lattice(0.0))
    c1 = compute_chromaticity(reqs, lattice(10000.0))

    assert c0.well_defined and c1.well_defined
    assert c1.xi_x == c0.xi_x
    assert c1.xi_y == c0.xi_y


def test_propagate_twiss_returns_n_plus_one_points_for_n_element_lattice():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="x",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.5),
        ],
    )

    points = _propagate_twiss(_beam(), lattice)

    assert points is not None
    assert len(points) == len(lattice.elements) + 1


def test_propagate_twiss_initial_point_matches_input_beta_and_alpha():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(name="d", elements=[Drift(name="D1", length_m=1.0)])

    points = _propagate_twiss(_beam(), lattice)

    assert points is not None
    initial = points[0]
    assert initial.s_m == 0.0
    assert initial.beta_x_m == pytest.approx(5.0, rel=1e-5)
    assert initial.beta_y_m == pytest.approx(5.0, rel=1e-5)
    assert initial.alpha_x == pytest.approx(0.0, abs=1e-5)
    assert initial.alpha_y == pytest.approx(0.0, abs=1e-5)


def test_propagate_twiss_drift_grows_beta_per_textbook_formula():
    """β(s) = β0 + s²/β0 for α=0, exact in the linear transfer-map sense."""
    pytest.importorskip("cheetah")
    L = 2.0
    lattice = LatticeDesign(name="d", elements=[Drift(name="D1", length_m=L)])

    points = _propagate_twiss(_beam(), lattice)

    assert points is not None
    assert points[-1].s_m == pytest.approx(L, rel=1e-6)
    expected_beta = 5.0 + (L * L) / 5.0
    assert points[-1].beta_x_m == pytest.approx(expected_beta, rel=1e-5)
    assert points[-1].beta_y_m == pytest.approx(expected_beta, rel=1e-5)


def test_propagate_twiss_dipole_generates_horizontal_dispersion():
    """A flat-input beam through a dipole picks up horizontal dispersion η_x = (L/θ)(1 - cos θ) at the exit."""
    pytest.importorskip("cheetah")
    L = 0.5
    theta = 0.1
    lattice = LatticeDesign(
        name="b",
        elements=[Dipole(name="B1", length_m=L, bend_angle_rad=theta)],
    )

    points = _propagate_twiss(_beam(), lattice)

    assert points is not None
    expected_eta = (L / theta) * (1.0 - math.cos(theta))
    assert points[0].dispersion_x_m == pytest.approx(0.0, abs=1e-6)
    assert points[-1].dispersion_x_m == pytest.approx(expected_eta, rel=2e-3)
    assert points[-1].dispersion_y_m == pytest.approx(0.0, abs=1e-6)


def test_propagate_twiss_returns_none_on_overfocused_lattice():
    """Over-strong quadrupole should drive β through nonpositive territory; the helper must report failure as None rather than leak."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    points = _propagate_twiss(_beam(), lattice)

    assert points is None


def test_propagate_twiss_includes_all_element_kinds():
    """Walk every element kind once so the helper exercises _build_cheetah_element's full dispatch."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="zoo",
        elements=[
            Drift(name="D1", length_m=0.2),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="D2", length_m=0.2),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=10.0),
            Drift(name="D3", length_m=0.2),
            Dipole(name="B1", length_m=0.4, bend_angle_rad=0.05),
            Drift(name="D4", length_m=0.2),
        ],
    )

    points = _propagate_twiss(_beam(), lattice)

    assert points is not None
    assert len(points) == len(lattice.elements) + 1
    for pt in points:
        assert math.isfinite(pt.beta_x_m) and pt.beta_x_m > 0.0
        assert math.isfinite(pt.beta_y_m) and pt.beta_y_m > 0.0
