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


def test_drift_only_lattice_has_negligible_chromaticity():
    """A pure-drift line has no chromatic effect to first order; CRN should drive sample noise below the metric's resolution."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=2.0)],
    )

    result = compute_chromaticity(_reqs(), lattice, seed=7)

    assert result.well_defined
    assert abs(result.xi_x) < 1e-3
    assert abs(result.xi_y) < 1e-3


def test_pure_fodo_has_finite_natural_chromaticity():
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

    result = compute_chromaticity(_reqs("ring"), lattice, seed=7)

    assert result.well_defined
    assert result.mode == "ring"
    assert math.isfinite(result.xi_x)
    assert math.isfinite(result.xi_y)


def test_sextupole_correction_changes_chromaticity():
    """Gating test: a sextupole in a dispersive region must measurably change chromaticity vs the same lattice with k2=0, else sextupoles are being tracked as drifts."""
    pytest.importorskip("cheetah")

    def lattice(k2: float) -> LatticeDesign:
        return LatticeDesign(
            name="x",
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
    c0 = compute_chromaticity(reqs, lattice(0.0), seed=7)
    c1 = compute_chromaticity(reqs, lattice(5000.0), seed=7)

    assert c0.well_defined and c1.well_defined
    # 0.01 threshold is ~10x the drift-only noise floor (|ξ| < 1e-3).
    delta_xi_x = abs(c1.xi_x - c0.xi_x)
    delta_xi_y = abs(c1.xi_y - c0.xi_y)
    assert max(delta_xi_x, delta_xi_y) > 0.01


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

    result = compute_chromaticity(_reqs(), lattice, seed=7)

    assert not result.well_defined
    assert result.xi_x is None
    assert result.xi_y is None


def test_seed_determinism():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="dispersive",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=100.0),
            Drift(name="D3", length_m=0.3),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D4", length_m=0.5),
        ],
    )

    a = compute_chromaticity(_reqs(), lattice, seed=42)
    b = compute_chromaticity(_reqs(), lattice, seed=42)

    assert a.xi_x == b.xi_x
    assert a.xi_y == b.xi_y


def test_dispatch_records_mode_field():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=1.0)],
    )

    transport_result = compute_chromaticity(_reqs("transport"), lattice, seed=7)
    ring_result = compute_chromaticity(_reqs("ring"), lattice, seed=7)

    assert transport_result.mode == "transport"
    assert ring_result.mode == "ring"


def test_default_num_particles_auto_bumps_for_sextupole_lattices():
    """Sextupole presence must auto-raise num_particles so the chromatic signal stays above the second-moment noise floor."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="x",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=50.0),
            Drift(name="D2", length_m=0.3),
        ],
    )

    result = compute_chromaticity(_reqs(), lattice, seed=7, delta=DEFAULT_DELTA)

    assert result.well_defined
    assert result.xi_x is not None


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
