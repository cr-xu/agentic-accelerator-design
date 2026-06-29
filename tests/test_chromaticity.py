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


def test_pure_fodo_has_negative_natural_chromaticity_in_x():
    """A FODO with QF (k1>0) sees β_x peak at QF; natural ξ_x = -(1/4π)·Σβ·k1·L is negative."""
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
    # QF focuses x-plane β; even with QD compensation the QF contribution
    # dominates so the natural-chromaticity x term must be negative.
    assert result.xi_x < 0.0
    # And the y-plane sees QD (k1<0) as the focusing element; ξ_y has the
    # opposite sign per the formula, so it must be negative too.
    assert result.xi_y < 0.0


def test_sextupole_correction_changes_chromaticity_linearly_in_k2():
    """ξ shift from a sextupole in a dispersive region is exactly β·η·k2·L/(4π); doubling k2 doubles the shift."""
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
    c0 = compute_chromaticity(reqs, lattice(0.0))
    c1 = compute_chromaticity(reqs, lattice(5000.0))
    c2 = compute_chromaticity(reqs, lattice(10000.0))

    assert c0.well_defined and c1.well_defined and c2.well_defined

    d1_x = c1.xi_x - c0.xi_x
    d2_x = c2.xi_x - c0.xi_x
    # Doubling k2 doubles the shift to within float32 precision (~1e-6 rel).
    assert d2_x == pytest.approx(2.0 * d1_x, rel=1e-4)
    assert abs(d1_x) > 0.01  # the shift is physically meaningful, not noise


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


def test_seed_is_ignored_after_metric_rewrite():
    """The new analytical formula is seed-independent; different seeds give bit-identical ξ."""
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

    a = compute_chromaticity(_reqs(), lattice, seed=0)
    b = compute_chromaticity(_reqs(), lattice, seed=12345)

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


def test_num_particles_kwarg_is_accepted_but_ignored():
    """num_particles is kept for back-compat but the analytical formula doesn't sample particles."""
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

    a = compute_chromaticity(_reqs(), lattice, num_particles=100)
    b = compute_chromaticity(_reqs(), lattice, num_particles=100000)

    assert a.well_defined and b.well_defined
    assert a.xi_x == b.xi_x and a.xi_y == b.xi_y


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


def test_sextupole_sign_flip_reverses_chromatic_shift():
    """ξ is linear in k2, so Δξ(+k2) = -Δξ(-k2) exactly."""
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
    c0 = compute_chromaticity(reqs, lattice(0.0))
    c_pos = compute_chromaticity(reqs, lattice(+3000.0))
    c_neg = compute_chromaticity(reqs, lattice(-3000.0))

    assert c0.well_defined and c_pos.well_defined and c_neg.well_defined
    shift_pos_x = c_pos.xi_x - c0.xi_x
    shift_neg_x = c_neg.xi_x - c0.xi_x
    assert shift_pos_x == pytest.approx(-shift_neg_x, rel=1e-4)


def test_two_sextupoles_chromatic_shifts_are_additive():
    """ξ contributions sum exactly (no quadratic cross-term) — the linear-in-k2 invariant."""
    pytest.importorskip("cheetah")

    def lattice(k2_a: float, k2_b: float) -> LatticeDesign:
        return LatticeDesign(
            name="dual_sext",
            elements=[
                Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
                Drift(name="D1", length_m=0.3),
                Sextupole(name="SA", length_m=0.2, k2_1_per_m3=k2_a),
                Drift(name="D2", length_m=0.3),
                Sextupole(name="SB", length_m=0.2, k2_1_per_m3=k2_b),
                Drift(name="D3", length_m=0.3),
            ],
        )

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, lattice(0.0, 0.0))
    c_a = compute_chromaticity(reqs, lattice(1500.0, 0.0))
    c_b = compute_chromaticity(reqs, lattice(0.0, 1500.0))
    c_both = compute_chromaticity(reqs, lattice(1500.0, 1500.0))

    d_a = c_a.xi_x - c0.xi_x
    d_b = c_b.xi_x - c0.xi_x
    d_both = c_both.xi_x - c0.xi_x
    # Strict additivity: d_both == d_a + d_b to float32 precision.
    assert d_both == pytest.approx(d_a + d_b, rel=1e-4, abs=1e-6)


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
