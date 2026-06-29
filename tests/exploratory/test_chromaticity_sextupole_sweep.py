"""Exploratory: chromaticity response to swept sextupole k2 in a dispersive cell.

Probes monotonicity of |Δξ| with |k2|, sign-flip symmetry, additivity across
multiple sextupoles in the same dispersive section, the
non-dispersive-sextupole-is-invisible invariant, and graceful degradation at
extreme |k2|.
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
        summary="x",
        beam=beam or _beam(),
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def _dispersive_with_sextupole(k2: float) -> LatticeDesign:
    """Standard probe lattice: bend creates dispersion, then sextupole sees it."""
    return LatticeDesign(
        name="probe",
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


def test_k2_at_plus_5000_pins_absolute_xi():
    """k2=+5000 in the standard dispersive cell pins ξ at known absolute values.
    A wrong prefactor (1/2π vs 1/4π), an η_x/η_y swap, or a sign error on the
    y-plane sextupole term would shift these. Linear-in-k2 alone would not
    pin the magnitude — these absolute values do."""
    pytest.importorskip("cheetah")
    c = compute_chromaticity(_reqs("ring"), _dispersive_with_sextupole(5000.0))
    assert c.well_defined
    assert c.xi_x == pytest.approx(+32.075, abs=1e-2)
    assert c.xi_y == pytest.approx(-74.485, abs=1e-2)


def test_k2_negative_pins_opposite_sign_absolute_xi():
    """k2=-5000 pins ξ at the sign-flipped absolute value, catching not just
    'sign flips' but the correct prefactor and η magnitude in the negative
    direction."""
    pytest.importorskip("cheetah")
    c = compute_chromaticity(_reqs("ring"), _dispersive_with_sextupole(-5000.0))
    assert c.well_defined
    assert c.xi_x == pytest.approx(-32.255, abs=1e-2)
    assert c.xi_y == pytest.approx(+74.149, abs=1e-2)


def test_swept_k2_pins_slope_per_unit_k2():
    """Pin the per-unit-k2 slope (Δξ_x / Δk2 across the linear regime) to its
    absolute value. From k2=0 → k2=1000: Δξ_x=+6.433, so slope = +6.433e-3 per
    unit k2. A bug that scaled k2 wrong or applied an extra factor would shift
    this slope; the existing test's 'envelope grows with |k2|' check would not."""
    pytest.importorskip("cheetah")

    c0 = compute_chromaticity(_reqs("ring"), _dispersive_with_sextupole(0.0))
    c1000 = compute_chromaticity(_reqs("ring"), _dispersive_with_sextupole(1000.0))

    assert c0.well_defined and c1000.well_defined
    slope_x = (c1000.xi_x - c0.xi_x) / 1000.0
    slope_y = (c1000.xi_y - c0.xi_y) / 1000.0
    assert slope_x == pytest.approx(+6.433e-3, abs=1e-5)
    assert slope_y == pytest.approx(-14.863e-3, abs=1e-5)


def test_dual_sextupole_xi_x_pins_to_known_value():
    """Two sextupoles in the same dispersive section with k2=k2'=1500 pin Δξ_x
    to +12.840 (sum of their individual β·η·k2·L contributions). A regression
    that double-counted one sextupole, dropped one, or introduced a cross-term
    would land at a different absolute value."""
    pytest.importorskip("cheetah")

    def lattice(k2_a: float, k2_b: float) -> LatticeDesign:
        return LatticeDesign(
            name="dual_sext",
            elements=[
                Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
                Drift(name="D1", length_m=0.4),
                Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
                Drift(name="D2", length_m=0.25),
                Sextupole(name="SA", length_m=0.15, k2_1_per_m3=k2_a),
                Drift(name="D3", length_m=0.25),
                Sextupole(name="SB", length_m=0.15, k2_1_per_m3=k2_b),
                Drift(name="D4", length_m=0.25),
                Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
                Drift(name="D5", length_m=0.4),
            ],
        )

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, lattice(0.0, 0.0))
    c_both = compute_chromaticity(reqs, lattice(1500.0, 1500.0))

    assert c0.well_defined and c_both.well_defined
    d_both_x = c_both.xi_x - c0.xi_x
    d_both_y = c_both.xi_y - c0.xi_y
    # Pin to absolute values measured from the formula's β·η accumulation.
    assert d_both_x == pytest.approx(+12.840, abs=1e-2)
    assert d_both_y == pytest.approx(-37.285, abs=1e-2)


def test_non_dispersive_sextupole_contributes_zero_chromaticity():
    """ξ from a sextupole is β·η·k2·L/(4π); with η=0 everywhere it vanishes exactly."""
    pytest.importorskip("cheetah")

    def non_dispersive(k2: float) -> LatticeDesign:
        # No Dipole anywhere -> η = 0 at the sextupole.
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

    reqs = _reqs("ring")
    k2 = 3000.0
    nd0 = compute_chromaticity(reqs, non_dispersive(0.0))
    nd_k = compute_chromaticity(reqs, non_dispersive(k2))
    d0 = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0))
    d_k = compute_chromaticity(reqs, _dispersive_with_sextupole(k2))

    assert all(c.well_defined for c in (nd0, nd_k, d0, d_k))

    # No dispersion source → the sextupole's contribution is exactly zero
    # on both planes regardless of k2.
    assert nd_k.xi_x == nd0.xi_x
    assert nd_k.xi_y == nd0.xi_y

    # The dispersive case sees a real chromaticity correction from the
    # same k2 (β·η·k2·L is the whole point of putting sextupoles in
    # dispersive regions).
    d_shift = max(abs(d_k.xi_x - d0.xi_x), abs(d_k.xi_y - d0.xi_y))
    assert d_shift > 1e-2


def test_extreme_k2_degrades_gracefully():
    """Extreme |k2| produces a far larger |ξ_x| than a moderate baseline (or signals failure cleanly)."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    c_moderate = compute_chromaticity(reqs, _dispersive_with_sextupole(1000.0), seed=7)
    c_extreme = compute_chromaticity(reqs, _dispersive_with_sextupole(1.0e6), seed=7)

    if c_extreme.well_defined:
        assert c_moderate.well_defined
        assert c_moderate.xi_x is not None and c_extreme.xi_x is not None
        assert math.isfinite(c_extreme.xi_x) and math.isfinite(c_extreme.xi_y)
        assert abs(c_extreme.xi_x) > 10 * abs(c_moderate.xi_x), (
            f"extreme k2 did not dominate moderate baseline: "
            f"moderate={c_moderate.xi_x:.3e} extreme={c_extreme.xi_x:.3e}"
        )
    else:
        assert c_moderate.well_defined and c_extreme.xi_x is None
        assert c_extreme.xi_y is None


def test_sextupole_between_fd_pair_moves_both_planes():
    """A sextupole sitting between focusing and defocusing quads in a dispersive section should disturb both xi_x and xi_y (cross-plane coupling via dispersion)."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0), seed=7)
    c1 = compute_chromaticity(reqs, _dispersive_with_sextupole(4000.0), seed=7)

    assert c0.well_defined and c1.well_defined

    d_x = abs(c1.xi_x - c0.xi_x)
    d_y = abs(c1.xi_y - c0.xi_y)

    # Both planes should move beyond the drift-only noise floor (~1e-3).
    threshold = 5.0e-3
    assert d_x > threshold, f"xi_x barely moved: d_x={d_x:.4e}"
    assert d_y > threshold, f"xi_y barely moved: d_y={d_y:.4e}"


def test_opposite_sign_sextupoles_partially_cancel():
    """Two sextupoles of equal |k2| but opposite sign in the same dispersive section should produce a smaller |Δξ| envelope than either one alone."""
    pytest.importorskip("cheetah")

    def lattice(k2_a: float, k2_b: float) -> LatticeDesign:
        return LatticeDesign(
            name="opposite",
            elements=[
                Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
                Drift(name="D1", length_m=0.4),
                Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
                Drift(name="D2", length_m=0.25),
                Sextupole(name="SA", length_m=0.15, k2_1_per_m3=k2_a),
                Drift(name="D3", length_m=0.25),
                Sextupole(name="SB", length_m=0.15, k2_1_per_m3=k2_b),
                Drift(name="D4", length_m=0.25),
                Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
                Drift(name="D5", length_m=0.4),
            ],
        )

    reqs = _reqs("ring")
    k2 = 5000.0
    c0 = compute_chromaticity(reqs, lattice(0.0, 0.0), seed=7)
    c_solo = compute_chromaticity(reqs, lattice(k2, 0.0), seed=7)
    c_cancel = compute_chromaticity(reqs, lattice(k2, -k2), seed=7)

    assert all(c.well_defined for c in (c0, c_solo, c_cancel))

    d_solo = max(abs(c_solo.xi_x - c0.xi_x), abs(c_solo.xi_y - c0.xi_y))
    d_cancel = max(abs(c_cancel.xi_x - c0.xi_x), abs(c_cancel.xi_y - c0.xi_y))

    # Single-sextupole shift must be a non-trivial signal; otherwise the
    # comparison below is uninformative.
    assert d_solo > 0.01, f"single-sextupole shift too small: {d_solo:.3e}"
    # Opposite-sign pair should produce a smaller |Δξ| envelope than the
    # single sextupole alone (the negative-k2 partner cancels part of it).
    assert d_cancel < d_solo, (
        f"opposite-sign pair did not cancel relative to single sextupole: "
        f"solo={d_solo:.3e} opposite_sign={d_cancel:.3e}"
    )
