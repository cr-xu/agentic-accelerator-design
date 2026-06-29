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


def _reqs(
    topology: str = "ring", beam: BeamInput | None = None
) -> ParsedRequirements:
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


def test_k2_sign_flip_flips_delta_xi_in_both_planes():
    """ξ is linear in k2, so Δξ(+k) = -Δξ(-k) on both planes — to float32 precision."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    c_zero = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0))
    c_pos = compute_chromaticity(reqs, _dispersive_with_sextupole(2000.0))
    c_neg = compute_chromaticity(reqs, _dispersive_with_sextupole(-2000.0))

    assert c_zero.well_defined and c_pos.well_defined and c_neg.well_defined

    dpos_x = c_pos.xi_x - c_zero.xi_x
    dneg_x = c_neg.xi_x - c_zero.xi_x
    dpos_y = c_pos.xi_y - c_zero.xi_y
    dneg_y = c_neg.xi_y - c_zero.xi_y

    # The shifts are physically meaningful (well above any float32 noise).
    assert abs(dpos_x) > 1e-3
    assert abs(dpos_y) > 1e-3
    # And they invert exactly under k2 sign reversal.
    assert dpos_x == pytest.approx(-dneg_x, rel=1e-4)
    assert dpos_y == pytest.approx(-dneg_y, rel=1e-4)


def test_correction_magnitude_grows_with_k2():
    """|ξ(k2=500) - ξ(0)| should be smaller than |ξ(k2=5000) - ξ(0)| in at least one plane."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0), seed=7)
    c_small = compute_chromaticity(reqs, _dispersive_with_sextupole(500.0), seed=7)
    c_large = compute_chromaticity(reqs, _dispersive_with_sextupole(5000.0), seed=7)

    assert c0.well_defined and c_small.well_defined and c_large.well_defined

    d_small = max(abs(c_small.xi_x - c0.xi_x), abs(c_small.xi_y - c0.xi_y))
    d_large = max(abs(c_large.xi_x - c0.xi_x), abs(c_large.xi_y - c0.xi_y))

    assert d_large > d_small, (
        f"expected monotone growth, got small={d_small:.4e} large={d_large:.4e}"
    )
    # Sanity: the larger k2 should produce a non-trivial shift.
    assert d_large > 0.01


def test_two_sextupoles_are_strictly_additive():
    """Each sextupole's ξ contribution is its own β·η·k2·L term — strictly additive, no cross-term."""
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
    k2 = 1500.0
    c0 = compute_chromaticity(reqs, lattice(0.0, 0.0))
    c_a = compute_chromaticity(reqs, lattice(k2, 0.0))
    c_b = compute_chromaticity(reqs, lattice(0.0, k2))
    c_both = compute_chromaticity(reqs, lattice(k2, k2))

    assert all(c.well_defined for c in (c0, c_a, c_b, c_both))

    planes_checked = 0
    for plane in ("xi_x", "xi_y"):
        d_a = getattr(c_a, plane) - getattr(c0, plane)
        d_b = getattr(c_b, plane) - getattr(c0, plane)
        d_both = getattr(c_both, plane) - getattr(c0, plane)
        d_sum = d_a + d_b

        # Require a real signal so additivity is being tested on something
        # meaningful, not on a wash of float32 round-off.
        if max(abs(d_a), abs(d_b), abs(d_both)) < 1.0e-3:
            continue
        planes_checked += 1
        assert d_both == pytest.approx(d_sum, rel=1e-4, abs=1e-6), (
            f"non-additive on {plane}: d_a={d_a:.3e} d_b={d_b:.3e} "
            f"d_both={d_both:.3e} sum={d_sum:.3e}"
        )

    assert planes_checked >= 1, "additivity not exercised on either plane"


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
    c_moderate = compute_chromaticity(
        reqs, _dispersive_with_sextupole(1000.0), seed=7
    )
    c_extreme = compute_chromaticity(
        reqs, _dispersive_with_sextupole(1.0e6), seed=7
    )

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


def test_swept_k2_shows_overall_monotone_envelope():
    """Sweeping |k2| from 0 upward, the envelope max(|Δξ_x|,|Δξ_y|) should be non-decreasing (allowing modest noise) across coarsely-spaced points."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    k2_values = [0.0, 500.0, 1500.0, 3000.0, 6000.0]
    results = [
        compute_chromaticity(reqs, _dispersive_with_sextupole(k), seed=7)
        for k in k2_values
    ]

    assert all(r.well_defined for r in results), (
        "expected all sweep points to remain feasible at moderate |k2|"
    )

    c0 = results[0]
    envelopes = [
        max(abs(r.xi_x - c0.xi_x), abs(r.xi_y - c0.xi_y)) for r in results
    ]

    # Envelope at k2=0 is exactly 0 by construction.
    assert envelopes[0] == 0.0
    # Pairwise non-decreasing across the full sweep (1% tolerance for float32 precision).
    for i in range(1, len(envelopes)):
        assert envelopes[i] >= envelopes[i - 1] * 0.99, (
            f"envelope decreased at index {i} (k2={k2_values[i]}): "
            f"{envelopes[i - 1]:.4e} -> {envelopes[i]:.4e}; full sweep={envelopes}"
        )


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

    d_solo = max(
        abs(c_solo.xi_x - c0.xi_x), abs(c_solo.xi_y - c0.xi_y)
    )
    d_cancel = max(
        abs(c_cancel.xi_x - c0.xi_x), abs(c_cancel.xi_y - c0.xi_y)
    )

    # Single-sextupole shift must be a non-trivial signal; otherwise the
    # comparison below is uninformative.
    assert d_solo > 0.01, f"single-sextupole shift too small: {d_solo:.3e}"
    # Opposite-sign pair should produce a smaller |Δξ| envelope than the
    # single sextupole alone (the negative-k2 partner cancels part of it).
    assert d_cancel < d_solo, (
        f"opposite-sign pair did not cancel relative to single sextupole: "
        f"solo={d_solo:.3e} opposite_sign={d_cancel:.3e}"
    )
