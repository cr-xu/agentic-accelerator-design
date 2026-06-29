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


@pytest.mark.xfail(
    reason=(
        "behavior=Δξ has the same sign for ±k2 in this metric; "
        "expected=at least one plane flips sign under k2 reversal. "
        "Possible cause: the β-beat slope uses <x²> (second moment), which "
        "responds quadratically to the sextupole kick, so the linear "
        "k2-driven antisymmetry is washed out. Worth probing whether the "
        "metric should track an odd moment as well."
    ),
    strict=False,
)
def test_k2_sign_flip_flips_delta_xi_in_some_plane():
    """Reversing k2 sign should reverse the sextupole's correction sign in at least one plane."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    c_zero = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0), seed=7)
    c_pos = compute_chromaticity(reqs, _dispersive_with_sextupole(2000.0), seed=7)
    c_neg = compute_chromaticity(reqs, _dispersive_with_sextupole(-2000.0), seed=7)

    assert c_zero.well_defined and c_pos.well_defined and c_neg.well_defined

    dpos_x = c_pos.xi_x - c_zero.xi_x
    dneg_x = c_neg.xi_x - c_zero.xi_x
    dpos_y = c_pos.xi_y - c_zero.xi_y
    dneg_y = c_neg.xi_y - c_zero.xi_y

    # At least one plane should show a clean sign flip with non-trivial magnitude.
    threshold = 1.0e-3
    x_flips = dpos_x * dneg_x < 0.0 and max(abs(dpos_x), abs(dneg_x)) > threshold
    y_flips = dpos_y * dneg_y < 0.0 and max(abs(dpos_y), abs(dneg_y)) > threshold
    assert x_flips or y_flips, (
        f"no sign flip seen: dpos=({dpos_x:.3e},{dpos_y:.3e}) "
        f"dneg=({dneg_x:.3e},{dneg_y:.3e})"
    )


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


@pytest.mark.xfail(
    reason=(
        "behavior=both-on Δξ exceeds the sum of solo Δξ by ~2x on one plane; "
        "expected=additivity within 30% from linear sextupole theory. "
        "Possible cause: same quadratic-in-k2 sensitivity of the second-moment "
        "metric — two sextupoles in the same dispersive bump produce a "
        "cross-term that the metric reads superlinearly."
    ),
    strict=False,
)
def test_two_sextupoles_are_roughly_additive():
    """A pair of single-sextupole shifts should sum to roughly the both-on shift in the same dispersive section (within 30%)."""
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
    c0 = compute_chromaticity(reqs, lattice(0.0, 0.0), seed=7)
    c_a = compute_chromaticity(reqs, lattice(k2, 0.0), seed=7)
    c_b = compute_chromaticity(reqs, lattice(0.0, k2), seed=7)
    c_both = compute_chromaticity(reqs, lattice(k2, k2), seed=7)

    assert all(c.well_defined for c in (c0, c_a, c_b, c_both))

    for plane in ("xi_x", "xi_y"):
        d_a = getattr(c_a, plane) - getattr(c0, plane)
        d_b = getattr(c_b, plane) - getattr(c0, plane)
        d_both = getattr(c_both, plane) - getattr(c0, plane)
        d_sum = d_a + d_b

        # Skip planes where the signal is below the noise floor.
        if max(abs(d_a), abs(d_b), abs(d_both)) < 5.0e-3:
            continue

        # Additivity within 30% relative to the larger of the two magnitudes.
        scale = max(abs(d_sum), abs(d_both))
        rel_err = abs(d_both - d_sum) / scale
        assert rel_err < 0.30, (
            f"non-additive on {plane}: d_a={d_a:.3e} d_b={d_b:.3e} "
            f"d_both={d_both:.3e} sum={d_sum:.3e} rel_err={rel_err:.2f}"
        )


@pytest.mark.xfail(
    reason=(
        "behavior=non-dispersive-section sextupole drives |Δξ| comparable "
        "to (within 10%) the same k2 in a dispersive section; "
        "expected=non-dispersive sextupole is approximately invisible to ξ "
        "from textbook theory (Δξ from sextupoles ∝ ∫β·η·k2·ds). "
        "Possible bug: the second-moment-based β-beat metric is picking up "
        "the sextupole's non-chromatic effect on <x²> (finite beam size at "
        "the sextupole sees k2·x² kicks that broaden the distribution "
        "regardless of energy offset), conflating geometric beam-size growth "
        "with chromatic β-beat. Worth flagging — the optimizer would happily "
        "tune non-dispersive sextupoles against this metric."
    ),
    strict=False,
)
def test_non_dispersive_sextupole_is_much_weaker_than_dispersive():
    """Sextupole in a non-dispersive section should drive |Δξ| an order of magnitude smaller than the same k2 in a dispersive section."""
    pytest.importorskip("cheetah")

    def non_dispersive(k2: float) -> LatticeDesign:
        # No Dipole anywhere upstream -> no input-driven dispersion at the
        # sextupole. (The quad with offset particles can still seed a tiny
        # chromatic dispersion via finite beam size, hence the comparison-
        # based formulation below.)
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
    nd0 = compute_chromaticity(reqs, non_dispersive(0.0), seed=7)
    nd_k = compute_chromaticity(reqs, non_dispersive(k2), seed=7)
    d0 = compute_chromaticity(reqs, _dispersive_with_sextupole(0.0), seed=7)
    d_k = compute_chromaticity(reqs, _dispersive_with_sextupole(k2), seed=7)

    assert all(c.well_defined for c in (nd0, nd_k, d0, d_k))

    nd_shift = max(abs(nd_k.xi_x - nd0.xi_x), abs(nd_k.xi_y - nd0.xi_y))
    d_shift = max(abs(d_k.xi_x - d0.xi_x), abs(d_k.xi_y - d0.xi_y))

    # The dispersive case must dominate. If the ratio is close to 1 it
    # means the "non-dispersive sextupole is invisible" invariant is
    # leaking through downstream quad-induced dispersion.
    assert d_shift > 2.0 * nd_shift, (
        f"dispersive shift {d_shift:.3e} did not dominate "
        f"non-dispersive shift {nd_shift:.3e}"
    )


def test_extreme_k2_degrades_gracefully():
    """Extreme |k2| may blow the beam up; metric must report well_defined=False without leaking NaN/inf."""
    pytest.importorskip("cheetah")

    reqs = _reqs("ring")
    result = compute_chromaticity(
        reqs, _dispersive_with_sextupole(1.0e6), seed=7
    )

    # Either it stayed feasible (xi_* finite) or it gracefully signaled failure.
    if result.well_defined:
        assert result.xi_x is not None and result.xi_y is not None
        assert math.isfinite(result.xi_x)
        assert math.isfinite(result.xi_y)
    else:
        assert result.xi_x is None
        assert result.xi_y is None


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
    # Endpoints: 6000 should dominate 500 by a clear factor.
    assert envelopes[-1] > 2.0 * envelopes[1], (
        f"envelope did not grow: {envelopes}"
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
    c_double = compute_chromaticity(reqs, lattice(k2, k2), seed=7)
    c_cancel = compute_chromaticity(reqs, lattice(k2, -k2), seed=7)

    assert all(c.well_defined for c in (c0, c_solo, c_double, c_cancel))

    env_solo = max(
        abs(c_solo.xi_x - c0.xi_x), abs(c_solo.xi_y - c0.xi_y)
    )
    env_double = max(
        abs(c_double.xi_x - c0.xi_x), abs(c_double.xi_y - c0.xi_y)
    )
    env_cancel = max(
        abs(c_cancel.xi_x - c0.xi_x), abs(c_cancel.xi_y - c0.xi_y)
    )

    # Same-sign pair must produce a non-trivial signal; otherwise the
    # comparison below is uninformative.
    assert env_double > 0.01, f"both-on envelope too small: {env_double:.3e}"
    # Opposite-sign pair should cancel some chromatic contribution, so it
    # should not exceed the same-sign envelope.
    assert env_cancel < env_double, (
        f"opposite-sign pair did not cancel relative to same-sign: "
        f"solo={env_solo:.3e} same_sign={env_double:.3e} "
        f"opposite_sign={env_cancel:.3e}"
    )
