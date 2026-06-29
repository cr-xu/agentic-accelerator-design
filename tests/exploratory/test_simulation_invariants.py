"""Exploratory invariants for simulate_design beyond the basic regression coverage."""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Cavity,
    Dipole,
    Drift,
    LatticeDesign,
    Marker,
    Monitor,
    Quadrupole,
    TwissPlane,
)
from agentic_accelerator_design.simulation import simulate_design


def _electron_beam(beta: float = 5.0) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        energy_spread=1.0e-3,
        twiss_x=TwissPlane(beta_m=beta),
        twiss_y=TwissPlane(beta_m=beta),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def test_drift_only_beta_growth_matches_textbook_formula():
    """For an alpha=0 input, beta(s) = beta0 + s^2 / beta0.

    Track two different drift lengths and check that the ratio of growth matches
    the analytic prediction to within a few percent (sample-moment noise floor).
    """
    pytest.importorskip("cheetah")
    beta0 = 4.0
    beam = _electron_beam(beta=beta0)

    s_short = 1.0
    s_long = 3.0
    lat_short = LatticeDesign(
        name="short", elements=[Drift(name="D", length_m=s_short)]
    )
    lat_long = LatticeDesign(name="long", elements=[Drift(name="D", length_m=s_long)])

    r_short = simulate_design(beam, lat_short, seed=42, num_particles=4000)
    r_long = simulate_design(beam, lat_long, seed=42, num_particles=4000)

    assert r_short.status == "ok"
    assert r_long.status == "ok"

    expected_short = beta0 + s_short * s_short / beta0
    expected_long = beta0 + s_long * s_long / beta0
    assert r_short.outgoing.beta_x_m == pytest.approx(expected_short, rel=0.05)
    assert r_long.outgoing.beta_x_m == pytest.approx(expected_long, rel=0.05)

    measured_ratio = r_long.outgoing.beta_x_m / r_short.outgoing.beta_x_m
    expected_ratio = expected_long / expected_short
    assert measured_ratio == pytest.approx(expected_ratio, rel=0.05)


def test_two_half_drifts_equivalent_to_one_full_drift():
    """Cheetah's drift map is linear and exact: splitting at the midpoint must not change the exit beam."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    full = LatticeDesign(name="full", elements=[Drift(name="D", length_m=2.0)])
    halves = LatticeDesign(
        name="halves",
        elements=[
            Drift(name="D1", length_m=1.0),
            Drift(name="D2", length_m=1.0),
        ],
    )

    r_full = simulate_design(beam, full, seed=7, num_particles=2000)
    r_halves = simulate_design(beam, halves, seed=7, num_particles=2000)

    assert r_full.status == "ok"
    assert r_halves.status == "ok"
    assert r_halves.outgoing.beta_x_m == pytest.approx(
        r_full.outgoing.beta_x_m, rel=1e-9, abs=1e-12
    )
    assert r_halves.outgoing.beta_y_m == pytest.approx(
        r_full.outgoing.beta_y_m, rel=1e-9, abs=1e-12
    )
    assert r_halves.total_length_m == pytest.approx(r_full.total_length_m)


def test_marker_between_drifts_is_a_no_op():
    """A zero-length Marker sandwiched in a drift line must produce the same exit Twiss as the drifts alone."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=3.0)
    plain = LatticeDesign(
        name="plain",
        elements=[
            Drift(name="D1", length_m=0.5),
            Drift(name="D2", length_m=0.5),
        ],
    )
    with_marker = LatticeDesign(
        name="marker",
        elements=[
            Drift(name="D1", length_m=0.5),
            Marker(name="M", length_m=0.0),
            Drift(name="D2", length_m=0.5),
        ],
    )

    r_plain = simulate_design(beam, plain, seed=42, num_particles=2000)
    r_marker = simulate_design(beam, with_marker, seed=42, num_particles=2000)

    assert r_plain.status == "ok"
    assert r_marker.status == "ok"
    assert r_marker.outgoing.beta_x_m == pytest.approx(
        r_plain.outgoing.beta_x_m, rel=1e-9, abs=1e-12
    )
    assert r_marker.outgoing.beta_y_m == pytest.approx(
        r_plain.outgoing.beta_y_m, rel=1e-9, abs=1e-12
    )
    assert r_marker.total_length_m == pytest.approx(r_plain.total_length_m)


def test_monitor_preserves_beam_state():
    """A Monitor element must not alter the beam: same exit Twiss as the drifts-only version."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=4.0)
    plain = LatticeDesign(
        name="plain",
        elements=[Drift(name="D1", length_m=0.4), Drift(name="D2", length_m=0.6)],
    )
    with_monitor = LatticeDesign(
        name="monitor",
        elements=[
            Drift(name="D1", length_m=0.4),
            Monitor(name="BPM", length_m=0.0),
            Drift(name="D2", length_m=0.6),
        ],
    )

    r_plain = simulate_design(beam, plain, seed=42, num_particles=2000)
    r_mon = simulate_design(beam, with_monitor, seed=42, num_particles=2000)

    assert r_plain.status == "ok"
    assert r_mon.status == "ok"
    assert r_mon.outgoing.beta_x_m == pytest.approx(
        r_plain.outgoing.beta_x_m, rel=1e-9, abs=1e-12
    )
    assert r_mon.outgoing.beta_y_m == pytest.approx(
        r_plain.outgoing.beta_y_m, rel=1e-9, abs=1e-12
    )
    assert r_mon.outgoing.alpha_x == pytest.approx(
        r_plain.outgoing.alpha_x, rel=1e-9, abs=1e-12
    )


def test_reversing_quad_drift_order_is_not_symmetric():
    """A quad followed by a drift focuses differently from a drift followed by a quad."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    quad_then_drift = LatticeDesign(
        name="QD",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0),
            Drift(name="D", length_m=1.5),
        ],
    )
    drift_then_quad = LatticeDesign(
        name="DQ",
        elements=[
            Drift(name="D", length_m=1.5),
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0),
        ],
    )

    r_qd = simulate_design(beam, quad_then_drift, seed=7, num_particles=2000)
    r_dq = simulate_design(beam, drift_then_quad, seed=7, num_particles=2000)

    assert r_qd.status == "ok"
    assert r_dq.status == "ok"
    rel_diff = abs(r_qd.outgoing.beta_x_m - r_dq.outgoing.beta_x_m) / max(
        r_qd.outgoing.beta_x_m, r_dq.outgoing.beta_x_m
    )
    assert rel_diff > 0.05, (
        f"reordering quad/drift should change exit beta_x by >5%, got {rel_diff:.3%}"
    )


def test_negative_bend_angle_mirrors_dispersion_sign():
    """Flipping the sign of bend_angle_rad must flip the sign of the accumulated dispersion."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    angle = 0.1
    pos_lat = LatticeDesign(
        name="pos",
        elements=[
            Drift(name="D0", length_m=0.2),
            Dipole(name="B1", length_m=0.5, bend_angle_rad=angle),
            Drift(name="D1", length_m=1.0),
        ],
    )
    neg_lat = LatticeDesign(
        name="neg",
        elements=[
            Drift(name="D0", length_m=0.2),
            Dipole(name="B1", length_m=0.5, bend_angle_rad=-angle),
            Drift(name="D1", length_m=1.0),
        ],
    )

    r_pos = simulate_design(beam, pos_lat, seed=11, num_particles=3000)
    r_neg = simulate_design(beam, neg_lat, seed=11, num_particles=3000)

    assert r_pos.status == "ok"
    assert r_neg.status == "ok"
    # Dispersion is meaningful at the exit; expect mirrored sign and similar magnitude.
    assert abs(r_pos.outgoing.dispersion_x_m) > 0.01
    assert abs(r_neg.outgoing.dispersion_x_m) > 0.01
    assert r_pos.outgoing.dispersion_x_m * r_neg.outgoing.dispersion_x_m < 0, (
        "negative bend angle should mirror dispersion sign"
    )
    assert abs(r_pos.outgoing.dispersion_x_m) == pytest.approx(
        abs(r_neg.outgoing.dispersion_x_m), rel=0.1
    )


def test_zero_voltage_cavity_acts_like_drift():
    """A Cavity with voltage_V=0 must not change the beam relative to an equivalent drift."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    drift_only = LatticeDesign(
        name="drift",
        elements=[
            Drift(name="D1", length_m=0.3),
            Drift(name="CAV", length_m=0.2),
            Drift(name="D2", length_m=0.3),
        ],
    )
    with_cavity = LatticeDesign(
        name="cavity",
        elements=[
            Drift(name="D1", length_m=0.3),
            Cavity(
                name="CAV",
                length_m=0.2,
                voltage_V=0.0,
                frequency_Hz=1.3e9,
                phase_rad=0.0,
            ),
            Drift(name="D2", length_m=0.3),
        ],
    )

    r_drift = simulate_design(beam, drift_only, seed=42, num_particles=2000)
    r_cav = simulate_design(beam, with_cavity, seed=42, num_particles=2000)

    assert r_drift.status == "ok"
    assert r_cav.status == "ok"
    # Floating-point tolerance: Cavity at zero voltage exercises a slightly different
    # numerical path than Drift but the physical result must be identical.
    assert r_cav.outgoing.beta_x_m == pytest.approx(
        r_drift.outgoing.beta_x_m, rel=1e-6, abs=1e-9
    )
    assert r_cav.outgoing.beta_y_m == pytest.approx(
        r_drift.outgoing.beta_y_m, rel=1e-6, abs=1e-9
    )
    assert r_cav.outgoing.energy_eV == pytest.approx(
        r_drift.outgoing.energy_eV, rel=1e-9
    )


def test_empty_lattice_returns_noop_result_or_raises():
    """A LatticeDesign with zero elements either yields incoming==outgoing or raises; either is acceptable."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    try:
        empty = LatticeDesign(name="empty", elements=[])
    except Exception:
        # Model rejects empty lattice at validation; that's a valid contract too.
        return

    try:
        result = simulate_design(beam, empty, seed=7, num_particles=1000)
    except Exception:
        # Tracker raised on the empty segment - also a valid contract.
        return

    assert result.status == "ok"
    assert result.total_length_m == 0.0
    assert len(result.per_element) == 1
    assert result.outgoing.s_m == pytest.approx(0.0)
    assert result.outgoing.beta_x_m == pytest.approx(
        result.incoming.beta_x_m, rel=1e-9, abs=1e-12
    )
    assert result.outgoing.beta_y_m == pytest.approx(
        result.incoming.beta_y_m, rel=1e-9, abs=1e-12
    )


def test_seed_determinism_across_two_evaluations():
    """Identical inputs with the same seed must produce bit-identical Twiss at every per-element point."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="fodo",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.5),
            Drift(name="D2", length_m=0.5),
            Dipole(name="B1", length_m=0.4, bend_angle_rad=0.05),
            Drift(name="D3", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-1.5),
            Drift(name="D4", length_m=0.5),
        ],
    )

    r1 = simulate_design(beam, lattice, seed=7, num_particles=2000)
    r2 = simulate_design(beam, lattice, seed=7, num_particles=2000)

    assert r1.status == "ok"
    assert r2.status == "ok"
    assert len(r1.per_element) == len(r2.per_element)
    for p1, p2 in zip(r1.per_element, r2.per_element):
        assert p1.beta_x_m == p2.beta_x_m
        assert p1.beta_y_m == p2.beta_y_m
        assert p1.alpha_x == p2.alpha_x
        assert p1.alpha_y == p2.alpha_y
        assert p1.sigma_x_m == p2.sigma_x_m
        assert p1.sigma_y_m == p2.sigma_y_m


def test_drift_only_per_element_grid_monotone():
    """For a drift line with alpha=0 input, beta_x must grow monotonically along s."""
    pytest.importorskip("cheetah")
    beam = _electron_beam(beta=3.0)
    lattice = LatticeDesign(
        name="multi-drift",
        elements=[
            Drift(name="D1", length_m=0.5),
            Drift(name="D2", length_m=0.5),
            Drift(name="D3", length_m=0.5),
            Drift(name="D4", length_m=0.5),
        ],
    )

    result = simulate_design(beam, lattice, seed=42, num_particles=2000)

    assert result.status == "ok"
    assert len(result.per_element) == 5
    betas = [p.beta_x_m for p in result.per_element]
    s_vals = [p.s_m for p in result.per_element]
    assert s_vals == sorted(s_vals)
    for prev, nxt in zip(betas, betas[1:]):
        assert nxt >= prev - 1e-6, (
            f"beta_x should grow along a drift but went {prev} -> {nxt}"
        )
    assert betas[-1] > betas[0]
    # Final beta should be close to analytic value at s=2.0 with beta0=3.0.
    expected_final = 3.0 + (2.0 ** 2) / 3.0
    assert betas[-1] == pytest.approx(expected_final, rel=0.05)
