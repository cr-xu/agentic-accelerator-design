"""Exploratory tests probing how compute_chromaticity reacts to delta, seed, and num_particles.

The central-difference estimator used by compute_chromaticity is O(delta^2)
accurate, so finite-difference sensitivity to delta within a sensible window
(5e-4 .. 2e-3) should be small. Probes here also exercise the noise floor at
very small delta, sign consistency w.r.t. k2 in a dispersive region, the
num_particles override, the boundary delta=0 case, seed reproducibility, and
the mode field's preservation under unstable optics.
"""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.chromaticity import (
    DEFAULT_DELTA,
    SEXTUPOLE_NUM_PARTICLES,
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
        energy_spread=0.0,  # CRN: pure energy offset per track
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(
    topology: str = "ring", beam: BeamInput | None = None
) -> ParsedRequirements:
    return ParsedRequirements(
        summary="exploratory",
        beam=beam or _beam(),
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def _dispersive_sextupole_fodo(k2: float = 5000.0) -> LatticeDesign:
    """A mildly-chromatic ring-mode FODO with a sextupole in the dispersive region.

    Default k2 is 5000 1/m^3 — large enough that the chromatic signal sits well
    above the second-moment sample noise floor at the default 5000 particles,
    so finite-difference comparisons across delta windows are meaningful.
    """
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


def _rel_diff(a: float, b: float) -> float:
    """Symmetric relative difference; falls back to absolute for tiny denominators."""
    denom = 0.5 * (abs(a) + abs(b))
    if denom < 1.0e-9:
        return abs(a - b)
    return abs(a - b) / denom


def test_delta_sweep_convergence_within_window():
    """xi at delta=5e-4 vs 2e-3 should agree on a stable dispersive ring (central diff is O(delta^2))."""
    pytest.importorskip("cheetah")
    # k2=5000 produces |xi| ~ 1e-2..5e-2 — well above the noise floor so the
    # delta-window comparison probes the estimator, not sample variance.
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    c_small = compute_chromaticity(reqs, lattice, seed=42, delta=5.0e-4)
    c_large = compute_chromaticity(reqs, lattice, seed=42, delta=2.0e-3)

    assert c_small.well_defined and c_large.well_defined
    assert c_small.xi_x is not None and c_large.xi_x is not None
    # 20% tolerance is generous for an O(delta^2) estimator on a stable lattice.
    assert _rel_diff(c_small.xi_x, c_large.xi_x) < 0.20
    assert _rel_diff(c_small.xi_y, c_large.xi_y) < 0.20


def test_delta_1e3_vs_2e3_agreement():
    """Default delta=1e-3 and delta=2e-3 should be within a few percent on a smooth lattice."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    c_default = compute_chromaticity(reqs, lattice, seed=42, delta=1.0e-3)
    c_double = compute_chromaticity(reqs, lattice, seed=42, delta=2.0e-3)

    assert c_default.well_defined and c_double.well_defined
    assert _rel_diff(c_default.xi_x, c_double.xi_x) < 0.15
    assert _rel_diff(c_default.xi_y, c_double.xi_y) < 0.15


def test_xi_sign_shifts_with_positive_k2_in_dispersive_region():
    """Adding positive k2 in a dispersive region must shift xi in a measurable direction relative to the k2=0 baseline."""
    pytest.importorskip("cheetah")
    reqs = _reqs("ring")
    baseline = compute_chromaticity(
        reqs, _dispersive_sextupole_fodo(k2=0.0), seed=42, delta=DEFAULT_DELTA
    )
    with_sext = compute_chromaticity(
        reqs, _dispersive_sextupole_fodo(k2=5000.0), seed=42, delta=DEFAULT_DELTA
    )

    assert baseline.well_defined and with_sext.well_defined
    # Textbook prediction: with positive η_x in the dispersive region, a positive
    # k2 sextupole contributes +Δξ_x and -Δξ_y (the y-plane gets the opposite
    # sign from the line-integral formula). Pinning both directions catches a
    # future regression that flips the sextupole's chromatic contribution.
    shift_x = with_sext.xi_x - baseline.xi_x
    shift_y = with_sext.xi_y - baseline.xi_y
    assert shift_x > 0
    assert shift_y < 0
    assert abs(shift_x) > 1e-3
    assert abs(shift_y) > 1e-3


def test_num_particles_override_is_a_no_op_after_metric_rewrite():
    """num_particles is kept for signature back-compat but the analytical formula doesn't sample particles."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    c_small = compute_chromaticity(reqs, lattice, num_particles=200)
    c_large = compute_chromaticity(reqs, lattice, num_particles=50000)

    assert c_small.well_defined and c_large.well_defined
    assert c_small.xi_x == c_large.xi_x
    assert c_small.xi_y == c_large.xi_y
    # Documented constant kept for back-compat with anything that imports it.
    assert SEXTUPOLE_NUM_PARTICLES == 5000


def test_delta_kwarg_is_a_no_op_after_metric_rewrite():
    """delta is kept for signature back-compat; the analytical formula doesn't take an energy-perturbation."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    a = compute_chromaticity(reqs, lattice, delta=1e-4)
    b = compute_chromaticity(reqs, lattice, delta=1e-2)
    c = compute_chromaticity(reqs, lattice, delta=0.0)

    assert a.well_defined and b.well_defined and c.well_defined
    assert a.xi_x == b.xi_x == c.xi_x
    assert a.xi_y == b.xi_y == c.xi_y


def test_seeds_now_produce_bit_identical_results():
    """The analytical line-integral formula is seed-independent; any two seeds yield identical ξ."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    a = compute_chromaticity(reqs, lattice, seed=7)
    b = compute_chromaticity(reqs, lattice, seed=42)

    assert a.well_defined and b.well_defined
    assert a.xi_x == b.xi_x
    assert a.xi_y == b.xi_y


def test_mode_field_preserved_for_unstable_lattice():
    """An unstable lattice surfaces as well_defined=False, but the mode label must still match the requested topology."""
    pytest.importorskip("cheetah")
    bad_lattice = LatticeDesign(
        name="unstable",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    ring_result = compute_chromaticity(_reqs("ring"), bad_lattice, seed=7)
    transport_result = compute_chromaticity(_reqs("transport"), bad_lattice, seed=7)

    # Precondition: fixture must actually produce an unstable lattice so the
    # mode-preservation assert below is meaningful. Fail loudly if the fixture
    # drifts and starts producing a well-defined result.
    assert ring_result.well_defined is False, "fixture must produce unstable lattice"
    # Both must report the unstable outcome.
    assert not ring_result.well_defined
    assert not transport_result.well_defined
    assert ring_result.xi_x is None and transport_result.xi_x is None
    # Critical: mode must still reflect the caller's intent even on the
    # well_defined=False branch — the reporter relies on it.
    assert ring_result.mode == "ring"
    assert transport_result.mode == "transport"


def test_repeat_call_with_identical_args_is_bit_identical():
    """Same inputs (same seed, same delta, same num_particles) must yield bit-identical xi values."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    a = compute_chromaticity(reqs, lattice, seed=42, delta=DEFAULT_DELTA)
    b = compute_chromaticity(reqs, lattice, seed=42, delta=DEFAULT_DELTA)

    assert a.well_defined and b.well_defined
    # Exact equality, not approximate — determinism is a contract.
    assert a.xi_x == b.xi_x
    assert a.xi_y == b.xi_y
    assert a.mode == b.mode
    assert a.well_defined == b.well_defined


def test_tiny_delta_does_not_silently_return_garbage():
    """At delta=1e-5 the central-difference signal is dominated by sample noise.

    The metric should either still produce a finite xi (the math doesn't break,
    just gets noisy) OR mark itself as not well_defined — but never crash and
    never return an outright NaN/Inf hidden as a "finite" float.
    """
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    result = compute_chromaticity(reqs, lattice, seed=42, delta=1.0e-5)

    if result.well_defined:
        assert result.xi_x is not None and result.xi_y is not None
        assert math.isfinite(result.xi_x)
        assert math.isfinite(result.xi_y)
    else:
        assert result.xi_x is None and result.xi_y is None
    # In either branch, mode is preserved.
    assert result.mode == "ring"


def test_delta_window_xi_y_also_converges():
    """The xi_y plane should also be well-behaved across the same delta window — both planes use the same estimator."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_fodo(k2=5000.0)
    reqs = _reqs("ring")

    deltas = [5.0e-4, 1.0e-3, 2.0e-3]
    results = [
        compute_chromaticity(reqs, lattice, seed=42, delta=d) for d in deltas
    ]
    assert all(r.well_defined for r in results)
    xi_y_values = [r.xi_y for r in results]
    # Spread across the window should not exceed the larger value's magnitude;
    # equivalently: max/min should be bounded by ~1.4x on a smooth lattice.
    mag = max(abs(v) for v in xi_y_values)
    spread = max(xi_y_values) - min(xi_y_values)
    if mag > 1.0e-6:
        assert spread / mag < 0.40
    else:
        # Near-zero xi_y: just assert all values are bounded.
        assert spread < 1.0e-3
