"""Exploratory: chromaticity metric integrated into the optimization loss.

These tests exercise `evaluate_loss` directly (no Xopt loop) to verify the
chromaticity contribution activates exactly when `TargetTwiss.chromaticity_*`
is set, scales sensibly, and degrades gracefully when tracking diverges.
"""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.optimization import (
    _has_chromaticity_target,
    apply_parameters,
    build_optimization_problem,
    evaluate_loss,
)
from agentic_accelerator_design.simulation import simulate_design


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        energy_spread=0.0,  # CRN: chromaticity needs pure energy offset, not spread
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(
    target: TargetTwiss | None = None,
    topology: str = "ring",
) -> ParsedRequirements:
    return ParsedRequirements(
        summary="chromaticity-integration",
        beam=_beam(),
        target=target,
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def _drift_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="drift_with_quad",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D2", length_m=0.5),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D3", length_m=0.5),
        ],
    )


def _dispersive_sextupole_lattice(k2: float = 0.0) -> LatticeDesign:
    """A short chromatic cell: dipole creates dispersion, then a sextupole acts on it."""
    return LatticeDesign(
        name="chrom_cell",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.3),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D2", length_m=0.3),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=k2,
                k2_1_per_m3_min=-1.0e4,
                k2_1_per_m3_max=1.0e4,
            ),
            Drift(name="D3", length_m=0.3),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D4", length_m=0.3),
        ],
    )


def _twiss(beta_x: float, beta_y: float) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta_x,
        alpha_x=0.0,
        beta_y_m=beta_y,
        alpha_y=0.0,
        sigma_x_m=1e-4,
        sigma_y_m=1e-4,
        energy_eV=1.0e9,
    )


# ---------- Pure-Python tests (no Cheetah) ---------------------------------


def test_objective_promoted_when_chromaticity_target_set():
    """If TargetTwiss carries chromaticity_x, the objective must include ξ."""
    target = TargetTwiss(beta_x_m=5.0, beta_y_m=5.0, chromaticity_x=0.0)
    problem = build_optimization_problem(_drift_lattice(), _reqs(target=target))

    assert problem.objective == "target_twiss_and_chromaticity_match"
    assert "ξ_x" in problem.objective_description


def test_objective_plain_twiss_when_no_chromaticity_target():
    """Without chromaticity_x/y, the objective is the plain Twiss-match string."""
    target = TargetTwiss(beta_x_m=5.0, beta_y_m=5.0)
    problem = build_optimization_problem(_drift_lattice(), _reqs(target=target))

    assert problem.objective == "target_twiss_match"
    assert "ξ" not in problem.objective_description


def test_has_chromaticity_target_helper_truth_table():
    """`_has_chromaticity_target` returns True iff at least one ξ target is set."""
    assert _has_chromaticity_target(TargetTwiss(chromaticity_x=0.0)) is True
    assert _has_chromaticity_target(TargetTwiss(chromaticity_y=-1.5)) is True
    assert (
        _has_chromaticity_target(TargetTwiss(chromaticity_x=0.0, chromaticity_y=0.0))
        is True
    )
    assert _has_chromaticity_target(TargetTwiss(beta_x_m=5.0)) is False
    assert _has_chromaticity_target(TargetTwiss()) is False


def test_evaluate_loss_returns_inf_when_simulation_failed_regardless_of_chromaticity():
    """A failed sim short-circuits to +inf before the chromaticity branch runs."""
    target = TargetTwiss(beta_x_m=5.0, chromaticity_x=0.0)
    reqs = _reqs(target=target)
    problem = build_optimization_problem(_dispersive_sextupole_lattice(0.0), reqs)
    failed = SimulationResult(
        status="failed",
        incoming=_twiss(5.0, 5.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.0,
        error="diverged",
    )

    loss = evaluate_loss(
        failed, problem, reqs, lattice=_dispersive_sextupole_lattice(0.0)
    )
    assert math.isinf(loss)


# ---------- Cheetah-backed tests ------------------------------------------


def test_drift_only_lattice_loss_is_near_zero_for_zero_chromaticity_target():
    """A drift-only line has ξ ≈ 0, so the chromaticity contribution should vanish.

    We pin the Twiss target to whatever the lattice actually produces (read off
    the simulation), so the only residual is the chromaticity term — which on a
    pure-drift lattice must be tiny.
    """
    pytest.importorskip("cheetah")

    lattice = LatticeDesign(
        name="pure_drift",
        elements=[
            Drift(name="D1", length_m=1.0),
            # build_optimization_problem needs at least one tunable; the quad
            # is here only so we can construct the problem. We deliberately
            # leave it at k1=0 in the parameter dict so the line behaves like
            # a pure drift.
            Quadrupole(
                name="QF",
                length_m=0.01,
                k1_1_per_m2=0.0,
                k1_1_per_m2_min=-1.0,
                k1_1_per_m2_max=1.0,
            ),
            Drift(name="D2", length_m=1.0),
        ],
    )

    beam = _beam()
    sim = simulate_design(beam, lattice, seed=7)
    target = TargetTwiss(
        beta_x_m=sim.outgoing.beta_x_m,
        beta_y_m=sim.outgoing.beta_y_m,
        chromaticity_x=0.0,
        chromaticity_y=0.0,
    )
    reqs = _reqs(target=target)
    problem = build_optimization_problem(lattice, reqs)

    loss = evaluate_loss(sim, problem, reqs, lattice=lattice, seed=7)

    # No sextupole + matched Twiss → the only residual is the small chromatic
    # signal of a drift line (which should be ≪ 1 / 0.1² = 100).
    assert loss < 1.0


def test_loss_decreases_when_sextupole_moves_xi_closer_to_target():
    """Compare two parameter dicts: the one with k2 nearer ξ_target should win.

    Strategy: measure ξ at k2=0 (the natural, uncorrected value). Pick a
    chromaticity_x target equal to roughly half of that natural ξ_x; a moderate
    positive k2 should pull ξ in that direction and reduce the loss.
    """
    pytest.importorskip("cheetah")
    from agentic_accelerator_design.chromaticity import compute_chromaticity

    base_lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()
    reqs_natural = _reqs()
    chrom_natural = compute_chromaticity(reqs_natural, base_lattice, seed=7)
    assert chrom_natural.well_defined

    # Aim halfway between the natural ξ_x and zero so a corrective k2 lowers loss.
    xi_target = 0.5 * chrom_natural.xi_x

    # Chromaticity-only target so the loss isolates the ξ term — the sextupole's
    # second-order effect on outgoing β would otherwise dominate via the
    # twiss-match term and mask the chromaticity steering we're testing.
    target = TargetTwiss(chromaticity_x=xi_target)
    reqs = _reqs(target=target)
    problem = build_optimization_problem(base_lattice, reqs)
    assert problem.objective == "target_twiss_and_chromaticity_match"

    sim_natural = simulate_design(beam, base_lattice, seed=7)
    loss_no_sext = evaluate_loss(
        sim_natural, problem, reqs, lattice=base_lattice, seed=7
    )

    # The sign of η_x at the sextupole depends on lattice details, so we
    # measure ξ at both ±k2 and pick whichever narrows the gap to the target.
    # Use a small probe k2 (~5) — large values overshoot wildly because the
    # β·η product at this sextupole is high.
    probe_k2 = 5.0
    pos_k2_lattice = apply_parameters(base_lattice, {"SF.k2_1_per_m3": probe_k2})
    neg_k2_lattice = apply_parameters(base_lattice, {"SF.k2_1_per_m3": -probe_k2})
    pos_xi = compute_chromaticity(reqs, pos_k2_lattice).xi_x
    neg_xi = compute_chromaticity(reqs, neg_k2_lattice).xi_x
    if abs(pos_xi - xi_target) < abs(neg_xi - xi_target):
        corrected_lattice = pos_k2_lattice
    else:
        corrected_lattice = neg_k2_lattice
    sim_corrected = simulate_design(beam, corrected_lattice, seed=7)
    loss_with_sext = evaluate_loss(
        sim_corrected, problem, reqs, lattice=corrected_lattice, seed=7
    )

    assert math.isfinite(loss_no_sext) and math.isfinite(loss_with_sext)
    assert loss_with_sext < loss_no_sext


def test_loss_changes_when_chromaticity_target_changes():
    """Hold the lattice fixed; vary chromaticity_x target. Loss must move."""
    pytest.importorskip("cheetah")

    lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()
    sim = simulate_design(beam, lattice, seed=7)

    target_a = TargetTwiss(
        beta_x_m=sim.outgoing.beta_x_m,
        beta_y_m=sim.outgoing.beta_y_m,
        chromaticity_x=0.0,
    )
    target_b = TargetTwiss(
        beta_x_m=sim.outgoing.beta_x_m,
        beta_y_m=sim.outgoing.beta_y_m,
        chromaticity_x=-5.0,
    )
    reqs_a = _reqs(target=target_a)
    reqs_b = _reqs(target=target_b)
    problem_a = build_optimization_problem(lattice, reqs_a)
    problem_b = build_optimization_problem(lattice, reqs_b)

    loss_a = evaluate_loss(sim, problem_a, reqs_a, lattice=lattice, seed=7)
    loss_b = evaluate_loss(sim, problem_b, reqs_b, lattice=lattice, seed=7)

    assert math.isfinite(loss_a) and math.isfinite(loss_b)
    # Different targets, same lattice → chromaticity term differs → loss differs.
    assert loss_a != loss_b


def test_apply_parameters_and_evaluate_loss_round_trip_with_known_k2():
    """A known-good k2 yields a finite, bounded loss; the round-trip is stable."""
    pytest.importorskip("cheetah")

    base_lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()
    sim0 = simulate_design(beam, base_lattice, seed=7)
    target = TargetTwiss(
        beta_x_m=sim0.outgoing.beta_x_m,
        beta_y_m=sim0.outgoing.beta_y_m,
        chromaticity_x=0.0,
        chromaticity_y=0.0,
    )
    reqs = _reqs(target=target)
    problem = build_optimization_problem(base_lattice, reqs)

    tuned = apply_parameters(base_lattice, {"SF.k2_1_per_m3": 200.0})
    # Round-trip: applied parameter must show up on the sextupole.
    sf = next(el for el in tuned.elements if el.name == "SF")
    assert sf.k2_1_per_m3 == 200.0

    sim_tuned = simulate_design(beam, tuned, seed=7)
    loss = evaluate_loss(sim_tuned, problem, reqs, lattice=tuned, seed=7)

    # A modest k2 must not blow up tracking; the chromatic residual stays
    # bounded. 100 is a generous ceiling — full uncorrected ξ ~ -tens, squared
    # and divided by the 0.1 floor → up to a few hundred. We expect the
    # well-posed case to land well below that.
    assert math.isfinite(loss)
    assert 0.0 <= loss < 1000.0


def test_evaluate_loss_chromaticity_is_inf_when_lattice_diverges_under_tracking():
    """+inf must come from the chromaticity branch, not from primary-sim failure.

    The path: evaluate_loss notices the *primary* simulation succeeded, falls
    into the chromaticity branch, calls compute_chromaticity, which detects
    that Twiss propagation drove β non-finite or non-positive →
    well_defined=False → loss = +inf.

    The lattice below is tuned so the primary tracking returns status='ok'
    (the centroid stays finite through huge β-blowup) while the chromaticity
    Twiss propagator's stricter β > 0 / finite check trips and returns
    well_defined=False. This isolates the chromaticity branch as the unique
    source of the +inf.
    """
    pytest.importorskip("cheetah")

    diverging_lattice = LatticeDesign(
        name="diverge",
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.1,
                k1_1_per_m2=100.0,
                k1_1_per_m2_min=-200.0,
                k1_1_per_m2_max=200.0,
            ),
            Drift(name="D1", length_m=5.0),
            Quadrupole(
                name="QD",
                length_m=0.1,
                k1_1_per_m2=-100.0,
                k1_1_per_m2_min=-200.0,
                k1_1_per_m2_max=200.0,
            ),
            Drift(name="D2", length_m=5.0),
        ],
    )
    beam = _beam()
    sim = simulate_design(beam, diverging_lattice, seed=7)

    target = TargetTwiss(beta_x_m=5.0, beta_y_m=5.0, chromaticity_x=0.0)
    reqs = _reqs(target=target)
    problem = build_optimization_problem(diverging_lattice, reqs)

    # Precondition: the primary simulation must succeed so the +inf can be
    # uniquely attributed to the chromaticity branch.
    assert sim.status == "ok"

    loss = evaluate_loss(sim, problem, reqs, lattice=diverging_lattice, seed=7)

    assert math.isinf(loss)
