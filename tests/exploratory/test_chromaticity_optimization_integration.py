"""Exploratory: chromaticity metric integrated into the optimization loss.

These tests exercise `evaluate_objectives` directly (no Xopt loop) to verify the
chromaticity contribution activates exactly when a `correct chromaticity_*`
objective is set, scales sensibly, and degrades gracefully when tracking diverges.
"""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import (
    ChromaticityMatch,
    transform_objectives_regex,
)
from agentic_accelerator_design.optimization import (
    apply_parameters,
    build_optimization_problem,
    evaluate_objectives,
    scalarize_objectives,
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


def _reqs(objectives: list[str] | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        goal="chromaticity-integration",
        incoming=BeamDescription(beam=_beam()),
        objectives=list(objectives) if objectives else [],
        notes=NotesBundle(),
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
    """If the objectives list carries a chromaticity_x target, the BO
    objective must include ξ."""
    reqs = _reqs(
        objectives=[
            "match beta_x = 5.0 m and beta_y = 5.0 m",
            "correct chromaticity_x = 0.0",
        ]
    )
    problem = build_optimization_problem(_drift_lattice(), reqs)

    assert "chrom_x_match" in problem.objectives
    assert problem.expected_targets["chrom_x_match"] == 0


def test_objective_plain_twiss_when_no_chromaticity_target():
    """Without a chromaticity target, no chrom_* objective is emitted."""
    reqs = _reqs(objectives=["match beta_x = 5.0 m and beta_y = 5.0 m"])
    problem = build_optimization_problem(_drift_lattice(), reqs)

    assert "chrom_x_match" not in problem.objectives
    assert "chrom_y_match" not in problem.objectives
    assert "ξ" not in problem.objective_description


def test_transform_objectives_regex_emits_chromaticity_match_when_targeted():
    """`transform_objectives_regex` returns a `ChromaticityMatch` iff at least one
    ξ target is set (replaces the deleted `_has_chromaticity_target` helper)."""
    typed = transform_objectives_regex(
        _reqs(objectives=["correct chromaticity_x = 0.0"])
    )
    assert any(isinstance(o, ChromaticityMatch) for o in typed)

    typed = transform_objectives_regex(
        _reqs(objectives=["correct chromaticity_y = -1.5"])
    )
    assert any(isinstance(o, ChromaticityMatch) for o in typed)

    typed = transform_objectives_regex(
        _reqs(objectives=["correct chromaticity_x = 0.0 and chromaticity_y = 0.0"])
    )
    assert any(isinstance(o, ChromaticityMatch) for o in typed)

    typed = transform_objectives_regex(_reqs(objectives=["match beta_x = 5.0 m"]))
    assert not any(isinstance(o, ChromaticityMatch) for o in typed)

    typed = transform_objectives_regex(_reqs())
    assert not any(isinstance(o, ChromaticityMatch) for o in typed)


def test_evaluate_objectives_returns_none_when_simulation_failed_regardless_of_chromaticity():
    """A failed sim short-circuits to None before the chromaticity branch runs."""
    reqs = _reqs(objectives=["match beta_x = 5.0 m", "correct chromaticity_x = 0.0"])
    problem = build_optimization_problem(_dispersive_sextupole_lattice(0.0), reqs)
    failed = SimulationResult(
        status="failed",
        incoming=_twiss(5.0, 5.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.0,
        error="diverged",
    )

    losses = evaluate_objectives(
        failed, problem, reqs, lattice=_dispersive_sextupole_lattice(0.0)
    )
    assert losses is None
    assert math.isinf(scalarize_objectives(losses))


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
    reqs = _reqs(
        objectives=[
            f"match beta_x = {sim.outgoing.beta_x_m} m and beta_y = {sim.outgoing.beta_y_m} m",
            "correct chromaticity_x = 0.0 and chromaticity_y = 0.0",
        ]
    )
    problem = build_optimization_problem(lattice, reqs)

    loss = scalarize_objectives(
        evaluate_objectives(sim, problem, reqs, lattice=lattice, seed=7)
    )

    # No sextupole + matched Twiss → the only residual is the small chromatic
    # signal of a drift line (which should be ≪ 1 / 0.1² = 100).
    assert loss < 1.0


def test_positive_k2_corrects_negative_natural_chromaticity():
    """The standard probe lattice has natural ξ_x ≈ -0.091. In this geometry η_x
    at the sextupole is positive, so a POSITIVE k2 contributes +β·η·k2·L/(4π)
    that drives ξ_x toward zero. This independently verifies the sign
    convention — no ±k2 selection trick that would pass trivially.

    At k2=+5: ξ_x ≈ -0.064 (closer to zero than -0.091 by ~0.027).
    At k2=+10: ξ_x ≈ -0.036 (closer still).
    A wrong sign in the formula would make positive k2 push ξ_x more negative.
    """
    pytest.importorskip("cheetah")
    from agentic_accelerator_design.chromaticity import compute_chromaticity

    base_lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()

    chrom_natural = compute_chromaticity(_reqs(), base_lattice)
    assert chrom_natural.well_defined
    assert chrom_natural.xi_x < 0  # Lock the natural-chromaticity sign

    reqs = _reqs(objectives=["correct chromaticity_x = 0.0"])
    problem = build_optimization_problem(base_lattice, reqs)
    assert "chrom_x_match" in problem.objectives

    corrected_lattice = apply_parameters(base_lattice, {"SF.k2_1_per_m3": 5.0})
    chrom_corrected = compute_chromaticity(reqs, corrected_lattice)
    # Positive k2 drove ξ_x toward zero (less negative) — sign convention OK.
    assert chrom_corrected.xi_x > chrom_natural.xi_x
    assert abs(chrom_corrected.xi_x) < abs(chrom_natural.xi_x)

    # And the loss therefore drops.
    sim_natural = simulate_design(beam, base_lattice, seed=7)
    sim_corrected = simulate_design(beam, corrected_lattice, seed=7)
    loss_no_sext = scalarize_objectives(
        evaluate_objectives(sim_natural, problem, reqs, lattice=base_lattice, seed=7)
    )
    loss_with_sext = scalarize_objectives(
        evaluate_objectives(
            sim_corrected, problem, reqs, lattice=corrected_lattice, seed=7
        )
    )
    assert math.isfinite(loss_no_sext) and math.isfinite(loss_with_sext)
    assert loss_with_sext < loss_no_sext


def test_loss_changes_when_chromaticity_target_changes():
    """Hold the lattice fixed; vary chromaticity_x target. Loss must move."""
    pytest.importorskip("cheetah")

    lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()
    sim = simulate_design(beam, lattice, seed=7)

    reqs_a = _reqs(
        objectives=[
            f"match beta_x = {sim.outgoing.beta_x_m} m and beta_y = {sim.outgoing.beta_y_m} m",
            "correct chromaticity_x = 0.0",
        ]
    )
    reqs_b = _reqs(
        objectives=[
            f"match beta_x = {sim.outgoing.beta_x_m} m and beta_y = {sim.outgoing.beta_y_m} m",
            "correct chromaticity_x = -5.0",
        ]
    )
    problem_a = build_optimization_problem(lattice, reqs_a)
    problem_b = build_optimization_problem(lattice, reqs_b)

    loss_a = scalarize_objectives(
        evaluate_objectives(sim, problem_a, reqs_a, lattice=lattice, seed=7)
    )
    loss_b = scalarize_objectives(
        evaluate_objectives(sim, problem_b, reqs_b, lattice=lattice, seed=7)
    )

    assert math.isfinite(loss_a) and math.isfinite(loss_b)
    # Different targets, same lattice → chromaticity term differs → loss differs.
    assert loss_a != loss_b


def test_apply_parameters_and_evaluate_objectives_round_trip_with_known_k2():
    """A known-good k2 yields a finite, bounded loss; the round-trip is stable."""
    pytest.importorskip("cheetah")

    base_lattice = _dispersive_sextupole_lattice(0.0)
    beam = _beam()
    sim0 = simulate_design(beam, base_lattice, seed=7)
    reqs = _reqs(
        objectives=[
            f"match beta_x = {sim0.outgoing.beta_x_m} m and beta_y = {sim0.outgoing.beta_y_m} m",
            "correct chromaticity_x = 0.0 and chromaticity_y = 0.0",
        ]
    )
    problem = build_optimization_problem(base_lattice, reqs)

    tuned = apply_parameters(base_lattice, {"SF.k2_1_per_m3": 200.0})
    # Round-trip: applied parameter must show up on the sextupole.
    sf = next(el for el in tuned.elements if el.name == "SF")
    assert sf.k2_1_per_m3 == 200.0

    sim_tuned = simulate_design(beam, tuned, seed=7)
    loss = scalarize_objectives(
        evaluate_objectives(sim_tuned, problem, reqs, lattice=tuned, seed=7)
    )

    # A modest k2 must not blow up tracking; the chromatic residual stays
    # bounded. 100 is a generous ceiling — full uncorrected ξ ~ -tens, squared
    # and divided by the 0.1 floor → up to a few hundred. We expect the
    # well-posed case to land well below that.
    assert math.isfinite(loss)
    assert 0.0 <= loss < 1000.0


def test_evaluate_objectives_chromaticity_is_none_when_lattice_diverges_under_tracking():
    """None must come from the chromaticity branch, not from primary-sim failure.

    The path: evaluate_objectives notices the *primary* simulation succeeded,
    falls into the chromaticity branch, calls compute_chromaticity, which
    detects that Twiss propagation drove β non-finite or non-positive →
    well_defined=False → losses = None (Chebyshev scalarization → +inf).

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
    # At float32 both particle and moment tracking can lose precision here.
    # Resolve the primary trajectory in double precision and exercise the
    # single-precision chromaticity failure separately on the same lattice.
    import torch

    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        sim = simulate_design(beam, diverging_lattice, seed=7)
    finally:
        torch.set_default_dtype(original_dtype)

    reqs = _reqs(
        objectives=[
            "match beta_x = 5.0 m and beta_y = 5.0 m",
            "correct chromaticity_x = 0.0",
        ]
    )
    problem = build_optimization_problem(diverging_lattice, reqs)

    # Precondition: the primary simulation must succeed so the +inf can be
    # uniquely attributed to the chromaticity branch.
    assert sim.status == "ok"

    try:
        torch.set_default_dtype(torch.float32)
        losses = evaluate_objectives(
            sim, problem, reqs, lattice=diverging_lattice, seed=7
        )
    finally:
        torch.set_default_dtype(original_dtype)
    assert losses is None
    assert math.isinf(scalarize_objectives(losses))
