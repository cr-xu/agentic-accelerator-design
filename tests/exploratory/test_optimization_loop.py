"""Exploratory probes around build_optimization_problem and the eval/budget stack.

These tests use evaluate_objectives directly and avoid the full Xopt loop wherever
possible. Where run_optimization is exercised, the budget is kept tiny.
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
    OptimizationProblem,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
    resolved_beam,
)
from agentic_accelerator_design.optimization import (
    apply_parameters,
    build_optimization_problem,
    evaluate_objectives,
    problem_to_xopt_vocs,
    prune_nondispersive_sextupoles,
    scalarize_objectives,
    split_budget,
    suggest_budget,
)


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        twiss_x=TwissPlane(beta_m=5.0, alpha=0.0),
        twiss_y=TwissPlane(beta_m=5.0, alpha=0.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(objectives: list[str] | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        goal="exploratory optimization probe",
        incoming=BeamDescription(beam=_beam()),
        objectives=list(objectives) if objectives else [],
        notes=NotesBundle(),
    )


def _two_quad_two_sext_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="QSQS",
        elements=[
            Drift(name="D1", length_m=0.4),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=1.5,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
            Drift(name="D2", length_m=0.4),
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=4.0,
                k2_1_per_m3_min=-20.0,
                k2_1_per_m3_max=20.0,
            ),
            Drift(name="D3", length_m=0.4),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-1.5,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
            Drift(name="D4", length_m=0.4),
            Sextupole(
                name="SD",
                length_m=0.1,
                k2_1_per_m3=-3.0,
                k2_1_per_m3_min=-20.0,
                k2_1_per_m3_max=20.0,
            ),
            Drift(name="D5", length_m=0.4),
        ],
    )


def _twiss(s: float, eta_x: float = 0.0) -> TwissPoint:
    return TwissPoint(
        s_m=s,
        beta_x_m=5.0,
        alpha_x=0.0,
        beta_y_m=5.0,
        alpha_y=0.0,
        sigma_x_m=1.0e-4,
        sigma_y_m=1.0e-4,
        energy_eV=1.0e9,
        dispersion_x_m=eta_x,
        dispersion_y_m=0.0,
    )


def test_every_quad_and_sextupole_becomes_a_variable():
    lattice = _two_quad_two_sext_lattice()

    problem = build_optimization_problem(lattice, _reqs())

    assert set(problem.variables) == {
        "QF.k1_1_per_m2",
        "QD.k1_1_per_m2",
        "SF.k2_1_per_m3",
        "SD.k2_1_per_m3",
    }


def test_each_variable_has_lower_lt_initial_lt_upper():
    lattice = _two_quad_two_sext_lattice()

    problem = build_optimization_problem(lattice, _reqs())

    for name, var in problem.variables.items():
        assert var.lower < var.upper, name
        # initial must lie inside the closed bounds, strictly less than upper
        # bound and strictly greater than lower bound for this lattice (we
        # picked non-extreme planner initials).
        assert (
            var.lower < var.initial < var.upper
        ), f"{name}: lower={var.lower} initial={var.initial} upper={var.upper}"


def test_initial_point_keys_match_variable_keys():
    """initial_point must seed from the LATTICE state, not from zeros/defaults."""
    lattice = LatticeDesign(
        name="seeded",
        elements=[
            Drift(name="D1", length_m=0.3),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.5,
                k1_1_per_m2_min=-5.0,
                k1_1_per_m2_max=5.0,
            ),
            Drift(name="D2", length_m=0.3),
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.05),
            Drift(name="D3", length_m=0.3),
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=100.0,
                k2_1_per_m3_min=-500.0,
                k2_1_per_m3_max=500.0,
            ),
            Drift(name="D4", length_m=0.3),
        ],
    )
    problem = build_optimization_problem(lattice, _reqs())

    point = problem.initial_point

    assert point["QF.k1_1_per_m2"] == 2.5
    assert point["SF.k2_1_per_m3"] == 100.0


def test_apply_parameters_overwrites_element_strengths_with_new_values():
    """apply_parameters must actually overwrite element strengths with the values
    passed in — and clear the conjugate physical-gradient field so the lattice
    is not left in an inconsistent dual-populated state. The previous version
    of this test passed `problem.initial_point` (each element's own k1/k2), so a
    no-op apply_parameters would have passed; here we pass values that differ
    from the lattice's initial state, exercising the real overwrite path."""
    lattice = _two_quad_two_sext_lattice()
    problem = build_optimization_problem(lattice, _reqs())

    new_values = {
        "QF.k1_1_per_m2": 0.123,
        "QD.k1_1_per_m2": -0.456,
        "SF.k2_1_per_m3": 77.0,
        "SD.k2_1_per_m3": -33.0,
    }
    # Precondition: chosen values differ from the lattice's current k1/k2 so
    # the assertion below tests the overwrite, not the original value.
    for key in new_values:
        assert problem.variables[key].initial != new_values[key]

    tuned = apply_parameters(lattice, new_values)
    by_name = {el.name: el for el in tuned.elements}
    assert by_name["QF"].k1_1_per_m2 == pytest.approx(0.123)
    assert by_name["QD"].k1_1_per_m2 == pytest.approx(-0.456)
    assert by_name["SF"].k2_1_per_m3 == pytest.approx(77.0)
    assert by_name["SD"].k2_1_per_m3 == pytest.approx(-33.0)
    # Conjugate physical-gradient fields must be cleared on tuned elements so
    # augment_lattice_units regenerates them consistently downstream.
    assert by_name["QF"].gradient_T_per_m is None
    assert by_name["QD"].gradient_T_per_m is None
    assert by_name["SF"].gradient2_T_per_m2 is None
    assert by_name["SD"].gradient2_T_per_m2 is None


def test_evaluate_objectives_on_initial_point_is_finite_for_sane_lattice():
    """A sane initial point and a real simulation must not produce NaN/inf loss."""
    pytest.importorskip("cheetah")
    from agentic_accelerator_design.simulation import simulate_design

    lattice = _two_quad_two_sext_lattice()
    requirements = _reqs(objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"])
    problem = build_optimization_problem(lattice, requirements)
    tuned = apply_parameters(lattice, problem.initial_point)

    sim = simulate_design(
        resolved_beam(requirements), tuned, seed=7, num_particles=2000
    )
    losses = evaluate_objectives(sim, problem, requirements, lattice=tuned, seed=7)

    assert losses is not None, f"sim.status={sim.status}"
    assert all(math.isfinite(v) and v >= 0.0 for v in losses.values())
    assert math.isfinite(scalarize_objectives(losses))


def test_prune_drops_sextupole_upstream_of_every_dipole():
    """Sextupoles placed before any dipole sit at η_x≈0, so prune drops them.

    The pruner is η-driven (via per_element dispersion), so we hand it a
    simulation whose dispersion stays zero at the sextupole location — the
    real-world cause of which is "no dipole upstream".
    """
    # The pruner refuses to empty the variable list, so include a quadrupole
    # variable as the "survivor" — otherwise it would back off and keep SF.
    lattice = LatticeDesign(
        name="sextupole_then_dipole",
        elements=[
            Drift(name="D1", length_m=0.3),
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=3.0,
                k2_1_per_m3_min=-30.0,
                k2_1_per_m3_max=30.0,
            ),
            Drift(name="D2", length_m=0.3),
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.05),
            Drift(name="D3", length_m=0.2),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
            Drift(name="D4", length_m=0.3),
        ],
    )
    problem = build_optimization_problem(lattice, _reqs())
    assert "SF.k2_1_per_m3" in problem.variables
    assert "QF.k1_1_per_m2" in problem.variables

    # Per-element dispersion: zero at and around the sextupole (index 1), then
    # ramps after the dipole. Length must be len(elements)+1.
    per_element = [
        _twiss(0.0, eta_x=0.0),  # before D1
        _twiss(0.3, eta_x=0.0),  # before SF
        _twiss(0.4, eta_x=0.0),  # after SF / before D2
        _twiss(0.7, eta_x=0.0),  # before B1
        _twiss(1.2, eta_x=0.05),  # after B1 / before D3
        _twiss(1.4, eta_x=0.05),  # after D3 / before QF
        _twiss(1.6, eta_x=0.05),  # after QF / before D4
        _twiss(1.9, eta_x=0.05),  # after D4
    ]
    assert len(per_element) == len(lattice.elements) + 1
    simulation = SimulationResult(
        status="ok",
        incoming=per_element[0],
        outgoing=per_element[-1],
        per_element=per_element,
        total_length_m=1.9,
    )

    pruned = prune_nondispersive_sextupoles(problem, lattice, simulation)

    assert "SF.k2_1_per_m3" not in pruned.variables
    assert "SF.k2_1_per_m3" in pruned.variables_skipped
    assert "QF.k1_1_per_m2" in pruned.variables


def test_problem_to_xopt_vocs_has_required_vocs_keys():
    lattice = _two_quad_two_sext_lattice()
    problem = build_optimization_problem(lattice, _reqs())

    vocs = problem_to_xopt_vocs(problem)

    # The two keys VOCS needs to construct a minimizer.
    assert "variables" in vocs
    assert "objectives" in vocs
    # variables: name → [lo, hi]
    assert set(vocs["variables"]) == set(problem.variables)
    for name, bounds in vocs["variables"].items():
        assert isinstance(bounds, list) and len(bounds) == 2
        lo, hi = bounds
        assert lo < hi
        assert lo == problem.variables[name].lower
        assert hi == problem.variables[name].upper
    # objectives is a {name: direction} dict. Multi-objective problems hand
    # MOBO the per-objective keys directly; single-objective fallback keeps
    # the legacy {"loss": "MINIMIZE"} shape for the EI evaluator.
    if problem.single_objective_fallback:
        assert vocs["objectives"] == {"loss": "MINIMIZE"}
    else:
        assert vocs["objectives"] == dict(problem.objectives)


def test_suggest_budget_grows_monotonically_with_variable_count():
    budgets: list[int] = []
    for n in (1, 3, 5, 8, 12, 20):
        lattice = LatticeDesign(
            name=f"L{n}",
            elements=[
                Quadrupole(
                    name=f"Q{i}",
                    length_m=0.2,
                    k1_1_per_m2=1.0,
                    k1_1_per_m2_min=-3.0,
                    k1_1_per_m2_max=3.0,
                )
                for i in range(n)
            ],
        )
        budgets.append(suggest_budget(build_optimization_problem(lattice, _reqs())))

    # Non-decreasing — the floor (20) and ceiling (100) make it not strictly
    # increasing for very small or very large n, but it must never shrink as
    # we add variables.
    for a, b in zip(budgets, budgets[1:]):
        assert a <= b, budgets
    # Smallest problem hits the floor, largest hits the ceiling.
    assert budgets[0] == 20
    assert budgets[-1] == 100
    # And somewhere in the middle the budget grows beyond the floor.
    assert any(b > 20 for b in budgets)


def test_split_budget_sums_back_to_total():
    for total in (4, 5, 10, 17, 20, 50, 100, 250):
        random, bayes = split_budget(total)
        assert random >= 2
        assert bayes >= 1
        assert (
            1 + random + bayes == total
        ), f"total={total} → 1+{random}+{bayes}={1 + random + bayes}"


def test_split_budget_clamps_below_minimum():
    # Anything under 4 is bumped up; the 1+random+bayes invariant then holds
    # against the clamped total, not the user-supplied one.
    for tiny in (-5, 0, 1, 2, 3):
        random, bayes = split_budget(tiny)
        assert 1 + random + bayes == 4, (tiny, random, bayes)


def test_initial_point_round_trip_through_OptimizationProblem_property():
    """initial_point is a derived property; ensure it tracks variable changes."""
    lattice = _two_quad_two_sext_lattice()
    problem = build_optimization_problem(lattice, _reqs())

    # Mutate via model_copy and confirm the derived dict follows.
    new_vars = dict(problem.variables)
    qf = new_vars["QF.k1_1_per_m2"]
    new_vars["QF.k1_1_per_m2"] = qf.model_copy(update={"initial": 0.5})
    updated = OptimizationProblem(
        variables=new_vars,
        objectives=dict(problem.objectives),
        reference_point=dict(problem.reference_point),
        objective_description=problem.objective_description,
        single_objective_fallback=problem.single_objective_fallback,
    )

    assert updated.initial_point["QF.k1_1_per_m2"] == 0.5
    # Other initial values are unchanged.
    for k, v in problem.initial_point.items():
        if k == "QF.k1_1_per_m2":
            continue
        assert updated.initial_point[k] == v
