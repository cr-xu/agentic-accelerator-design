import math

import pytest

from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import (
    BeamInput,
    DesignRequest,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    RunSpec,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.optimization import (
    apply_parameters,
    build_optimization_problem,
    build_optimization_spec,
    evaluate_loss,
    problem_to_xopt_vocs,
)
from agentic_accelerator_design.simulation import build_simulation_spec


def test_xopt_config_contains_two_variables_and_loss_objective():
    request = DesignRequest.model_validate(
        load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    )

    spec = build_optimization_spec(request)

    assert spec.generator["name"] == "expected_improvement"
    assert spec.vocs["variables"] == {"qf_k1": [0.0, 8.0], "qd_k1": [-8.0, 0.0]}
    assert spec.vocs["objectives"] == {"beta_loss": "MINIMIZE"}


def test_run_spec_bundles_local_execution_inputs():
    request = DesignRequest.model_validate(
        load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    )

    run_spec = RunSpec(
        request=request,
        simulation=build_simulation_spec(request),
        optimization=build_optimization_spec(request),
    )

    assert run_spec.backend == "academy_local"


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        twiss_x=TwissPlane(beta_m=10.0, alpha=0.0),
        twiss_y=TwissPlane(beta_m=10.0, alpha=0.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _two_quad_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="L",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D3", length_m=0.5),
        ],
    )


def _requirements(target: TargetTwiss | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        summary="test",
        beam=_beam(),
        target=target,
        notes=NotesBundle(),
    )


def _twiss(beta_x: float, beta_y: float, alpha_x: float = 0.0, alpha_y: float = 0.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta_x,
        alpha_x=alpha_x,
        beta_y_m=beta_y,
        alpha_y=alpha_y,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )


def test_build_optimization_problem_picks_every_quad_k1():
    lattice = _two_quad_lattice()

    problem = build_optimization_problem(lattice, _requirements())

    assert set(problem.variables) == {"QF.k1_1_per_m2", "QD.k1_1_per_m2"}
    qf = problem.variables["QF.k1_1_per_m2"]
    assert qf.initial == 2.0
    assert qf.lower == -4.0 and qf.upper == 4.0
    qd = problem.variables["QD.k1_1_per_m2"]
    assert qd.initial == -2.0
    assert qd.lower == -4.0 and qd.upper == 4.0
    assert problem.initial_point == {"QF.k1_1_per_m2": 2.0, "QD.k1_1_per_m2": -2.0}


def test_build_optimization_problem_uses_unit_bound_for_zero_initial():
    lattice = LatticeDesign(
        name="L",
        elements=[Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=0.0)],
    )

    problem = build_optimization_problem(lattice, _requirements())

    bounds = problem.variables["Q1.k1_1_per_m2"]
    assert bounds.lower == -2.0 and bounds.upper == 2.0


def test_build_optimization_problem_target_match_objective_when_target_set():
    lattice = _two_quad_lattice()
    target = TargetTwiss(beta_x_m=3.0, beta_y_m=5.0)

    problem = build_optimization_problem(lattice, _requirements(target=target))

    assert problem.objective == "target_twiss_match"
    assert "β_x → 3" in problem.objective_description
    assert "β_y → 5" in problem.objective_description


def test_build_optimization_problem_falls_back_when_no_target():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())

    assert problem.objective == "minimize_final_beta_sum"
    assert "β_x + β_y" in problem.objective_description


def test_build_optimization_problem_falls_back_when_target_is_all_none():
    lattice = _two_quad_lattice()
    target = TargetTwiss()

    problem = build_optimization_problem(lattice, _requirements(target=target))

    assert problem.objective == "minimize_final_beta_sum"


def test_build_optimization_problem_raises_when_no_quads():
    lattice = LatticeDesign(
        name="L",
        elements=[Drift(name="D1", length_m=1.0)],
    )

    with pytest.raises(ValueError, match="no tunable quadrupoles"):
        build_optimization_problem(lattice, _requirements())


def test_apply_parameters_overwrites_named_quads_and_clears_stale_physical():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(
                name="QF", length_m=0.2, k1_1_per_m2=2.0, gradient_T_per_m=6.67
            ),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
        ],
    )

    tuned = apply_parameters(
        lattice, {"QF.k1_1_per_m2": 3.5, "QD.k1_1_per_m2": -3.5}
    )

    assert tuned.elements[0].k1_1_per_m2 == 3.5
    assert tuned.elements[0].gradient_T_per_m is None
    assert tuned.elements[1].k1_1_per_m2 == -3.5


def test_apply_parameters_leaves_unrelated_elements_alone():
    lattice = _two_quad_lattice()

    tuned = apply_parameters(lattice, {"QF.k1_1_per_m2": 9.0})

    assert tuned.elements[0].name == "D1"
    assert tuned.elements[1].k1_1_per_m2 == 9.0
    assert tuned.elements[3].k1_1_per_m2 == -2.0


def test_evaluate_loss_target_match_is_zero_when_on_target():
    target = TargetTwiss(beta_x_m=3.0, beta_y_m=5.0, alpha_x=0.0, alpha_y=0.0)
    problem = build_optimization_problem(_two_quad_lattice(), _requirements(target=target))
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )

    assert evaluate_loss(result, problem, _requirements(target=target)) == 0.0


def test_evaluate_loss_target_match_squares_relative_error():
    target = TargetTwiss(beta_x_m=4.0, beta_y_m=10.0)
    problem = build_optimization_problem(_two_quad_lattice(), _requirements(target=target))
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(2.0, 5.0),
        per_element=[_twiss(2.0, 5.0)],
        total_length_m=1.0,
    )

    loss = evaluate_loss(result, problem, _requirements(target=target))

    # (2-4)/4 = -0.5 → 0.25; (5-10)/10 = -0.5 → 0.25; sum = 0.5
    assert loss == pytest.approx(0.5)


def test_evaluate_loss_target_match_adds_alpha_terms():
    target = TargetTwiss(beta_x_m=1.0, alpha_x=0.0, alpha_y=2.0)
    problem = build_optimization_problem(_two_quad_lattice(), _requirements(target=target))
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(1.0, 5.0, alpha_x=1.0, alpha_y=0.0),
        per_element=[_twiss(1.0, 5.0)],
        total_length_m=1.0,
    )

    loss = evaluate_loss(result, problem, _requirements(target=target))

    # beta_x ok (0), alpha_x: (1-0)^2 = 1, alpha_y: (0-2)^2 = 4
    assert loss == pytest.approx(5.0)


def test_evaluate_loss_minimize_final_beta_sum_returns_sum():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(3.5, 4.5),
        per_element=[_twiss(3.5, 4.5)],
        total_length_m=1.0,
    )

    assert evaluate_loss(result, problem, _requirements()) == pytest.approx(8.0)


def test_evaluate_loss_returns_inf_when_simulation_failed():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())
    result = SimulationResult(
        status="failed",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.0,
        error="diverged",
    )

    assert math.isinf(evaluate_loss(result, problem, _requirements()))


def test_problem_to_xopt_vocs_round_trip():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())

    vocs = problem_to_xopt_vocs(problem)

    assert vocs == {
        "variables": {
            "QF.k1_1_per_m2": [-4.0, 4.0],
            "QD.k1_1_per_m2": [-4.0, 4.0],
        },
        "objectives": {"loss": "MINIMIZE"},
    }
