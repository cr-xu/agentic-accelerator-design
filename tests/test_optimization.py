import math
import threading

import pytest

from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Cavity,
    Dipole,
    Drift,
    HorizontalCorrector,
    LatticeDesign,
    NotesBundle,
    OptimizationProblem,
    ParetoPoint,
    ParsedRequirements,
    PeriodicSolution,
    Quadrupole,
    Sextupole,
    SimulationResult,
    Solenoid,
    TransverseDeflectingCavity,
    TwissPlane,
    TwissPoint,
    VocsVariable,
    resolved_beam,
)
from agentic_accelerator_design.objectives_transform import (
    ChromaticityMatch,
    MinimizeFinalBeta,
    TwissMatch,
    _parse_objective_text,
    transform_objectives_regex,
)
from agentic_accelerator_design.optimization import (
    _compress_for_gp,
    apply_parameters,
    build_optimization_problem,
    evaluate_objectives,
    pick_recommended_point,
    problem_to_xopt_vocs,
    prune_nondispersive_sextupoles,
    run_optimization,
    scalarize_objectives,
    split_budget,
    suggest_budget,
)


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


def _requirements(*, objectives: list[str] | None = None) -> ParsedRequirements:
    """Free-text objectives — the transform_objectives_regex regex maps them to
    typed BO objectives inside optimization.py."""
    return ParsedRequirements(
        goal="test",
        incoming=BeamDescription(beam=_beam()),
        objectives=list(objectives) if objectives else [],
        notes=NotesBundle(),
    )


def _twiss(
    beta_x: float, beta_y: float, alpha_x: float = 0.0, alpha_y: float = 0.0
) -> TwissPoint:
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


# ---------------------------------------------------------------------------
# transform_objectives_regex — the important-validation transformation boundary
# from loose free-text objectives to typed BO objectives.
# ---------------------------------------------------------------------------


def test_parse_objective_text_extracts_single_beta():
    parsed = _parse_objective_text("match beta_x = 3.0 m at exit")
    assert len(parsed) == 1
    assert isinstance(parsed[0], TwissMatch)
    assert parsed[0].beta_x_m == 3.0


def test_parse_objective_text_extracts_multiple_twiss_fields_from_one_string():
    parsed = _parse_objective_text(
        "match beta_x = 3.0 m, beta_y = 5.0 m, alpha_x = 0.5, alpha_y = -0.2"
    )
    twiss = next(o for o in parsed if isinstance(o, TwissMatch))
    assert twiss.beta_x_m == 3.0
    assert twiss.beta_y_m == 5.0
    assert twiss.alpha_x == 0.5
    assert twiss.alpha_y == -0.2


def test_parse_objective_text_extracts_chromaticity_with_explicit_value():
    parsed = _parse_objective_text("set chromaticity_x = -1.5 and chromaticity_y = 2.0")
    chrom = next(o for o in parsed if isinstance(o, ChromaticityMatch))
    assert chrom.chromaticity_x == -1.5
    assert chrom.chromaticity_y == 2.0


def test_parse_objective_text_defaults_chromaticity_to_zero_without_value():
    """'correct chromaticity' → both planes to 0 (full correction)."""
    parsed = _parse_objective_text("correct chromaticity")
    chrom = next(o for o in parsed if isinstance(o, ChromaticityMatch))
    assert chrom.chromaticity_x == 0.0
    assert chrom.chromaticity_y == 0.0


def test_parse_objective_text_returns_empty_when_nothing_recognized():
    """Empty return signals 'the regex found no scorable target' — caller
    decides whether to fall back to MinimizeFinalBeta or record as free text."""
    assert _parse_objective_text("keep the beam collimated") == []


def test_transform_objectives_regex_falls_back_to_minimize_final_beta_when_empty():
    req = _requirements()
    typed = transform_objectives_regex(req)
    assert any(isinstance(o, MinimizeFinalBeta) for o in typed)


def test_transform_objectives_regex_records_unrecognized_text_as_free_text():
    """Free-text objectives that don't match any pattern must not silently
    vanish — they're preserved so the LLM judge/reporter can see the user's
    stated intent even when the executor can't score it."""
    req = _requirements(objectives=["survive the whole beamline without loss"])
    typed = transform_objectives_regex(req)
    assert any(
        getattr(o, "description", None) == "survive the whole beamline without loss"
        for o in typed
    )


def test_transform_objectives_regex_maps_beta_and_chromaticity_from_loose_text():
    req = _requirements(
        objectives=[
            "match beta_x = 3.0 m at exit",
            "correct chromaticity_x = 0.0",
        ]
    )
    typed = transform_objectives_regex(req)
    twiss = [o for o in typed if isinstance(o, TwissMatch)]
    chrom = [o for o in typed if isinstance(o, ChromaticityMatch)]
    assert len(twiss) == 1 and twiss[0].beta_x_m == 3.0
    assert len(chrom) == 1 and chrom[0].chromaticity_x == 0.0


def test_periodic_variable_bounds_use_reference_energy():
    lattice = LatticeDesign(
        name="cell",
        elements=[Quadrupole(name="Q", length_m=0.2, k1_1_per_m2=1.0)],
    )
    described = ParsedRequirements(
        goal="test", incoming=BeamDescription(beam=_beam(energy_eV=2.0e9))
    )
    periodic = ParsedRequirements(
        goal="test", incoming=PeriodicSolution(energy_eV=2.0e9)
    )
    expected = build_optimization_problem(lattice, described)
    actual = build_optimization_problem(lattice, periodic)
    assert actual.variables == expected.variables
    assert actual.variables["Q.k1_1_per_m2"].bound_source == "physics-default"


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


def test_build_optimization_problem_target_match_objective_when_target_set():
    lattice = _two_quad_lattice()
    objectives = ["match beta_x = 3.0 m and beta_y = 5.0 m at exit"]

    problem = build_optimization_problem(lattice, _requirements(objectives=objectives))

    assert problem.objectives == {
        "beta_x_match": "MINIMIZE",
        "beta_y_match": "MINIMIZE",
    }
    # Two objectives → multi-objective MOBO path.
    assert problem.single_objective_fallback is False
    assert set(problem.reference_point) == set(problem.objectives)
    assert problem.expected_targets == {"beta_x_match": 3, "beta_y_match": 5}


def test_build_optimization_problem_single_objective_when_only_one_target_field():
    lattice = _two_quad_lattice()
    objectives = ["match beta_x = 5.0 m at exit"]

    problem = build_optimization_problem(lattice, _requirements(objectives=objectives))

    assert problem.objectives == {"beta_x_match": "MINIMIZE"}
    # One objective → legacy single-objective EI path.
    assert problem.single_objective_fallback is True


def test_pick_recommended_point_chebyshev_minimizes_worst_objective():
    objective_names = ["a", "b"]
    front = [
        ParetoPoint(params={"x": 0.0}, losses={"a": 0.1, "b": 0.9}),
        ParetoPoint(params={"x": 1.0}, losses={"a": 0.5, "b": 0.5}),
        ParetoPoint(params={"x": 2.0}, losses={"a": 0.8, "b": 0.2}),
    ]
    # L∞ distances: 0.9, 0.5, 0.8 → index 1 wins.
    assert pick_recommended_point(front, objective_names) == 1


def test_pick_recommended_point_returns_none_for_empty_front():
    assert pick_recommended_point([], ["a"]) is None


def test_build_optimization_problem_falls_back_when_no_target():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())

    assert problem.objectives == {
        "final_beta_x": "MINIMIZE",
        "final_beta_y": "MINIMIZE",
    }
    assert problem.expected_targets is None


def test_build_optimization_problem_refuses_untranslated_prose():
    from agentic_accelerator_design.objectives_transform import ObjectivesUnprocessable

    with pytest.raises(ObjectivesUnprocessable, match="LLM required"):
        build_optimization_problem(
            _two_quad_lattice(), _requirements(objectives=["just focus the beam"])
        )


def test_user_variable_bounds_are_enforced_for_lattice_initial():
    with pytest.raises(ValueError, match="outside the declared bounds"):
        build_optimization_problem(
            _two_quad_lattice(),
            _requirements(),
            user_variables={"QF.k1_1_per_m2": VocsVariable(lower=4, upper=8)},
        )


def test_build_optimization_problem_emits_one_objective_per_target_field():
    lattice = _two_quad_lattice()
    objectives = [
        "match beta_x = 5.0 m, beta_y = 8.0 m, alpha_x = 0.0",
        "chromaticity_x = 1.0 and chromaticity_y = 2.0",
    ]

    problem = build_optimization_problem(lattice, _requirements(objectives=objectives))

    assert set(problem.objectives) == {
        "beta_x_match",
        "beta_y_match",
        "alpha_x_match",
        "chrom_x_match",
        "chrom_y_match",
    }
    assert all(v == 1.0 for v in problem.reference_point.values())


def test_build_optimization_problem_falls_back_to_physics_default_when_no_bounds_set():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    qf = problem.variables["QF.k1_1_per_m2"]
    assert qf.bound_source == "physics-default"
    # k1_max = G_max(30 T/m) / Bρ where Bρ = 1 GeV / c ≈ 3.336 T·m → k1_max ≈ 8.99
    assert qf.upper == pytest.approx(30.0 / (1.0e9 / 2.99792458e8))
    assert qf.lower == -qf.upper


def test_build_optimization_problem_marks_planner_bounds_as_planner():
    lattice = _two_quad_lattice()

    problem = build_optimization_problem(lattice, _requirements())

    assert problem.variables["QF.k1_1_per_m2"].bound_source == "planner"


def test_build_optimization_problem_blends_one_sided_planner_bound_with_physics():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0, k1_1_per_m2_min=1.0),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["QF.k1_1_per_m2"]
    assert var.lower == 1.0
    assert var.upper == pytest.approx(30.0 / (1.0e9 / 2.99792458e8))
    assert var.bound_source == "physics-default"


def test_build_optimization_problem_honors_user_variables():
    """A non-empty user_variables REPLACES auto-derivation; only the named
    knobs are tuned and bounds/initial come straight from the declaration."""
    lattice = _two_quad_lattice()

    problem = build_optimization_problem(
        lattice,
        _requirements(),
        user_variables={
            "QF.k1_1_per_m2": VocsVariable(lower=-1.0, upper=1.0, initial=0.25),
        },
    )

    # Only the declared variable — QD was auto-derived before, now dropped.
    assert list(problem.variables) == ["QF.k1_1_per_m2"]
    var = problem.variables["QF.k1_1_per_m2"]
    assert var.bound_source == "user"
    assert var.initial == 0.25
    assert (var.lower, var.upper) == (-1.0, 1.0)


def test_build_optimization_problem_user_variables_falls_back_to_lattice_initial():
    """When VocsVariable.initial is omitted, the pipeline reads the current
    value off the referenced element."""
    lattice = _two_quad_lattice()  # QF.k1_1_per_m2 seeded at 2.0

    problem = build_optimization_problem(
        lattice,
        _requirements(),
        user_variables={
            "QF.k1_1_per_m2": VocsVariable(lower=-5.0, upper=5.0),
        },
    )

    var = problem.variables["QF.k1_1_per_m2"]
    assert var.initial == 2.0
    assert var.bound_source == "user"


def test_build_optimization_problem_empty_user_variables_falls_back_to_auto():
    """An empty user_variables={} is the identity — same variables as an
    LLM-path build (both quads, planner bounds)."""
    lattice = _two_quad_lattice()

    problem = build_optimization_problem(lattice, _requirements(), user_variables={})

    assert set(problem.variables) == {"QF.k1_1_per_m2", "QD.k1_1_per_m2"}
    assert problem.variables["QF.k1_1_per_m2"].bound_source == "planner"


def test_build_optimization_problem_user_variable_unknown_element_errors():
    lattice = _two_quad_lattice()
    with pytest.raises(ValueError, match="unknown element"):
        build_optimization_problem(
            lattice,
            _requirements(),
            user_variables={
                "GHOST.k1_1_per_m2": VocsVariable(lower=-1.0, upper=1.0),
            },
        )


def test_build_optimization_problem_user_variable_non_tunable_field_errors():
    lattice = _two_quad_lattice()
    with pytest.raises(ValueError, match="non-tunable field"):
        build_optimization_problem(
            lattice,
            _requirements(),
            user_variables={
                "QF.length_m": VocsVariable(lower=0.1, upper=0.5),
            },
        )


def test_build_optimization_problem_user_variable_bad_key_shape_errors():
    lattice = _two_quad_lattice()
    with pytest.raises(ValueError, match="element.field"):
        build_optimization_problem(
            lattice,
            _requirements(),
            user_variables={"QF_no_dot": VocsVariable(lower=-1.0, upper=1.0)},
        )


def test_build_optimization_problem_widens_physics_bounds_to_include_initial():
    lattice = LatticeDesign(
        name="L",
        elements=[Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=50.0)],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["QF.k1_1_per_m2"]
    assert var.upper >= 50.0
    assert var.initial == 50.0


def test_build_optimization_problem_raises_when_no_field_is_tunable():
    # Cavity has no physics-default fallback; without planner bounds it stays fixed.
    lattice = LatticeDesign(
        name="L",
        elements=[
            Cavity(
                name="RF1",
                length_m=0.3,
                voltage_V=1.0e6,
                frequency_Hz=1.3e9,
            ),
        ],
    )

    with pytest.raises(ValueError, match="No tunable elements"):
        build_optimization_problem(lattice, _requirements())


def test_build_optimization_problem_tunes_sextupole_when_bounds_set():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=10.0,
                k2_1_per_m3_min=0.0,
                k2_1_per_m3_max=50.0,
            ),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["SF.k2_1_per_m3"]
    assert var.initial == 10.0 and var.lower == 0.0 and var.upper == 50.0


def test_build_optimization_problem_tunes_solenoid_when_bounds_set():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Solenoid(
                name="SOL",
                length_m=0.3,
                k_1_per_m=0.5,
                k_1_per_m_min=-1.0,
                k_1_per_m_max=1.0,
            ),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["SOL.k_1_per_m"]
    assert var.initial == 0.5 and var.lower == -1.0 and var.upper == 1.0


def test_build_optimization_problem_tunes_dipole_bend_when_bounds_set():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Dipole(
                name="B1",
                length_m=1.0,
                bend_angle_rad=0.05,
                bend_angle_rad_min=0.04,
                bend_angle_rad_max=0.06,
            ),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["B1.bend_angle_rad"]
    assert var.initial == 0.05 and var.lower == 0.04 and var.upper == 0.06


def test_build_optimization_problem_tunes_corrector_angle_when_bounds_set():
    lattice = LatticeDesign(
        name="L",
        elements=[
            HorizontalCorrector(
                name="HC1",
                length_m=0.1,
                angle_rad=0.0,
                angle_rad_min=-1e-3,
                angle_rad_max=1e-3,
            ),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    var = problem.variables["HC1.angle_rad"]
    assert var.lower == -1e-3 and var.upper == 1e-3


@pytest.mark.parametrize("element_type", [Cavity, TransverseDeflectingCavity])
def test_build_optimization_problem_tunes_cavity_voltage_and_phase_independently(
    element_type,
):
    lattice = LatticeDesign(
        name="L",
        elements=[
            element_type(
                name="RF1",
                length_m=0.3,
                voltage_V=1.0e6,
                frequency_Hz=1.3e9,
                phase_rad=0.0,
                voltage_V_min=5.0e5,
                voltage_V_max=2.0e6,
            ),
        ],
    )

    problem = build_optimization_problem(lattice, _requirements())

    assert set(problem.variables) == {"RF1.voltage_V"}
    assert problem.variables["RF1.voltage_V"].lower == 5.0e5

    lattice.elements[0].phase_rad_min = -math.pi
    lattice.elements[0].phase_rad_max = math.pi
    problem = build_optimization_problem(lattice, _requirements())
    assert set(problem.variables) == {"RF1.voltage_V", "RF1.phase_rad"}
    assert problem.variables["RF1.phase_rad"].upper == math.pi


def test_apply_parameters_writes_back_non_quad_kinds_and_clears_conjugate():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=10.0,
                gradient2_T_per_m2=33.4,
            ),
            Solenoid(
                name="SOL",
                length_m=0.3,
                k_1_per_m=0.5,
                field_T=3.0,
            ),
        ],
    )

    tuned = apply_parameters(lattice, {"SF.k2_1_per_m3": 20.0, "SOL.k_1_per_m": 0.9})

    assert tuned.elements[0].k2_1_per_m3 == 20.0
    assert tuned.elements[0].gradient2_T_per_m2 is None
    assert tuned.elements[1].k_1_per_m == 0.9
    assert tuned.elements[1].field_T is None


def test_apply_parameters_overwrites_named_quads_and_clears_stale_physical():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0, gradient_T_per_m=6.67),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
        ],
    )

    tuned = apply_parameters(lattice, {"QF.k1_1_per_m2": 3.5, "QD.k1_1_per_m2": -3.5})

    assert tuned.elements[0].k1_1_per_m2 == 3.5
    assert tuned.elements[0].gradient_T_per_m is None
    assert tuned.elements[1].k1_1_per_m2 == -3.5


def test_apply_parameters_leaves_unrelated_elements_alone():
    lattice = _two_quad_lattice()

    tuned = apply_parameters(lattice, {"QF.k1_1_per_m2": 9.0})

    assert tuned.elements[0].name == "D1"
    assert tuned.elements[1].k1_1_per_m2 == 9.0
    assert tuned.elements[3].k1_1_per_m2 == -2.0


def test_evaluate_objectives_target_match_is_zero_when_on_target():
    objectives = ["match beta_x = 3.0 m, beta_y = 5.0 m, alpha_x = 0.0, alpha_y = 0.0"]
    problem = build_optimization_problem(
        _two_quad_lattice(), _requirements(objectives=objectives)
    )
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(3.0, 5.0),
        per_element=[_twiss(3.0, 5.0)],
        total_length_m=1.0,
    )

    losses = evaluate_objectives(result, problem, _requirements(objectives=objectives))

    assert losses == {
        "beta_x_match": pytest.approx(0.0),
        "beta_y_match": pytest.approx(0.0),
        "alpha_x_match": pytest.approx(0.0),
        "alpha_y_match": pytest.approx(0.0),
    }


def test_evaluate_objectives_target_match_squares_relative_error():
    objectives = ["match beta_x = 4.0 m and beta_y = 10.0 m"]
    problem = build_optimization_problem(
        _two_quad_lattice(), _requirements(objectives=objectives)
    )
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(2.0, 5.0),
        per_element=[_twiss(2.0, 5.0)],
        total_length_m=1.0,
    )

    losses = evaluate_objectives(result, problem, _requirements(objectives=objectives))

    # (2-4)/4 = -0.5 → 0.25; (5-10)/10 = -0.5 → 0.25
    assert losses == {
        "beta_x_match": pytest.approx(0.25),
        "beta_y_match": pytest.approx(0.25),
    }


def test_evaluate_objectives_target_match_adds_alpha_terms():
    objectives = ["match beta_x = 1.0 m, alpha_x = 0.0, alpha_y = 2.0"]
    problem = build_optimization_problem(
        _two_quad_lattice(), _requirements(objectives=objectives)
    )
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(1.0, 5.0, alpha_x=1.0, alpha_y=0.0),
        per_element=[_twiss(1.0, 5.0)],
        total_length_m=1.0,
    )

    losses = evaluate_objectives(result, problem, _requirements(objectives=objectives))

    # beta_x ok (0), alpha_x: (1-0)^2 = 1, alpha_y: (0-2)^2 = 4
    assert losses == {
        "beta_x_match": pytest.approx(0.0),
        "alpha_x_match": pytest.approx(1.0),
        "alpha_y_match": pytest.approx(4.0),
    }


def test_evaluate_objectives_minimize_final_beta_emits_per_plane():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())
    result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(3.5, 4.5),
        per_element=[_twiss(3.5, 4.5)],
        total_length_m=1.0,
    )

    losses = evaluate_objectives(result, problem, _requirements())

    assert losses == {
        "final_beta_x": pytest.approx(3.5),
        "final_beta_y": pytest.approx(4.5),
    }


def test_evaluate_objectives_returns_none_when_simulation_failed():
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())
    result = SimulationResult(
        status="failed",
        incoming=_twiss(10.0, 10.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.0,
        error="diverged",
    )

    assert evaluate_objectives(result, problem, _requirements()) is None


def test_evaluate_objectives_chromaticity_path_returns_none_when_lattice_omitted():
    """When the problem includes a ξ objective but no lattice is supplied,
    chromaticity can't be recomputed, so ``sim_output.chromaticity`` stays
    None. The regex-fallback program's ``if chrom is None: return None`` guard
    then flags the whole evaluation infeasible — BO logs the point and moves
    on rather than being handed a partial residual vector missing the ξ term.
    (Pre-consumer-swap the typed-class branch silently dropped the ξ term and
    returned the Twiss residuals; the new behavior is stricter but only fires
    on tests — production always threads a lattice through.)"""
    pytest.importorskip("cheetah")
    lattice = _two_quad_lattice()
    objectives = [
        "match beta_x = 5.0 m and beta_y = 5.0 m",
        "correct chromaticity_x = 0.0",
    ]
    reqs = _requirements(objectives=objectives)
    problem = build_optimization_problem(lattice, reqs)

    on_target = SimulationResult(
        status="ok",
        incoming=_twiss(5.0, 5.0),
        outgoing=_twiss(5.0, 5.0),
        per_element=[_twiss(5.0, 5.0)],
        total_length_m=1.0,
    )

    losses = evaluate_objectives(on_target, problem, reqs)
    assert losses is None


def test_evaluate_objectives_chromaticity_path_returns_none_on_unstable_lattice():
    """A simulation failure must propagate as None so BO drops the point."""
    pytest.importorskip("cheetah")
    bad_lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.3,
                k1_1_per_m2=5000.0,
                k1_1_per_m2_min=-9000.0,
                k1_1_per_m2_max=9000.0,
            ),
            Drift(name="D", length_m=1.0),
        ],
    )
    reqs = _requirements(
        objectives=[
            "match beta_x = 5.0 m",
            "correct chromaticity_x = 0.0",
        ]
    )
    problem = build_optimization_problem(bad_lattice, reqs)
    failed = SimulationResult(
        status="failed",
        incoming=_twiss(5.0, 5.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.3,
        error="diverged",
    )
    assert (
        evaluate_objectives(failed, problem, reqs, lattice=bad_lattice, seed=7) is None
    )


def test_scalarize_objectives_returns_chebyshev_and_inf_for_none():
    assert scalarize_objectives({"a": 0.1, "b": 0.9}) == pytest.approx(0.9)
    assert math.isinf(scalarize_objectives(None))
    assert scalarize_objectives({}) == 0.0


def test_problem_to_xopt_vocs_emits_per_objective_keys_when_multi_objective():
    # No target → 2 objectives (final_beta_x/y) → MOBO branch → vocs carries
    # the per-objective dict so MOBOGenerator can build one GP per objective.
    problem = build_optimization_problem(_two_quad_lattice(), _requirements())

    vocs = problem_to_xopt_vocs(problem)

    assert vocs == {
        "variables": {
            "QF.k1_1_per_m2": [-4.0, 4.0],
            "QD.k1_1_per_m2": [-4.0, 4.0],
        },
        "objectives": {"final_beta_x": "MINIMIZE", "final_beta_y": "MINIMIZE"},
    }


def test_problem_to_xopt_vocs_emits_legacy_loss_key_when_single_objective():
    # One-target problem stays on the legacy ExpectedImprovement path whose
    # evaluator returns `{"loss": ...}`; vocs must declare the same key.
    problem = build_optimization_problem(
        _two_quad_lattice(),
        _requirements(objectives=["match beta_x = 5.0 m"]),
    )

    vocs = problem_to_xopt_vocs(problem)

    assert vocs["objectives"] == {"loss": "MINIMIZE"}


def test_run_optimization_records_initial_point_as_iteration_zero():
    lattice = _two_quad_lattice()
    requirements = _requirements(objectives=["match beta_x = 5.0 m and beta_y = 5.0 m"])
    problem = build_optimization_problem(lattice, requirements)

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=2,
        bayes_evaluations=2,
    )

    assert result.iterations[0].i == 0
    assert result.iterations[0].params == {
        "QF.k1_1_per_m2": 2.0,
        "QD.k1_1_per_m2": -2.0,
    }
    assert result.iterations[0].is_best_so_far is True
    assert result.initial_loss == result.iterations[0].loss


def test_run_optimization_emits_one_event_per_evaluation():
    lattice = _two_quad_lattice()
    requirements = _requirements()
    problem = build_optimization_problem(lattice, requirements)
    events: list[dict] = []

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        on_iteration=events.append,
        random_evaluations=2,
        bayes_evaluations=2,
    )

    assert len(events) == result.total_iterations
    assert events[0]["i"] == 0
    assert events[-1]["i"] == len(events) - 1
    assert all(e["total"] == 1 + 2 + 2 for e in events)


def test_run_optimization_finds_lower_loss_than_initial():
    lattice = _two_quad_lattice()
    requirements = _requirements(objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"])
    problem = build_optimization_problem(lattice, requirements)

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=5,
        bayes_evaluations=5,
        seed=1,
    )

    assert result.status == "ok"
    assert result.best_loss is not None
    assert result.best_loss <= result.initial_loss


def test_run_optimization_seed_lands_in_xopt_training_data():
    """Regression: with wide physics-default bounds, the planner seed must reach
    Xopt's training data, otherwise BO stays stuck at the initial loss."""
    lattice = LatticeDesign(
        name="triplet",
        elements=[
            Drift(name="D0", length_m=0.3),
            Quadrupole(
                name="QF1",
                length_m=0.3,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-9.0,
                k1_1_per_m2_max=9.0,
            ),
            Drift(name="D1", length_m=0.5),
            Quadrupole(
                name="QD",
                length_m=0.6,
                k1_1_per_m2=-1.0,
                k1_1_per_m2_min=-9.0,
                k1_1_per_m2_max=9.0,
            ),
            Drift(name="D2", length_m=0.5),
            Quadrupole(
                name="QF2",
                length_m=0.3,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-9.0,
                k1_1_per_m2_max=9.0,
            ),
            Drift(name="D3", length_m=1.0),
        ],
    )
    requirements = ParsedRequirements(
        goal="match",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=4.0),
                twiss_y=TwissPlane(beta_m=4.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=[
            "match beta_x = 1.0 m, beta_y = 1.0 m, alpha_x = 0.0, alpha_y = 0.0"
        ],
        notes=NotesBundle(),
    )
    problem = build_optimization_problem(lattice, requirements)

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=8,
        bayes_evaluations=15,
        seed=1,
    )

    assert result.status == "ok"
    assert result.best_loss is not None
    assert result.best_loss < result.initial_loss


def test_run_optimization_mobo_populates_pareto_front_and_recommended_point():
    """End-to-end MOBO smoke: multi-target problem → MOBO branch → result must
    carry a non-empty Pareto front, a valid recommended_point_index, and a
    consistent best_params/best_losses/best_loss triple. Catches schema and
    wiring regressions that the simpler "best_loss decreased" assertion misses.
    """
    pytest.importorskip("cheetah")
    lattice = _two_quad_lattice()
    requirements = _requirements(
        objectives=["match beta_x = 3.0 m, beta_y = 3.0 m, alpha_x = 0.0"]
    )
    problem = build_optimization_problem(lattice, requirements)
    # Sanity: 3 targets → MOBO branch.
    assert problem.single_objective_fallback is False
    assert set(problem.objectives) == {
        "beta_x_match",
        "beta_y_match",
        "alpha_x_match",
    }

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=4,
        bayes_evaluations=6,
        seed=11,
    )

    assert result.status == "ok"
    # Schema: per-objective vectors and Pareto front are populated.
    assert result.objective_names == list(problem.objectives)
    assert result.initial_losses is not None
    assert set(result.initial_losses) == set(problem.objectives)
    assert result.best_losses is not None
    assert set(result.best_losses) == set(problem.objectives)
    assert len(result.pareto_front) >= 1
    assert result.recommended_point_index is not None
    assert 0 <= result.recommended_point_index < len(result.pareto_front)
    # Consistency: best_params/best_losses must equal the recommended point.
    recommended = result.pareto_front[result.recommended_point_index]
    assert recommended.params == result.best_params
    assert recommended.losses == result.best_losses
    # best_loss is the Chebyshev of the recommended point's losses.
    assert result.best_loss == pytest.approx(max(result.best_losses.values()))
    # Every iteration with a feasible result must carry a `losses` dict.
    feasible_iters = [it for it in result.iterations if it.losses is not None]
    assert feasible_iters, "expected at least one feasible iteration"
    for it in feasible_iters:
        assert set(it.losses).issubset(set(problem.objectives))
    # Pareto front contains only non-dominated points (verify against history).
    for i, pi in enumerate(result.pareto_front):
        for j, pj in enumerate(result.pareto_front):
            if i == j:
                continue
            # No other front point dominates pi.
            le_all = all(pj.losses[n] <= pi.losses[n] for n in result.objective_names)
            lt_any = any(pj.losses[n] < pi.losses[n] for n in result.objective_names)
            assert not (le_all and lt_any), f"point {i} dominated by point {j}"


def test_run_optimization_single_objective_fallback_records_pareto_front_of_one():
    """One-target problem takes the legacy EI path; the result still fills the
    new schema fields, with a one-entry Pareto front at the best-recorded
    design."""
    pytest.importorskip("cheetah")
    lattice = _two_quad_lattice()
    requirements = _requirements(objectives=["match beta_x = 3.0 m"])
    problem = build_optimization_problem(lattice, requirements)
    assert problem.single_objective_fallback is True

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=3,
        bayes_evaluations=4,
        seed=11,
    )

    assert result.status == "ok"
    assert result.objective_names == ["beta_x_match"]
    assert result.best_losses is not None and set(result.best_losses) == {
        "beta_x_match"
    }
    # Single-objective fallback emits a one-entry "front" so downstream code
    # that iterates over result.pareto_front keeps working.
    assert len(result.pareto_front) == 1
    assert result.recommended_point_index == 0
    # The scalar matches Chebyshev of the one-entry vector.
    assert result.best_loss == pytest.approx(result.best_losses["beta_x_match"])


def test_optimization_problem_back_compat_validator_migrates_legacy_objective():
    """A past run's optimization_problem.json carries the old `objective:
    Literal[...]` field. The model_validator must accept it without raising
    so server-side past-run reload survives."""
    legacy_payload = {
        "variables": {
            "QF.k1_1_per_m2": {
                "lower": -4.0,
                "upper": 4.0,
                "initial": 2.0,
                "bound_source": "planner",
            },
        },
        "objective": "target_twiss_match",  # legacy field
        "objective_description": "Match β_x → 3 m.",
        "variables_skipped": {},
    }

    problem = OptimizationProblem.model_validate(legacy_payload)

    # Migration installed a stand-in objective + reference point and routed
    # the loaded problem onto the single-objective EI path so re-running an
    # old artifact doesn't accidentally take the MOBO branch with garbage
    # reference points.
    assert problem.objectives == {"legacy_loss": "MINIMIZE"}
    assert problem.reference_point == {"legacy_loss": 1.0}
    assert problem.single_objective_fallback is True
    assert problem.objective_description == "Match β_x → 3 m."


def test_run_optimization_stop_event_breaks_bayes_loop():
    lattice = _two_quad_lattice()
    requirements = _requirements()
    problem = build_optimization_problem(lattice, requirements)
    stop = threading.Event()
    events: list[dict] = []

    def callback(event: dict) -> None:
        events.append(event)
        if len(events) >= 3:
            stop.set()

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(requirements),
        lattice=lattice,
        requirements=requirements,
        on_iteration=callback,
        random_evaluations=2,
        bayes_evaluations=20,
        stop_event=stop,
    )

    assert result.total_iterations < 1 + 2 + 20


def test_compress_for_gp_log1p_compresses_cliff_to_gp_range():
    """Cliff losses (1e8) must compress to a tractable GP scale that doesn't
    drown the variance among basin samples (0.04). Before the log1p change,
    handing the GP a raw 1e6 vs a seed of 0.04 made every basin sample look
    identical to the GP and EI never picked a good acquisition point."""
    seed = _compress_for_gp(0.04)
    cliff = _compress_for_gp(1.0e8)
    inf = _compress_for_gp(float("inf"))
    nan = _compress_for_gp(float("nan"))

    assert seed == pytest.approx(math.log1p(0.04))
    assert cliff == pytest.approx(math.log1p(1.0e8))
    # The cliff-to-seed ratio in log space is bounded; previously it was 25M.
    assert cliff / seed < 500
    # Non-finite must collapse to the sentinel — bounded, not 1e30.
    assert math.isfinite(inf) and inf < 25
    assert math.isfinite(nan) and nan < 25


def test_suggest_budget_scales_with_variable_count():
    one_quad = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(
                name="Q1",
                length_m=0.2,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            )
        ],
    )
    many_quads = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(
                name=f"Q{i}",
                length_m=0.2,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            )
            for i in range(15)
        ],
    )

    assert suggest_budget(build_optimization_problem(one_quad, _requirements())) == 20
    assert (
        suggest_budget(build_optimization_problem(_two_quad_lattice(), _requirements()))
        == 20
    )
    assert (
        suggest_budget(build_optimization_problem(many_quads, _requirements())) == 100
    )


def test_split_budget_reserves_one_for_initial_so_total_matches_budget():
    for total in [4, 20, 40, 50, 100]:
        random, bayes = split_budget(total)
        assert 1 + random + bayes == total, f"{total} → 1+{random}+{bayes}"

    assert split_budget(20) == (3, 16)
    assert split_budget(40) == (7, 32)
    assert split_budget(4) == (2, 1)


def test_parsed_requirements_accepts_optimization_budget():
    reqs = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(beam=_beam()),
        optimization_budget=42,
    )

    assert reqs.optimization_budget == 42


def test_parsed_requirements_rejects_nonsense_budget():
    """Below the minimum still fails at Pydantic — but the upper bound is
    now runtime-enforced by run_config.max_budget, not the model itself,
    so a large integer must validate cleanly (prod mode needs to accept
    values in the tens of thousands)."""
    for bad in [0, 3]:
        with pytest.raises(ValueError):
            ParsedRequirements(
                goal="x",
                incoming=BeamDescription(beam=_beam()),
                optimization_budget=bad,
            )
    # 10_000 used to be rejected by le=500; the runtime cap replaces it.
    reqs = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(beam=_beam()),
        optimization_budget=10_000,
    )
    assert reqs.optimization_budget == 10_000


def _twiss_at(s: float, eta_x: float = 0.0) -> TwissPoint:
    return TwissPoint(
        s_m=s,
        beta_x_m=5.0,
        alpha_x=0.0,
        beta_y_m=5.0,
        alpha_y=0.0,
        sigma_x_m=1e-4,
        sigma_y_m=1e-4,
        energy_eV=1.0e9,
        dispersion_x_m=eta_x,
        dispersion_y_m=0.0,
    )


def test_prune_drops_sextupole_in_nondispersive_region():
    """A sextupole at zero dispersion cannot affect chromaticity, so prune it."""
    lattice = LatticeDesign(
        name="x",
        elements=[
            Drift(name="D1", length_m=0.5),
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
                k2_1_per_m3=5.0,
                k2_1_per_m3_min=-50.0,
                k2_1_per_m3_max=50.0,
            ),
            Drift(name="D3", length_m=0.5),
        ],
    )
    problem = build_optimization_problem(lattice, _requirements())
    assert "SF.k2_1_per_m3" in problem.variables

    simulation = SimulationResult(
        status="ok",
        incoming=_twiss_at(0.0, eta_x=0.0),
        outgoing=_twiss_at(1.7, eta_x=0.0),
        per_element=[_twiss_at(s, eta_x=0.0) for s in (0.0, 0.5, 0.7, 1.0, 1.2, 1.7)],
        total_length_m=1.7,
    )
    pruned = prune_nondispersive_sextupoles(problem, lattice, simulation)

    assert "SF.k2_1_per_m3" not in pruned.variables
    assert "QF.k1_1_per_m2" in pruned.variables
    assert "SF.k2_1_per_m3" in pruned.variables_skipped
    assert "η_x" in pruned.variables_skipped["SF.k2_1_per_m3"]


def test_prune_keeps_sextupole_at_dispersive_location():
    lattice = LatticeDesign(
        name="x",
        elements=[
            Drift(name="D1", length_m=0.5),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=5.0,
                k2_1_per_m3_min=-50.0,
                k2_1_per_m3_max=50.0,
            ),
            Drift(name="D2", length_m=0.5),
        ],
    )
    problem = build_optimization_problem(lattice, _requirements())

    # 5 cm dispersion at the sextupole — well above the 1 cm threshold.
    simulation = SimulationResult(
        status="ok",
        incoming=_twiss_at(0.0, eta_x=0.0),
        outgoing=_twiss_at(1.2, eta_x=0.05),
        per_element=[
            _twiss_at(0.0, eta_x=0.0),
            _twiss_at(0.5, eta_x=0.05),
            _twiss_at(0.7, eta_x=0.05),
            _twiss_at(1.2, eta_x=0.05),
        ],
        total_length_m=1.2,
    )
    pruned = prune_nondispersive_sextupoles(problem, lattice, simulation)

    assert "SF.k2_1_per_m3" in pruned.variables
    assert "SF.k2_1_per_m3" not in pruned.variables_skipped


def test_build_optimization_problem_picks_chromaticity_objective_when_targeted():
    """A chromaticity target must add its own per-objective entry."""
    lattice = _two_quad_lattice()
    objectives = [
        "match beta_x = 5.0 m",
        "correct chromaticity_x = 0.0",
    ]
    problem = build_optimization_problem(lattice, _requirements(objectives=objectives))

    assert set(problem.objectives) == {"beta_x_match", "chrom_x_match"}
    assert problem.expected_targets["chrom_x_match"] == 0


def test_build_optimization_problem_keeps_plain_twiss_objective_when_no_chromaticity():
    lattice = _two_quad_lattice()
    problem = build_optimization_problem(
        _two_quad_lattice(),
        _requirements(objectives=["match beta_x = 5.0 m"]),
    )

    assert problem.objectives == {"beta_x_match": "MINIMIZE"}


def test_prune_refuses_to_empty_variable_list():
    """Pruning to zero variables would crash downstream callers, so leave them."""
    lattice = LatticeDesign(
        name="x",
        elements=[
            Drift(name="D1", length_m=0.5),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=5.0,
                k2_1_per_m3_min=-50.0,
                k2_1_per_m3_max=50.0,
            ),
            Drift(name="D2", length_m=0.5),
        ],
    )
    problem = build_optimization_problem(lattice, _requirements())
    assert "SF.k2_1_per_m3" in problem.variables

    simulation = SimulationResult(
        status="ok",
        incoming=_twiss_at(0.0, eta_x=0.0),
        outgoing=_twiss_at(1.2, eta_x=0.0),
        per_element=[_twiss_at(s, eta_x=0.0) for s in (0.0, 0.5, 0.7, 1.2)],
        total_length_m=1.2,
    )
    pruned = prune_nondispersive_sextupoles(problem, lattice, simulation)

    assert "SF.k2_1_per_m3" in pruned.variables


def test_explicit_tuning_kinds_exclude_correctors_on_fixed_line():
    lattice = _two_quad_lattice()
    lattice.elements.append(HorizontalCorrector(name="HC", angle_rad=0.0))
    req = _requirements()
    req.tunable_element_kinds = ["quadrupole", "solenoid"]
    assert set(build_optimization_problem(lattice, req).variables) == {
        "QF.k1_1_per_m2",
        "QD.k1_1_per_m2",
    }
