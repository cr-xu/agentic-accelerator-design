"""Round-trip and back-compat tests for the MOBO schema migration.

These cover the JSON shapes that ride between the optimizer, the artifact
files on disk, and the front-end. They are pure model tests — no Cheetah,
no LLMs, no HTTP — so they run fast and catch schema drift without spinning
up the rest of the stack.
"""

import json

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.models import (
    DesignVariable,
    OptimizationIteration,
    OptimizationProblem,
    OptimizationResult,
    ParetoPoint,
)


def _three_var_dict() -> dict[str, DesignVariable]:
    return {
        "QF.k1_1_per_m2": DesignVariable(
            lower=-4.0, upper=4.0, initial=2.0, bound_source="planner"
        ),
        "QD.k1_1_per_m2": DesignVariable(
            lower=-4.0, upper=4.0, initial=-2.0, bound_source="planner"
        ),
        "SF.k2_1_per_m3": DesignVariable(
            lower=-50.0, upper=50.0, initial=5.0, bound_source="planner"
        ),
    }


def _multi_objective_problem() -> OptimizationProblem:
    return OptimizationProblem(
        variables=_three_var_dict(),
        objectives={
            "beta_x_match": "MINIMIZE",
            "beta_y_match": "MINIMIZE",
            "chrom_x_match": "MINIMIZE",
        },
        reference_point={
            "beta_x_match": 1.0,
            "beta_y_match": 1.0,
            "chrom_x_match": 1.0,
        },
        objective_description="Match β_x → 3 m, β_y → 5 m, ξ_x → 0.",
        single_objective_fallback=False,
        variables_skipped={"SD.k2_1_per_m3": "η_x ≈ 0 at element"},
    )


def _five_iterations_with_losses() -> list[OptimizationIteration]:
    """Iteration 0 is the seed; 1-4 are explored points; one is infeasible."""
    return [
        OptimizationIteration(
            i=0,
            params={
                "QF.k1_1_per_m2": 2.0,
                "QD.k1_1_per_m2": -2.0,
                "SF.k2_1_per_m3": 5.0,
            },
            loss=0.9,
            losses={"beta_x_match": 0.6, "beta_y_match": 0.9, "chrom_x_match": 0.4},
            is_best_so_far=True,
        ),
        OptimizationIteration(
            i=1,
            params={
                "QF.k1_1_per_m2": 2.5,
                "QD.k1_1_per_m2": -2.5,
                "SF.k2_1_per_m3": 8.0,
            },
            loss=0.7,
            losses={"beta_x_match": 0.4, "beta_y_match": 0.7, "chrom_x_match": 0.3},
            is_best_so_far=True,
        ),
        OptimizationIteration(
            i=2,
            params={
                "QF.k1_1_per_m2": 3.0,
                "QD.k1_1_per_m2": -3.0,
                "SF.k2_1_per_m3": 10.0,
            },
            loss=0.5,
            losses={"beta_x_match": 0.2, "beta_y_match": 0.5, "chrom_x_match": 0.25},
            is_best_so_far=True,
        ),
        OptimizationIteration(
            i=3,
            params={
                "QF.k1_1_per_m2": 3.5,
                "QD.k1_1_per_m2": -3.5,
                "SF.k2_1_per_m3": 20.0,
            },
            loss=0.4,
            losses={"beta_x_match": 0.1, "beta_y_match": 0.4, "chrom_x_match": 0.2},
            is_best_so_far=True,
        ),
        OptimizationIteration(
            i=4,
            params={
                "QF.k1_1_per_m2": 3.9,
                "QD.k1_1_per_m2": -3.9,
                "SF.k2_1_per_m3": 49.0,
            },
            loss=0.6,
            losses={"beta_x_match": 0.6, "beta_y_match": 0.3, "chrom_x_match": 0.2},
            is_best_so_far=False,
        ),
    ]


def _multi_objective_result() -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=0.9,
        best_loss=0.4,
        objective_names=["beta_x_match", "beta_y_match", "chrom_x_match"],
        initial_losses={
            "beta_x_match": 0.6,
            "beta_y_match": 0.9,
            "chrom_x_match": 0.4,
        },
        best_losses={
            "beta_x_match": 0.1,
            "beta_y_match": 0.4,
            "chrom_x_match": 0.2,
        },
        pareto_front=[
            ParetoPoint(
                params={
                    "QF.k1_1_per_m2": 2.5,
                    "QD.k1_1_per_m2": -2.5,
                    "SF.k2_1_per_m3": 8.0,
                },
                losses={
                    "beta_x_match": 0.4,
                    "beta_y_match": 0.7,
                    "chrom_x_match": 0.3,
                },
            ),
            ParetoPoint(
                params={
                    "QF.k1_1_per_m2": 3.0,
                    "QD.k1_1_per_m2": -3.0,
                    "SF.k2_1_per_m3": 10.0,
                },
                losses={
                    "beta_x_match": 0.2,
                    "beta_y_match": 0.5,
                    "chrom_x_match": 0.25,
                },
            ),
            ParetoPoint(
                params={
                    "QF.k1_1_per_m2": 3.5,
                    "QD.k1_1_per_m2": -3.5,
                    "SF.k2_1_per_m3": 20.0,
                },
                losses={
                    "beta_x_match": 0.1,
                    "beta_y_match": 0.4,
                    "chrom_x_match": 0.2,
                },
            ),
        ],
        recommended_point_index=2,
        best_params={
            "QF.k1_1_per_m2": 3.5,
            "QD.k1_1_per_m2": -3.5,
            "SF.k2_1_per_m3": 20.0,
        },
        iterations=_five_iterations_with_losses(),
        total_iterations=5,
    )


def test_optimization_result_full_round_trip_preserves_every_field():
    """Populated multi-objective result → JSON → back must equal the original.

    Pydantic's model equality compares every declared field; if the JSON-mode
    dump/load loses a field (or coerces types), this fails.
    """
    original = _multi_objective_result()

    payload = original.model_dump_json()
    revived = OptimizationResult.model_validate_json(payload)

    assert revived == original
    # And the structural shape used by the front-end is sound.
    assert len(revived.pareto_front) == 3
    assert revived.recommended_point_index == 2
    assert revived.pareto_front[2].params == revived.best_params
    assert revived.pareto_front[2].losses == revived.best_losses
    assert len(revived.iterations) == 5
    assert all(it.losses is not None for it in revived.iterations)


def test_optimization_result_round_trip_with_infeasible_iterations():
    """An iteration with losses=None (infeasible point) must survive round-trip
    as None, not as {} or as a missing field."""
    iterations = _five_iterations_with_losses()
    iterations[1] = OptimizationIteration(
        i=1,
        params={
            "QF.k1_1_per_m2": 99.0,  # off-the-cliff design
            "QD.k1_1_per_m2": -99.0,
            "SF.k2_1_per_m3": 0.0,
        },
        loss=None,
        losses=None,
        is_best_so_far=False,
    )
    iterations[4] = OptimizationIteration(
        i=4,
        params={
            "QF.k1_1_per_m2": -10.0,
            "QD.k1_1_per_m2": 10.0,
            "SF.k2_1_per_m3": 0.0,
        },
        loss=None,
        losses=None,
        is_best_so_far=False,
    )
    original = _multi_objective_result().model_copy(update={"iterations": iterations})

    revived = OptimizationResult.model_validate_json(original.model_dump_json())

    assert revived == original
    infeasible = [it for it in revived.iterations if it.loss is None]
    assert len(infeasible) == 2
    for it in infeasible:
        assert it.losses is None
        # params stay populated even on infeasible — BO still wants the design.
        assert set(it.params) == {
            "QF.k1_1_per_m2",
            "QD.k1_1_per_m2",
            "SF.k2_1_per_m3",
        }


def test_optimization_result_round_trip_single_objective_fallback():
    """One-target run takes the legacy EI path: pareto_front has exactly one
    entry, recommended_point_index is 0, objective_names is single-element."""
    original = OptimizationResult(
        status="ok",
        initial_loss=0.6,
        best_loss=0.05,
        objective_names=["beta_x_match"],
        initial_losses={"beta_x_match": 0.6},
        best_losses={"beta_x_match": 0.05},
        pareto_front=[
            ParetoPoint(
                params={"QF.k1_1_per_m2": 3.1, "QD.k1_1_per_m2": -3.1},
                losses={"beta_x_match": 0.05},
            ),
        ],
        recommended_point_index=0,
        best_params={"QF.k1_1_per_m2": 3.1, "QD.k1_1_per_m2": -3.1},
        iterations=[
            OptimizationIteration(
                i=0,
                params={"QF.k1_1_per_m2": 2.0, "QD.k1_1_per_m2": -2.0},
                loss=0.6,
                losses={"beta_x_match": 0.6},
                is_best_so_far=True,
            ),
            OptimizationIteration(
                i=1,
                params={"QF.k1_1_per_m2": 3.1, "QD.k1_1_per_m2": -3.1},
                loss=0.05,
                losses={"beta_x_match": 0.05},
                is_best_so_far=True,
            ),
        ],
        total_iterations=2,
    )

    revived = OptimizationResult.model_validate_json(original.model_dump_json())

    assert revived == original
    assert len(revived.pareto_front) == 1
    assert revived.recommended_point_index == 0
    assert revived.objective_names == ["beta_x_match"]


@pytest.mark.parametrize(
    "legacy_objective",
    [
        "target_twiss_match",
        "target_twiss_and_chromaticity_match",
        "minimize_final_beta_sum",
    ],
)
def test_back_compat_migration_accepts_each_legacy_objective_literal(
    legacy_objective: str,
) -> None:
    """Each historical `objective:` literal must hydrate to the same
    stand-in single-objective shape (legacy_loss → MINIMIZE, ref=1.0,
    single_objective_fallback=True)."""
    legacy_payload = {
        "variables": {
            "QF.k1_1_per_m2": {
                "lower": -4.0,
                "upper": 4.0,
                "initial": 2.0,
                "bound_source": "planner",
            },
        },
        "objective": legacy_objective,
        "objective_description": f"Legacy run with {legacy_objective}.",
    }

    problem = OptimizationProblem.model_validate(legacy_payload)

    assert problem.objectives == {"legacy_loss": "MINIMIZE"}
    assert problem.reference_point == {"legacy_loss": 1.0}
    assert problem.single_objective_fallback is True
    assert problem.objective_description == f"Legacy run with {legacy_objective}."
    # variables_skipped defaults to empty when absent in the payload.
    assert problem.variables_skipped == {}


def test_back_compat_migration_preserves_existing_variables_skipped():
    """variables_skipped that was persisted on the legacy artifact must
    survive the migration unchanged — past-run reload depends on the
    disclosure block staying populated."""
    legacy_payload = {
        "variables": {
            "QF.k1_1_per_m2": {
                "lower": -4.0,
                "upper": 4.0,
                "initial": 2.0,
                "bound_source": "planner",
            },
        },
        "objective": "target_twiss_match",
        "objective_description": "Legacy run.",
        "variables_skipped": {
            "SD.k2_1_per_m3": "η_x ≈ 0 at element",
            "RF1.voltage_V": "no planner bounds",
        },
    }

    problem = OptimizationProblem.model_validate(legacy_payload)

    assert problem.variables_skipped == {
        "SD.k2_1_per_m3": "η_x ≈ 0 at element",
        "RF1.voltage_V": "no planner bounds",
    }
    # Migration still ran around the preserved field.
    assert problem.objectives == {"legacy_loss": "MINIMIZE"}
    assert problem.single_objective_fallback is True


def test_optimization_problem_rejects_reference_point_missing_objective_key():
    """The post-validator must reject any objective without a matching
    reference-point entry — otherwise MOBO has no hypervolume reference."""
    with pytest.raises(ValidationError) as exc:
        OptimizationProblem(
            variables=_three_var_dict(),
            objectives={
                "beta_x_match": "MINIMIZE",
                "beta_y_match": "MINIMIZE",
            },
            reference_point={"beta_x_match": 1.0},  # missing beta_y_match
            objective_description="x",
            single_objective_fallback=False,
        )
    assert "reference_point missing entries" in str(exc.value)
    assert "beta_y_match" in str(exc.value)


def test_optimization_problem_rejects_reference_point_with_extra_key():
    """An extra reference-point entry means the artifact is out of sync with
    the objectives dict; refuse to load it rather than silently ignore."""
    with pytest.raises(ValidationError) as exc:
        OptimizationProblem(
            variables=_three_var_dict(),
            objectives={"beta_x_match": "MINIMIZE"},
            reference_point={
                "beta_x_match": 1.0,
                "phantom_objective": 0.5,  # not in objectives
            },
            objective_description="x",
            single_objective_fallback=True,
        )
    assert "reference_point has entries" in str(exc.value)
    assert "phantom_objective" in str(exc.value)


def _best_solution_payload(result: OptimizationResult) -> dict:
    """Mirror the dict that server._emit_best_solution writes."""
    return {
        "tuned_lattice": {"name": "L", "description": "", "elements": []},
        "tuned_simulation": {
            "status": "ok",
            "incoming": {
                "s_m": 0.0,
                "beta_x_m": 10.0,
                "alpha_x": 0.0,
                "beta_y_m": 10.0,
                "alpha_y": 0.0,
                "sigma_x_m": 0.0,
                "sigma_y_m": 0.0,
                "energy_eV": 1.0e9,
                "dispersion_x_m": 0.0,
                "dispersion_y_m": 0.0,
            },
            "outgoing": {
                "s_m": 1.5,
                "beta_x_m": 3.0,
                "alpha_x": 0.0,
                "beta_y_m": 5.0,
                "alpha_y": 0.0,
                "sigma_x_m": 0.0,
                "sigma_y_m": 0.0,
                "energy_eV": 1.0e9,
                "dispersion_x_m": 0.0,
                "dispersion_y_m": 0.0,
            },
            "per_element": [],
            "total_length_m": 1.5,
            "warnings": [],
            "error": None,
        },
        "initial_loss": result.initial_loss,
        "best_loss": result.best_loss,
        "best_params": result.best_params,
        "objective_names": list(result.objective_names),
        "initial_losses": (
            dict(result.initial_losses) if result.initial_losses else None
        ),
        "best_losses": dict(result.best_losses) if result.best_losses else None,
        "recommended_point_index": result.recommended_point_index,
        "pareto_front_size": len(result.pareto_front),
        "quality_status": "success",
        "quality_reason": "BO improved loss and tuned outputs hit all targets",
    }


# The exact field set the front-end destructures from the best_solution event
# in app.js::renderBestSolution. Keep this list in sync with that destructure.
_BEST_SOLUTION_FRONTEND_KEYS = {
    "tuned_lattice",
    "tuned_simulation",
    "initial_loss",
    "best_loss",
    "best_params",
    "chromaticity",
    "objective_names",
    "initial_losses",
    "best_losses",
    "recommended_point_index",
    "pareto_front_size",
}


def test_best_solution_dict_round_trips_through_json_with_required_keys():
    """The best_solution.json dict is not a Pydantic model — it's a hand-built
    dict written by the server and consumed by the front-end. Verify it
    survives JSON round-trip with every field app.js needs."""
    payload = _best_solution_payload(_multi_objective_result())

    revived = json.loads(json.dumps(payload))

    assert revived == payload
    # Every key the front-end destructures must exist (chromaticity is
    # optional and may be None when no chromaticity target was set).
    missing = _BEST_SOLUTION_FRONTEND_KEYS - set(revived) - {"chromaticity"}
    assert not missing, f"best_solution missing keys for app.js: {missing}"
    # Types app.js depends on.
    assert isinstance(revived["objective_names"], list)
    assert len(revived["objective_names"]) == 3
    assert isinstance(revived["initial_losses"], dict)
    assert isinstance(revived["best_losses"], dict)
    assert set(revived["initial_losses"]) == set(revived["objective_names"])
    assert set(revived["best_losses"]) == set(revived["objective_names"])
    assert isinstance(revived["pareto_front_size"], int)
    assert revived["pareto_front_size"] == 3
    assert revived["recommended_point_index"] == 2
    assert isinstance(revived["best_params"], dict)


def test_best_solution_dict_round_trips_with_optional_chromaticity_present():
    """When chromaticity is computed it rides on the same payload; make sure
    that doesn't break the round trip either."""
    payload = _best_solution_payload(_multi_objective_result())
    payload["chromaticity"] = {
        "xi_x": -0.5,
        "xi_y": -0.3,
        "well_defined": True,
    }
    payload["replan_recommended"] = False

    revived = json.loads(json.dumps(payload))

    assert revived == payload
    assert revived["chromaticity"]["xi_x"] == -0.5
    assert revived["chromaticity"]["well_defined"] is True


def test_result_json_runs_index_summary_round_trip():
    """The result.json that the /api/runs index reads is a flat dict. Verify
    its multi-objective fields (objective_names + best_losses) survive a JSON
    round-trip alongside the scalar best_loss — the runs list page reads all
    three."""
    result = _multi_objective_result()
    summary = {
        "id": "run-abc-123",
        "name": "fodo match β_x β_y ξ_x",
        "status": "success",
        "quality_reason": "BO improved loss and tuned outputs hit all targets",
        "replan_recommended": False,
        "best_loss": result.best_loss,
        "objective_names": list(result.objective_names),
        "best_losses": dict(result.best_losses) if result.best_losses else None,
        "date": "2026-06-30T12:34:56",
        "prompt": "Match β_x to 3 m and β_y to 5 m with ξ_x at zero.",
        "error": None,
        "artifacts": {
            "prompt": "prompt.txt",
            "lattice": "lattice.json",
            "simulation": "simulation.json",
            "optimization_problem": "optimization_problem.json",
            "optimization": "optimization.json",
            "best_solution": "best_solution.json",
            "report": "report.json",
            "report_md": "report.md",
        },
        "attempts": 1,
    }

    revived = json.loads(json.dumps(summary))

    assert revived == summary
    # The new MOBO-flavoured fields the runs page consumes.
    assert revived["objective_names"] == [
        "beta_x_match",
        "beta_y_match",
        "chrom_x_match",
    ]
    assert revived["best_losses"] == {
        "beta_x_match": 0.1,
        "beta_y_match": 0.4,
        "chrom_x_match": 0.2,
    }
    # Scalar best_loss matches Chebyshev (max) of best_losses.
    assert revived["best_loss"] == pytest.approx(max(revived["best_losses"].values()))
    # The V3 hook field is always present and boolean.
    assert isinstance(revived["replan_recommended"], bool)


def test_result_json_runs_index_summary_single_objective_round_trip():
    """The runs index entry for a single-objective run keeps the same shape
    with one-entry objective_names/best_losses."""
    summary = {
        "id": "run-xyz-001",
        "name": "match β_x",
        "status": "success",
        "quality_reason": "BO improved loss",
        "replan_recommended": False,
        "best_loss": 0.05,
        "objective_names": ["beta_x_match"],
        "best_losses": {"beta_x_match": 0.05},
        "date": "2026-06-30T01:00:00",
        "prompt": "Match β_x to 3 m.",
        "error": None,
        "artifacts": {"prompt": "prompt.txt"},
        "attempts": 1,
    }

    revived = json.loads(json.dumps(summary))

    assert revived == summary
    assert len(revived["objective_names"]) == 1
    assert revived["best_losses"]["beta_x_match"] == 0.05


def test_pareto_point_round_trips_inside_optimization_result():
    """ParetoPoint is exercised via OptimizationResult.pareto_front; verify
    each point survives the nested round-trip with both params and losses
    dicts intact (key set + values)."""
    original = _multi_objective_result()

    revived = OptimizationResult.model_validate_json(original.model_dump_json())

    assert len(revived.pareto_front) == len(original.pareto_front)
    for revived_point, original_point in zip(
        revived.pareto_front, original.pareto_front
    ):
        assert isinstance(revived_point, ParetoPoint)
        assert revived_point.params == original_point.params
        assert revived_point.losses == original_point.losses
        # Each Pareto point's losses cover every declared objective.
        assert set(revived_point.losses) == set(revived.objective_names)


def test_pareto_point_standalone_round_trip():
    """Sanity: the model also round-trips on its own (in case any caller ever
    serializes a single point)."""
    original = ParetoPoint(
        params={"QF.k1_1_per_m2": 3.5, "QD.k1_1_per_m2": -3.5},
        losses={"beta_x_match": 0.1, "beta_y_match": 0.4},
    )

    revived = ParetoPoint.model_validate_json(original.model_dump_json())

    assert revived == original
