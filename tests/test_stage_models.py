"""Validation + JSON-roundtrip tests for the multi-stage orchestration
Pydantic models (StageSpec, StagePlan, StageResult, StageMemory).

Behavior-only unit tests; no pipeline wiring exercised (that's later commits).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.models import (
    Drift,
    LatticeDesign,
    OptimizationResult,
    Quadrupole,
    SimulationResult,
    StageMemory,
    StagePlan,
    StageResult,
    StageSpec,
    TwissPoint,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spec(**overrides) -> StageSpec:
    defaults = dict(id="stage-1", objectives=[0])
    defaults.update(overrides)
    return StageSpec(**defaults)


def _twiss(beta: float = 5.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta,
        alpha_x=0.0,
        beta_y_m=beta,
        alpha_y=0.0,
        sigma_x_m=1e-4,
        sigma_y_m=1e-4,
        energy_eV=1e9,
    )


def _lattice() -> LatticeDesign:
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
        ],
    )


def _sim() -> SimulationResult:
    t = _twiss(5.0)
    return SimulationResult(
        status="ok",
        incoming=t,
        outgoing=t,
        per_element=[t],
        total_length_m=0.7,
    )


def _opt() -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=1.0,
        best_loss=0.1,
        objective_names=["loss"],
        initial_losses={"loss": 1.0},
        best_losses={"loss": 0.1},
        pareto_front=[],
        recommended_point_index=None,
        best_params={"QF.k1_1_per_m2": 1.5},
        iterations=[],
        total_iterations=1,
        error=None,
    )


# ---------------------------------------------------------------------------
# StageSpec: id + dedup + disjoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "good_id",
    ["a", "stage-1", "quads", "q-2b-final", "z9"],
)
def test_stage_spec_id_pattern_accepts_kebab_lowercase(good_id):
    _spec(id=good_id)


@pytest.mark.parametrize(
    "bad_id",
    [
        "Stage-1",  # uppercase
        "1stage",  # leading digit
        "stage_1",  # underscore
        "stage 1",  # space
        "-stage",  # leading hyphen
        "",  # empty
        "a" * 65,  # too long
    ],
)
def test_stage_spec_id_pattern_rejects_bad_ids(bad_id):
    with pytest.raises(ValidationError):
        _spec(id=bad_id)


def test_stage_spec_objectives_must_be_non_empty():
    with pytest.raises(ValidationError):
        _spec(objectives=[])


@pytest.mark.parametrize(
    "field,value",
    [
        ("objectives", [0, 1, 0]),
        ("variables_include", ["a", "b", "a"]),
        ("variables_exclude", ["x", "y", "x"]),
    ],
)
def test_stage_spec_rejects_duplicates_within_a_list(field, value):
    with pytest.raises(ValidationError) as exc:
        _spec(**{field: value})
    assert "unique" in str(exc.value)


def test_stage_spec_include_and_exclude_must_be_disjoint():
    with pytest.raises(ValidationError) as exc:
        _spec(
            variables_include=["QF.k1_1_per_m2", "QD.k1_1_per_m2"],
            variables_exclude=["QD.k1_1_per_m2"],
        )
    assert "disjoint" in str(exc.value)


def test_stage_spec_include_and_exclude_default_to_empty():
    spec = _spec()
    assert spec.variables_include == []
    assert spec.variables_exclude == []
    assert spec.starting_lattice_from is None


# ---------------------------------------------------------------------------
# StagePlan: stages non-empty, unique ids, backward-only lattice refs
# ---------------------------------------------------------------------------


def test_stage_plan_stages_must_be_non_empty():
    with pytest.raises(ValidationError):
        StagePlan(stages=[])


def test_stage_plan_rejects_duplicate_stage_ids():
    with pytest.raises(ValidationError) as exc:
        StagePlan(
            stages=[
                _spec(id="stage-1", objectives=[0]),
                _spec(id="stage-1", objectives=[1]),
            ]
        )
    assert "duplicate stage id" in str(exc.value)


def test_stage_plan_accepts_backward_starting_lattice_from_reference():
    plan = StagePlan(
        stages=[
            _spec(id="stage-1", objectives=[0]),
            _spec(id="stage-2", objectives=[1], starting_lattice_from="stage-1"),
        ]
    )
    assert plan.stages[1].starting_lattice_from == "stage-1"


def test_stage_plan_rejects_forward_starting_lattice_from_reference():
    with pytest.raises(ValidationError) as exc:
        StagePlan(
            stages=[
                _spec(id="stage-1", objectives=[0], starting_lattice_from="stage-2"),
                _spec(id="stage-2", objectives=[1]),
            ]
        )
    assert "does not reference a prior stage" in str(exc.value)


def test_stage_plan_rejects_starting_lattice_from_referencing_self():
    with pytest.raises(ValidationError):
        StagePlan(
            stages=[
                _spec(id="stage-1", objectives=[0], starting_lattice_from="stage-1"),
            ]
        )


def test_stage_plan_accepts_starting_lattice_from_none_on_non_first_stage():
    """Documented semantics: None on a non-first stage means 'reset to
    run.lattice_design' — a valid choice for a stage that wants to start
    fresh rather than inherit stage N-1's tuned lattice."""
    plan = StagePlan(
        stages=[
            _spec(id="stage-1", objectives=[0]),
            _spec(id="stage-2", objectives=[1], starting_lattice_from=None),
        ]
    )
    assert plan.stages[1].starting_lattice_from is None


def test_stage_plan_defaults_derivation_to_one_per_objective():
    plan = StagePlan(stages=[_spec()])
    assert plan.derivation == "one_per_objective"


# ---------------------------------------------------------------------------
# StageResult: error required iff failed
# ---------------------------------------------------------------------------


def test_stage_result_failed_status_requires_error():
    with pytest.raises(ValidationError) as exc:
        StageResult(stage_id="stage-1", status="failed")
    assert "requires a non-empty error message" in str(exc.value)


def test_stage_result_failed_status_rejects_empty_error_string():
    with pytest.raises(ValidationError):
        StageResult(stage_id="stage-1", status="failed", error="")


def test_stage_result_ok_status_rejects_error_field():
    with pytest.raises(ValidationError) as exc:
        StageResult(
            stage_id="stage-1",
            status="ok",
            error="something",
            optimization_result=_opt(),
            tuned_lattice=_lattice(),
            simulation_result=_sim(),
        )
    assert "error may only be set when status='failed'" in str(exc.value)


def test_stage_result_skipped_status_rejects_error_field():
    with pytest.raises(ValidationError):
        StageResult(stage_id="stage-1", status="skipped", error="skip reason")


def test_stage_result_ok_status_allows_all_result_fields_populated():
    r = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt(),
        tuned_lattice=_lattice(),
        simulation_result=_sim(),
    )
    assert r.status == "ok"
    assert r.optimization_result is not None
    assert r.error is None


# ---------------------------------------------------------------------------
# StageMemory: default construction
# ---------------------------------------------------------------------------


def test_stage_memory_defaults_are_empty_but_present():
    m = StageMemory()
    assert m.completed_stages == []
    assert m.frozen == {}
    assert m.frozen_by_stage == {}


def test_stage_memory_frozen_carries_variable_name_to_value_map():
    m = StageMemory(
        frozen={"QF.k1_1_per_m2": 1.7, "QD.k1_1_per_m2": -1.2},
        frozen_by_stage={
            "QF.k1_1_per_m2": "stage-1",
            "QD.k1_1_per_m2": "stage-1",
        },
    )
    assert m.frozen["QF.k1_1_per_m2"] == 1.7
    assert m.frozen_by_stage["QD.k1_1_per_m2"] == "stage-1"


# ---------------------------------------------------------------------------
# JSON roundtrip: every model must survive dump → validate_json → dump
# ---------------------------------------------------------------------------


def test_json_roundtrip_stage_spec():
    spec = _spec(
        id="quads",
        description="Tune quadrupoles for β match",
        objectives=[0, 1],
        variables_include=["QF.k1_1_per_m2"],
        variables_exclude=["S1.k2_1_per_m3"],
        starting_lattice_from=None,
    )
    roundtripped = StageSpec.model_validate_json(spec.model_dump_json())
    assert roundtripped.model_dump() == spec.model_dump()


def test_json_roundtrip_stage_plan_with_two_stages():
    plan = StagePlan(
        derivation="one_per_objective",
        stages=[
            _spec(id="stage-1", objectives=[0]),
            _spec(id="stage-2", objectives=[1], starting_lattice_from="stage-1"),
        ],
    )
    roundtripped = StagePlan.model_validate_json(plan.model_dump_json())
    assert roundtripped.model_dump() == plan.model_dump()


def test_json_roundtrip_stage_result_ok_and_failed():
    ok = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt(),
        tuned_lattice=_lattice(),
        simulation_result=_sim(),
    )
    failed = StageResult(
        stage_id="stage-2",
        status="failed",
        error="beam diverged during tracking",
    )
    for r in (ok, failed):
        assert (
            StageResult.model_validate_json(r.model_dump_json()).model_dump()
            == r.model_dump()
        )


def test_json_roundtrip_stage_memory_with_frozen_and_history():
    memory = StageMemory(
        completed_stages=[
            StageResult(
                stage_id="stage-1",
                status="ok",
                optimization_result=_opt(),
                tuned_lattice=_lattice(),
                simulation_result=_sim(),
            )
        ],
        frozen={"QF.k1_1_per_m2": 1.7},
        frozen_by_stage={"QF.k1_1_per_m2": "stage-1"},
    )
    roundtripped = StageMemory.model_validate_json(memory.model_dump_json())
    assert roundtripped.model_dump() == memory.model_dump()
