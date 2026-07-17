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
    StageVerdict,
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


# ---------------------------------------------------------------------------
# StageVerdict: step-5 per-stage LLM judgment schema
# ---------------------------------------------------------------------------


def test_stage_verdict_minimal_construction_uses_defaults():
    v = StageVerdict(feasible=True, confidence=0.75, reason="β_x match within 2%")
    assert v.feasible is True
    assert v.confidence == 0.75
    assert v.should_reoptimize is False
    assert v.next_action == "accept"


def test_stage_verdict_rejects_confidence_below_zero():
    with pytest.raises(ValidationError):
        StageVerdict(feasible=True, confidence=-0.01, reason="x")


def test_stage_verdict_rejects_confidence_above_one():
    with pytest.raises(ValidationError):
        StageVerdict(feasible=True, confidence=1.01, reason="x")


def test_stage_verdict_confidence_zero_and_one_are_valid_bounds():
    StageVerdict(feasible=True, confidence=0.0, reason="no signal")
    StageVerdict(feasible=True, confidence=1.0, reason="perfect match")


def test_stage_verdict_rejects_empty_reason():
    with pytest.raises(ValidationError):
        StageVerdict(feasible=True, confidence=0.5, reason="")


def test_stage_verdict_rejects_reason_above_600_chars():
    with pytest.raises(ValidationError):
        StageVerdict(feasible=True, confidence=0.5, reason="x" * 601)


def test_stage_verdict_accepts_reason_at_600_char_boundary():
    v = StageVerdict(feasible=True, confidence=0.5, reason="x" * 600)
    assert len(v.reason) == 600


def test_stage_verdict_next_action_accepts_all_four_values():
    """A2 widens next_action from 3 values to 4 (adds redesign_topology).
    Guard the enum surface so a downstream refactor doesn't quietly drop
    one of the branches the orchestrator switches on."""
    for action in ("accept", "retry_same_stage", "redesign_topology", "abort_plan"):
        v = StageVerdict(
            feasible=True, confidence=0.5, reason="test", next_action=action
        )
        assert v.next_action == action


def test_stage_verdict_rejects_unknown_next_action():
    """Guardrail: a stray next_action value (typo, stale enum) must fail
    validation up front — the orchestrator has no fallback branch for
    unknown actions and would silently accept without honoring the vote."""
    with pytest.raises(ValidationError):
        StageVerdict(
            feasible=True,
            confidence=0.5,
            reason="test",
            next_action="restart_run",  # not in the enum
        )


@pytest.mark.parametrize("action", ["accept", "retry_same_stage", "abort_plan"])
def test_stage_verdict_next_action_accepts_all_enum_values(action):
    v = StageVerdict(feasible=False, confidence=0.3, reason="ξ off", next_action=action)
    assert v.next_action == action


def test_stage_verdict_next_action_rejects_unknown_value():
    with pytest.raises(ValidationError):
        StageVerdict(
            feasible=False, confidence=0.3, reason="ξ off", next_action="replan"
        )


def test_stage_verdict_should_reoptimize_defaults_false_and_accepts_true():
    default = StageVerdict(feasible=False, confidence=0.4, reason="miss")
    assert default.should_reoptimize is False
    on = StageVerdict(
        feasible=False,
        confidence=0.4,
        reason="miss",
        should_reoptimize=True,
        next_action="retry_same_stage",
    )
    assert on.should_reoptimize is True


def test_stage_verdict_json_roundtrip_preserves_every_field():
    v = StageVerdict(
        feasible=False,
        confidence=0.9,
        reason="sextupoles saturated at bounds",
        should_reoptimize=True,
        next_action="abort_plan",
    )
    round_tripped = StageVerdict.model_validate_json(v.model_dump_json())
    assert round_tripped.model_dump() == v.model_dump()


# ---------------------------------------------------------------------------
# StageResult.verdict: optional slot for the step-5 judgment
# ---------------------------------------------------------------------------


def test_stage_result_verdict_defaults_to_none():
    r = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt(),
        tuned_lattice=_lattice(),
        simulation_result=_sim(),
    )
    assert r.verdict is None


def test_stage_result_accepts_populated_verdict_on_ok_status():
    r = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt(),
        tuned_lattice=_lattice(),
        simulation_result=_sim(),
        verdict=StageVerdict(
            feasible=True, confidence=0.8, reason="β within tolerance"
        ),
    )
    assert r.verdict is not None
    assert r.verdict.feasible is True


def test_stage_result_accepts_populated_verdict_on_failed_status():
    r = StageResult(
        stage_id="stage-1",
        status="failed",
        error="opt diverged",
        verdict=StageVerdict(
            feasible=False,
            confidence=0.95,
            reason="optimizer failed; verdict recorded for step-6 abort",
            next_action="abort_plan",
        ),
    )
    assert r.verdict is not None
    assert r.verdict.next_action == "abort_plan"


def test_stage_result_json_roundtrip_with_verdict_preserves_field():
    r = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt(),
        tuned_lattice=_lattice(),
        simulation_result=_sim(),
        verdict=StageVerdict(
            feasible=True,
            confidence=0.6,
            reason="acceptable but retryable",
            should_reoptimize=True,
            next_action="retry_same_stage",
        ),
    )
    round_tripped = StageResult.model_validate_json(r.model_dump_json())
    assert round_tripped.model_dump() == r.model_dump()
    assert round_tripped.verdict is not None
    assert round_tripped.verdict.should_reoptimize is True


def test_stage_result_json_without_verdict_key_parses_as_none():
    """Byte-parity guard: legacy pre-step-5 result.json bytes on disk have
    no 'verdict' key. They must still validate with verdict=None."""
    legacy = {"stage_id": "stage-1", "status": "skipped"}
    r = StageResult.model_validate(legacy)
    assert r.verdict is None
