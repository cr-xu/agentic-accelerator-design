"""Unit tests for the multi-stage orchestrator.

Most tests stub ``run_optimization`` (Xopt is heavy — ~seconds per real
call). Two tests use a real single-stage run with ``bayes_evaluations=0``
(sparse-pass semantics) to exercise the actual optimization path.
"""

from __future__ import annotations

import threading

import pytest

import agentic_accelerator_design.orchestrator as orch_module
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Drift,
    LatticeDesign,
    NotesBundle,
    OptimizationIteration,
    OptimizationResult,
    ParsedRequirements,
    PeriodicSolution,
    Quadrupole,
    SimulationResult,
    StagePlan,
    StageResult,
    StageSpec,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import (
    ChromaticityMatch,
    FreeTextObjective,
    MinimizeFinalBeta,
    TwissMatch,
)
from agentic_accelerator_design.orchestrator import (
    _select_objectives_for_stage,
    derive_stage_plan,
    run_stage_plan,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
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


def _reqs(objectives: list[str] | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        goal="orch-test",
        incoming=BeamDescription(beam=_beam()),
        objectives=objectives or [],
        notes=NotesBundle(),
    )


def _periodic_reqs() -> ParsedRequirements:
    return ParsedRequirements(
        goal="periodic",
        incoming=PeriodicSolution(),
        objectives=[],
        notes=NotesBundle(),
    )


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


def _stub_opt_result(best_params: dict[str, float]) -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=1.0,
        best_loss=0.1,
        objective_names=["loss"],
        initial_losses={"loss": 1.0},
        best_losses={"loss": 0.1},
        pareto_front=[],
        recommended_point_index=None,
        best_params=dict(best_params),
        iterations=[
            OptimizationIteration(
                i=0,
                params=best_params,
                loss=0.1,
                losses={"loss": 0.1},
                is_best_so_far=True,
            )
        ],
        total_iterations=1,
        error=None,
    )


def _stub_failed_opt_result(error: str = "diverged") -> OptimizationResult:
    return OptimizationResult(
        status="failed",
        initial_loss=None,
        best_loss=None,
        objective_names=[],
        initial_losses=None,
        best_losses=None,
        pareto_front=[],
        recommended_point_index=None,
        best_params={},
        iterations=[],
        total_iterations=0,
        error=error,
    )


def _stub_simulate(*args, **kwargs) -> SimulationResult:
    t = _twiss(5.0)
    return SimulationResult(
        status="ok",
        incoming=t,
        outgoing=t,
        per_element=[t],
        total_length_m=1.9,
    )


# ---------------------------------------------------------------------------
# derive_stage_plan
# ---------------------------------------------------------------------------


def test_derive_stage_plan_one_stage_per_scorable_objective_in_order():
    typed = [
        TwissMatch(beta_x_m=3.0),
        ChromaticityMatch(chromaticity_x=0.0),
        MinimizeFinalBeta(),
    ]
    plan = derive_stage_plan(_reqs(), typed)
    assert plan is not None
    assert plan.derivation == "one_per_objective"
    assert [s.id for s in plan.stages] == ["stage-1", "stage-2", "stage-3"]
    assert [s.objectives for s in plan.stages] == [[0], [1], [2]]
    assert [s.starting_lattice_from for s in plan.stages] == [
        None,
        "stage-1",
        "stage-2",
    ]


def test_derive_stage_plan_skips_free_text_and_reindexes():
    """FreeTextObjective is dropped but the numeric indices point at the
    ORIGINAL typed_objectives list, so a later stage's objectives=[2]
    refers to typed_objectives[2] not the k-th non-free-text entry."""
    typed = [
        TwissMatch(beta_x_m=3.0),
        FreeTextObjective(description="preserve emittance"),
        MinimizeFinalBeta(),
    ]
    plan = derive_stage_plan(_reqs(), typed)
    assert plan is not None
    assert [s.id for s in plan.stages] == ["stage-1", "stage-2"]
    assert [s.objectives for s in plan.stages] == [[0], [2]]
    # Chain: stage-2 starts from stage-1's tuned lattice, not from the
    # skipped free-text entry's slot.
    assert plan.stages[1].starting_lattice_from == "stage-1"


def test_derive_stage_plan_returns_none_when_no_scorable_objectives():
    """Only FreeTextObjective entries → no plan; caller falls back to legacy."""
    typed = [FreeTextObjective(description="just get the beam through")]
    assert derive_stage_plan(_reqs(), typed) is None


def test_derive_stage_plan_returns_none_when_empty_typed_objectives():
    assert derive_stage_plan(_reqs(), []) is None


def test_derive_stage_plan_produces_valid_plan_that_survives_pydantic_validation():
    """Cross-check that derive_stage_plan never emits a plan the StagePlan
    validator would reject (unique ids, valid starting_lattice_from chain)."""
    typed = [TwissMatch(beta_x_m=3.0), MinimizeFinalBeta()]
    plan = derive_stage_plan(_reqs(), typed)
    # Roundtrip through model_validate_json exercises every validator.
    StagePlan.model_validate_json(plan.model_dump_json())


# ---------------------------------------------------------------------------
# _select_objectives_for_stage
# ---------------------------------------------------------------------------


def test_select_objectives_for_stage_preserves_order():
    typed = [
        TwissMatch(beta_x_m=1.0),
        ChromaticityMatch(chromaticity_x=0.0),
        MinimizeFinalBeta(),
    ]
    assert _select_objectives_for_stage(typed, [2, 0]) == [typed[2], typed[0]]


def test_select_objectives_for_stage_returns_empty_for_empty_indices():
    assert _select_objectives_for_stage([TwissMatch()], []) == []


# ---------------------------------------------------------------------------
# run_stage_plan: single-stage happy path with stubbed optimizer
# ---------------------------------------------------------------------------


def test_run_stage_plan_single_stage_emits_started_iter_done_events(monkeypatch):
    """Stubbed run_optimization returns a valid OptimizationResult; the
    orchestrator wraps it in a StageResult, records events in order, and
    re-simulates to populate tuned_simulation."""
    events: list[dict] = []

    def _fake_run_opt(*, on_iteration=None, **kwargs):
        if on_iteration is not None:
            on_iteration({"i": 0, "loss": 0.5})
            on_iteration({"i": 1, "loss": 0.1})
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7, "QD.k1_1_per_m2": -1.8})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed)
    results = run_stage_plan(plan, _lattice(), _reqs(), typed, on_event=events.append)

    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].tuned_lattice is not None
    assert results[0].simulation_result is not None
    assert results[0].optimization_result.best_params == {
        "QF.k1_1_per_m2": 1.7,
        "QD.k1_1_per_m2": -1.8,
    }

    kinds = [e["event"] for e in events]
    # stage_program fires immediately after stage_started with the resolved
    # per-stage ObjectiveProgram (None here — no runtime configured).
    # stage_verdict lands between stage_iter and stage_done when the
    # runtime is None: the orchestrator synthesizes a placeholder
    # StageVerdict without any LLM call and emits the same event.
    assert kinds == [
        "stage_started",
        "stage_program",
        "stage_iter",
        "stage_iter",
        "stage_verdict",
        "stage_done",
    ]
    for e in events:
        assert e["stage_id"] == "stage-1"
        assert e["stage_index"] == 0
        assert e["total_stages"] == 1


# ---------------------------------------------------------------------------
# run_stage_plan: two-stage feed-forward
# ---------------------------------------------------------------------------


def test_run_stage_plan_feeds_forward_tuned_lattice_between_stages(monkeypatch):
    """Stage 2's starting lattice must be seeded with stage 1's best_params
    via apply_parameters. Uses two DIFFERENT objective kinds (Twiss +
    chromaticity) on a mixed quad+sextupole lattice so stages partition
    naturally — commit 6 auto-freezes stage 1's quads, so a plan where
    stage 2 also tuned quads would have nothing left to optimize."""
    from agentic_accelerator_design.models import Sextupole

    captured: list[LatticeDesign] = []

    def _fake_run_opt(*, lattice, **kwargs):
        captured.append(lattice)
        if len(captured) == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.7, "QD.k1_1_per_m2": -1.9})
        return _stub_opt_result({"SF.k2_1_per_m3": 250.0})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    mixed = LatticeDesign(
        name="mix",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=100.0,
                k2_1_per_m3_min=-500.0,
                k2_1_per_m3_max=500.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D2", length_m=0.5),
        ],
    )
    from agentic_accelerator_design.objectives_transform import ChromaticityMatch

    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=mixed)
    results = run_stage_plan(plan, mixed, _reqs(), typed)

    assert [r.status for r in results] == ["ok", "ok"]
    assert len(captured) == 2
    # Stage 1 saw the base lattice untouched (no prior frozen vars).
    assert _quad_k1(captured[0], "QF") == 2.0
    assert _quad_k1(captured[0], "QD") == -2.0
    # Stage 2 saw the frozen-memory feed-forward: QF/QD carry stage 1's
    # tuned values via apply_parameters.
    assert _quad_k1(captured[1], "QF") == 1.7
    assert _quad_k1(captured[1], "QD") == -1.9


def _quad_k1(lattice: LatticeDesign, name: str) -> float:
    for el in lattice.elements:
        if el.name == name and el.kind == "quadrupole":
            return el.k1_1_per_m2
    raise AssertionError(f"quad {name} not in lattice")


# ---------------------------------------------------------------------------
# run_stage_plan: failure short-circuit
# ---------------------------------------------------------------------------


def test_run_stage_plan_short_circuits_after_stage_returns_failed(monkeypatch):
    """Stage 1 fails → stage 2 is emitted as skipped and stage 2's
    optimizer is never called."""
    calls: list[int] = []

    def _fake_run_opt(**kwargs):
        calls.append(len(calls))
        return _stub_failed_opt_result("beam diverged")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    events: list[dict] = []
    typed = [TwissMatch(beta_x_m=3.0), TwissMatch(beta_x_m=1.0)]
    plan = derive_stage_plan(_reqs(), typed)
    results = run_stage_plan(plan, _lattice(), _reqs(), typed, on_event=events.append)

    assert [r.status for r in results] == ["failed", "skipped"]
    assert results[0].error and "beam diverged" in results[0].error
    assert len(calls) == 1, "stage 2 optimizer must not have been called"
    kinds = [e["event"] for e in events]
    # stage_program fires between stage_started and run_optimization; a
    # run_optimization failure lands stage_failed AFTER it, then the tail
    # stages get skipped.
    assert kinds == ["stage_started", "stage_program", "stage_failed", "stage_skipped"]


def test_run_stage_plan_short_circuits_when_build_optimization_problem_raises(
    monkeypatch,
):
    def _boom(*args, **kwargs):
        raise ValueError("no tunables")

    monkeypatch.setattr(orch_module, "build_optimization_problem", _boom)

    typed = [TwissMatch(beta_x_m=3.0), TwissMatch(beta_x_m=1.0)]
    plan = derive_stage_plan(_reqs(), typed)
    results = run_stage_plan(plan, _lattice(), _reqs(), typed)

    assert [r.status for r in results] == ["failed", "skipped"]
    assert "no tunables" in results[0].error


# ---------------------------------------------------------------------------
# run_stage_plan: stop_event
# ---------------------------------------------------------------------------


def test_run_stage_plan_honors_stop_event_between_stages(monkeypatch):
    """After stage 1 completes, setting stop_event marks stage 2 as
    skipped without invoking run_optimization for it."""
    calls: list[int] = []
    stop = threading.Event()

    def _fake_run_opt(**kwargs):
        calls.append(len(calls))
        stop.set()
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    typed = [TwissMatch(beta_x_m=3.0), TwissMatch(beta_x_m=1.0)]
    plan = derive_stage_plan(_reqs(), typed)
    results = run_stage_plan(plan, _lattice(), _reqs(), typed, stop_event=stop)

    assert [r.status for r in results] == ["ok", "skipped"]
    assert len(calls) == 1


def test_run_stage_plan_passes_stop_event_into_run_optimization(monkeypatch):
    """stop_event must reach run_optimization's kwargs, not just get
    polled between stages — a mid-stage stop needs to halt the Xopt loop
    directly."""
    seen_stop: list = []

    def _fake_run_opt(*, stop_event=None, **kwargs):
        seen_stop.append(stop_event)
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    stop = threading.Event()
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed)
    run_stage_plan(plan, _lattice(), _reqs(), typed, stop_event=stop)

    assert seen_stop == [stop]


# ---------------------------------------------------------------------------
# run_stage_plan: resolved_beam raise on stage 1
# ---------------------------------------------------------------------------


def test_run_stage_plan_marks_stage_1_failed_when_resolved_beam_raises():
    """PeriodicSolution has no solver; resolved_beam raises. That must
    become a StageResult(status='failed') for stage 1, not a bare
    exception propagating out."""
    typed = [TwissMatch(beta_x_m=3.0), TwissMatch(beta_x_m=1.0)]
    plan = derive_stage_plan(_periodic_reqs(), typed)
    results = run_stage_plan(plan, _lattice(), _periodic_reqs(), typed)

    assert [r.status for r in results] == ["failed", "skipped"]
    assert results[0].error  # non-empty; content is repr(exception)


# ---------------------------------------------------------------------------
# build_optimization_problem: new include/exclude kwargs
# ---------------------------------------------------------------------------


def test_build_optimization_problem_include_variables_narrows_to_intersection():
    from agentic_accelerator_design.optimization import build_optimization_problem

    problem = build_optimization_problem(
        _lattice(), _reqs(), include_variables=["QF.k1_1_per_m2"]
    )
    assert list(problem.variables) == ["QF.k1_1_per_m2"]


def test_build_optimization_problem_exclude_variables_removes_from_derived():
    from agentic_accelerator_design.optimization import build_optimization_problem

    problem = build_optimization_problem(
        _lattice(), _reqs(), exclude_variables=["QD.k1_1_per_m2"]
    )
    assert "QD.k1_1_per_m2" not in problem.variables
    assert "QF.k1_1_per_m2" in problem.variables


def test_build_optimization_problem_include_and_exclude_compose():
    from agentic_accelerator_design.optimization import build_optimization_problem

    problem = build_optimization_problem(
        _lattice(),
        _reqs(),
        include_variables=["QF.k1_1_per_m2", "QD.k1_1_per_m2"],
        exclude_variables=["QD.k1_1_per_m2"],
    )
    assert list(problem.variables) == ["QF.k1_1_per_m2"]


def test_build_optimization_problem_include_raises_on_empty_intersection():
    from agentic_accelerator_design.optimization import build_optimization_problem

    with pytest.raises(ValueError) as exc:
        build_optimization_problem(
            _lattice(), _reqs(), include_variables=["nonexistent.field"]
        )
    assert "removed every derived variable" in str(exc.value)


def test_build_optimization_problem_exclude_all_raises():
    from agentic_accelerator_design.optimization import build_optimization_problem

    with pytest.raises(ValueError) as exc:
        build_optimization_problem(
            _lattice(),
            _reqs(),
            exclude_variables=["QF.k1_1_per_m2", "QD.k1_1_per_m2"],
        )
    assert "removed every derived variable" in str(exc.value)


# ---------------------------------------------------------------------------
# One real single-stage run to prove the wiring works end-to-end
# ---------------------------------------------------------------------------


def test_run_stage_plan_end_to_end_single_stage_with_real_optimizer():
    """Real run_optimization, bayes_evaluations=0 for speed. Confirms the
    orchestrator produces a valid StageResult populated with a real
    OptimizationResult and a re-simulated tuned lattice."""
    pytest.importorskip("cheetah")

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(objectives=["match beta_x = 3.0 m"]), typed)
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(objectives=["match beta_x = 3.0 m"]),
        typed,
        random_evaluations=2,
        bayes_evaluations=0,
    )

    assert len(results) == 1
    r = results[0]
    assert r.status == "ok"
    assert r.stage_id == "stage-1"
    assert r.optimization_result.status == "ok"
    assert r.tuned_lattice is not None
    assert r.simulation_result is not None
    assert r.simulation_result.status == "ok"


# ---------------------------------------------------------------------------
# run_stage_plan: per-stage ObjectiveProgram
# ---------------------------------------------------------------------------


def test_run_stage_plan_calls_per_stage_transform_with_stage_subset(monkeypatch):
    """When runtime is provided, each stage invokes transform_stage_typed_to_program
    with ONLY that stage's typed-objective subset (not the whole-run list),
    and the resulting per-stage program is what flows into run_optimization."""
    from pydantic import AnyUrl

    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    typed = [
        TwissMatch(beta_x_m=3.0),
        ChromaticityMatch(chromaticity_x=0.0),
    ]

    # Capture what the per-stage transform is called with, and what program
    # run_optimization is handed for each stage.
    transform_calls: list[list] = []
    program_calls: list[ObjectiveProgram | None] = []

    def _fake_transform(stage_typed, base_reqs, config, client=None):
        transform_calls.append(list(stage_typed))
        return ObjectiveProgram(
            name=f"stage-program-{len(transform_calls)}",
            source="def objective(sim_output):\n    return {'beta_x_match': 0.0}\n",
            rationale=f"synthetic rationale for stage {len(transform_calls)}",
        )

    def _fake_run_opt(*, objective_program=None, **kwargs):
        program_calls.append(objective_program)
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(
        orch_module, "transform_stage_typed_to_program", _fake_transform
    )
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    from agentic_accelerator_design.models import Sextupole

    mixed = LatticeDesign(
        name="mix",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=1.5,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-1.5,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
            Sextupole(
                name="SF",
                length_m=0.1,
                k2_1_per_m3=100.0,
                k2_1_per_m3_min=-200.0,
                k2_1_per_m3_max=200.0,
            ),
        ],
    )
    plan = derive_stage_plan(_reqs(), typed, lattice=mixed)
    runtime = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="k",
        api_base=AnyUrl("https://x.example/v1"),
    )
    run_stage_plan(plan, mixed, _reqs(), typed, runtime=runtime)

    # One transform per stage, each seeing only its own typed subset:
    assert len(transform_calls) == 2
    assert transform_calls[0] == [typed[0]]  # β_x only
    assert transform_calls[1] == [typed[1]]  # ξ_x only
    # And each stage's optimizer was handed the corresponding per-stage
    # program:
    assert [p.name for p in program_calls] == [
        "stage-program-1",
        "stage-program-2",
    ]


def test_run_stage_plan_reuses_whole_run_program_when_runtime_none(monkeypatch):
    """No runtime → no LLM call, and the stage optimizer is handed the
    whole-run objective_program the caller passed in (fast-path / test
    behavior before per-stage transforms landed)."""
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    whole_run_program = ObjectiveProgram(
        name="whole-run",
        source="def objective(sim_output):\n    return {'beta_x_match': 0.0}\n",
    )
    program_calls: list[ObjectiveProgram | None] = []
    transform_calls: list[int] = []

    def _fake_transform(*args, **kwargs):
        transform_calls.append(1)
        return ObjectiveProgram(name="should-not-be-used", source="")

    def _fake_run_opt(*, objective_program=None, **kwargs):
        program_calls.append(objective_program)
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(
        orch_module, "transform_stage_typed_to_program", _fake_transform
    )
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed)
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        objective_program=whole_run_program,
        runtime=None,
    )

    assert transform_calls == []  # no per-stage transform invoked
    assert program_calls == [whole_run_program]


def test_run_stage_plan_stage_program_falls_back_on_transform_failure(monkeypatch):
    """A per-stage transform that raises must degrade to the whole-run
    program rather than fail the stage — same fail-open contract as the
    whole-run transform."""
    from pydantic import AnyUrl

    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    whole_run_program = ObjectiveProgram(
        name="whole-run",
        source="def objective(sim_output):\n    return {'beta_x_match': 0.0}\n",
    )
    program_calls: list[ObjectiveProgram | None] = []

    def _boom(*args, **kwargs):
        raise RuntimeError("LLM outage mid-stage")

    def _fake_run_opt(*, objective_program=None, **kwargs):
        program_calls.append(objective_program)
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(orch_module, "transform_stage_typed_to_program", _boom)
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    runtime = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="k",
        api_base=AnyUrl("https://x.example/v1"),
    )
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed)
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        objective_program=whole_run_program,
        runtime=runtime,
    )
    assert program_calls == [whole_run_program]


def test_run_stage_plan_stage_program_event_carries_source_and_rationale(monkeypatch):
    """The stage_program event payload must include name/source/rationale so
    consumers (frontend accordion, per-stage artifact writer) can render or
    persist the LLM's translation without a second fetch."""
    from pydantic import AnyUrl

    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    def _fake_transform(*args, **kwargs):
        return ObjectiveProgram(
            name="stage-scoped",
            source="def objective(sim_output):\n    return {'beta_x_match': 0.0}\n",
            rationale="per-stage physics note",
        )

    def _fake_run_opt(**kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    monkeypatch.setattr(
        orch_module, "transform_stage_typed_to_program", _fake_transform
    )
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    events: list[dict] = []
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed)
    runtime = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="k",
        api_base=AnyUrl("https://x.example/v1"),
    )
    run_stage_plan(
        plan, _lattice(), _reqs(), typed, on_event=events.append, runtime=runtime
    )

    prog_events = [e for e in events if e["event"] == "stage_program"]
    assert len(prog_events) == 1
    payload = prog_events[0]["payload"]
    assert payload["program_name"] == "stage-scoped"
    assert payload["program_rationale"] == "per-stage physics note"
    assert "def objective" in payload["program_source"]


def test_run_stage_plan_stage_program_swaps_regex_fallback_on_canonical_key_drift(
    monkeypatch,
):
    """Regression from verify workflow (per-stage-program-1): when the
    per-stage LLM program emits residual keys that don't match the VOCS
    (canonical-key drift — LLM writes 'beta_x_target' where the VOCS
    expects 'beta_x_match'), evaluate_objectives would filter them all
    out on every iteration and BO would starve silently. The coverage
    check on stage_program must catch this and fall back to the
    stage-scoped regex program whose keys match _select_objectives by
    construction."""
    from pydantic import AnyUrl

    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram
    from agentic_accelerator_design.simulation_backends.output import SimulationOutput

    def _drifted_transform(*args, **kwargs):
        # LLM emitted a program that returns 'beta_x_target' (non-canonical)
        # instead of 'beta_x_match'. Compiles + runs cleanly — no exception —
        # but the residual key doesn't match what build_optimization_problem
        # put in problem.objectives.
        return ObjectiveProgram(
            name="llm_generated",
            source=(
                "def objective(sim_output):\n"
                "    return {'beta_x_target': "
                "    float(sim_output.result.outgoing.beta_x_m)}\n"
            ),
            rationale="LLM invented a non-canonical residual key",
        )

    def _fake_run_opt(*, objective_program=None, **kwargs):
        # Capture which program the retry loop received — that's what the
        # coverage-check + regex-fallback swap should replace.
        _fake_run_opt.received = objective_program
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    _fake_run_opt.received = None
    monkeypatch.setattr(
        orch_module, "transform_stage_typed_to_program", _drifted_transform
    )
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    sample = SimulationOutput(
        result=SimulationResult(
            status="ok",
            incoming=_twiss(5.0),
            outgoing=_twiss(5.0),
            per_element=[_twiss(5.0)],
            total_length_m=1.9,
        )
    )
    sample.chromaticity = None

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    runtime = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="k",
        api_base=AnyUrl("https://x.example/v1"),
    )
    events: list[dict] = []
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=runtime,
        coverage_sample=sample,
    )

    # The canonical-key-drifted LLM program must have been REPLACED with
    # the regex fallback before hitting run_optimization.
    assert _fake_run_opt.received is not None
    assert _fake_run_opt.received.name != "llm_generated", (
        "canonical-key-drifted LLM program leaked through to run_optimization; "
        "the coverage check + regex fallback should have swapped it out"
    )
    assert "beta_x_match" in _fake_run_opt.received.source, (
        "regex fallback should produce the canonical beta_x_match key that "
        "build_optimization_problem's VOCS was built to expect"
    )
    # And the stage_program event's payload must reflect the fallback
    # program, not the discarded LLM output.
    prog_events = [e for e in events if e["event"] == "stage_program"]
    assert len(prog_events) == 1
    assert prog_events[0]["payload"]["program_name"] != "llm_generated"


def test_run_stage_plan_stage_program_skips_coverage_check_when_no_sample(monkeypatch):
    """When coverage_sample is None (test / single-stage caller that didn't
    plumb it), the orchestrator must NOT run the coverage check and must
    hand the LLM's program through unchanged — same pre-B2 behavior for
    unaware callers."""
    from pydantic import AnyUrl

    from agentic_accelerator_design.config import LLMRuntimeConfig
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    def _fake_transform(*args, **kwargs):
        return ObjectiveProgram(
            name="llm_generated",
            source="def objective(sim_output):\n    return {'beta_x_target': 0.0}\n",
            rationale="drifted key intentionally",
        )

    def _fake_run_opt(*, objective_program=None, **kwargs):
        _fake_run_opt.received = objective_program
        return _stub_opt_result({"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0})

    _fake_run_opt.received = None
    monkeypatch.setattr(
        orch_module, "transform_stage_typed_to_program", _fake_transform
    )
    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    runtime = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="k",
        api_base=AnyUrl("https://x.example/v1"),
    )
    run_stage_plan(
        plan, _lattice(), _reqs(), typed, runtime=runtime
    )  # NO coverage_sample kwarg

    assert _fake_run_opt.received is not None
    assert (
        _fake_run_opt.received.name == "llm_generated"
    ), "coverage-sample-less callers must NOT trigger the fallback swap"
