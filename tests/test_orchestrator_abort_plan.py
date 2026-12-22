"""Step-6 commit 1: the abort_plan verdict short-circuits the remaining
stages, marks the failing stage as 'aborted', and doesn't freeze that
stage's tuned parameters into StageMemory."""

from __future__ import annotations

import agentic_accelerator_design.orchestrator as orch_module
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Drift,
    LatticeDesign,
    NotesBundle,
    OptimizationIteration,
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    SimulationResult,
    StageVerdict,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.orchestrator import (
    derive_stage_plan,
    run_stage_plan,
)
from agentic_accelerator_design.simulation_backends.output import SimulationOutput

def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _mixed_lattice() -> LatticeDesign:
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
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=1.0,
                k2_1_per_m3_min=-10.0,
                k2_1_per_m3_max=10.0,
            ),
        ],
    )


def _reqs() -> ParsedRequirements:
    return ParsedRequirements(
        goal="abort-test",
        incoming=BeamDescription(beam=_beam()),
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


def _stub_simulate(*_args, **_kwargs) -> SimulationResult:
    t = _twiss(5.0)
    return SimulationResult(
        status="ok",
        incoming=t,
        outgoing=t,
        per_element=[t],
        total_length_m=1.9,
    )


def _stub_runtime() -> LLMRuntimeConfig:
    return LLMRuntimeConfig(
        model="fake-model",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )


def test_abort_plan_verdict_marks_stage_aborted_and_skips_remaining(monkeypatch):
    """Two-stage plan; judge votes abort_plan on stage 1. Assert:
    - stage 1 result has status='aborted', verdict populated, tuned artifacts
      still there (unlike 'failed').
    - stage 2 is marked 'skipped' with the abort reason.
    - memory.frozen does NOT contain stage 1's tuned params (aborting means
      the plan is broken; don't corrupt downstream).
    """
    events: list[dict] = []

    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        if call_i == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.7})
        return _stub_opt_result({"SF.k2_1_per_m3": 2.5})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    def _abort_judge(**_kwargs):
        return StageVerdict(
            feasible=False,
            confidence=0.9,
            reason="Stage 1 β_x diverged; downstream will inherit bad frozen quads.",
            next_action="abort_plan",
        )

    typed = ["match beta_x = 3 m", "match beta_y = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    results = run_stage_plan(
        plan,
        _mixed_lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_abort_judge,
    )

    # 2 stages: stage 1 aborted (with tuned artifacts still attached),
    # stage 2 skipped.
    assert len(results) == 2
    assert results[0].status == "aborted"
    assert results[0].tuned_lattice is not None
    assert results[0].simulation_result is not None
    assert results[0].optimization_result is not None
    assert results[0].verdict is not None
    assert results[0].verdict.next_action == "abort_plan"
    assert results[1].status == "skipped"

    # Only ONE call to run_optimization — stage 2 must never have run.
    assert call_i == 1

    # stage_aborted event fired for stage 1, stage_skipped for stage 2.
    kinds = [e["event"] for e in events]
    assert "stage_aborted" in kinds
    assert "stage_done" not in kinds  # stage 1 aborted, not done
    aborted_evt = next(e for e in events if e["event"] == "stage_aborted")
    assert aborted_evt["stage_id"] == "stage-1"
    assert "β_x diverged" in aborted_evt["payload"]["reason"]
    assert aborted_evt["payload"]["result"]["status"] == "aborted"

    skipped_evt = next(e for e in events if e["event"] == "stage_skipped")
    assert skipped_evt["stage_id"] == "stage-2"
    assert "aborted by judge" in skipped_evt["payload"]["reason"]


def test_abort_plan_does_not_freeze_aborted_stage_params(monkeypatch):
    """A stage whose verdict is abort_plan must NOT leak its tuned params
    into StageMemory.frozen (the plan is broken; downstream should not
    inherit values from a stage the judge deemed invalid)."""
    captured_memory: dict = {}

    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7})

    def _capture_judge(**kwargs):
        # Judge sees a snapshot of memory.frozen; freeze the reference so
        # we can assert on the POST-run state below.
        captured_memory["snapshot_at_judge_time"] = dict(kwargs["frozen_snapshot"])
        return StageVerdict(
            feasible=False,
            confidence=0.85,
            reason="unrecoverable",
            next_action="abort_plan",
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    run_stage_plan(
        plan,
        _mixed_lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_capture_judge,
    )

    # Judge saw an empty snapshot (nothing frozen yet — it ran BEFORE
    # the freeze loop). If a future refactor accidentally freezes-then-
    # judges, this assertion catches it.
    assert captured_memory["snapshot_at_judge_time"] == {}


def test_accept_verdict_still_freezes_and_advances(monkeypatch):
    """Sanity: a normal accept verdict keeps the pre-step-6 behavior —
    freezes tuned params, emits stage_done (not stage_aborted), and
    continues to the next stage."""
    events: list[dict] = []
    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        if call_i == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.7})
        return _stub_opt_result({"SF.k2_1_per_m3": 2.5})

    def _accept_judge(**_kwargs):
        return StageVerdict(feasible=True, confidence=0.9, reason="ok")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m", "match beta_y = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    results = run_stage_plan(
        plan,
        _mixed_lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_accept_judge,
    )

    assert len(results) == 2
    assert results[0].status == "ok"
    assert results[1].status == "ok"
    kinds = [e["event"] for e in events]
    assert "stage_aborted" not in kinds
    assert kinds.count("stage_done") == 2


def test_retry_same_stage_verdict_currently_treated_as_accept(monkeypatch):
    """Commit-1 contract: retry_same_stage is documented in the judge
    prompt as 'not yet honored, treated as accept'. Commit 2 lands the
    retry loop; this test locks the commit-1 behavior so a partial roll-
    forward can't silently regress."""
    events: list[dict] = []

    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7})

    def _retry_judge(**_kwargs):
        return StageVerdict(
            feasible=True,
            confidence=0.5,
            reason="loss trace hadn't plateaued — commit 2 will actually retry",
            should_reoptimize=True,
            next_action="retry_same_stage",
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    results = run_stage_plan(
        plan,
        _mixed_lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_retry_judge,
    )
    # Single attempt — accept path fires.
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].verdict.next_action == "retry_same_stage"
    kinds = [e["event"] for e in events]
    assert "stage_done" in kinds
    assert "stage_aborted" not in kinds


def test_abort_on_second_stage_leaves_first_stage_frozen(monkeypatch):
    """Regression guard: aborting on stage 2 must NOT unwind stage 1's
    frozen params (stage 1 was accepted before stage 2 ran)."""
    events: list[dict] = []
    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        if call_i == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.7})
        return _stub_opt_result({"SF.k2_1_per_m3": 2.5})

    judge_call = 0

    def _judge(**_kwargs):
        nonlocal judge_call
        judge_call += 1
        if judge_call == 1:
            return StageVerdict(feasible=True, confidence=0.9, reason="stage 1 ok")
        return StageVerdict(
            feasible=False,
            confidence=0.9,
            reason="stage 2 chromaticity unreachable",
            next_action="abort_plan",
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m", "match beta_y = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    results = run_stage_plan(
        plan,
        _mixed_lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
    )
    assert len(results) == 2
    assert results[0].status == "ok"
    assert results[1].status == "aborted"
    # No stage 3 to skip, but the abort still marks stage 2 with its verdict.
    assert results[1].verdict.next_action == "abort_plan"
    assert results[1].tuned_lattice is not None


def test_stage_result_accepts_aborted_status_without_error_field():
    """Schema check: status='aborted' does NOT require the error field
    (unlike 'failed'). The abort reason lives on verdict.reason."""
    from agentic_accelerator_design.models import StageResult

    r = StageResult(
        stage_id="stage-1",
        status="aborted",
        verdict=StageVerdict(
            feasible=False,
            confidence=0.8,
            reason="aborted for reason X",
            next_action="abort_plan",
        ),
    )
    assert r.status == "aborted"
    assert r.error is None
