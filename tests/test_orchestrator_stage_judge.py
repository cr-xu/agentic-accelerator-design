"""Step-5 per-stage LLM judge tests: judge is called with correct inputs,
placeholder verdict when runtime=None, fail-open on judge exception,
stage_verdict SSE event emitted, and StageResult.verdict populated."""

from __future__ import annotations

import pytest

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
    SimulationResult,
    StageVerdict,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import TwissMatch
from agentic_accelerator_design.orchestrator import (
    _placeholder_verdict,
    derive_stage_plan,
    run_stage_plan,
)

# ---------------------------------------------------------------------------
# Fixtures — trimmed copies of test_orchestrator's helpers, kept local so
# the two files remain independently movable.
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


def _reqs() -> ParsedRequirements:
    return ParsedRequirements(
        goal="judge-test",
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


def _install_stubs(monkeypatch):
    monkeypatch.setattr(
        orch_module,
        "run_optimization",
        lambda **_kwargs: _stub_opt_result({"QF.k1_1_per_m2": 1.7}),
    )
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)


# ---------------------------------------------------------------------------
# _placeholder_verdict factory
# ---------------------------------------------------------------------------


def test_placeholder_verdict_is_accept_with_zero_confidence():
    v = _placeholder_verdict("no LLM")
    assert isinstance(v, StageVerdict)
    assert v.feasible is True
    assert v.confidence == 0.0
    assert v.next_action == "accept"
    assert v.should_reoptimize is False
    assert "no LLM" in v.reason


def test_placeholder_verdict_returns_fresh_instance_per_call():
    a = _placeholder_verdict("A")
    b = _placeholder_verdict("B")
    assert a is not b
    assert a.reason == "A" and b.reason == "B"


# ---------------------------------------------------------------------------
# run_stage_plan with runtime=None (fast-path invariant): no judge call
# ---------------------------------------------------------------------------


def test_run_stage_plan_with_runtime_none_never_calls_judge(monkeypatch):
    _install_stubs(monkeypatch)
    judge_calls: list = []

    def _fail_if_called(**_kwargs):
        judge_calls.append(_kwargs)
        raise AssertionError("judge must NOT be called when runtime=None")

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=None,
        judge=_fail_if_called,
    )
    assert judge_calls == []
    assert len(results) == 1
    assert results[0].verdict is not None
    assert results[0].verdict.confidence == 0.0
    assert "no LLM configured" in results[0].verdict.reason


def test_run_stage_plan_with_judge_none_never_calls_judge(monkeypatch):
    """Passing runtime but judge=None should also skip; the guard is 'both
    or neither.' Prevents a partial-wiring bug from silently NOT judging."""
    _install_stubs(monkeypatch)

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=None,
    )
    assert results[0].verdict is not None
    assert results[0].verdict.next_action == "accept"


# ---------------------------------------------------------------------------
# run_stage_plan with a real judge callable populates StageResult.verdict
# ---------------------------------------------------------------------------


def test_run_stage_plan_populates_verdict_from_judge(monkeypatch):
    _install_stubs(monkeypatch)
    judge_calls: list = []

    def _fake_judge(**kwargs):
        judge_calls.append(kwargs)
        return StageVerdict(
            feasible=True,
            confidence=0.9,
            reason="β_x within 2% of target",
            should_reoptimize=False,
            next_action="accept",
        )

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_fake_judge,
    )

    assert len(judge_calls) == 1
    call = judge_calls[0]
    # Judge received: requirements, stage, stage_objectives, frozen_snapshot,
    # result, config, completion_client
    assert call["stage"].id == "stage-1"
    assert call["stage_objectives"] == typed
    assert call["frozen_snapshot"] == {}
    assert call["result"].status == "ok"
    assert call["config"].litellm_model == _stub_runtime().litellm_model

    assert results[0].verdict is not None
    assert results[0].verdict.confidence == 0.9
    assert results[0].verdict.reason == "β_x within 2% of target"


def test_run_stage_plan_judge_receives_frozen_snapshot_on_stage_2(monkeypatch):
    """After stage 1 freezes QF.k1_1_per_m2, the judge for stage 2 should
    see the frozen snapshot — proves the annotation happens BEFORE the
    freeze so a step-6 abort_plan verdict could veto without racing."""
    _install_stubs(monkeypatch)
    from agentic_accelerator_design.models import Sextupole

    # Two-stage plan: TwissMatch tunes QF, ChromaticityMatch tunes SF.
    lattice = LatticeDesign(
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
    from agentic_accelerator_design.objectives_transform import ChromaticityMatch

    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]

    call_snapshots: list[dict] = []

    def _fake_judge(**kwargs):
        call_snapshots.append(dict(kwargs["frozen_snapshot"]))
        return StageVerdict(
            feasible=True,
            confidence=0.8,
            reason="ok",
        )

    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        if call_i == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.7})
        return _stub_opt_result({"SF.k2_1_per_m3": 2.5})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)

    plan = derive_stage_plan(_reqs(), typed, lattice=lattice)
    run_stage_plan(
        plan,
        lattice,
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_fake_judge,
    )

    assert len(call_snapshots) == 2
    # Stage 1 judged with an empty frozen snapshot.
    assert call_snapshots[0] == {}
    # Stage 2 judged AFTER stage 1's freeze — QF's tuned value is present.
    assert call_snapshots[1] == {"QF.k1_1_per_m2": pytest.approx(1.7)}


# ---------------------------------------------------------------------------
# Fail-open on judge exception
# ---------------------------------------------------------------------------


def test_run_stage_plan_judge_exception_falls_open_with_placeholder(monkeypatch):
    _install_stubs(monkeypatch)

    def _boom_judge(**_kwargs):
        raise RuntimeError("LLM API 500")

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_boom_judge,
    )

    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].verdict is not None
    assert results[0].verdict.next_action == "accept"
    assert results[0].verdict.confidence == 0.0
    assert "LLM API 500" in results[0].verdict.reason


def test_run_stage_plan_judge_exception_reason_is_truncated(monkeypatch):
    """A judge raising a giant traceback shouldn't emit a StageVerdict that
    fails the 600-char reason validator. Cap is 400+ellipsis."""
    _install_stubs(monkeypatch)

    def _giant_judge(**_kwargs):
        raise RuntimeError("x" * 5000)

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_giant_judge,
    )
    assert len(results[0].verdict.reason) <= 600
    assert results[0].verdict.reason.endswith("...")


# ---------------------------------------------------------------------------
# stage_verdict SSE event
# ---------------------------------------------------------------------------


def test_run_stage_plan_emits_stage_verdict_event(monkeypatch):
    _install_stubs(monkeypatch)
    events: list[dict] = []

    def _judge(**_kwargs):
        return StageVerdict(feasible=True, confidence=0.7, reason="ok")

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
    )

    verdict_events = [e for e in events if e["event"] == "stage_verdict"]
    assert len(verdict_events) == 1
    ve = verdict_events[0]
    assert ve["stage_id"] == "stage-1"
    assert ve["payload"]["stage_id"] == "stage-1"
    assert ve["payload"]["verdict"]["confidence"] == 0.7
    # Verdict event lands BEFORE stage_done so a consumer can react to
    # the judgment before the "stage is fully done" marker fires.
    event_order = [e["event"] for e in events]
    verdict_idx = event_order.index("stage_verdict")
    done_idx = event_order.index("stage_done")
    assert verdict_idx < done_idx


def test_run_stage_plan_no_verdict_event_when_stage_failed(monkeypatch):
    """A stage that fails at optimize time doesn't get a verdict — the
    judge only annotates completed (status='ok') stages. This keeps step 5
    from second-guessing the optimizer's own error signaling."""
    from agentic_accelerator_design.models import OptimizationResult

    monkeypatch.setattr(
        orch_module,
        "run_optimization",
        lambda **_kwargs: OptimizationResult(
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
            error="diverged",
        ),
    )
    monkeypatch.setattr(orch_module, "simulate_design", _stub_simulate)
    events: list[dict] = []

    def _judge(**_kwargs):
        return StageVerdict(feasible=True, confidence=0.7, reason="ok")

    typed = [TwissMatch(beta_x_m=3.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
    )

    assert results[0].status == "failed"
    assert results[0].verdict is None
    verdict_events = [e for e in events if e["event"] == "stage_verdict"]
    assert verdict_events == []
