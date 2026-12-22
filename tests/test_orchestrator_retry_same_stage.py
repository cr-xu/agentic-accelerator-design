"""Step-6 commit 2: retry_same_stage verdict re-runs the stage from a new
seed, capped at max_stage_retries. Prior attempts land on
StageResult.prior_attempts; only the winning attempt is frozen; single-
attempt runs stay byte-identical to pre-step-6."""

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
    SimulationResult,
    StageResult,
    StageVerdict,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.orchestrator import (
    _dump_stage_result,
    derive_stage_plan,
    run_stage_plan,
)
from agentic_accelerator_design.simulation_backends.output import SimulationOutput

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
        ],
    )


def _reqs() -> ParsedRequirements:
    return ParsedRequirements(
        goal="retry-test",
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


def _stub_opt_result(
    best_params: dict[str, float], best_loss: float = 0.1
) -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=1.0,
        best_loss=best_loss,
        objective_names=["loss"],
        initial_losses={"loss": 1.0},
        best_losses={"loss": best_loss},
        pareto_front=[],
        recommended_point_index=None,
        best_params=dict(best_params),
        iterations=[
            OptimizationIteration(
                i=0,
                params=best_params,
                loss=best_loss,
                losses={"loss": best_loss},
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


# ---------------------------------------------------------------------------
# Retry: happy path — retry once, second attempt accepted
# ---------------------------------------------------------------------------


def test_retry_same_stage_then_accept_records_prior_attempt(monkeypatch):
    events: list[dict] = []
    seeds_seen: list[int] = []
    call_i = 0

    def _fake_run_opt(**kwargs):
        nonlocal call_i
        call_i += 1
        seeds_seen.append(kwargs["seed"])
        if call_i == 1:
            return _stub_opt_result({"QF.k1_1_per_m2": 1.4}, best_loss=0.8)
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7}, best_loss=0.05)

    judge_i = 0

    def _judge(**_kwargs):
        nonlocal judge_i
        judge_i += 1
        if judge_i == 1:
            return StageVerdict(
                feasible=True,
                confidence=0.5,
                reason="loss trace not plateaued",
                should_reoptimize=True,
                next_action="retry_same_stage",
            )
        return StageVerdict(feasible=True, confidence=0.9, reason="ok now")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
        seed=42,
        max_stage_retries=2,
    )

    # Ran twice; first attempt lives on prior_attempts, second is the winner.
    assert call_i == 2
    assert seeds_seen == [42, 42 + 1000]  # attempt_index seed derivation
    assert len(results) == 1
    winner = results[0]
    assert winner.status == "ok"
    assert winner.optimization_result.best_loss == 0.05
    assert winner.verdict.next_action == "accept"
    assert len(winner.prior_attempts) == 1
    assert winner.prior_attempts[0].optimization_result.best_loss == 0.8
    assert winner.prior_attempts[0].verdict.next_action == "retry_same_stage"
    # Non-nesting invariant: the prior attempt itself has no prior_attempts.
    assert winner.prior_attempts[0].prior_attempts == []

    # Event ordering: stage_started → iter/verdict → stage_retry_attempting
    #                 → iter/verdict → stage_done. stage_aborted absent.
    kinds = [e["event"] for e in events]
    assert "stage_retry_attempting" in kinds
    assert kinds.count("stage_verdict") == 2  # one per attempt
    assert kinds.count("stage_done") == 1
    assert "stage_aborted" not in kinds

    retry_evt = next(e for e in events if e["event"] == "stage_retry_attempting")
    assert retry_evt["payload"]["attempt"] == 2  # 1-based next attempt
    assert retry_evt["payload"]["max_attempts"] == 3
    assert retry_evt["payload"]["prior_loss"] == 0.8

    # Per-attempt stage_verdict frames carry attempt_index.
    verdict_evts = [e for e in events if e["event"] == "stage_verdict"]
    assert verdict_evts[0]["payload"]["attempt_index"] == 0
    assert verdict_evts[1]["payload"]["attempt_index"] == 1


# ---------------------------------------------------------------------------
# Retry cap: judge keeps voting retry, orchestrator gives up gracefully
# ---------------------------------------------------------------------------


def test_retry_same_stage_hits_cap_then_accepts_last_attempt(monkeypatch):
    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        return _stub_opt_result({"QF.k1_1_per_m2": 1.5}, best_loss=0.5)

    def _judge(**_kwargs):
        return StageVerdict(
            feasible=True,
            confidence=0.4,
            reason="still not great",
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
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=2,
    )
    # Cap is 2 retries → 3 total attempts.
    assert call_i == 3
    assert len(results) == 1
    winner = results[0]
    # Loop exits by falling through the retry_same_stage branch after
    # attempt_index==max_stage_retries; the "last" attempt is accepted
    # as-is, its verdict field still reads retry_same_stage.
    assert winner.status == "ok"
    assert winner.verdict.next_action == "retry_same_stage"
    assert len(winner.prior_attempts) == 2


# ---------------------------------------------------------------------------
# Retry then abort: aborted stage carries the prior attempts
# ---------------------------------------------------------------------------


def test_retry_then_abort_populates_prior_attempts_on_aborted_stage(monkeypatch):
    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.4}, best_loss=0.9)

    judge_i = 0

    def _judge(**_kwargs):
        nonlocal judge_i
        judge_i += 1
        if judge_i == 1:
            return StageVerdict(
                feasible=True,
                confidence=0.5,
                reason="retry",
                next_action="retry_same_stage",
            )
        return StageVerdict(
            feasible=False,
            confidence=0.9,
            reason="retry didn't help; abandoning plan",
            next_action="abort_plan",
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=2,
    )
    assert len(results) == 1
    aborted = results[0]
    assert aborted.status == "aborted"
    assert aborted.verdict.next_action == "abort_plan"
    assert len(aborted.prior_attempts) == 1
    assert aborted.prior_attempts[0].verdict.next_action == "retry_same_stage"


# ---------------------------------------------------------------------------
# Byte-parity: single-attempt runs produce identical result.json / SSE
# ---------------------------------------------------------------------------


def test_single_attempt_result_json_omits_prior_attempts_key(monkeypatch):
    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7})

    def _accept_judge(**_kwargs):
        return StageVerdict(feasible=True, confidence=0.9, reason="ok")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_accept_judge,
        max_stage_retries=2,
    )
    # No retry fired; the winner's prior_attempts list is empty; the
    # serialized shape drops the key entirely so single-attempt
    # result.json files stay byte-identical to pre-step-6.
    assert results[0].prior_attempts == []
    payload = _dump_stage_result(results[0])
    assert "prior_attempts" not in payload


def test_dump_stage_result_prunes_prior_attempts_to_lean_shape():
    """When prior_attempts is populated, the serialized SSE/artifact
    payload replaces each nested StageResult with a lean summary so the
    on-disk / on-wire size stays bounded."""
    prior = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.0}, best_loss=0.5),
        tuned_lattice=_lattice(),
        simulation_result=_stub_simulate(),
        verdict=StageVerdict(
            feasible=True,
            confidence=0.5,
            reason="not quite",
            next_action="retry_same_stage",
        ),
    )
    winner = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.7}, best_loss=0.05),
        tuned_lattice=_lattice(),
        simulation_result=_stub_simulate(),
        verdict=StageVerdict(feasible=True, confidence=0.9, reason="ok now"),
        prior_attempts=[prior],
    )
    payload = _dump_stage_result(winner)
    assert isinstance(payload["prior_attempts"], list)
    assert len(payload["prior_attempts"]) == 1
    lean = payload["prior_attempts"][0]
    # Lean shape: attempt_index + best_loss + verdict.{next_action,reason}
    assert set(lean.keys()) == {"attempt_index", "best_loss", "verdict"}
    assert lean["attempt_index"] == 0
    assert lean["best_loss"] == 0.5
    assert lean["verdict"] == {
        "next_action": "retry_same_stage",
        "reason": "not quite",
    }
    # Full StageResult metadata (problem, tuned_lattice) is NOT included
    # in the lean shape.
    assert "tuned_lattice" not in lean
    assert "problem" not in lean


# ---------------------------------------------------------------------------
# Retry cap = 0 (default / test mode) disables the retry loop entirely
# ---------------------------------------------------------------------------


def test_max_stage_retries_zero_never_retries_even_if_judge_votes_retry(monkeypatch):
    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        return _stub_opt_result({"QF.k1_1_per_m2": 1.4}, best_loss=0.8)

    def _judge(**_kwargs):
        return StageVerdict(
            feasible=True,
            confidence=0.5,
            reason="retry please",
            next_action="retry_same_stage",
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=0,
    )
    assert call_i == 1
    assert len(results) == 1
    assert results[0].verdict.next_action == "retry_same_stage"
    assert results[0].prior_attempts == []


# ---------------------------------------------------------------------------
# Fast path: runtime=None → no judge → no retries regardless of cap
# ---------------------------------------------------------------------------


def test_fast_path_runtime_none_never_retries(monkeypatch):
    call_i = 0

    def _fake_run_opt(**_kwargs):
        nonlocal call_i
        call_i += 1
        return _stub_opt_result({"QF.k1_1_per_m2": 1.7})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=None,
        judge=None,
        max_stage_retries=2,
    )
    # No judge → placeholder verdict has next_action="accept" → loop exits
    # after attempt 0.
    assert call_i == 1
    assert results[0].verdict.next_action == "accept"
    assert results[0].prior_attempts == []


# ---------------------------------------------------------------------------
# Non-nesting model validator
# ---------------------------------------------------------------------------


def test_stage_result_rejects_nested_prior_attempts():
    """A prior_attempts entry may not itself have non-empty
    prior_attempts. Enforced by _validate_prior_attempts_not_nested so a
    future refactor can't accidentally start branching the retry tree."""
    import pytest
    from pydantic import ValidationError

    inner = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.0}),
        tuned_lattice=_lattice(),
        simulation_result=_stub_simulate(),
    )
    middle = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.2}),
        tuned_lattice=_lattice(),
        simulation_result=_stub_simulate(),
        prior_attempts=[inner],
    )
    with pytest.raises(ValidationError) as exc:
        StageResult(
            stage_id="stage-1",
            status="ok",
            optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.4}),
            tuned_lattice=_lattice(),
            simulation_result=_stub_simulate(),
            prior_attempts=[middle],
        )
    assert "one level deep" in str(exc.value)


# ---------------------------------------------------------------------------
# run_config: per-mode max_stage_retries table
# ---------------------------------------------------------------------------


def test_max_stage_retries_test_mode_is_zero():
    from agentic_accelerator_design.run_config import RunConfig, max_stage_retries

    assert max_stage_retries(RunConfig(mode="test")) == 0


def test_max_stage_retries_dev_and_prod_default_to_two():
    from agentic_accelerator_design.run_config import RunConfig, max_stage_retries

    assert max_stage_retries(RunConfig(mode="dev")) == 2
    assert max_stage_retries(RunConfig(mode="prod")) == 2


# ---------------------------------------------------------------------------
# SSE payload shape for the retry event (consumed by the frontend in commit 3)
# ---------------------------------------------------------------------------


def test_stage_done_result_carries_lean_prior_attempts_on_wire(monkeypatch):
    """The stage_done SSE frame's result.prior_attempts must be the
    pruned shape (attempt_index, best_loss, verdict summary) — NOT the
    full nested StageResult tree. Frontend renderAttemptRow reads exactly
    those three keys."""
    events: list[dict] = []
    judge_i = 0

    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.4}, best_loss=0.5)

    def _judge(**_kwargs):
        nonlocal judge_i
        judge_i += 1
        if judge_i == 1:
            return StageVerdict(
                feasible=True,
                confidence=0.5,
                reason="under-converged",
                next_action="retry_same_stage",
            )
        return StageVerdict(feasible=True, confidence=0.9, reason="ok")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=2,
    )
    done_evt = next(e for e in events if e["event"] == "stage_done")
    result = done_evt["payload"]["result"]
    assert isinstance(result["prior_attempts"], list)
    assert len(result["prior_attempts"]) == 1
    lean = result["prior_attempts"][0]
    assert set(lean.keys()) == {"attempt_index", "best_loss", "verdict"}
    # Full nested StageResult fields must NOT leak through — that would
    # bloat SSE and disagree with the lean-shape contract the frontend
    # relies on.
    assert "tuned_lattice" not in lean
    assert "optimization_result" not in lean


def test_stage_retry_attempting_event_payload_shape(monkeypatch):
    events: list[dict] = []

    def _fake_run_opt(**_kwargs):
        return _stub_opt_result({"QF.k1_1_per_m2": 1.4}, best_loss=0.87)

    judge_i = 0

    def _judge(**_kwargs):
        nonlocal judge_i
        judge_i += 1
        if judge_i == 1:
            return StageVerdict(
                feasible=True,
                confidence=0.5,
                reason="retry",
                next_action="retry_same_stage",
            )
        return StageVerdict(feasible=True, confidence=0.9, reason="ok")

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=2,
    )
    retry_evt = next(e for e in events if e["event"] == "stage_retry_attempting")
    # Frontend consumes exactly these three fields (stage_id lives on the
    # envelope, not the payload).
    assert set(retry_evt["payload"].keys()) == {
        "stage_id",
        "attempt",
        "max_attempts",
        "prior_loss",
    }
    assert retry_evt["payload"]["attempt"] == 2
    assert retry_evt["payload"]["max_attempts"] == 3
    assert retry_evt["payload"]["prior_loss"] == 0.87
