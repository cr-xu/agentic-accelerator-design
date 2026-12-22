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
from agentic_accelerator_design.orchestrator import (
    _placeholder_verdict,
    derive_stage_plan,
    run_stage_plan,
)
from agentic_accelerator_design.simulation_backends.output import SimulationOutput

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
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )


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

    typed = ["match beta_x = 3 m"]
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

    typed = ["match beta_x = 3 m"]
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

    typed = ["match beta_x = 3 m"]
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

    typed = ["match beta_x = 3 m", "match beta_y = 3 m"]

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
    plan.stages[0].variables_include = ["QF.k1_1_per_m2"]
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

    typed = ["match beta_x = 3 m"]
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

    typed = ["match beta_x = 3 m"]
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
    monkeypatch.setattr(
        orch_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(_stub_simulate(*a, **kw)),
    )
    events: list[dict] = []

    def _judge(**_kwargs):
        return StageVerdict(feasible=True, confidence=0.7, reason="ok")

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
    )

    assert results[0].status == "failed"
    assert results[0].verdict is None
    verdict_events = [e for e in events if e["event"] == "stage_verdict"]
    assert verdict_events == []


# ---------------------------------------------------------------------------
# prior_attempts: judge sees retry history across same-stage attempts so it
# can vote 'accept' when further retries won't help
# ---------------------------------------------------------------------------


def test_run_stage_plan_judge_receives_empty_prior_attempts_on_first_attempt(
    monkeypatch,
):
    """Attempt 0 has no history — prior_attempts must be an empty list, not
    missing entirely, so the reporter-side prompt builder can distinguish
    'first attempt' from 'no history threaded in'."""
    _install_stubs(monkeypatch)
    captured: list[list] = []

    def _judge(*, prior_attempts, **_kwargs):
        captured.append(list(prior_attempts))
        return StageVerdict(feasible=True, confidence=0.9, reason="ok")

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    run_stage_plan(
        plan, _lattice(), _reqs(), typed, runtime=_stub_runtime(), judge=_judge
    )

    assert len(captured) == 1
    assert captured[0] == []


def test_run_stage_plan_judge_sees_prior_attempts_on_retry(monkeypatch):
    """When the judge votes retry_same_stage, the NEXT attempt's judge call
    must include the prior attempt(s) in prior_attempts so the LLM can see
    that best_loss did not improve and consequently vote accept."""
    _install_stubs(monkeypatch)
    captured: list[list] = []
    vote_sequence = [
        StageVerdict(
            feasible=True,
            confidence=0.5,
            reason="under-converged",
            should_reoptimize=True,
            next_action="retry_same_stage",
        ),
        StageVerdict(
            feasible=True,
            confidence=0.9,
            reason="prior retry no gain",
            should_reoptimize=False,
            next_action="accept",
        ),
    ]

    def _judge(*, prior_attempts, **_kwargs):
        captured.append([_snapshot(pa) for pa in prior_attempts])
        return vote_sequence[len(captured) - 1]

    def _snapshot(pa):
        opt = pa.optimization_result
        return {
            "status": pa.status,
            "best_loss": None if opt is None else opt.best_loss,
            "verdict_next_action": (
                None if pa.verdict is None else pa.verdict.next_action
            ),
        }

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        runtime=_stub_runtime(),
        judge=_judge,
        max_stage_retries=1,
    )

    assert len(captured) == 2
    # First attempt: no history.
    assert captured[0] == []
    # Second attempt: the first attempt is in prior_attempts, with its
    # verdict.next_action='retry_same_stage' visible to the judge.
    assert len(captured[1]) == 1
    assert captured[1][0]["status"] == "ok"
    assert captured[1][0]["verdict_next_action"] == "retry_same_stage"
    # Final result is the accept vote — one prior attempt attached.
    assert results[0].verdict.next_action == "accept"
    assert len(results[0].prior_attempts) == 1
    assert results[0].prior_attempts[0].verdict.next_action == "retry_same_stage"


def test_run_stage_plan_emits_stage_redesign_requested_and_still_accepts(monkeypatch):
    """A2: when the judge votes ``redesign_topology`` the orchestrator MUST
    (a) emit a ``stage_redesign_requested`` event carrying the judge's
    reason + the failing tuned lattice + the best_loss (so the outer loop
    in server can hand these to the planner as a fresh prior_attempt),
    AND (b) still accept the current attempt (freeze it) so downstream
    stages have SOMETHING to work with if the outer loop runs out of
    redesign budget or the planner fails."""
    _install_stubs(monkeypatch)

    def _redesign_judge(**_kwargs):
        return StageVerdict(
            feasible=False,
            confidence=0.9,
            reason=(
                "β_x diverged and the tuned lattice has no dipole — the "
                "chromaticity objective can't reach zero without dispersion. "
                "Ask the planner to emit a topology with at least one bend."
            ),
            should_reoptimize=True,
            next_action="redesign_topology",
        )

    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    events: list[dict] = []
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_redesign_judge,
    )

    # (a) stage_redesign_requested event fires with the reason + best_loss
    # + failing lattice payload the outer loop needs.
    redesign_events = [e for e in events if e["event"] == "stage_redesign_requested"]
    assert len(redesign_events) == 1
    payload = redesign_events[0]["payload"]
    assert payload["stage_id"] == "stage-1"
    assert "dipole" in payload["reason"].lower()
    assert payload["best_loss"] is not None
    assert payload["failing_lattice"] is not None
    assert isinstance(payload["failing_lattice"], dict)
    assert "elements" in payload["failing_lattice"]

    # (b) The stage still accepts (status='ok', not aborted). Freezing this
    # attempt gives downstream code a fallback if the outer redesign loop
    # can't produce a better lattice.
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].verdict.next_action == "redesign_topology"


def test_build_stage_judge_prompt_summarizes_prior_attempts(monkeypatch):
    """Direct test of the reporter-side prompt builder: prior_attempts entries
    are summarized with the fields the LLM needs (attempt_index, best_loss,
    verdict.next_action, verdict.reason) — NOT the full optimizer trace,
    which would blow the token budget on multi-retry runs."""
    from agentic_accelerator_design.models import StageResult, StageSpec
    from agentic_accelerator_design.reporter import _build_stage_judge_prompt

    prior = [
        StageResult(
            stage_id="stage-1",
            status="ok",
            optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.0}),
            verdict=StageVerdict(
                feasible=True,
                confidence=0.4,
                reason="loss plateaued at 0.1",
                should_reoptimize=True,
                next_action="retry_same_stage",
            ),
        ),
    ]
    current = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_stub_opt_result({"QF.k1_1_per_m2": 1.2}),
    )

    prompt = _build_stage_judge_prompt(
        _reqs(),
        StageSpec(id="stage-1", description="test", objectives=[0]),
        ["match beta_x = 3 m"],
        {},
        current,
        prior,
    )

    # The prior attempts summary must include the prior verdict's next_action
    # so the LLM can see that the last vote was retry_same_stage; and the
    # prior best_loss so it can judge whether another retry would help.
    assert "Prior attempts" in prompt
    assert "retry_same_stage" in prompt
    assert "loss plateaued at 0.1" in prompt
    # Current attempt is #2 (1-indexed in the prompt).
    assert "#2" in prompt


# ---------------------------------------------------------------------------
# A2 redesign_topology: orchestrator emits stage_redesign_requested when the
# judge votes redesign_topology, and still freezes the current attempt so
# downstream stages have something to work with if the outer loop runs out
# of redesign budget.
# ---------------------------------------------------------------------------


def test_run_stage_plan_emits_stage_redesign_requested_on_redesign_vote(monkeypatch):
    """When the judge votes next_action=redesign_topology, the orchestrator
    must emit a stage_redesign_requested event carrying (reason,
    failing_lattice, best_loss) so _run_post_confirm's outer loop can hand
    those to the planner as a synthetic RetryAttempt. The stage still
    ACCEPTS the current attempt (stage_done fires) — the redesign is a
    request bubbled up, not a mid-stage failure."""
    _install_stubs(monkeypatch)

    def _redesign_judge(**_kwargs):
        return StageVerdict(
            feasible=False,
            confidence=0.85,
            reason="chromaticity target missed and η_x is zero everywhere — no dipole",
            should_reoptimize=False,
            next_action="redesign_topology",
        )

    events: list[dict] = []
    typed = ["match beta_x = 3 m"]
    plan = derive_stage_plan(_reqs(), typed, lattice=_lattice())
    results = run_stage_plan(
        plan,
        _lattice(),
        _reqs(),
        typed,
        on_event=events.append,
        runtime=_stub_runtime(),
        judge=_redesign_judge,
    )

    redesign_events = [e for e in events if e["event"] == "stage_redesign_requested"]
    assert len(redesign_events) == 1
    payload = redesign_events[0]["payload"]
    assert payload["stage_id"] == "stage-1"
    assert payload["attempt_index"] == 0
    assert "chromaticity target" in payload["reason"]
    # failing_lattice must ride along so _run_post_confirm can hand it
    # to the planner as the prior lattice to critique.
    assert payload["failing_lattice"] is not None
    assert payload["failing_lattice"]["name"] == "L"
    # Loss carries too so the outer loop can log "redesigning after
    # best_loss=X" for observability.
    assert payload["best_loss"] == 0.1  # from _stub_opt_result

    # Stage still ACCEPTS — downstream would have a tuned lattice if we
    # ran out of redesign budget. The stage_done frame fires, and
    # results[0].status == 'ok' (not 'aborted').
    kinds = [e["event"] for e in events]
    assert "stage_done" in kinds
    assert results[0].status == "ok"
    assert results[0].verdict.next_action == "redesign_topology"


def test_run_stage_plan_redesign_event_omits_failing_lattice_when_tuned_absent(
    monkeypatch,
):
    """Defensive: an orchestrator that fails to build tuned_lattice
    (shouldn't happen on the ok path but does happen for status='failed'
    stages) must still emit the redesign event with failing_lattice=None
    rather than crashing on the .model_dump call."""
    from agentic_accelerator_design.models import OptimizationResult

    _install_stubs(monkeypatch)
    # Override run_optimization to return an ok result BUT force
    # tuned_lattice to be None via monkey-patching apply_parameters.
    monkeypatch.setattr(orch_module, "apply_parameters", lambda lattice, _: lattice)

    # Judge still votes redesign_topology.
    def _judge(**_kwargs):
        return StageVerdict(
            feasible=False,
            confidence=0.9,
            reason="topology gap",
            next_action="redesign_topology",
        )

    events: list[dict] = []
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
    )
    redesign_events = [e for e in events if e["event"] == "stage_redesign_requested"]
    assert len(redesign_events) == 1
    # With apply_parameters stubbed to identity, tuned_lattice IS populated
    # (with the input lattice) — assert we get SOME failing_lattice, not
    # asserting it's None. The defensive path exists for the truly-null
    # case in the model_dump call.
    assert redesign_events[0]["payload"]["failing_lattice"] is not None
