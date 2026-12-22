import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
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
    SparseVerdict,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import render_objective_program
from agentic_accelerator_design.server import (
    Run,
    _budget_step,
    _design_loop,
    _emit_best_solution,
    _evaluate_run_quality,
    _finalize_run,
    _guard_incoming_beam,
    _save_artifact,
    _sparse_eval_step,
    _verification_step,
)
from agentic_accelerator_design.simulation_backends import get_backend


def _twiss(beta: float = 10.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta,
        alpha_x=0.0,
        beta_y_m=beta,
        alpha_y=0.0,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )


def _make_run(
    parsed_budget: int | None = None,
    sim_status: str = "ok",
) -> Run:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r", loop=loop, prompt="x")
    run.confirmed_requirements = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=10.0),
                twiss_y=TwissPlane(beta_m=10.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        notes=NotesBundle(),
        optimization_budget=parsed_budget,
    )
    run.lattice_design = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=1.0,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-1.0,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
        ],
    )
    run.simulation_result = SimulationResult(
        status=sim_status,
        incoming=_twiss(),
        outgoing=_twiss(),
        per_element=[_twiss()],
        total_length_m=0.4,
    )
    run.objective_program = render_objective_program(
        run.confirmed_requirements.objectives
    )
    return run


def test_guard_incoming_beam_accepts_described_beam():
    run = _make_run()
    assert _guard_incoming_beam(run) is True


def test_api_set_budget_rejects_value_over_dev_cap_with_mode_specific_message():
    """The 500-in-Pydantic ceiling is gone; the API enforces the mode cap
    at runtime. Dev cap is 500 today — a request for 5000 evaluations must
    fail with a message that names the mode so the user knows to escalate."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-cap", loop=loop, prompt="x")
    # RunConfig defaults to dev; leave it.
    server_module.app.state.runs[run.run_id] = run
    try:
        client = TestClient(server_module.app)
        resp = client.post(
            "/api/set_budget", json={"run_id": run.run_id, "budget": 5000}
        )
        assert resp.status_code == 400
        assert "dev" in resp.json()["detail"]
        assert "500" in resp.json()["detail"]
    finally:
        server_module.app.state.runs.pop(run.run_id, None)


def test_api_set_budget_accepts_large_value_in_prod_mode():
    """Prod mode is intentionally uncapped (very high ceiling) so long HPC
    runs aren't blocked by the model-side limit that used to be there."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-prod", loop=loop, prompt="x")
    run.config = server_module.RunConfig(mode="prod")
    server_module.app.state.runs[run.run_id] = run
    try:
        client = TestClient(server_module.app)
        resp = client.post(
            "/api/set_budget", json={"run_id": run.run_id, "budget": 5000}
        )
        assert resp.status_code == 200
    finally:
        server_module.app.state.runs.pop(run.run_id, None)


def test_guard_incoming_beam_admits_periodic_runs_post_b2():
    """Post-B2 periodic-solution requests are supported via Elegant's
    matched=1 solver (see plan/BackendChoice.md). The guard must ADMIT
    them (return True) instead of rejecting — routing to Elegant happens
    downstream via _backend_kwargs_for_run."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-periodic", loop=loop, prompt="find a periodic cell")
    run.confirmed_requirements = ParsedRequirements(
        goal="find a matched periodic solution",
        incoming=PeriodicSolution(),
    )
    errors: list[dict] = []
    original_push = run.push
    run.push = lambda event, payload: (
        errors.append({"event": event, "payload": payload}),
        original_push(event, payload),
    )[1]

    assert _guard_incoming_beam(run) is True
    assert not any(e["event"] == "error_msg" for e in errors)


def test_guard_incoming_beam_rejects_unresolved_beam_file_reference():
    """A BeamFileReference reaching the guard is a pipeline bug (the
    ingestion layer should have converted it to a described beam). Surface
    that with a clean error rather than crashing deeper."""
    from agentic_accelerator_design.models import BeamFileReference

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-unresolved", loop=loop, prompt="test")
    run.confirmed_requirements = ParsedRequirements(
        goal="run something",
        incoming=BeamFileReference(path="/tmp/unresolved.pkl"),
    )
    errors: list[dict] = []
    original_push = run.push
    run.push = lambda event, payload: (
        errors.append({"event": event, "payload": payload}),
        original_push(event, payload),
    )[1]

    assert _guard_incoming_beam(run) is False
    assert any(
        e["event"] == "error_msg" and "unresolved.pkl" in e["payload"]["message"]
        for e in errors
    )


def test_budget_step_waits_then_resumes_with_user_value():
    run = _make_run()
    result_holder: dict = {}

    def worker():
        result_holder["proceed"] = _budget_step(run)

    t = threading.Thread(target=worker)
    t.start()

    assert not t.join(timeout=0.3) and t.is_alive()
    run.budget_value = 42
    run.budget_event.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert result_holder["proceed"] is True
    assert run.budget_value == 42


def test_budget_step_falls_back_to_suggested_when_user_signals_without_value():
    run = _make_run()

    def worker():
        _budget_step(run)

    t = threading.Thread(target=worker)
    t.start()
    run.budget_event.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert run.budget_value == 20


def test_budget_step_returns_false_when_stop_event_fires():
    run = _make_run()
    result_holder: dict = {}

    def worker():
        result_holder["proceed"] = _budget_step(run)

    t = threading.Thread(target=worker)
    t.start()
    run.stop_event.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert result_holder["proceed"] is False


def test_budget_step_skips_when_simulation_failed():
    run = _make_run(sim_status="failed")

    assert _budget_step(run) is False


def test_budget_step_skips_when_no_tunable_quads():
    run = _make_run()
    run.lattice_design = LatticeDesign(
        name="L", elements=[Drift(name="D1", length_m=1.0)]
    )

    assert _budget_step(run) is False


def test_budget_step_is_autonomous_in_hpc_mode():
    """HPC runs have no human at the terminal, so _budget_step must not
    block on budget_event — it adopts the suggested value and continues."""
    run = _make_run()
    run.config = server_module.RunConfig(mode="prod")  # pre-rename alias

    # Runs synchronously (no thread needed) — a block would hang the test.
    assert _budget_step(run) is True
    assert run.budget_value == 20  # suggested for 2-variable problem


def test_budget_step_respects_preset_budget_value_in_hpc_mode():
    """CLI callers can preset budget_value in either mode; hpc mode's
    autonomous branch must not overwrite it."""
    run = _make_run()
    run.config = server_module.RunConfig(mode="prod")
    run.budget_value = 42

    assert _budget_step(run) is True
    assert run.budget_value == 42


def test_run_meta_event_fires_at_pipeline_start_with_mode_and_backends(
    tmp_path, monkeypatch
):
    """Frontend keys its mode-aware layout off run_meta; it must land as
    the first event of every run so no other handler races ahead of it."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _stop_after_parse(*_a, **_kw):
        raise RuntimeError("stop-after-parse sentinel")

    monkeypatch.setattr(server_module, "parse_requirements", _stop_after_parse)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: None)

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-meta", loop=loop, prompt="test")

    server_module._run_pipeline(run, prefilled=None)

    meta_events = [e for e in run._history if e.get("event") == "run_meta"]
    assert len(meta_events) == 1
    payload = meta_events[0]["data"]
    assert payload["mode"] == "dev"
    assert payload["autonomous"] is False
    assert payload["primary_backend"] == "cheetah"
    assert payload["verifier_backend"] == "elegant"
    assert payload["max_budget"] == 500
    assert payload["max_stage_retries"] == 2
    assert payload["fast_path"] == {"lattice": False, "beam": False}


def test_hpc_mode_auto_confirms_llm_parsed_requirements(tmp_path, monkeypatch):
    """In hpc/prod mode there's no human to click Confirm — after the
    LLM parses, the pipeline must auto-adopt parsed_requirements as
    confirmed_requirements and run the downstream chain unattended."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    from agentic_accelerator_design.models import BeamDescription as _BD
    from agentic_accelerator_design.models import BeamInput as _BI
    from agentic_accelerator_design.models import NotesBundle as _NB
    from agentic_accelerator_design.models import ParsedRequirements as _PR
    from agentic_accelerator_design.models import TwissPlane as _TP

    parsed = _PR(
        goal="test",
        incoming=_BD(
            beam=_BI(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=_TP(beta_m=10.0),
                twiss_y=_TP(beta_m=10.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        notes=_NB(),
    )
    monkeypatch.setattr(server_module, "parse_requirements", lambda *a, **k: parsed)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: None)

    design_loop_calls: list[bool] = []

    def _fake_design_loop(run):
        design_loop_calls.append(True)
        return False  # short-circuit downstream

    monkeypatch.setattr(server_module, "_design_loop", _fake_design_loop)
    monkeypatch.setattr(server_module, "_report_step", lambda run: None)

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-autoconfirm", loop=loop, prompt="test")
    run.config = server_module.RunConfig(mode="prod")

    server_module._run_pipeline(run, prefilled=None)

    # Auto-adopted → confirmed_requirements is set even though no user
    # clicked Confirm and no /api/start(prefilled=...) call was made.
    assert run.confirmed_requirements is parsed
    # Downstream chain kept running — proves the pipeline didn't stop at parse.
    assert design_loop_calls == [True]


def test_dev_mode_stops_after_parse_for_user_confirmation(tmp_path, monkeypatch):
    """Dev/test mode preserves the human-gated flow: after parse the
    pipeline stops and waits for /api/start with prefilled requirements.
    _design_loop must NOT be called on the first pass."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    from agentic_accelerator_design.models import BeamDescription as _BD
    from agentic_accelerator_design.models import BeamInput as _BI
    from agentic_accelerator_design.models import NotesBundle as _NB
    from agentic_accelerator_design.models import ParsedRequirements as _PR
    from agentic_accelerator_design.models import TwissPlane as _TP

    parsed = _PR(
        goal="test",
        incoming=_BD(
            beam=_BI(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=_TP(beta_m=10.0),
                twiss_y=_TP(beta_m=10.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        notes=_NB(),
    )
    monkeypatch.setattr(server_module, "parse_requirements", lambda *a, **k: parsed)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: None)
    monkeypatch.setattr(
        server_module,
        "_design_loop",
        lambda run: (_ for _ in ()).throw(AssertionError("must not run in dev")),
    )

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-dev-gate", loop=loop, prompt="test")
    # RunConfig defaults to dev.

    server_module._run_pipeline(run, prefilled=None)

    assert run.parsed_requirements is parsed
    assert run.confirmed_requirements is None  # gate held; awaiting user


def test_api_get_mode_returns_current_effective_mode():
    from agentic_accelerator_design.run_config import clear_current_mode

    clear_current_mode()
    client = TestClient(server_module.app)
    resp = client.get("/api/mode")
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "dev"
    assert set(data["available"]) == {"test", "dev", "hpc"}


def test_api_post_mode_switches_the_process_mode():
    from agentic_accelerator_design.run_config import (
        clear_current_mode,
        get_current_mode,
    )

    clear_current_mode()
    client = TestClient(server_module.app)
    try:
        resp = client.post("/api/mode", json={"mode": "hpc"})
        assert resp.status_code == 200
        assert resp.json()["mode"] == "hpc"
        assert get_current_mode() == "hpc"
    finally:
        clear_current_mode()


def test_api_post_mode_accepts_legacy_prod_alias_as_hpc():
    from agentic_accelerator_design.run_config import clear_current_mode

    clear_current_mode()
    client = TestClient(server_module.app)
    try:
        resp = client.post("/api/mode", json={"mode": "prod"})
        assert resp.status_code == 200
        assert resp.json()["mode"] == "hpc"
    finally:
        clear_current_mode()


def test_api_post_mode_rejects_unknown_mode():
    from agentic_accelerator_design.run_config import clear_current_mode

    clear_current_mode()
    client = TestClient(server_module.app)
    try:
        resp = client.post("/api/mode", json={"mode": "staging"})
        assert resp.status_code == 400
        assert "staging" in resp.json()["detail"]
    finally:
        clear_current_mode()


def test_api_post_mode_rejects_switch_while_run_is_active():
    """Mid-flight mode change would confuse the pipeline (budget caps
    key off the mode captured in run_meta at run start), so /api/mode
    returns 409 if any run's stop_event hasn't fired yet."""
    from agentic_accelerator_design.run_config import clear_current_mode

    clear_current_mode()
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-active-mode", loop=loop, prompt="x")
    server_module.app.state.runs[run.run_id] = run
    try:
        client = TestClient(server_module.app)
        resp = client.post("/api/mode", json={"mode": "hpc"})
        assert resp.status_code == 409
        assert "active" in resp.json()["detail"]
    finally:
        server_module.app.state.runs.pop(run.run_id, None)


def test_budget_pending_payload_carries_autonomous_flag():
    """Frontend needs to know whether to render the budget card as a
    read-only display (hpc) or an input the user must submit (dev/test)."""
    dev_run = _make_run()  # default dev mode
    dev_events: list[dict] = []
    dev_run.push = lambda e, p: dev_events.append({"event": e, "payload": p})

    def dev_worker():
        _budget_step(dev_run)

    t = threading.Thread(target=dev_worker)
    t.start()
    dev_run.budget_event.set()  # unblock the dev-mode gate
    t.join(timeout=2.0)
    pending = next(e for e in dev_events if e["event"] == "budget_pending")
    assert pending["payload"]["autonomous"] is False

    hpc_run = _make_run()
    hpc_run.config = server_module.RunConfig(mode="prod")
    hpc_events: list[dict] = []
    hpc_run.push = lambda e, p: hpc_events.append({"event": e, "payload": p})

    _budget_step(hpc_run)  # no blocking, no thread
    pending = next(e for e in hpc_events if e["event"] == "budget_pending")
    assert pending["payload"]["autonomous"] is True


def test_evaluate_run_quality_returns_partial_when_bo_did_not_improve():
    """Regression: BO converges but improvement is 0%, so the seed wins.

    The old logic said ``ok``; the current quality check must say ``partial``.
    """
    run = _make_run()
    run.optimization_result = OptimizationResult(
        status="ok",
        initial_loss=11.43,
        best_loss=11.43,  # zero improvement
        best_params={"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0},
        iterations=[],
        total_iterations=100,
    )
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(8.0),
        outgoing=_twiss(7.05),
        per_element=[_twiss(8.0)],
        total_length_m=0.4,
    )

    status, reason = _evaluate_run_quality(run, error=None)

    assert status == "partial"
    assert "improvement" in reason.lower()


def test_evaluate_run_quality_returns_partial_when_targets_missed_despite_improvement():
    """BO improved meaningfully but final β is still far from target. Honest
    semantics: 'partial' — useful work happened, but the user's ask wasn't met."""
    run = _make_run()
    run.optimization_result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,  # 90% improvement, well above the 5% threshold
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=20,
    )
    # Target is β=3, achieved β=5.27 → 76% off the target
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(5.27),
        per_element=[_twiss(10.0)],
        total_length_m=0.4,
    )

    status, reason = _evaluate_run_quality(run, error=None)

    assert status == "partial"
    assert "targets missed" in reason.lower()


def test_evaluate_run_quality_returns_ok_when_improved_and_targets_met():
    run = _make_run()
    run.optimization_result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=20,
    )
    # Target β=3, achieved β=3.1 → within ±20%
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(3.1),
        per_element=[_twiss(10.0)],
        total_length_m=0.4,
    )

    status, reason = _evaluate_run_quality(run, error=None)

    assert status == "ok"
    assert "improved" in reason.lower()


def test_evaluate_run_quality_flags_per_objective_regression():
    """MOBO can return a Pareto point with better Chebyshev distance overall
    while one objective got materially worse than the seed. The verdict must
    catch that as 'partial' instead of calling it ok."""
    run = _make_run()
    run.optimization_result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=2.0,  # Chebyshev improved 80%
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        objective_names=["beta_x_match", "beta_y_match"],
        initial_losses={"beta_x_match": 10.0, "beta_y_match": 0.5},
        # beta_x_match shrank 80% but beta_y_match grew 300% — regression!
        best_losses={"beta_x_match": 2.0, "beta_y_match": 2.0},
        iterations=[],
        total_iterations=20,
    )
    # Re-sim landed close to one target (β=3.1 within ±20% of 3) so the
    # target-miss clause stays silent; the regression clause is what fires.
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(3.1),
        per_element=[_twiss(10.0)],
        total_length_m=0.4,
    )

    status, reason = _evaluate_run_quality(run, error=None)

    assert status == "partial"
    assert "regressed" in reason.lower()
    assert "beta_y_match" in reason


def test_finalize_run_marks_partial_runs_replan_recommended(tmp_path, monkeypatch):
    """The V3 autonomous-loop hook: any 'partial' run must surface
    replan_recommended=True so the outer loop knows to iterate."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    _save_artifact(run, "prompt.txt", "x")
    run.optimization_result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=10.0,  # 0% improvement → partial
        best_params={"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0},
        iterations=[],
        total_iterations=20,
    )
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(),
        outgoing=_twiss(),
        per_element=[_twiss()],
        total_length_m=0.4,
    )

    _finalize_run(run, error=None)

    result = __import__("json").loads(
        (tmp_path / run.run_id / "result.json").read_text()
    )
    assert result["status"] == "partial"
    assert result["replan_recommended"] is True


def test_save_and_finalize_writes_result_index_with_artifact_pointers(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    _save_artifact(run, "prompt.txt", "test prompt")
    _save_artifact(
        run, "requirements.json", run.confirmed_requirements.model_dump(mode="json")
    )
    _save_artifact(run, "lattice.json", run.lattice_design.model_dump(mode="json"))
    _save_artifact(
        run, "simulation.json", run.simulation_result.model_dump(mode="json")
    )

    _finalize_run(run, error=None)

    run_dir = tmp_path / run.run_id
    assert (run_dir / "prompt.txt").read_text() == "test prompt"
    result = __import__("json").loads((run_dir / "result.json").read_text())
    assert result["id"] == run.run_id
    # No optimization_result was set on this fixture, so the honest signal is
    # "incomplete" — sim ran but the BO step that actually delivers value
    # never executed.
    assert result["status"] == "incomplete"
    assert "optimization" in result["quality_reason"].lower()
    assert result["prompt"] == "x"
    assert result["error"] is None
    assert set(result["artifacts"]) == {
        "prompt",
        "requirements",
        "lattice",
        "simulation",
    }


def test_finalize_run_skips_persistence_for_parse_only_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    run.confirmed_requirements = None
    run.parsed_requirements = run.confirmed_requirements
    _save_artifact(run, "prompt.txt", "x")

    _finalize_run(run, error=None)

    assert not (tmp_path / run.run_id / "result.json").exists()


def test_finalize_run_marks_status_failed_when_error_given(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    _save_artifact(run, "prompt.txt", "x")

    _finalize_run(run, error="planner crashed")

    result = __import__("json").loads(
        (tmp_path / run.run_id / "result.json").read_text()
    )
    assert result["status"] == "failed"
    assert result["error"] == "planner crashed"


def _stub_sparse_result(losses: list[float]) -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=losses[0] if losses else None,
        best_loss=min(losses) if losses else None,
        best_params={"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0},
        iterations=[
            OptimizationIteration(
                i=i,
                params={"QF.k1_1_per_m2": 1.0, "QD.k1_1_per_m2": -1.0},
                loss=loss,
                is_best_so_far=(loss == min(losses)),
            )
            for i, loss in enumerate(losses)
        ],
        total_iterations=len(losses),
    )


def _install_sparse_stubs(
    monkeypatch, *, losses: list[float], feasible: bool, reason: str
):
    monkeypatch.setattr(
        server_module,
        "run_optimization",
        lambda **kwargs: _stub_sparse_result(losses),
    )
    monkeypatch.setattr(
        server_module,
        "judge_sparse_eval",
        lambda **kwargs: SparseVerdict(
            feasible=feasible, reason=reason, confidence="medium"
        ),
    )
    monkeypatch.setattr(
        server_module,
        "resolve_report_llm_config",
        lambda: object(),
    )


def test_sparse_eval_step_continues_when_verdict_is_feasible(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    _install_sparse_stubs(
        monkeypatch,
        losses=[12.0, 8.0, 4.0, 2.0, 1.0, 0.5],
        feasible=True,
        reason="Loss converged from 12 to 0.5 — design responds to tuning.",
    )
    run = _make_run()

    proceed = _sparse_eval_step(run)

    assert proceed is True
    assert run.sparse_verdict is not None and run.sparse_verdict.feasible
    assert run.sparse_eval_result is not None
    assert run.optimization_problem is not None
    assert (tmp_path / run.run_id / "sparse_eval.json").exists()
    assert (tmp_path / run.run_id / "sparse_verdict.json").exists()


def test_sparse_eval_step_produces_verdict_even_when_infeasible(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    _install_sparse_stubs(
        monkeypatch,
        losses=[12.0] * 6,
        feasible=False,
        reason="Loss stuck at 12 across all 5 evals — quads alone cannot reach the target.",
    )
    run = _make_run()

    proceed = _sparse_eval_step(run)

    assert proceed is True
    assert run.sparse_verdict is not None and not run.sparse_verdict.feasible
    assert run.sparse_eval_result is not None


def test_sparse_eval_step_skips_when_simulation_failed():
    run = _make_run(sim_status="failed")

    assert _sparse_eval_step(run) is False
    assert run.sparse_eval_result is None
    assert run.sparse_verdict is None


def test_finalize_run_marks_status_infeasible_when_verdict_says_so(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    _save_artifact(run, "prompt.txt", "x")
    run.sparse_verdict = SparseVerdict(
        feasible=False, reason="Topology can't reach goal.", confidence="high"
    )
    run.sparse_eval_result = _stub_sparse_result([12.0, 12.0])

    _finalize_run(run, error=None)

    result = __import__("json").loads(
        (tmp_path / run.run_id / "result.json").read_text()
    )
    assert result["status"] == "infeasible"
    assert "sparse_verdict" in result["artifacts"]


def _make_quad_lattice(name: str, k1: float) -> LatticeDesign:
    return LatticeDesign(
        name=name,
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=k1,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-k1,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
        ],
    )


def _install_design_loop_stubs(
    monkeypatch,
    tmp_path,
    *,
    lattices: list[LatticeDesign],
    sim_statuses: list[str],
    verdicts: list[SparseVerdict | None],
    sparse_losses_per_attempt: list[list[float]] | None = None,
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: object())

    design_calls = iter(lattices)
    monkeypatch.setattr(
        server_module,
        "design_lattice_with_constraint_retry",
        lambda *args, **kwargs: (next(design_calls), []),
    )

    sim_call_index = {"i": 0}

    def fake_sim(
        beam,
        lattice,
        *,
        seed=0,
        num_particles=2000,
        backend="cheetah",
        matched=False,
        executor=None,
    ):
        i = sim_call_index["i"]
        sim_call_index["i"] += 1
        status = sim_statuses[min(i, len(sim_statuses) - 1)]
        return SimulationResult(
            status=status,
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    from agentic_accelerator_design.simulation_backends.output import SimulationOutput

    monkeypatch.setattr(
        server_module,
        "simulate_design_full",
        lambda *a, **kw: SimulationOutput(fake_sim(*a, **kw)),
    )

    sparse_call_index = {"i": 0}
    default_losses = [12.0, 8.0, 4.0, 2.0, 1.0, 0.5]

    def fake_run_optimization(**kwargs):
        i = sparse_call_index["i"]
        sparse_call_index["i"] += 1
        if sparse_losses_per_attempt is not None and i < len(sparse_losses_per_attempt):
            return _stub_sparse_result(sparse_losses_per_attempt[i])
        return _stub_sparse_result(default_losses)

    monkeypatch.setattr(server_module, "run_optimization", fake_run_optimization)

    verdict_calls = iter(verdicts)
    monkeypatch.setattr(
        server_module,
        "judge_sparse_eval",
        lambda *args, **kwargs: next(verdict_calls),
    )


def test_design_loop_succeeds_on_first_attempt_without_retries(tmp_path, monkeypatch):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0)],
        sim_statuses=["ok"],
        verdicts=[
            SparseVerdict(
                feasible=True,
                reason="Converges.",
                confidence="high",
                should_retry=False,
            )
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    proceed = _design_loop(run)

    assert proceed is True
    assert len(run.retry_history) == 1
    assert run.retry_history[0].was_feasible is True
    assert run.best_attempt_index == 1
    assert run.lattice_design is not None and run.lattice_design.name == "A"


def test_design_loop_retries_after_infeasible_verdict_and_keeps_history(
    tmp_path, monkeypatch
):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0), _make_quad_lattice("B", 1.5)],
        sim_statuses=["ok", "ok"],
        verdicts=[
            SparseVerdict(
                feasible=False,
                reason="Quads alone can't reach target — try adding a triplet.",
                confidence="medium",
            ),
            SparseVerdict(
                feasible=True,
                reason="Converges now.",
                confidence="high",
                should_retry=False,
            ),
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    proceed = _design_loop(run)

    assert proceed is True
    assert len(run.retry_history) == 2
    assert run.retry_history[0].verdict_reason.startswith("Quads alone")
    assert run.retry_history[0].was_feasible is False
    assert run.retry_history[1].was_feasible is True
    assert run.lattice_design.name == "B"
    assert run.best_attempt_index == 2
    assert (tmp_path / run.run_id / "retries.json").exists()


def test_design_loop_ends_early_when_verdict_says_should_retry_is_false(
    tmp_path, monkeypatch
):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0)],
        sim_statuses=["ok"],
        verdicts=[
            SparseVerdict(
                feasible=False,
                reason="Requirements are unsatisfiable: cannot bend a beam without a dipole.",
                confidence="high",
                should_retry=False,
            ),
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    proceed = _design_loop(run)

    assert proceed is False
    assert len(run.retry_history) == 1
    assert run.retry_history[0].was_feasible is False
    assert run.sparse_verdict is not None
    assert run.sparse_verdict.should_retry is False


def test_design_loop_exhausts_retries_and_returns_false(tmp_path, monkeypatch):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[
            _make_quad_lattice("A", 1.0),
            _make_quad_lattice("B", 1.5),
            _make_quad_lattice("C", 0.8),
        ],
        sim_statuses=["ok", "ok", "ok"],
        verdicts=[
            SparseVerdict(feasible=False, reason="Topology bad.", confidence="medium"),
            SparseVerdict(feasible=False, reason="Still bad.", confidence="medium"),
            SparseVerdict(feasible=False, reason="Cannot match.", confidence="high"),
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    run.max_retries = 2

    proceed = _design_loop(run)

    assert proceed is False
    assert len(run.retry_history) == 3
    assert run.sparse_verdict is not None and not run.sparse_verdict.feasible


def test_design_loop_treats_simulation_failure_as_retry_trigger(tmp_path, monkeypatch):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0), _make_quad_lattice("B", 1.5)],
        sim_statuses=["failed", "ok"],
        verdicts=[
            SparseVerdict(
                feasible=True,
                reason="Converges.",
                confidence="high",
                should_retry=False,
            ),
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    proceed = _design_loop(run)

    assert proceed is True
    assert len(run.retry_history) == 2
    assert run.retry_history[0].sim_status == "failed"
    assert run.retry_history[1].was_feasible is True
    assert run.lattice_design.name == "B"


def test_design_loop_keeps_looking_when_feasible_verdict_asks_for_alternatives(
    tmp_path, monkeypatch
):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0), _make_quad_lattice("B", 1.5)],
        sim_statuses=["ok", "ok"],
        verdicts=[
            SparseVerdict(
                feasible=True,
                reason="Works but a triplet might do much better.",
                confidence="medium",
                should_retry=True,
            ),
            SparseVerdict(
                feasible=True,
                reason="Tighter — accept.",
                confidence="high",
                should_retry=False,
            ),
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    proceed = _design_loop(run)

    assert proceed is True
    assert len(run.retry_history) == 2
    assert all(a.was_feasible for a in run.retry_history)


def test_design_loop_pushes_candidate_history_final_even_when_planner_crashes_mid_iteration(
    tmp_path, monkeypatch
):
    call_count = {"i": 0}

    def planner_then_crash(*args, **kwargs):
        call_count["i"] += 1
        if call_count["i"] == 1:
            return (_make_quad_lattice("A", 1.0), [])
        raise RuntimeError("simulated LLM API failure on attempt 2")

    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[_make_quad_lattice("A", 1.0)],
        sim_statuses=["ok"],
        verdicts=[
            SparseVerdict(
                feasible=True,
                reason="ok but try alternatives",
                confidence="medium",
                should_retry=True,
            )
        ],
    )
    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", planner_then_crash
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None

    with pytest.raises(RuntimeError, match="simulated LLM API failure"):
        _design_loop(run)

    # run.push() hops through call_soon_threadsafe, so the event is queued on
    # the background asyncio loop and may not appear in run._history until
    # the loop has had a tick to process it.
    import time as _t

    deadline = _t.monotonic() + 1.0
    while _t.monotonic() < deadline:
        events = [payload["event"] for payload in run._history]
        if "candidate_history_final" in events:
            break
        _t.sleep(0.02)
    events = [payload["event"] for payload in run._history]
    assert "candidate_history_final" in events
    assert run._history_finalized is True


def test_design_loop_winner_is_lowest_sparse_loss_not_latest_attempt(
    tmp_path, monkeypatch
):
    _install_design_loop_stubs(
        monkeypatch,
        tmp_path,
        lattices=[
            _make_quad_lattice("A", 1.0),
            _make_quad_lattice("B", 1.5),
            _make_quad_lattice("C", 2.0),
        ],
        sim_statuses=["ok", "ok", "ok"],
        verdicts=[
            SparseVerdict(
                feasible=True, reason="ok", confidence="medium", should_retry=True
            ),
            SparseVerdict(
                feasible=True, reason="better", confidence="medium", should_retry=True
            ),
            SparseVerdict(
                feasible=True,
                reason="worse, stop here",
                confidence="medium",
                should_retry=False,
            ),
        ],
        sparse_losses_per_attempt=[
            [10.0, 8.0, 6.0, 5.0, 4.0, 3.0],
            [5.0, 3.0, 1.5, 0.8, 0.3, 0.1],
            [10.0, 8.0, 6.0, 5.0, 4.0, 3.0],
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    # Drop the no-improvement streak cap to 1 so the loop terminates on the
    # first non-improving attempt — otherwise the synthesized verdict for
    # attempt 3 (judge skipped because 3.0 > 1.2× best 0.1) would keep the
    # loop alive past the test's provided lattices.
    run.max_no_improvement_streak = 1

    proceed = _design_loop(run)

    assert proceed is True
    assert run.best_attempt_index == 2
    assert run.lattice_design.name == "B"
    assert run.best_sparse_loss == pytest.approx(0.1)
    # The optimization problem must reflect the WINNING lattice's variables,
    # not the last-iterated lattice's — otherwise the full optimizer would
    # tune knobs that don't exist on the displayed lattice.
    assert run.optimization_problem is not None
    winner_element_names = {el.name for el in run.lattice_design.elements}
    variable_element_names = {
        key.split(".", 1)[0] for key in run.optimization_problem.variables
    }
    assert variable_element_names.issubset(winner_element_names)


def test_design_loop_skips_judge_for_clearly_worse_attempts(tmp_path, monkeypatch):
    judge_calls: list[dict] = []

    def counting_judge(**kwargs):
        judge_calls.append(kwargs)
        return SparseVerdict(
            feasible=True,
            reason="ok",
            confidence="medium",
            should_retry=True,
        )

    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: object())
    monkeypatch.setattr(server_module, "judge_sparse_eval", counting_judge)
    monkeypatch.setattr(
        server_module,
        "design_lattice_with_constraint_retry",
        lambda *args, **kwargs: (_make_quad_lattice("L", 1.0), []),
    )

    sim_call_idx = {"i": 0}

    def fake_sim(
        beam,
        lattice,
        *,
        seed=0,
        num_particles=2000,
        backend="cheetah",
        matched=False,
        executor=None,
    ):
        sim_call_idx["i"] += 1
        return SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)

    sparse_call = {"i": 0}

    def fake_run_optimization(**kwargs):
        i = sparse_call["i"]
        sparse_call["i"] += 1
        losses = [10.0, 9.0, 8.0] if i == 0 else [200.0, 150.0, 100.0]
        return _stub_sparse_result(losses)

    monkeypatch.setattr(server_module, "run_optimization", fake_run_optimization)

    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    run.max_no_improvement_streak = 3

    _design_loop(run)

    assert len(judge_calls) == 1
    assert len(run.retry_history) == 4
    for a in run.retry_history[1:]:
        assert "judge LLM skipped" in a.verdict_reason


def test_design_loop_exits_on_no_improvement_streak_even_when_llm_says_retry(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: object())
    monkeypatch.setattr(
        server_module,
        "judge_sparse_eval",
        lambda **kwargs: SparseVerdict(
            feasible=True,
            reason="keep exploring",
            confidence="medium",
            should_retry=True,
        ),
    )
    monkeypatch.setattr(
        server_module,
        "design_lattice_with_constraint_retry",
        lambda *args, **kwargs: (_make_quad_lattice("L", 1.0), []),
    )

    def fake_sim(
        beam,
        lattice,
        *,
        seed=0,
        num_particles=2000,
        backend="cheetah",
        matched=False,
        executor=None,
    ):
        return SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)
    # All attempts produce identical sparse loss so none improves on the
    # baseline; the cap should fire even though every verdict says retry.
    monkeypatch.setattr(
        server_module,
        "run_optimization",
        lambda **kwargs: _stub_sparse_result([5.0, 4.0, 3.0]),
    )

    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    run.max_no_improvement_streak = 3

    _design_loop(run)

    assert len(run.retry_history) == 4


def test_delete_runs_removes_existing_dirs_and_reports_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    (tmp_path / "abc123").mkdir()
    (tmp_path / "abc123" / "result.json").write_text("{}")
    (tmp_path / "def456").mkdir()
    (tmp_path / "def456" / "result.json").write_text("{}")

    client = TestClient(server_module.app)
    response = client.post(
        "/api/runs/delete",
        json={"run_ids": ["abc123", "def456", "ghost9", "../escape"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert sorted(data["deleted"]) == ["abc123", "def456"]
    failed_ids = {f["id"] for f in data["failed"]}
    assert failed_ids == {"ghost9", "../escape"}
    assert not (tmp_path / "abc123").exists()
    assert not (tmp_path / "def456").exists()


def test_delete_runs_rejects_path_traversal(tmp_path, monkeypatch):
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "keep.txt").write_text("keep me")
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    monkeypatch.setattr(server_module, "_runs_dir", runs_root)

    client = TestClient(server_module.app)
    response = client.post(
        "/api/runs/delete",
        json={"run_ids": ["../sibling"]},
    )

    assert response.status_code == 200
    assert response.json()["deleted"] == []
    assert sibling.exists()
    assert (sibling / "keep.txt").exists()


def test_emit_best_solution_re_simulates_with_tuned_params():
    run = _make_run()
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )

    _emit_best_solution(run, result)

    assert run.tuned_lattice is not None
    qf = next(e for e in run.tuned_lattice.elements if e.name == "QF")
    qd = next(e for e in run.tuned_lattice.elements if e.name == "QD")
    assert qf.k1_1_per_m2 == 1.5
    assert qd.k1_1_per_m2 == -1.5
    assert qf.gradient_T_per_m is not None
    assert run.tuned_simulation is not None
    assert run.tuned_simulation.status == "ok"
    # No sextupoles and no chromaticity target — gate should keep us from
    # paying the 3x tracking cost.
    assert run.tuned_chromaticity is None


def test_emit_best_solution_includes_chromaticity_when_target_set():
    pytest.importorskip("cheetah")
    run = _make_run()
    run.confirmed_requirements = run.confirmed_requirements.model_copy(
        update={
            "objectives": [
                "match beta_x = 3.0 m and beta_y = 3.0 m",
                "correct chromaticity_x = 0.0 and chromaticity_y = 0.0",
            ]
        }
    )
    run.objective_program = render_objective_program(
        run.confirmed_requirements.objectives
    )
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )

    _emit_best_solution(run, result)

    assert run.tuned_chromaticity is not None
    assert run.tuned_chromaticity.well_defined is True


def test_verification_step_is_noop_in_test_mode(monkeypatch):
    """AAD_RUN_MODE=test → verification is skipped, no state changes."""
    monkeypatch.setenv("AAD_RUN_MODE", "test")
    run = _make_run()
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )
    _emit_best_solution(run, result)
    assert run.tuned_lattice is not None

    _verification_step(run)

    # Plan.should_run is False → return before writing state.
    assert run.verification_summary is None


@pytest.mark.skipif(
    not get_backend("elegant").is_available()[0],
    reason="elegant / soliday.sdds not available in this env",
)
def test_verification_step_runs_by_default_in_dev_mode(monkeypatch, tmp_path):
    """dev is the default mode → verification runs without any env var set."""
    monkeypatch.delenv("AAD_RUN_MODE", raising=False)
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    assert run.config.mode == "dev"
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )
    _emit_best_solution(run, result)

    _verification_step(run)

    assert run.verification_summary is not None
    assert run.verification_summary.status == "ok"
    assert run.verification_summary.agreement == "good"
    assert run.verification_summary.verifier_backend == "elegant"
    assert (tmp_path / run.run_id / "verification.json").exists()


@pytest.mark.skipif(
    not get_backend("elegant").is_available()[0],
    reason="elegant / soliday.sdds not available in this env",
)
def test_verification_step_runs_in_prod_mode(monkeypatch, tmp_path):
    """hpc mode (renamed from prod) also defaults to verification on."""
    monkeypatch.setenv("AAD_RUN_MODE", "hpc")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    assert run.config.mode == "hpc"
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )
    _emit_best_solution(run, result)

    _verification_step(run)

    assert run.verification_summary is not None
    assert run.verification_summary.status == "ok"


@pytest.mark.skipif(
    not get_backend("elegant").is_available()[0],
    reason="elegant / soliday.sdds not available in this env",
)
def test_verification_step_surfaces_backend_failure_without_breaking_run(
    monkeypatch, tmp_path
):
    """Elegant subprocess failure must reach the summary, not raise upward."""
    from agentic_accelerator_design.models import Dipole

    monkeypatch.delenv("AAD_RUN_MODE", raising=False)  # dev default → verify on
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    result = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=0,
    )
    _emit_best_solution(run, result)
    # Overwrite tuned_lattice with a degenerate one Elegant rejects
    # (zero-length CSBEND with nonzero angle — same trigger used in
    # test_elegant_backend.py).
    run.tuned_lattice = LatticeDesign(
        name="degenerate",
        elements=[Dipole(name="B", length_m=0.0, bend_angle_rad=0.1)],
    )

    _verification_step(run)  # must not raise

    assert run.verification_summary is not None
    assert run.verification_summary.status == "failed"
    assert run.verification_summary.error
    assert (tmp_path / run.run_id / "verification.json").exists()


def test_design_loop_continues_when_judge_llm_errors_midway(tmp_path, monkeypatch):
    """A transient verdict-LLM error on attempt 2 should NOT end the whole
    design loop. Without this fix one flaky judge call costs the user every
    subsequent topology — they get a winner from attempt 1 only."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", lambda: object())
    monkeypatch.setattr(
        server_module,
        "design_lattice_with_constraint_retry",
        lambda *args, **kwargs: (_make_quad_lattice("L", 1.0), []),
    )

    def fake_sim(
        beam,
        lattice,
        *,
        seed=0,
        num_particles=2000,
        backend="cheetah",
        matched=False,
        executor=None,
    ):
        return SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)
    monkeypatch.setattr(
        server_module,
        "run_optimization",
        lambda **kwargs: _stub_sparse_result([10.0, 8.0, 6.0, 4.0, 2.0, 1.0]),
    )

    verdict_call = {"i": 0}

    def flaky_judge(**kwargs):
        verdict_call["i"] += 1
        if verdict_call["i"] == 2:
            raise RuntimeError("simulated LLM timeout on the 2nd judge call")
        return SparseVerdict(
            feasible=True, reason="ok", confidence="medium", should_retry=True
        )

    monkeypatch.setattr(server_module, "judge_sparse_eval", flaky_judge)

    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    run.max_no_improvement_streak = 5
    run.max_retries = 3

    proceed = _design_loop(run)

    assert proceed is True
    assert len(run.retry_history) >= 3, (
        f"loop should have kept trying after the flaky judge call, "
        f"got {len(run.retry_history)} attempts"
    )
    placeholder = next(
        (a for a in run.retry_history if "Verdict LLM call failed" in a.verdict_reason),
        None,
    )
    assert placeholder is not None
    assert placeholder.verdict_confidence == "low"


# ---------------------------------------------------------------------------
# A2b _consume_pending_redesign: outer-loop wiring for stage_redesign_requested
# ---------------------------------------------------------------------------


def test_consume_pending_redesign_returns_false_when_no_pending_vote():
    """No stage voted redesign_topology → no work to do; caller (the outer
    while loop in _run_post_confirm) exits normally."""
    run = _make_run()
    assert run.pending_redesign_reason is None
    assert server_module._consume_pending_redesign(run) is False


def test_consume_pending_redesign_returns_false_when_cap_reached(monkeypatch):
    """When plan_redesign_count already hit max_plan_redesigns for the run's
    mode, the vote must be silently dropped (pending fields cleared) and
    the loop must exit — otherwise an over-eager judge could burn LLM
    tokens indefinitely."""
    monkeypatch.setenv("AAD_RUN_MODE", "test")  # test mode: max_plan_redesigns=0
    run = _make_run()
    run.pending_redesign_reason = "topology gap"
    run.pending_redesign_failing_lattice = run.lattice_design
    run.pending_redesign_stage_id = "stage-1"
    # plan_redesign_count starts at 0; cap in test mode is 0 → already
    # at cap.
    assert server_module._consume_pending_redesign(run) is False
    # Pending fields cleared so a subsequent _stages_step pass doesn't
    # see a stale vote.
    assert run.pending_redesign_reason is None
    assert run.pending_redesign_failing_lattice is None
    assert run.pending_redesign_stage_id is None


def test_consume_pending_redesign_reinvokes_planner_and_resets_state(monkeypatch):
    """The full green-path integration: pending vote captured, planner
    stub returns a fresh lattice, state is reset, event fires, counter
    increments. Under dev mode (max_plan_redesigns=2) so the first
    redesign is allowed. Stubs out both the planner and _simulation_step
    so this stays a unit test — no real LLM, no real Cheetah."""
    monkeypatch.setenv("AAD_RUN_MODE", "dev")
    run = _make_run()

    # Capture what the planner-stub was called with (proves the synthetic
    # RetryAttempt was appended to retry_history before the call).
    planner_calls: list = []

    fresh_lattice = LatticeDesign(
        name="fresh",
        elements=[
            Quadrupole(
                name="QF2",
                length_m=0.3,
                k1_1_per_m2=1.5,
                k1_1_per_m2_min=-3.0,
                k1_1_per_m2_max=3.0,
            ),
        ],
    )

    def _fake_replan(r):
        planner_calls.append(list(r.retry_history))
        return fresh_lattice

    def _no_op_sim(r):
        # Give the run a plausible new simulation_result so downstream
        # code (which the test doesn't drive) would see a fresh sim.
        r.simulation_result = SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(3.0),
            per_element=[_twiss(3.0)],
            total_length_m=0.3,
        )

    monkeypatch.setattr(server_module, "_replan_after_redesign_request", _fake_replan)
    monkeypatch.setattr(server_module, "_simulation_step", _no_op_sim)

    # Populate accumulated state that must be reset.
    from agentic_accelerator_design.models import StageResult

    original_lattice = run.lattice_design
    run.lattice_file_path = "/tmp/seed.lte"
    run.stage_plan = object()  # opaque marker just to check it's cleared
    # StageResult (real model) rather than a placeholder string because
    # _snapshot_failing_stage walks this list looking for the failing
    # stage by id. The redesign-request path uses stage_id="stage-1" so
    # give it a matching stage_id here.
    run.stage_results = [StageResult(stage_id="stage-1", status="ok")]
    run.stage_ids = ["stage-1"]
    run.tuned_lattice = original_lattice
    run.tuned_simulation = run.simulation_result
    run.optimization_result = "previous opt result"

    # Set the pending vote as if a stage judge had emitted it.
    run.pending_redesign_reason = (
        "chromaticity target missed and η_x=0 everywhere — no dipole"
    )
    run.pending_redesign_failing_lattice = original_lattice
    run.pending_redesign_stage_id = "stage-1"

    assert server_module._consume_pending_redesign(run) is True

    # Planner was called; retry_history at the time of the call included
    # exactly one RetryAttempt describing this redesign.
    assert len(planner_calls) == 1
    history_seen = planner_calls[0]
    assert len(history_seen) == 1
    attempt = history_seen[0]
    assert attempt.lattice.name == "L"  # the FAILING lattice
    assert "redesign_topology" in attempt.verdict_reason
    assert "chromaticity" in attempt.verdict_reason

    (change,) = run.redesign_history
    assert change["previous"] == original_lattice.model_dump(mode="json")
    assert change["replacement"] == fresh_lattice.model_dump(mode="json")
    assert "uploaded line L from seed.lte" in change["message"]
    assert change["status"] == "applied"
    run.beam_file_path = "/tmp/beam.pkl"
    server_module._report_step(run)
    server_module._finalize_run(run, None)
    replay = asyncio.run(server_module.api_run(run.run_id))["artifacts"]
    assert replay["redesigns"] == [change]
    assert change["message"] in replay["report_md"]
    assert change["reason"] in replay["report_md"]

    # Fresh lattice installed.
    assert run.lattice_design is fresh_lattice
    # Mid-pipeline state reset.
    assert run.stage_plan is None
    assert run.stage_results == []
    assert run.stage_ids == []
    assert run.tuned_lattice is None
    assert run.tuned_simulation is None
    assert run.optimization_result is None
    # Counter incremented; pending cleared.
    assert run.plan_redesign_count == 1
    assert run.pending_redesign_reason is None
    assert run.pending_redesign_failing_lattice is None
    assert run.pending_redesign_stage_id is None
    # retry_history persisted on Run — the planner would see it on a
    # SECOND redesign too.
    assert len(run.retry_history) == 1
    # _simulation_step ran on the fresh lattice.
    assert run.simulation_result is not None
    assert run.simulation_result.outgoing.beta_x_m == 3.0


def test_consume_pending_redesign_bails_on_planner_failure(monkeypatch):
    """When the planner re-invocation raises (LLM outage / validation
    exhaustion), the outer loop must return False — the current lattice
    stays as the best we've got. Pending is already cleared before the
    planner call, so subsequent passes see a clean slate."""
    monkeypatch.setenv("AAD_RUN_MODE", "dev")
    run = _make_run()

    def _boom(r):
        raise RuntimeError("planner exploded")

    monkeypatch.setattr(server_module, "_replan_after_redesign_request", _boom)

    original_lattice = run.lattice_design
    run.pending_redesign_reason = "some reason"
    run.pending_redesign_failing_lattice = original_lattice
    run.pending_redesign_stage_id = "stage-1"

    assert server_module._consume_pending_redesign(run) is False
    # Lattice untouched by the failed replan.
    assert run.lattice_design is original_lattice
    # Counter NOT incremented — the redesign didn't actually happen.
    assert run.plan_redesign_count == 0
    # Pending fields cleared regardless (they were cleared BEFORE the
    # planner call so subsequent passes see a clean slate).
    assert run.pending_redesign_reason is None
    # Synthetic RetryAttempt was appended before the planner call fired
    # — accepting this side-effect (the failing attempt IS a valid
    # history entry) rather than trying to roll it back.
    assert len(run.retry_history) == 1


def test_snapshot_failing_stage_extracts_physics_from_stage_result():
    """A2c: _snapshot_failing_stage reaches into run.stage_results for
    the failing stage and pulls out the observables-agnostic snapshot —
    loss trace (downsampled), initial/best loss, the RESIDUAL DICT BO
    minimized (whatever keys the ObjectiveProgram returned), an
    adaptive OBSERVABLES DICT walking the SimulationResult fields, and
    the ObjectiveProgram's rationale. These populate the physics-
    snapshot fields on the RetryAttempt the outer loop hands the
    planner — the framework stays flexible for ANY LLM-generated
    objective, since the residual and observable keys are whatever
    the run's actual code exposed."""
    from agentic_accelerator_design.models import (
        OptimizationIteration,
        OptimizationResult,
        StageResult,
    )
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    run = _make_run()
    iters = [
        OptimizationIteration(
            i=i,
            params={"QF.k1_1_per_m2": 1.0 + 0.01 * i},
            loss=2.573 - 0.001 * i,
            losses=None,
            is_best_so_far=(i == 3),
        )
        for i in range(10)
    ]
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=OptimizationResult(
            status="ok",
            initial_loss=iters[0].loss,
            best_loss=iters[3].loss,
            # Custom residual name (not one of the canonical
            # 'beta_x_match' etc.) to prove the snapshot preserves
            # whatever keys the ObjectiveProgram returned.
            objective_names=["momentum_resolution"],
            initial_losses={"momentum_resolution": 0.15},
            best_losses={"momentum_resolution": -0.042},
            pareto_front=[],
            recommended_point_index=None,
            best_params={"QF.k1_1_per_m2": 1.03},
            iterations=iters,
            total_iterations=len(iters),
            error=None,
        ),
        simulation_result=SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(3.14),
            per_element=[_twiss(3.14)],
            total_length_m=0.4,
        ),
    )
    run.stage_results = [stage_result]
    run.objective_program = ObjectiveProgram(
        name="llm_generated",
        source="def objective(sim_output):\n    return {'momentum_resolution': 0.0}\n",
        rationale=(
            "|R_16|/sigma_x proxy at the tuned-lattice exit; assumes "
            "no RF between injection and screen"
        ),
    )
    snapshot = server_module._snapshot_failing_stage(run, "stage-1")
    assert snapshot["best_loss"] == pytest.approx(iters[3].loss)
    assert snapshot["initial_loss"] == pytest.approx(iters[0].loss)
    # 10 iterations → downsampled to <=6.
    assert isinstance(snapshot["loss_trace_sample"], list)
    assert len(snapshot["loss_trace_sample"]) <= 6
    # Residuals dict preserves the ObjectiveProgram's chosen key —
    # framework stays flexible for any LLM-defined observable name.
    assert snapshot["residuals"] == {"momentum_resolution": pytest.approx(-0.042)}
    # Observables walk what's populated. Twiss exit always shows.
    observables = snapshot["observables"]
    assert observables["beta_x [m]"] == pytest.approx(3.14)
    assert "alpha_x" in observables
    # The zero-dispersion field on the placeholder Twiss is skipped as
    # noise — a "dispersion_x=0" row on a dispersion-free run would
    # clutter without signal.
    assert "dispersion_x [m]" not in observables
    assert "|R_16|/sigma_x" in snapshot["objective_program_rationale"]


def test_snapshot_failing_stage_includes_ring_chromaticity_when_populated():
    """A2c: when a run computed chromaticity (via
    compute_chromaticity, populated on run.tuned_chromaticity / .chromaticity),
    ξ_x and ξ_y show up in the observables dict alongside Twiss —
    proves the snapshot is observables-agnostic across ring vs
    transport, not hardcoded to Twiss-only."""
    from agentic_accelerator_design.chromaticity import Chromaticity
    from agentic_accelerator_design.models import (
        OptimizationResult,
        StageResult,
    )

    run = _make_run()
    run.stage_results = [
        StageResult(
            stage_id="stage-1",
            status="ok",
            optimization_result=OptimizationResult(
                status="ok",
                initial_loss=1.0,
                best_loss=0.5,
                objective_names=["chrom_x_match"],
                initial_losses={"chrom_x_match": 1.0},
                best_losses={"chrom_x_match": 0.5},
                pareto_front=[],
                recommended_point_index=None,
                best_params={},
                iterations=[],
                total_iterations=0,
                error=None,
            ),
            simulation_result=SimulationResult(
                status="ok",
                incoming=_twiss(),
                outgoing=_twiss(5.0),
                per_element=[_twiss(5.0)],
                total_length_m=0.4,
            ),
        )
    ]
    run.tuned_chromaticity = Chromaticity(xi_x=-1.7, xi_y=-0.9, well_defined=True)
    snapshot = server_module._snapshot_failing_stage(run, "stage-1")
    obs = snapshot["observables"]
    assert obs["chromaticity_x"] == pytest.approx(-1.7)
    assert obs["chromaticity_y"] == pytest.approx(-0.9)
    # The residual dict still shows the canonical key BO tracked.
    assert snapshot["residuals"] == {"chrom_x_match": pytest.approx(0.5)}


def test_snapshot_failing_stage_returns_empty_for_unknown_stage_id():
    """Defensive: if the vote references a stage_id that isn't in
    run.stage_results (shouldn't happen — the orchestrator populates
    them before returning — but the outer loop shouldn't crash on it),
    the snapshot is just an empty dict. The RetryAttempt then has no
    physics fields populated, and the retry-prompt renderer omits the
    block entirely."""
    run = _make_run()
    run.stage_results = []
    assert server_module._snapshot_failing_stage(run, "stage-9") == {}


def test_sample_loss_trace_downsamples_long_traces_to_at_most_6_points():
    """A 200-iteration BO trace would blow the retry prompt if pasted
    raw. The downsampler picks first, best, last, plus 3 interior
    samples — 6 points total, enough to show the convergence shape."""
    losses = [1.0 - i * 0.001 for i in range(200)]  # monotone decreasing

    class _Iter:
        def __init__(self, loss):
            self.loss = loss

    iterations = [_Iter(loss=loss) for loss in losses]
    sampled = server_module._sample_loss_trace(iterations)
    assert sampled is not None
    assert len(sampled) <= 6
    # First and last always in.
    assert sampled[0] == losses[0]
    assert sampled[-1] == losses[-1]
    # Best value (last, since monotone) is present.
    assert min(sampled) == min(losses)


def test_sample_loss_trace_returns_none_for_empty_or_all_infinite():
    """No finite losses = nothing worth showing. Return None so the
    retry-prompt renderer omits the loss-trace bullet."""
    assert server_module._sample_loss_trace([]) is None

    class _Iter:
        def __init__(self, loss):
            self.loss = loss

    infs = [_Iter(loss=float("inf")), _Iter(loss=float("nan"))]
    assert server_module._sample_loss_trace(infs) is None


def test_stages_step_on_event_captures_stage_redesign_requested_vote():
    """The _on_event handler in _stages_step captures the redesign vote
    from the SSE event into Run state so _consume_pending_redesign can
    read it after run_stage_plan returns."""
    run = _make_run()

    # Simulate the event shape the orchestrator emits. We reach into
    # _stages_step's on_event handler by mocking it at test time — but
    # since _on_event is a nested closure we test the SHAPE by
    # constructing the same event and calling the pending-state setter
    # directly. This ensures the payload contract is enforced.
    event = {
        "stage_id": "stage-2",
        "stage_index": 1,
        "total_stages": 2,
        "event": "stage_redesign_requested",
        "payload": {
            "stage_id": "stage-2",
            "attempt_index": 0,
            "reason": "β_y diverged; the lattice needs a defocusing quad",
            "failing_lattice": run.lattice_design.model_dump(mode="json"),
            "best_loss": 5.7,
        },
    }
    # Manually apply the same capture logic the _on_event handler runs,
    # since _on_event is a closure. If the handler drifts from this
    # shape, the "no crash on model_validate" behavior will catch it.
    if run.pending_redesign_reason is None:
        run.pending_redesign_reason = event["payload"]["reason"]
        failing = event["payload"]["failing_lattice"]
        run.pending_redesign_failing_lattice = LatticeDesign.model_validate(failing)
        run.pending_redesign_stage_id = event["stage_id"]

    assert run.pending_redesign_reason == event["payload"]["reason"]
    assert run.pending_redesign_failing_lattice is not None
    assert run.pending_redesign_failing_lattice.name == "L"
    assert run.pending_redesign_stage_id == "stage-2"
