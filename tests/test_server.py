import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    NotesBundle,
    OptimizationIteration,
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    SparseVerdict,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.server import (
    Run,
    _budget_step,
    _design_loop,
    _emit_best_solution,
    _finalize_run,
    _save_artifact,
    _sparse_eval_step,
)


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
        summary="x",
        beam=BeamInput(
            particle="electron",
            energy_eV=1.0e9,
            twiss_x=TwissPlane(beta_m=10.0),
            twiss_y=TwissPlane(beta_m=10.0),
            emittance_x_normalized_m_rad=1.0e-6,
            emittance_y_normalized_m_rad=1.0e-6,
        ),
        target=TargetTwiss(beta_x_m=3.0, beta_y_m=3.0),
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
    return run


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
    assert result["status"] == "ok"
    assert result["prompt"] == "x"
    assert result["error"] is None
    assert set(result["artifacts"]) == {
        "prompt",
        "requirements",
        "lattice",
        "simulation",
    }


def test_finalize_run_skips_persistence_for_parse_only_runs(tmp_path, monkeypatch):
    # Parse-only runs (Run clicked, Confirm not clicked) shouldn't pollute
    # Past Runs. _make_run() sets confirmed_requirements by default, so clear
    # it to simulate the parse-only state.
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run()
    run.confirmed_requirements = None
    run.parsed_requirements = run.confirmed_requirements  # already None too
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

    # _sparse_eval_step now returns True iff a verdict was produced; the
    # feasible-vs-infeasible decision belongs to _design_loop.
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

    def fake_sim(beam, lattice, *, seed=0, num_particles=2000):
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

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)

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
    run.max_retries = 2  # cap at 3 total attempts so this test stays fast

    proceed = _design_loop(run)

    assert proceed is False
    assert len(run.retry_history) == 3  # every attempt is recorded now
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
    # Attempt 1 succeeds (records itself), attempt 2's planner LLM call raises.
    # The finally-block backstop must still push candidate_history_final so the
    # frontend can hide the retry banner instead of getting stuck on
    # "Attempt 2 of 25".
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
    # Attempt 2 has the best sparse loss (0.1); attempt 3 ends the loop with
    # a worse loss (3.0). The winner — and the lattice handed to full
    # optimization — must be attempt 2's lattice ("B"), not attempt 3's ("C").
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
            [10.0, 8.0, 6.0, 5.0, 4.0, 3.0],  # attempt 1 best 3.0
            [5.0, 3.0, 1.5, 0.8, 0.3, 0.1],  # attempt 2 best 0.1 ← winner
            [10.0, 8.0, 6.0, 5.0, 4.0, 3.0],  # attempt 3 best 3.0
        ],
    )
    run = _make_run()
    run.lattice_design = None
    run.simulation_result = None
    # With the no-improvement cap (B) on the default value of 4, attempt 3's
    # auto-synthesized verdict (judge skipped via E because 3.0 > 1.2×0.1)
    # would keep the loop alive past the test's provided lattices. Drop the
    # streak cap to 1 so the loop terminates on the first non-improving
    # attempt — that's exactly when the winner-selection check is meaningful.
    run.max_no_improvement_streak = 1

    proceed = _design_loop(run)

    assert proceed is True
    assert run.best_attempt_index == 2
    assert run.lattice_design.name == "B"
    assert run.best_sparse_loss == pytest.approx(0.1)
    # The optimization problem must reflect the WINNING lattice's variables,
    # not the last-iterated lattice's — otherwise the full optimizer would
    # tune knobs that don't exist on the displayed lattice and make zero
    # progress. With Quadrupole-only lattices the keys are derived from
    # element name, so winner B's variables exist.
    assert run.optimization_problem is not None
    winner_element_names = {el.name for el in run.lattice_design.elements}
    variable_element_names = {
        key.split(".", 1)[0] for key in run.optimization_problem.variables
    }
    assert variable_element_names.issubset(winner_element_names)


def test_design_loop_skips_judge_for_clearly_worse_attempts(tmp_path, monkeypatch):
    """E: the LLM judge isn't called for attempts whose sparse loss is
    materially worse than the best-so-far (the threshold is 1.2× best).
    A synthesized verdict keeps the loop alive without burning an LLM call
    on an obvious loser. The no-improvement cap is what eventually stops it."""
    judge_calls: list[dict] = []

    def counting_judge(**kwargs):
        judge_calls.append(kwargs)
        # First attempt: feasible, want to keep exploring.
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

    def fake_sim(beam, lattice, *, seed=0, num_particles=2000):
        sim_call_idx["i"] += 1
        return SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)

    # Attempt 1: sparse_best_loss=10 (becomes baseline).
    # Attempts 2..: sparse_best_loss=100 (way worse → judge skipped).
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
    run.max_no_improvement_streak = 3  # exits after 1 good + 3 losers

    _design_loop(run)

    # Judge should have been called exactly ONCE — for the first (baseline)
    # attempt. The subsequent non-contender attempts got synthesized verdicts.
    assert len(judge_calls) == 1
    assert len(run.retry_history) == 4  # 1 good + 3 no-improves
    # The non-contender attempts carry the synthesized reason.
    for a in run.retry_history[1:]:
        assert "judge LLM skipped" in a.verdict_reason


def test_design_loop_exits_on_no_improvement_streak_even_when_llm_says_retry(
    tmp_path, monkeypatch
):
    """B: the deterministic no-improvement cap fires even if the LLM keeps
    saying should_retry=True forever."""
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

    def fake_sim(beam, lattice, *, seed=0, num_particles=2000):
        return SimulationResult(
            status="ok",
            incoming=_twiss(),
            outgoing=_twiss(),
            per_element=[_twiss()],
            total_length_m=0.4,
        )

    monkeypatch.setattr(server_module, "simulate_design", fake_sim)
    # All attempts produce IDENTICAL sparse loss so none improves on the
    # baseline. The cap should fire even though every verdict says retry.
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

    # 1 baseline attempt + 3 no-improves = 4 total before cap fires.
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
    """When the user asked for a chromaticity target the best-solution
    artifact must carry the tuned chromaticity so the UI can show it."""
    pytest.importorskip("cheetah")
    run = _make_run()
    # Switch the target to one that requests chromaticity correction so the
    # _maybe_compute_chromaticity_on gate fires.
    run.confirmed_requirements = run.confirmed_requirements.model_copy(
        update={
            "target": TargetTwiss(
                beta_x_m=3.0, beta_y_m=3.0, chromaticity_x=0.0, chromaticity_y=0.0
            )
        }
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
    assert run.tuned_chromaticity.mode in ("ring", "transport")
