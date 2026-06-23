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
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.server import (
    Run,
    _budget_step,
    _emit_best_solution,
    _finalize_run,
    _save_artifact,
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
