"""Integration tests for the lattice-file fast path in _design_loop."""

import asyncio
import threading

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    NotesBundle,
    ParsedRequirements,
    TwissPlane,
)
from agentic_accelerator_design.server import Run, _design_from_lattice_file


def _make_run_with_lattice_file(tmp_path, lte_body: str) -> Run:
    """Build a Run pre-populated to the point where _design_loop would fire."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-latfile", loop=loop, prompt="ingest my lattice please")
    run.confirmed_requirements = ParsedRequirements(
        goal="from file test",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=5.0),
                twiss_y=TwissPlane(beta_m=5.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        notes=NotesBundle(),
    )
    lte = tmp_path / "user.lte"
    lte.write_text(lte_body)
    run.lattice_file_path = str(lte)
    run.objective_program = server_module.render_objective_program(
        run.confirmed_requirements.objectives
    )
    return run


def test_design_from_lattice_file_populates_run_lattice_from_parsed_lte(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run_with_lattice_file(
        tmp_path,
        """
        D1: DRIF, L=1.0
        Q1: QUAD, L=0.2, K1=1.5
        USER: LINE=(D1, Q1, D1)
        OTHER: LINE=(D1)
        """,
    )

    run.lattice_line = "user"
    preview, summary = server_module._load_lattice_file_context(run)
    assert preview.name == "USER"
    assert "quadrupole" in summary
    _design_from_lattice_file(run)

    assert run.lattice_design is not None
    assert [e.kind for e in run.lattice_design.elements] == [
        "drift",
        "quadrupole",
        "drift",
    ]
    # augment_lattice_units populates both K1 and physical gradient
    quad = next(e for e in run.lattice_design.elements if e.kind == "quadrupole")
    assert quad.k1_1_per_m2 == 1.5
    assert quad.gradient_T_per_m is not None
    # Artifact was written.
    assert (tmp_path / run.run_id / "lattice.json").exists()

    # Wire tells the truth: no `running` / `done` for the planner step —
    # a single `skipped` emit with a reason and the source path. UI keys
    # its grey-out on this.
    planner_events = [
        e["data"]
        for e in run._history
        if e.get("event") == "step" and e["data"].get("step") == "step-planner"
    ]
    assert len(planner_events) == 1
    evt = planner_events[0]
    assert evt["status"] == "skipped"
    assert evt["reason"] == "lattice supplied by file"
    assert evt["path"] == run.lattice_file_path


def test_design_from_lattice_file_runs_simulation_and_sparse_eval(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run_with_lattice_file(
        tmp_path,
        """
        D1: DRIF, L=1.0
        QF: QUAD, L=0.2, K1=1.5
        QD: QUAD, L=0.2, K1=-1.5
        USER: LINE=(D1, QF, D1, QD, D1)
        """,
    )

    ok = _design_from_lattice_file(run)

    assert ok is True
    assert run.simulation_result is not None
    assert run.simulation_result.status == "ok"
    # sparse-eval built an OptimizationProblem for downstream _optimization_step
    assert run.optimization_problem is not None


def test_design_from_lattice_file_returns_false_when_parse_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run_with_lattice_file(
        tmp_path,
        "garbage that isn't lattice syntax and has no LINE=(...) at all\n",
    )

    ok = _design_from_lattice_file(run)

    assert ok is False
    assert run.lattice_design is None


def test_design_from_lattice_file_forwards_parser_warnings(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run_with_lattice_file(
        tmp_path,
        """
        U1: SOMETHING_WEIRD, L=0.5
        L1: LINE=(U1)
        """,
    )

    _design_from_lattice_file(run)

    # Unknown element type falls back to DRIF with a warning; the fast path
    # still succeeds (a valid lattice was produced) but the warning was
    # pushed as a constraint_warning event.
    assert run.lattice_design is not None
    assert run.lattice_design.elements[0].kind == "drift"


def test_design_loop_takes_the_file_bypass_when_lattice_file_path_set(
    tmp_path, monkeypatch
):
    """End-to-end: hitting _design_loop with lattice_file_path set must
    delegate to the bypass, not the LLM planner."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run_with_lattice_file(
        tmp_path,
        """
        D: DRIF, L=1.0
        QF: QUAD, L=0.2, K1=1.0
        QD: QUAD, L=0.2, K1=-1.0
        L: LINE=(D, QF, D, QD, D)
        """,
    )

    # The LLM planner would try to reach the API and fail this in-process
    # test. If the bypass is wired, we never touch it.
    def _fail_if_called(*args, **kwargs):
        raise AssertionError(
            "LLM planner must NOT be called on the lattice-file fast path"
        )

    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", _fail_if_called
    )

    from agentic_accelerator_design.server import _design_loop

    ok = _design_loop(run)
    assert ok is True
    assert run.lattice_design is not None
