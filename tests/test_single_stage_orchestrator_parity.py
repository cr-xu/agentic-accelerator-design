"""Byte-parity: a single-stage orchestrator run must produce the same
optimization_result / optimization_problem bytes as the legacy
_optimization_step on the same input + seed.

Locked in here so subsequent commits (per-stage persistence, frontend
accordion, variable partitioning) can't silently drift single-objective
behavior — the whole point of steps 3-5 is that they add multi-stage
capability without changing single-stage output.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    TwissPlane,
)
from agentic_accelerator_design.objectives_transform import render_objective_program
from agentic_accelerator_design.optimization import build_optimization_problem
from agentic_accelerator_design.server import Run, _optimization_step, _stages_step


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
    # Deliberately empty objectives → transform_objectives_regex injects a
    # single MinimizeFinalBeta, producing exactly one scorable typed
    # objective and thus a single-stage plan. This is the byte-parity case.
    return ParsedRequirements(
        goal="parity",
        incoming=BeamDescription(beam=_beam()),
        objectives=["match beta_x = 3 m"],
        notes=NotesBundle(),
    )


def _make_run(tmp_path, run_id: str) -> Run:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    r = Run(run_id=run_id, loop=loop, prompt="p")
    r.confirmed_requirements = _reqs()
    r.lattice_design = _lattice()
    r.objective_program = render_objective_program(r.confirmed_requirements.objectives)
    r.budget_value = 6  # matches split_budget default of 1 + 2 random + 3 bayes
    r.optimization_problem = build_optimization_problem(
        r.lattice_design,
        r.confirmed_requirements,
        objective_program=r.objective_program,
    )
    # Deterministic seed so the two runs' RNG sequences match. The Run
    # constructor derives seed from run_id, so the two runs need the same
    # run_id for byte-parity on Xopt's stochastic parts.
    return r


def _canonical(model_dump: dict) -> str:
    """Sort-key JSON so per-run ordering differences don't false-flag."""
    return json.dumps(model_dump, sort_keys=True, indent=2)


def test_single_stage_orchestrator_result_matches_legacy_optimization_step(
    tmp_path, monkeypatch
):
    """Two runs with identical inputs and identical run_ids (same seed):
    the legacy _optimization_step and the new _stages_step must produce
    byte-equal OptimizationResult JSON. This is the single-objective
    byte-parity guarantee for commits 3-5.
    """
    pytest.importorskip("cheetah")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    legacy_run = _make_run(tmp_path, run_id="parity-run")
    _optimization_step(legacy_run)
    assert legacy_run.optimization_result is not None
    assert legacy_run.optimization_result.status == "ok"
    legacy_json = _canonical(legacy_run.optimization_result.model_dump(mode="json"))

    orch_run = _make_run(tmp_path, run_id="parity-run")
    _stages_step(orch_run)
    assert orch_run.optimization_result is not None
    assert orch_run.optimization_result.status == "ok"
    orch_json = _canonical(orch_run.optimization_result.model_dump(mode="json"))

    assert (
        legacy_json == orch_json
    ), "single-stage orchestrator must match legacy _optimization_step byte-for-byte"


def test_single_stage_orchestrator_populates_stage_plan_and_results(
    tmp_path, monkeypatch
):
    """Even in the byte-parity case, the orchestrator populates
    Run.stage_plan and Run.stage_results — the on-disk shape stays
    identical (commit 4's problem) but the in-memory state gains the new
    fields for downstream commits to consume."""
    pytest.importorskip("cheetah")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _make_run(tmp_path, run_id="stage-state")
    _stages_step(run)

    assert run.stage_plan is not None
    assert [s.id for s in run.stage_plan.stages] == ["stage-1"]
    assert len(run.stage_results) == 1
    assert run.stage_results[0].status == "ok"
    assert run.stage_results[0].optimization_result is not None
    # Byte-parity: run.optimization_result IS terminal stage's result.
    terminal_json = _canonical(
        run.stage_results[0].optimization_result.model_dump(mode="json")
    )
    top_level_json = _canonical(run.optimization_result.model_dump(mode="json"))
    assert terminal_json == top_level_json


def test_stages_step_emits_outer_step_optimizer_frame(tmp_path, monkeypatch):
    """Existing frontend keys off step-optimizer running/done. The
    orchestrator MUST emit those regardless of how many per-stage events
    it also emits, otherwise the current UI hangs."""
    pytest.importorskip("cheetah")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _make_run(tmp_path, run_id="outer-frame")
    _stages_step(run)

    # Poll _history — Run.push is thread-safe async delivery.
    import time

    for _ in range(50):
        step_events = [
            e["data"]
            for e in run._history
            if e.get("event") == "step" and e["data"].get("step") == "step-optimizer"
        ]
        if len(step_events) >= 2:
            break
        time.sleep(0.02)

    step_statuses = [d["status"] for d in step_events]
    assert "running" in step_statuses
    assert "done" in step_statuses


def test_stages_step_writes_optimization_json_at_top_level(tmp_path, monkeypatch):
    """optimization.json must land at runs/<id>/optimization.json (flat) —
    per-stage placement is deferred to commit 6. Reading the file back
    must give the terminal stage's OptimizationResult exactly."""
    pytest.importorskip("cheetah")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _make_run(tmp_path, run_id="artifact-check")
    _stages_step(run)

    artifact = tmp_path / "artifact-check" / "optimization.json"
    assert artifact.exists()
    data = json.loads(artifact.read_text())
    assert data["status"] == "ok"
    assert data == run.optimization_result.model_dump(mode="json")
