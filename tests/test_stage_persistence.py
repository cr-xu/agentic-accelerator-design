"""Per-stage artifact helper (_save_stage_artifact) + /api/run legacy
read-shim for the multi-stage orchestrator.

Commit 4/6 of step 3 — adds the helper and the API shape without
reshaping on-disk ``result.json``. Writers land in commit 5.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.server import (
    Run,
    _save_artifact,
    _save_stage_artifact,
    app,
)


def _make_run(tmp_path, run_id: str = "persist-test") -> Run:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return Run(run_id=run_id, loop=loop, prompt="p")


# ---------------------------------------------------------------------------
# _save_stage_artifact: write path + traversal rejection
# ---------------------------------------------------------------------------


def test_save_stage_artifact_writes_to_runs_id_stages_stage_id_filename(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run(tmp_path, "r1")

    _save_stage_artifact(run, "stage-1", "result.json", {"status": "ok"})

    expected = tmp_path / "r1" / "stages" / "stage-1" / "result.json"
    assert expected.exists()
    assert json.loads(expected.read_text()) == {"status": "ok"}


def test_save_stage_artifact_writes_string_payload_verbatim(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run(tmp_path, "r1")

    _save_stage_artifact(run, "stage-1", "log.txt", "hello world")

    path = tmp_path / "r1" / "stages" / "stage-1" / "log.txt"
    assert path.read_text() == "hello world"


@pytest.mark.parametrize(
    "stage_id",
    ["..", "../elsewhere", "/absolute", "with/slash", "back\\slash", ""],
)
def test_save_stage_artifact_rejects_traversal_in_stage_id(
    stage_id, tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run(tmp_path, "r1")

    with pytest.raises(ValueError):
        _save_stage_artifact(run, stage_id, "result.json", {})


@pytest.mark.parametrize(
    "filename",
    ["..", "../result.json", "/result.json", "sub/result.json", ".hidden", ""],
)
def test_save_stage_artifact_rejects_traversal_in_filename(
    filename, tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run(tmp_path, "r1")

    with pytest.raises(ValueError):
        _save_stage_artifact(run, "stage-1", filename, {})


# ---------------------------------------------------------------------------
# /api/run: dual-emit stages alongside artifacts
# ---------------------------------------------------------------------------


def _seed_legacy_run(tmp_path, run_id: str) -> None:
    """Write a minimal result.json + one flat artifact matching pre-step-3
    on-disk shape (no stage_ids, no stages/ dir)."""
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "optimization.json").write_text(json.dumps({"status": "ok"}))
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "id": run_id,
                "name": run_id,
                "status": "ok",
                "quality_reason": "test",
                "replan_recommended": False,
                "best_loss": 0.1,
                "objective_names": ["loss"],
                "best_losses": {"loss": 0.1},
                "date": "2026-01-01T00:00:00",
                "prompt": "test",
                "error": None,
                "artifacts": {"optimization": "optimization.json"},
                "attempts": 1,
            }
        )
    )


def _seed_two_stage_run(tmp_path, run_id: str) -> None:
    """Hand-craft the on-disk shape a commit-5-written two-stage run
    produces: top-level result.json with ``stage_ids``, plus per-stage
    dirs under stages/."""
    run_dir = tmp_path / run_id
    (run_dir / "stages" / "stage-1").mkdir(parents=True)
    (run_dir / "stages" / "stage-2").mkdir(parents=True)
    (run_dir / "stages" / "stage-1" / "result.json").write_text(
        json.dumps({"stage": 1, "status": "ok"})
    )
    (run_dir / "stages" / "stage-1" / "spec.json").write_text(
        json.dumps({"id": "stage-1"})
    )
    (run_dir / "stages" / "stage-2" / "result.json").write_text(
        json.dumps({"stage": 2, "status": "ok"})
    )
    (run_dir / "stages" / "stage-2" / "spec.json").write_text(
        json.dumps({"id": "stage-2"})
    )
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "id": run_id,
                "name": run_id,
                "status": "ok",
                "quality_reason": "test",
                "replan_recommended": False,
                "best_loss": 0.1,
                "objective_names": ["loss"],
                "best_losses": {"loss": 0.1},
                "date": "2026-01-01T00:00:00",
                "prompt": "test",
                "error": None,
                "artifacts": {},
                "attempts": 1,
                "stage_ids": ["stage-1", "stage-2"],
            }
        )
    )


def test_api_run_synthesizes_legacy_stage_when_result_has_no_stage_ids(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    _seed_legacy_run(tmp_path, "legacy")

    client = TestClient(app)
    resp = client.get("/api/run/legacy")

    assert resp.status_code == 200
    body = resp.json()
    # Top-level artifacts dict still present (dual-emit; commit 5 stops
    # relying on it on the frontend but the API keeps both keys).
    assert "artifacts" in body
    assert body["artifacts"]["optimization"] == {"status": "ok"}
    # New stages key: one synthetic 'legacy' bundle that mirrors the
    # already-resolved top-level artifacts (frontend gets one code path
    # regardless of legacy vs staged).
    assert body["stages"] == [
        {"id": "legacy", "artifacts": {"optimization": {"status": "ok"}}}
    ]


def test_api_run_returns_per_stage_bundles_when_stage_ids_present(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    _seed_two_stage_run(tmp_path, "twostage")

    client = TestClient(app)
    resp = client.get("/api/run/twostage")

    assert resp.status_code == 200
    body = resp.json()
    stages = body["stages"]
    assert [s["id"] for s in stages] == ["stage-1", "stage-2"]
    # Each stage bundle's artifacts are parsed by stem name.
    assert stages[0]["artifacts"]["result"] == {"stage": 1, "status": "ok"}
    assert stages[0]["artifacts"]["spec"] == {"id": "stage-1"}
    assert stages[1]["artifacts"]["result"] == {"stage": 2, "status": "ok"}


def test_api_run_returns_404_for_missing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)
    resp = client.get("/api/run/does-not-exist")
    assert resp.status_code == 404


def test_api_run_stage_bundle_survives_missing_stage_dir(tmp_path, monkeypatch):
    """A stage id listed in result.json but with no on-disk directory is
    dropped from the bundle list (rather than raising) — defensive against
    a partially-written run."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "id": "partial",
                "name": "partial",
                "status": "ok",
                "quality_reason": "test",
                "replan_recommended": False,
                "best_loss": 0.1,
                "objective_names": ["loss"],
                "best_losses": {"loss": 0.1},
                "date": "2026-01-01T00:00:00",
                "prompt": "test",
                "error": None,
                "artifacts": {},
                "attempts": 1,
                "stage_ids": ["stage-1", "stage-missing"],
            }
        )
    )
    (run_dir / "stages" / "stage-1").mkdir(parents=True)
    (run_dir / "stages" / "stage-1" / "result.json").write_text(json.dumps({}))

    client = TestClient(app)
    resp = client.get("/api/run/partial")

    stages = resp.json()["stages"]
    assert [s["id"] for s in stages] == ["stage-1"]


# ---------------------------------------------------------------------------
# _finalize_run byte-parity: commit 4 must not change the legacy shape
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Writer wiring: _stages_step must land per-stage artifacts on disk
# ---------------------------------------------------------------------------


def test_stages_step_writes_spec_and_result_per_stage(tmp_path, monkeypatch):
    """After _stages_step runs, each stage id in the plan must have both
    spec.json and result.json under runs/<id>/stages/<sid>/."""
    pytest.importorskip("cheetah")
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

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
    from agentic_accelerator_design.server import _stages_step

    run = _make_run(tmp_path, "writer-check")
    beam = BeamInput(
        particle="electron",
        energy_eV=1e9,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1e-6,
        emittance_y_normalized_m_rad=1e-6,
    )
    run.confirmed_requirements = ParsedRequirements(
        goal="writer-test",
        incoming=BeamDescription(beam=beam),
        objectives=["match beta_x = 3 m"],
        notes=NotesBundle(),
    )
    run.lattice_design = LatticeDesign(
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
    run.objective_program = render_objective_program(
        run.confirmed_requirements.objectives
    )
    run.budget_value = 6
    run.optimization_problem = build_optimization_problem(
        run.lattice_design,
        run.confirmed_requirements,
        objective_program=run.objective_program,
    )

    _stages_step(run)

    assert run.stage_ids == ["stage-1"]
    spec_path = tmp_path / "writer-check" / "stages" / "stage-1" / "spec.json"
    result_path = tmp_path / "writer-check" / "stages" / "stage-1" / "result.json"
    assert spec_path.exists(), "spec.json must be written per stage"
    assert result_path.exists(), "result.json must be written per stage"

    spec = json.loads(spec_path.read_text())
    assert spec["id"] == "stage-1"
    result = json.loads(result_path.read_text())
    assert result["stage_id"] == "stage-1"
    assert result["status"] == "ok"
    # Byte-parity guard: single-attempt runs must NOT introduce a
    # prior_attempts key into result.json (step-6 commit 2 pop rule).
    assert "prior_attempts" not in result


def test_finalize_run_populates_stage_ids_only_when_present(tmp_path, monkeypatch):
    """result.json.stage_ids appears only when Run.stage_ids is populated;
    legacy runs (no orchestrator) omit the key so the read-shim falls
    back to the synthetic 'legacy' bundle."""
    from agentic_accelerator_design.models import (
        BeamDescription,
        BeamInput,
        NotesBundle,
        ParsedRequirements,
        TwissPlane,
    )
    from agentic_accelerator_design.server import _finalize_run

    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    run = _make_run(tmp_path, "with-stages")
    run.confirmed_requirements = ParsedRequirements(
        goal="t",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1e9,
                twiss_x=TwissPlane(beta_m=10.0),
                twiss_y=TwissPlane(beta_m=10.0),
                emittance_x_normalized_m_rad=1e-6,
                emittance_y_normalized_m_rad=1e-6,
            )
        ),
        objectives=["match beta_x = 3 m"],
        notes=NotesBundle(),
    )
    run.stage_ids = ["stage-1", "stage-2"]
    _save_artifact(run, "prompt.txt", "x")
    _finalize_run(run, error=None)

    result = json.loads((tmp_path / "with-stages" / "result.json").read_text())
    assert result["stage_ids"] == ["stage-1", "stage-2"]


def test_finalize_run_result_json_shape_unchanged_for_legacy_run(tmp_path, monkeypatch):
    """Commit 4 explicitly defers reshaping result.json. A minimal
    legacy-style run (no stage_ids) must produce the same top-level keys
    it did before this commit."""
    from agentic_accelerator_design.server import _finalize_run

    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    run = _make_run(tmp_path, "legacy-finalize")
    _save_artifact(run, "prompt.txt", run.prompt)
    # Confirmed requirements are the only real gate _finalize_run has.
    from agentic_accelerator_design.models import (
        BeamDescription,
        BeamInput,
        NotesBundle,
        ParsedRequirements,
        TwissPlane,
    )

    run.confirmed_requirements = ParsedRequirements(
        goal="test",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1e9,
                twiss_x=TwissPlane(beta_m=10.0),
                twiss_y=TwissPlane(beta_m=10.0),
                emittance_x_normalized_m_rad=1e-6,
                emittance_y_normalized_m_rad=1e-6,
            )
        ),
        objectives=["match beta_x = 3 m"],
        notes=NotesBundle(),
    )

    _finalize_run(run, error=None)

    result = json.loads((tmp_path / "legacy-finalize" / "result.json").read_text())
    # Load-bearing keys per the adversarial review: quality_reason,
    # replan_recommended, attempts, best_losses stay at top level.
    for key in (
        "id",
        "name",
        "status",
        "quality_reason",
        "replan_recommended",
        "best_loss",
        "objective_names",
        "best_losses",
        "date",
        "prompt",
        "error",
        "artifacts",
        "attempts",
    ):
        assert key in result, f"result.json missing legacy key {key!r}"
    # And the new stage_ids key MUST NOT appear when empty (adversarial
    # objection: absent means legacy).
    assert "stage_ids" not in result
