"""End-to-end pipeline tests for the full MOBO backend run.

Existing tests cover the individual steps in isolation. These tests drive the
whole pipeline programmatically — build → simulate → optimize → re-sim →
write artifacts — and then re-read every artifact from disk to confirm that
the on-disk shape matches what the FastAPI /api/runs and /api/run/{id}
endpoints expect to serve to the UI.

Skips parser/planner LLM calls by hand-building ParsedRequirements +
LatticeDesign in the same shape /tmp/seed_mobo_runs.py uses.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    OptimizationProblem,
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    TwissPlane,
)
from agentic_accelerator_design.optimization import (
    apply_parameters,
    build_optimization_problem,
    run_optimization,
)
from agentic_accelerator_design.simulation import simulate_design

# Real cheetah-backed runs cost real seconds; cap the BO budget low enough
# that 3 runs (1-, 2-, 3-objective) finish well under the 30 s allowance.
_RANDOM_EVALS = 3
_BAYES_EVALS = 4
_SEED = 42


# ---------------------------------------------------------------------------
# Fixtures: lattice + beam + requirements builders.
# Modeled on /tmp/seed_mobo_runs.py so the test exercises the same physics
# path as real seed runs do.
# ---------------------------------------------------------------------------


def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        energy_spread=0.0,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _dispersive_lattice() -> LatticeDesign:
    """Dispersion-bearing cell so chromaticity objectives don't get pruned."""
    return LatticeDesign(
        name="dispersive-cell",
        description="Smoke cell: dipole creates dispersion, sextupole acts on it.",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.3),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D2", length_m=0.3),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=0.0,
                k2_1_per_m3_min=-1.0e3,
                k2_1_per_m3_max=1.0e3,
            ),
            Drift(name="D3", length_m=0.3),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D4", length_m=0.3),
        ],
    )


def _requirements(objectives: list[str], prompt: str) -> ParsedRequirements:
    return ParsedRequirements(
        goal=prompt,
        incoming=BeamDescription(beam=_beam()),
        objectives=list(objectives) if objectives else [],
        notes=NotesBundle(),
    )


# ---------------------------------------------------------------------------
# Pipeline driver: build → simulate → optimize → re-sim → write artifacts.
# Mirrors server._optimization_step + _emit_best_solution + _finalize_run.
# ---------------------------------------------------------------------------


def _run_full_pipeline(
    run_id: str,
    runs_dir: Path,
    objectives: list[str],
    prompt: str,
) -> tuple[OptimizationResult, dict, dict]:
    """Drive the full pipeline end-to-end and write artifacts to disk.

    Returns (optimization_result, best_solution_payload, result_summary).
    """
    beam = _beam()
    lattice = _dispersive_lattice()
    requirements = _requirements(objectives, prompt)

    # Build → initial sim → MOBO/EI → re-sim with best params.
    sim = simulate_design(beam, lattice, seed=_SEED)
    assert sim.status == "ok"

    problem = build_optimization_problem(lattice, requirements)
    result = run_optimization(
        problem=problem,
        beam=beam,
        lattice=lattice,
        requirements=requirements,
        random_evaluations=_RANDOM_EVALS,
        bayes_evaluations=_BAYES_EVALS,
        seed=_SEED,
    )
    assert result.status == "ok"

    tuned = apply_parameters(lattice, result.best_params)
    tuned_sim = simulate_design(beam, tuned, seed=_SEED)

    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Write upstream artifacts (matches server._run_pipeline ordering).
    (run_dir / "prompt.txt").write_text(prompt)
    (run_dir / "requirements.json").write_text(requirements.model_dump_json(indent=2))
    (run_dir / "lattice.json").write_text(lattice.model_dump_json(indent=2))
    (run_dir / "simulation.json").write_text(sim.model_dump_json(indent=2))
    (run_dir / "optimization_problem.json").write_text(
        problem.model_dump_json(indent=2)
    )
    (run_dir / "optimization.json").write_text(result.model_dump_json(indent=2))

    # best_solution.json — must match the shape server._emit_best_solution writes.
    best_payload: dict = {
        "tuned_lattice": tuned.model_dump(mode="json"),
        "tuned_simulation": tuned_sim.model_dump(mode="json"),
        "initial_loss": result.initial_loss,
        "best_loss": result.best_loss,
        "best_params": result.best_params,
        "objective_names": list(result.objective_names),
        "initial_losses": (
            dict(result.initial_losses) if result.initial_losses else None
        ),
        "best_losses": dict(result.best_losses) if result.best_losses else None,
        "recommended_point_index": result.recommended_point_index,
        "pareto_front_size": len(result.pareto_front),
        "quality_status": "ok",
        "quality_reason": "end-to-end pipeline test",
    }
    (run_dir / "best_solution.json").write_text(json.dumps(best_payload, indent=2))

    # result.json — the index /api/runs reads. Must match server._finalize_run.
    summary = {
        "id": run_id,
        "name": f"e2e {prompt[:60]}",
        "status": "ok",
        "quality_reason": "end-to-end pipeline test",
        "replan_recommended": False,
        "best_loss": result.best_loss,
        "objective_names": list(result.objective_names),
        "best_losses": dict(result.best_losses) if result.best_losses else None,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "prompt": prompt,
        "error": None,
        "attempts": 1,
        "artifacts": {
            "prompt": "prompt.txt",
            "requirements": "requirements.json",
            "lattice": "lattice.json",
            "simulation": "simulation.json",
            "optimization_problem": "optimization_problem.json",
            "optimization": "optimization.json",
            "best_solution": "best_solution.json",
        },
    }
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2))

    return result, best_payload, summary


# ---------------------------------------------------------------------------
# Artifact-shape assertions, reused across the 1/2/3-objective tests.
# ---------------------------------------------------------------------------


def _assert_artifacts_on_disk(
    run_dir: Path,
    expected_objective_names: set[str],
    expected_num_objectives: int,
) -> None:
    """Read every artifact back from disk and assert the shape /api/run/{id}
    expects."""
    # best_solution.json
    best = json.loads((run_dir / "best_solution.json").read_text())
    assert isinstance(best, dict)
    for key in (
        "tuned_lattice",
        "tuned_simulation",
        "initial_loss",
        "best_loss",
        "best_params",
        "objective_names",
        "initial_losses",
        "best_losses",
        "recommended_point_index",
        "pareto_front_size",
    ):
        assert key in best, f"best_solution.json missing key {key!r}"
    assert isinstance(best["objective_names"], list)
    assert set(best["objective_names"]) == expected_objective_names
    assert len(best["objective_names"]) == expected_num_objectives
    assert isinstance(best["best_params"], dict)
    assert isinstance(best["best_losses"], dict)
    assert set(best["best_losses"]) == expected_objective_names
    assert isinstance(best["best_loss"], (int, float))
    assert best["pareto_front_size"] >= 1
    # Re-validate the embedded models — exercises the same parser the UI uses.
    LatticeDesign.model_validate(best["tuned_lattice"])

    # optimization.json — must round-trip back into OptimizationResult.
    opt = json.loads((run_dir / "optimization.json").read_text())
    opt_model = OptimizationResult.model_validate(opt)
    assert opt_model.status == "ok"
    assert set(opt_model.objective_names) == expected_objective_names
    assert len(opt_model.objective_names) == expected_num_objectives
    assert opt_model.best_losses is not None
    assert set(opt_model.best_losses) == expected_objective_names
    assert opt_model.initial_losses is not None
    assert set(opt_model.initial_losses) == expected_objective_names
    assert len(opt_model.pareto_front) >= 1
    assert opt_model.recommended_point_index is not None
    assert 0 <= opt_model.recommended_point_index < len(opt_model.pareto_front)

    # Pareto front must contain only non-dominated points.
    for i, pi in enumerate(opt_model.pareto_front):
        assert set(pi.losses) == expected_objective_names
        for j, pj in enumerate(opt_model.pareto_front):
            if i == j:
                continue
            le_all = all(
                pj.losses[n] <= pi.losses[n] for n in opt_model.objective_names
            )
            lt_any = any(pj.losses[n] < pi.losses[n] for n in opt_model.objective_names)
            assert not (le_all and lt_any), (
                f"Pareto front point {i} dominated by point {j}; "
                "non-domination filter regressed"
            )

    # optimization_problem.json must also round-trip.
    prob = json.loads((run_dir / "optimization_problem.json").read_text())
    prob_model = OptimizationProblem.model_validate(prob)
    assert set(prob_model.objectives) == expected_objective_names

    # result.json — UI index entry.
    result_json = json.loads((run_dir / "result.json").read_text())
    assert result_json["id"] == run_dir.name
    assert result_json["status"] == "ok"
    assert isinstance(result_json["best_loss"], (int, float))
    assert set(result_json["objective_names"]) == expected_objective_names
    assert isinstance(result_json["best_losses"], dict)
    assert set(result_json["best_losses"]) == expected_objective_names
    assert "artifacts" in result_json and isinstance(result_json["artifacts"], dict)


# ---------------------------------------------------------------------------
# Tests: 1, 2, and 3 objectives — covers the EI fallback, the 2D-scatter UI
# shape, and the parallel-coordinates UI shape respectively.
# ---------------------------------------------------------------------------


@pytest.fixture
def mobo_runs_dir(tmp_path, monkeypatch):
    """Point server._runs_dir at a tmp directory so /api/runs sees only the
    runs this test seeded."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    monkeypatch.setattr(server_module, "_runs_dir", runs_dir)
    return runs_dir


def test_full_pipeline_single_objective_writes_consistent_artifacts(mobo_runs_dir):
    """1-objective: legacy single-objective EI fallback path. The result still
    fills the new schema fields (objective_names, pareto_front of one)."""
    pytest.importorskip("cheetah")
    objectives = ["match beta_x = 3.0 m"]
    run_id = "e2e-1obj"

    result, best_payload, summary = _run_full_pipeline(
        run_id=run_id,
        runs_dir=mobo_runs_dir,
        objectives=objectives,
        prompt="1-obj pipeline e2e: match beta_x = 3 m",
    )

    # In-memory result sanity.
    assert result.objective_names == ["beta_x_match"]
    assert len(result.pareto_front) == 1
    assert result.recommended_point_index == 0

    _assert_artifacts_on_disk(
        run_dir=mobo_runs_dir / run_id,
        expected_objective_names={"beta_x_match"},
        expected_num_objectives=1,
    )


def test_full_pipeline_two_objective_writes_consistent_artifacts(mobo_runs_dir):
    """2-objective: 2D-scatter Pareto UI shape. Must take the MOBO branch."""
    pytest.importorskip("cheetah")
    objectives = ["match beta_x = 3.0 m and beta_y = 3.0 m"]
    run_id = "e2e-2obj"

    result, best_payload, summary = _run_full_pipeline(
        run_id=run_id,
        runs_dir=mobo_runs_dir,
        objectives=objectives,
        prompt="2-obj pipeline e2e: match beta_x and beta_y",
    )

    # Sanity: MOBO branch was taken, not EI fallback.
    assert set(result.objective_names) == {"beta_x_match", "beta_y_match"}
    assert len(result.pareto_front) >= 1
    assert result.recommended_point_index is not None

    _assert_artifacts_on_disk(
        run_dir=mobo_runs_dir / run_id,
        expected_objective_names={"beta_x_match", "beta_y_match"},
        expected_num_objectives=2,
    )


def test_full_pipeline_three_objective_writes_consistent_artifacts(mobo_runs_dir):
    """3-objective: parallel-coordinates UI shape. Drives the MOBO branch
    with the wider per-objective vectors and asserts they all round-trip."""
    pytest.importorskip("cheetah")
    objectives = ["match beta_x = 3.0 m, beta_y = 3.0 m, alpha_x = 0.0"]
    run_id = "e2e-3obj"

    result, best_payload, summary = _run_full_pipeline(
        run_id=run_id,
        runs_dir=mobo_runs_dir,
        objectives=objectives,
        prompt="3-obj pipeline e2e: match beta_x, beta_y, alpha_x",
    )

    # Sanity: MOBO branch, 3 objectives, real Pareto front.
    assert set(result.objective_names) == {
        "beta_x_match",
        "beta_y_match",
        "alpha_x_match",
    }
    assert len(result.pareto_front) >= 1
    # best_loss must equal Chebyshev of the recommended point's per-objective vector.
    assert result.best_loss == pytest.approx(max(result.best_losses.values()))

    _assert_artifacts_on_disk(
        run_dir=mobo_runs_dir / run_id,
        expected_objective_names={"beta_x_match", "beta_y_match", "alpha_x_match"},
        expected_num_objectives=3,
    )


# ---------------------------------------------------------------------------
# UI hydration: /api/runs index and /api/run/{id} round-trip.
# ---------------------------------------------------------------------------


def test_api_runs_index_lists_seeded_run_with_multi_objective_fields(mobo_runs_dir):
    """Verify result.json shape works with the /api/runs index — the run must
    appear with its multi-objective fields populated."""
    pytest.importorskip("cheetah")
    objectives = ["match beta_x = 3.0 m and beta_y = 3.0 m"]
    run_id = "e2e-api-runs"

    result, _, _ = _run_full_pipeline(
        run_id=run_id,
        runs_dir=mobo_runs_dir,
        objectives=objectives,
        prompt="api runs index test",
    )

    client = TestClient(server_module.app)
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    listing = resp.json()
    assert isinstance(listing, list)

    matching = [entry for entry in listing if entry["id"] == run_id]
    assert len(matching) == 1, (
        f"seeded run {run_id!r} did not show up in /api/runs; "
        f"got {[e['id'] for e in listing]}"
    )
    entry = matching[0]
    # /api/runs intentionally returns a compact subset — at minimum these
    # fields drive the past-runs panel UI.
    assert entry["status"] == "ok"
    assert entry["best_loss"] == pytest.approx(result.best_loss)
    assert entry["prompt"] == "api runs index test"
    assert entry["name"].startswith("e2e ")
    assert entry["date"] is not None


def test_api_run_endpoint_round_trips_optimization_result(mobo_runs_dir):
    """Round-trip: write artifacts → GET /api/run/{id} → reconstruct
    OptimizationResult from the response → assert it equals the original."""
    pytest.importorskip("cheetah")
    objectives = ["match beta_x = 3.0 m, beta_y = 3.0 m, alpha_x = 0.0"]
    run_id = "e2e-roundtrip"

    original, _, _ = _run_full_pipeline(
        run_id=run_id,
        runs_dir=mobo_runs_dir,
        objectives=objectives,
        prompt="round-trip test",
    )

    client = TestClient(server_module.app)
    resp = client.get(f"/api/run/{run_id}")
    assert resp.status_code == 200
    payload = resp.json()

    # Artifacts come back hydrated (already JSON-parsed) under `artifacts`.
    assert "artifacts" in payload
    assert "optimization" in payload["artifacts"]
    reconstructed = OptimizationResult.model_validate(
        payload["artifacts"]["optimization"]
    )

    # Reconstructed result must equal the original on every field that the UI
    # and the autonomous loop care about.
    assert reconstructed.status == original.status
    assert reconstructed.objective_names == original.objective_names
    assert reconstructed.best_loss == pytest.approx(original.best_loss)
    assert reconstructed.initial_loss == pytest.approx(original.initial_loss)
    assert reconstructed.best_params == original.best_params
    assert reconstructed.best_losses == original.best_losses
    assert reconstructed.initial_losses == original.initial_losses
    assert reconstructed.recommended_point_index == original.recommended_point_index
    assert reconstructed.total_iterations == original.total_iterations
    assert len(reconstructed.pareto_front) == len(original.pareto_front)
    for orig_pt, reco_pt in zip(
        original.pareto_front, reconstructed.pareto_front, strict=True
    ):
        assert orig_pt.params == reco_pt.params
        assert orig_pt.losses == reco_pt.losses

    # best_solution.json must also be hydrated for the Best Solution card.
    assert "best_solution" in payload["artifacts"]
    best_solution = payload["artifacts"]["best_solution"]
    assert set(best_solution["objective_names"]) == set(original.objective_names)
    assert best_solution["best_loss"] == pytest.approx(original.best_loss)
