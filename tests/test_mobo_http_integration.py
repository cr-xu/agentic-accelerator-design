"""HTTP-layer integration tests for the multi-objective optimization (MOBO)
wiring on v2-multiobjective.

These tests do not exercise the BO inner loop or any LLM call. They seed
result.json + best_solution.json + optimization.json + optimization_problem.json
on disk in the exact shape `server._finalize_run` / `_emit_best_solution`
write, and assert that the FastAPI hydration endpoints return the new MOBO
fields the front-end (app.js) consumes:

    objective_names, initial_losses, best_losses,
    pareto_front, recommended_point_index

Plus: legacy back-compat for old `objective: <literal>` artifacts, and the
existing delete endpoint still working for the new-shape runs.
"""

import datetime as _dt
import json

import pytest
from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import (
    DesignVariable,
    LatticeDesign,
    OptimizationProblem,
    OptimizationResult,
    ParetoPoint,
    Quadrupole,
    SimulationResult,
    TwissPoint,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_runs_dir(tmp_path, monkeypatch):
    """Point server._runs_dir at a per-test tmp_path so the real runs/
    directory is never touched."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    return tmp_path


@pytest.fixture
def client():
    return TestClient(server_module.app)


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


def _tuned_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="L-tuned",
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=1.5,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-1.5,
                k1_1_per_m2_min=-2.0,
                k1_1_per_m2_max=2.0,
            ),
        ],
    )


def _mobo_optimization_result() -> OptimizationResult:
    """A canonical MOBO result with a 3-point Pareto front."""
    pareto = [
        ParetoPoint(
            params={"QF.k1_1_per_m2": 1.4, "QD.k1_1_per_m2": -1.4},
            losses={"beta_x_match": 0.5, "beta_y_match": 1.8},
        ),
        ParetoPoint(
            params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
            losses={"beta_x_match": 1.0, "beta_y_match": 1.0},
        ),
        ParetoPoint(
            params={"QF.k1_1_per_m2": 1.6, "QD.k1_1_per_m2": -1.6},
            losses={"beta_x_match": 1.8, "beta_y_match": 0.5},
        ),
    ]
    return OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        objective_names=["beta_x_match", "beta_y_match"],
        initial_losses={"beta_x_match": 10.0, "beta_y_match": 8.0},
        best_losses={"beta_x_match": 1.0, "beta_y_match": 1.0},
        pareto_front=pareto,
        recommended_point_index=1,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=20,
    )


def _so_optimization_result() -> OptimizationResult:
    """A single-objective result (one objective, one Pareto point)."""
    pareto = [
        ParetoPoint(
            params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
            losses={"beta_x_match": 1.0},
        ),
    ]
    return OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=1.0,
        objective_names=["beta_x_match"],
        initial_losses={"beta_x_match": 10.0},
        best_losses={"beta_x_match": 1.0},
        pareto_front=pareto,
        recommended_point_index=0,
        best_params={"QF.k1_1_per_m2": 1.5, "QD.k1_1_per_m2": -1.5},
        iterations=[],
        total_iterations=20,
    )


def _mobo_optimization_problem() -> OptimizationProblem:
    return OptimizationProblem(
        variables={
            "QF.k1_1_per_m2": DesignVariable(lower=-2.0, upper=2.0, initial=1.0),
            "QD.k1_1_per_m2": DesignVariable(lower=-2.0, upper=2.0, initial=-1.0),
        },
        objectives={"beta_x_match": "MINIMIZE", "beta_y_match": "MINIMIZE"},
        reference_point={"beta_x_match": 10.0, "beta_y_match": 10.0},
        objective_description="Match β_x and β_y to 3 m at the exit.",
        single_objective_fallback=False,
    )


def _seed_mobo_past_run(
    runs_dir,
    *,
    run_id: str = "mobo-r1",
    prompt: str = "design a FODO that matches beta_x and beta_y",
    name: str = "mobo-run-one",
    status: str = "ok",
    quality_reason: str = "BO improved 90% and targets met.",
    optimization_result: OptimizationResult | None = None,
    optimization_problem: OptimizationProblem | None = None,
    include_best_solution: bool = True,
) -> dict:
    """Write the exact set of files _finalize_run + _emit_best_solution
    produce for a finished MOBO run."""
    if optimization_result is None:
        optimization_result = _mobo_optimization_result()
    if optimization_problem is None:
        optimization_problem = _mobo_optimization_problem()

    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt)
    (run_dir / "optimization.json").write_text(
        json.dumps(optimization_result.model_dump(mode="json"), indent=2)
    )
    (run_dir / "optimization_problem.json").write_text(
        json.dumps(optimization_problem.model_dump(mode="json"), indent=2)
    )

    tuned = _tuned_lattice()
    tuned_sim = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(3.0),
        per_element=[_twiss(10.0), _twiss(3.0)],
        total_length_m=0.4,
    )

    artifacts = {
        "prompt": "prompt.txt",
        "optimization_problem": "optimization_problem.json",
        "optimization": "optimization.json",
    }

    if include_best_solution:
        best_payload = {
            "tuned_lattice": tuned.model_dump(mode="json"),
            "tuned_simulation": tuned_sim.model_dump(mode="json"),
            "initial_loss": optimization_result.initial_loss,
            "best_loss": optimization_result.best_loss,
            "best_params": optimization_result.best_params,
            "objective_names": list(optimization_result.objective_names),
            "initial_losses": (
                dict(optimization_result.initial_losses)
                if optimization_result.initial_losses
                else None
            ),
            "best_losses": (
                dict(optimization_result.best_losses)
                if optimization_result.best_losses
                else None
            ),
            "recommended_point_index": optimization_result.recommended_point_index,
            "pareto_front_size": len(optimization_result.pareto_front),
            "quality_status": status,
            "quality_reason": quality_reason,
        }
        (run_dir / "best_solution.json").write_text(json.dumps(best_payload, indent=2))
        artifacts["best_solution"] = "best_solution.json"

    summary = {
        "id": run_id,
        "name": name,
        "status": status,
        "quality_reason": quality_reason,
        "replan_recommended": status == "partial",
        "best_loss": optimization_result.best_loss,
        "objective_names": list(optimization_result.objective_names),
        "best_losses": (
            dict(optimization_result.best_losses)
            if optimization_result.best_losses
            else None
        ),
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "prompt": prompt,
        "error": None,
        "artifacts": artifacts,
        "attempts": 1,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_api_run_returns_mobo_fields_on_past_run_hydration(isolated_runs_dir, client):
    """Coverage #1: GET /api/run/{run_id} must surface the MOBO fields on
    the rehydrated optimization + best_solution artifacts so the front-end
    can render the Pareto front and per-objective table from disk."""
    _seed_mobo_past_run(isolated_runs_dir, run_id="mobo-r1")

    response = client.get("/api/run/mobo-r1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "mobo-r1"
    assert payload["status"] == "ok"
    # Top-level summary surfaces the MOBO list/dict already (commit 528295c).
    assert payload["objective_names"] == ["beta_x_match", "beta_y_match"]
    assert payload["best_losses"] == {"beta_x_match": 1.0, "beta_y_match": 1.0}

    artifacts = payload["artifacts"]
    # optimization.json was hydrated into a dict (not just a filename pointer).
    assert isinstance(artifacts["optimization"], dict)
    opt = artifacts["optimization"]
    assert opt["objective_names"] == ["beta_x_match", "beta_y_match"]
    assert opt["initial_losses"] == {"beta_x_match": 10.0, "beta_y_match": 8.0}
    assert opt["best_losses"] == {"beta_x_match": 1.0, "beta_y_match": 1.0}
    assert opt["recommended_point_index"] == 1
    assert isinstance(opt["pareto_front"], list)
    assert len(opt["pareto_front"]) == 3
    # Every Pareto point must carry params + losses dicts keyed by objective.
    for point in opt["pareto_front"]:
        assert set(point.keys()) == {"params", "losses"}
        assert set(point["losses"].keys()) == {"beta_x_match", "beta_y_match"}

    best = artifacts["best_solution"]
    assert best["objective_names"] == ["beta_x_match", "beta_y_match"]
    assert best["initial_losses"] == {"beta_x_match": 10.0, "beta_y_match": 8.0}
    assert best["best_losses"] == {"beta_x_match": 1.0, "beta_y_match": 1.0}
    assert best["recommended_point_index"] == 1
    assert best["pareto_front_size"] == 3


def test_api_runs_index_lists_new_shape_runs_with_correct_best_loss(
    isolated_runs_dir, client
):
    """Coverage #2a: GET /api/runs (the index listing) must include each
    MOBO/SO run and forward the scalar best_loss (the Chebyshev summary)
    that the past-runs UI shows in the loss column."""
    _seed_mobo_past_run(
        isolated_runs_dir,
        run_id="mobo-a",
        prompt="match beta_x and beta_y",
        name="mobo-a",
    )
    _seed_mobo_past_run(
        isolated_runs_dir,
        run_id="so-b",
        prompt="just match beta_x",
        name="so-b",
        optimization_result=_so_optimization_result(),
    )

    response = client.get("/api/runs")

    assert response.status_code == 200
    entries = response.json()
    assert isinstance(entries, list)
    assert len(entries) == 2

    by_id = {entry["id"]: entry for entry in entries}
    assert set(by_id) == {"mobo-a", "so-b"}

    # Fields the index endpoint guarantees today.
    for entry in entries:
        assert set(entry.keys()) >= {
            "id",
            "name",
            "status",
            "best_loss",
            "date",
            "prompt",
        }
        assert entry["status"] == "ok"

    assert by_id["mobo-a"]["best_loss"] == 1.0
    assert by_id["so-b"]["best_loss"] == 1.0
    assert by_id["mobo-a"]["prompt"] == "match beta_x and beta_y"


@pytest.mark.xfail(
    reason=(
        "api_runs (server.py L283-306) does not forward objective_names or "
        "best_losses from result.json into the index response. result.json on "
        "disk already carries them (see _finalize_run L560-577) so the fix is "
        "a one-line dict extension in api_runs. Until that ships, the past-"
        "runs UI cannot show a multi-objective badge without fetching each "
        "result individually."
    ),
    strict=True,
)
def test_api_runs_index_forwards_objective_names_and_best_losses(
    isolated_runs_dir, client
):
    """Coverage #2b: the index listing SHOULD also surface objective_names
    and best_losses per entry — the data is on disk (_finalize_run writes
    it into result.json) but api_runs currently drops the fields. Marked
    xfail+strict so the day api_runs is fixed this turns green and the
    xfail marker has to be removed (a forcing function)."""
    _seed_mobo_past_run(
        isolated_runs_dir,
        run_id="mobo-a",
        prompt="match beta_x and beta_y",
        name="mobo-a",
    )

    response = client.get("/api/runs")
    entry = next(e for e in response.json() if e["id"] == "mobo-a")

    assert entry.get("objective_names") == ["beta_x_match", "beta_y_match"]
    assert entry.get("best_losses") == {"beta_x_match": 1.0, "beta_y_match": 1.0}


def test_api_run_payload_shape_matches_frontend_expectations(isolated_runs_dir, client):
    """Coverage #3: round-trip key + type contract for app.js consumers.

    renderBestSolution() destructures these fields from best_solution:
        tuned_lattice, tuned_simulation, initial_loss, best_loss, best_params,
        chromaticity, objective_names, initial_losses, best_losses,
        recommended_point_index, pareto_front_size

    renderParetoFront() reads from state.optimizationResult:
        objective_names, pareto_front, recommended_point_index
    (state.optimizationResult is hydrated from artifacts["optimization"].)
    """
    _seed_mobo_past_run(isolated_runs_dir, run_id="mobo-shape")

    response = client.get("/api/run/mobo-shape")

    assert response.status_code == 200
    payload = response.json()
    best = payload["artifacts"]["best_solution"]
    opt = payload["artifacts"]["optimization"]

    # --- renderBestSolution destructure contract ---
    expected_best_keys = {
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
    }
    missing_in_best = expected_best_keys - set(best.keys())
    assert not missing_in_best, f"best_solution missing keys: {missing_in_best}"

    assert isinstance(best["tuned_lattice"], dict)
    assert isinstance(best["tuned_lattice"]["elements"], list)
    assert isinstance(best["tuned_simulation"], dict)
    assert best["tuned_simulation"]["status"] in {"ok", "failed"}
    assert isinstance(best["best_loss"], (int, float))
    assert isinstance(best["initial_loss"], (int, float))
    assert isinstance(best["best_params"], dict)
    assert isinstance(best["objective_names"], list)
    assert all(isinstance(n, str) for n in best["objective_names"])
    assert isinstance(best["initial_losses"], dict)
    assert isinstance(best["best_losses"], dict)
    assert isinstance(best["recommended_point_index"], int)
    assert isinstance(best["pareto_front_size"], int)
    assert best["pareto_front_size"] >= 1

    # The per-objective dicts must be keyed identically to objective_names so
    # the renderObjectiveTable() loop can zip them.
    assert set(best["initial_losses"]) == set(best["objective_names"])
    assert set(best["best_losses"]) == set(best["objective_names"])

    # --- renderParetoFront / state.optimizationResult contract ---
    assert "pareto_front" in opt
    assert isinstance(opt["pareto_front"], list)
    assert all(
        set(point.keys()) == {"params", "losses"} for point in opt["pareto_front"]
    )
    assert opt["recommended_point_index"] is not None
    assert 0 <= opt["recommended_point_index"] < len(opt["pareto_front"])
    # Each Pareto point's losses must use the same objective keys.
    for point in opt["pareto_front"]:
        assert set(point["losses"]) == set(opt["objective_names"])


def test_api_run_back_compat_loads_legacy_optimization_problem_via_model_validator(
    isolated_runs_dir, client
):
    """Coverage #4: an OLD-shape optimization_problem.json with
    `objective: "target_twiss_match"` (no `objectives` / `reference_point`)
    must still hydrate. The hydration is endpoint-level (api_run returns the
    raw JSON dict from disk), and a second-stage validation through
    OptimizationProblem.model_validate must trip the migration validator
    without raising."""
    legacy_problem = {
        "variables": {
            "QF.k1_1_per_m2": {
                "lower": -4.0,
                "upper": 4.0,
                "initial": 2.0,
                "bound_source": "planner",
            },
        },
        "objective": "target_twiss_match",  # legacy field
        "objective_description": "Match β_x → 3 m.",
        "variables_skipped": {},
    }

    run_id = "legacy-r1"
    run_dir = isolated_runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text("legacy prompt")
    (run_dir / "optimization_problem.json").write_text(
        json.dumps(legacy_problem, indent=2)
    )

    # Minimal result.json so /api/run finds the run.
    summary = {
        "id": run_id,
        "name": run_id,
        "status": "ok",
        "quality_reason": "ok",
        "replan_recommended": False,
        "best_loss": None,
        "objective_names": [],
        "best_losses": None,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "prompt": "legacy prompt",
        "error": None,
        "artifacts": {
            "prompt": "prompt.txt",
            "optimization_problem": "optimization_problem.json",
        },
        "attempts": 1,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2))

    response = client.get(f"/api/run/{run_id}")

    # The endpoint must not raise — it just returns the raw JSON dict.
    assert response.status_code == 200
    body = response.json()
    raw_problem = body["artifacts"]["optimization_problem"]
    # The on-disk artifact still carries the legacy field verbatim; the
    # endpoint does not run the migration.
    assert raw_problem.get("objective") == "target_twiss_match"

    # The migration must succeed when the dict is re-validated through the
    # model (which is what any downstream code path doing a model_validate on
    # the hydrated artifact would do).
    migrated = OptimizationProblem.model_validate(raw_problem)
    assert migrated.objectives == {"legacy_loss": "MINIMIZE"}
    assert migrated.reference_point == {"legacy_loss": 1.0}
    assert migrated.single_objective_fallback is True
    assert migrated.objective_description == "Match β_x → 3 m."


def test_delete_runs_removes_mobo_new_shape_runs(isolated_runs_dir, client):
    """Coverage #5: the delete endpoint must continue to work on runs that
    carry the new MOBO artifacts (best_solution.json with objective_names /
    pareto_front_size etc.). This is a regression guard — if a future change
    started inspecting result.json before deleting, MOBO runs could fail to
    delete because of an extra field, etc."""
    _seed_mobo_past_run(isolated_runs_dir, run_id="mobo-doomed-1")
    _seed_mobo_past_run(
        isolated_runs_dir,
        run_id="mobo-doomed-2",
        optimization_result=_so_optimization_result(),
    )

    # Sanity check: both runs are visible to the index before deletion.
    pre = client.get("/api/runs").json()
    pre_ids = {entry["id"] for entry in pre}
    assert {"mobo-doomed-1", "mobo-doomed-2"}.issubset(pre_ids)

    response = client.post(
        "/api/runs/delete",
        json={"run_ids": ["mobo-doomed-1", "mobo-doomed-2"]},
    )

    assert response.status_code == 200
    body = response.json()
    assert sorted(body["deleted"]) == ["mobo-doomed-1", "mobo-doomed-2"]
    assert body["failed"] == []
    assert not (isolated_runs_dir / "mobo-doomed-1").exists()
    assert not (isolated_runs_dir / "mobo-doomed-2").exists()

    # And the index reflects the deletion.
    post = client.get("/api/runs").json()
    post_ids = {entry["id"] for entry in post}
    assert "mobo-doomed-1" not in post_ids
    assert "mobo-doomed-2" not in post_ids


def test_api_run_returns_404_for_unknown_run(isolated_runs_dir, client):
    """Sanity guard: a non-existent run id returns 404, not a misleading
    empty MOBO payload (e.g. {} parsed into objective_names=[])."""
    response = client.get("/api/run/does-not-exist")
    assert response.status_code == 404
