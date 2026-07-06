"""Edge cases around the MOBO branch of run_optimization plus the Pareto
helpers it relies on. The happy path is covered by tests in
tests/test_optimization.py — these tests poke the corners: every evaluation
infeasible, a degenerate one-point front, mid-run stop, seed residuals above
the default reference point, hand-built dominance for the picker, the
verdict's per-objective regression clause firing on a real MOBO run, the
single-objective fallback still emitting a one-entry front, and the
small-input safety of the public helpers."""

from __future__ import annotations

import asyncio
import threading

from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Drift,
    LatticeDesign,
    NotesBundle,
    OptimizationIteration,
    OptimizationResult,
    ParetoPoint,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.optimization import (
    _compute_pareto_front,
    build_optimization_problem,
    pick_recommended_point,
    run_optimization,
    scalarize_objectives,
)
from agentic_accelerator_design.server import Run, _evaluate_run_quality

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _two_quad_lattice() -> LatticeDesign:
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


def _diverging_lattice() -> LatticeDesign:
    """A lattice whose every evaluation diverges under tracking — mirrors the
    pattern from
    ``test_evaluate_objectives_chromaticity_path_returns_none_on_unstable_lattice``
    so MOBO sees losses=None on every probed point."""
    return LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(
                name="QF",
                length_m=0.3,
                k1_1_per_m2=5000.0,
                k1_1_per_m2_min=4500.0,
                k1_1_per_m2_max=5500.0,
            ),
            Drift(name="D", length_m=1.0),
        ],
    )


def _requirements(objectives: list[str] | None = None) -> ParsedRequirements:
    return ParsedRequirements(
        goal="edge",
        incoming=BeamDescription(beam=_beam()),
        objectives=list(objectives) if objectives else [],
        notes=NotesBundle(),
    )


def _iter(
    i: int, losses: dict[str, float] | None, *, params: dict[str, float] | None = None
) -> OptimizationIteration:
    """Hand-built iteration record with the same loss/losses contract as
    ``run_optimization``."""
    return OptimizationIteration(
        i=i,
        params=params if params is not None else {"x": float(i)},
        loss=scalarize_objectives(losses) if losses is not None else None,
        losses=losses,
        is_best_so_far=False,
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


def _empty_run() -> Run:
    """A minimal Run skeleton with just enough state for
    ``_evaluate_run_quality`` to inspect."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return Run(run_id="edge", loop=loop, prompt="x")


# ---------------------------------------------------------------------------
# 1. All-infeasible: every evaluation diverges
# ---------------------------------------------------------------------------


def test_run_optimization_all_infeasible_returns_failed_result():
    """When every probed point yields losses=None (the diverging-lattice
    pattern), the result must declare itself failed end-to-end: empty Pareto
    front, None best_loss, None recommended_point_index, and a non-empty
    error string so the UI can surface it."""
    import pytest

    pytest.importorskip("cheetah")

    lattice = _diverging_lattice()
    requirements = _requirements(objectives=["match beta_x = 5.0 m and beta_y = 5.0 m"])
    problem = build_optimization_problem(lattice, requirements)

    result = run_optimization(
        problem=problem,
        beam=_beam(),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=2,
        bayes_evaluations=2,
        seed=42,
    )

    assert result.status == "failed"
    assert result.best_loss is None
    assert result.pareto_front == []
    assert result.recommended_point_index is None
    assert result.error is not None and result.error != ""
    # Every recorded iteration must carry losses=None — that's the very thing
    # that made the run infeasible. Catches a regression where the diverged
    # path quietly fills in a sentinel vector.
    for it in result.iterations:
        assert it.losses is None


# ---------------------------------------------------------------------------
# 2. Degenerate front with only one Pareto point
# ---------------------------------------------------------------------------


def test_compute_pareto_front_returns_single_point_when_one_dominates_rest():
    """Exactly one feasible iteration is non-dominated; the picker must pick
    it (index 0) without crashing on the degenerate case."""
    objective_names = ["a", "b"]
    iterations = [
        _iter(0, {"a": 0.1, "b": 0.1}),  # dominates everything below
        _iter(1, {"a": 0.5, "b": 0.5}),
        _iter(2, {"a": 0.9, "b": 0.9}),
    ]

    front = _compute_pareto_front(iterations, objective_names)

    assert len(front) == 1
    assert front[0].losses == {"a": 0.1, "b": 0.1}
    assert pick_recommended_point(front, objective_names) == 0


# ---------------------------------------------------------------------------
# 3. stop_event fires mid-MOBO
# ---------------------------------------------------------------------------


def test_run_optimization_mobo_stops_when_stop_event_fires():
    """A multi-objective run takes the MOBO branch; stop_event must break the
    bayes loop just like it does on the single-objective EI path. After ~3
    iterations the run must return with total_iterations strictly less than
    the requested 1 + random + bayes total."""
    import pytest

    pytest.importorskip("cheetah")

    lattice = _two_quad_lattice()
    # No target → two-objective β-minimization → MOBO branch.
    requirements = _requirements()
    problem = build_optimization_problem(lattice, requirements)
    assert problem.single_objective_fallback is False

    stop = threading.Event()
    events: list[dict] = []

    def callback(event: dict) -> None:
        events.append(event)
        if len(events) >= 3:
            stop.set()

    requested_total = 1 + 2 + 10  # initial + random + bayes
    result = run_optimization(
        problem=problem,
        beam=_beam(),
        lattice=lattice,
        requirements=requirements,
        on_iteration=callback,
        random_evaluations=2,
        bayes_evaluations=10,
        stop_event=stop,
        seed=42,
    )

    assert result.total_iterations < requested_total
    # And the callback observed the stop boundary cleanly.
    assert len(events) == result.total_iterations


# ---------------------------------------------------------------------------
# 4. Reference-point sharpening: seed residuals exceed the default 1.0
# ---------------------------------------------------------------------------


def test_mobo_handles_seed_residuals_above_default_reference_point():
    """The default reference point is 1.0 per objective. When the seed sits
    above that — easy with a small target like β=0.5 m against an initial
    that gives β=10 — the un-sharpened ref point would put the seed outside
    the hypervolume box and MOBO's expected hypervolume improvement would
    collapse to 0. ``_build_mobo_xopt`` widens ref_point to
    ``2*initial_losses`` per objective specifically to prevent that. Verify
    the run still produces a non-empty Pareto front."""
    import pytest

    pytest.importorskip("cheetah")

    lattice = _two_quad_lattice()
    # Targeting β=0.5 m against a seed that produces β~5-10 m → seed residual
    # ((beta-0.5)/0.5)^2 lands well above the default reference value of 1.0.
    requirements = _requirements(objectives=["match beta_x = 0.5 m and beta_y = 0.5 m"])
    problem = build_optimization_problem(lattice, requirements)
    # Sanity: this is the MOBO branch and the declared reference point is the
    # default 1.0 per objective.
    assert problem.single_objective_fallback is False
    assert all(v == 1.0 for v in problem.reference_point.values())

    result = run_optimization(
        problem=problem,
        beam=_beam(),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=1,
        bayes_evaluations=2,
        seed=42,
    )

    assert result.status == "ok"
    # The seed residual must in fact exceed the default 1.0 reference,
    # otherwise this test isn't exercising the sharpening clause.
    assert result.initial_losses is not None
    assert max(result.initial_losses.values()) > 1.0
    # And the front must be non-empty — that's the symptom that the
    # hypervolume box stayed open after sharpening.
    assert len(result.pareto_front) >= 1
    assert result.recommended_point_index is not None


# ---------------------------------------------------------------------------
# 5. _compute_pareto_front correctness on hand-built dominance
# ---------------------------------------------------------------------------


def test_compute_pareto_front_filters_strictly_dominated_points():
    """Hand-built dominance: A=(1,4) and B=(4,1) are mutually non-dominated;
    C=(2,3) is non-dominated relative to A/B; D=(3,5) is strictly dominated
    by A; E=(5,2) is strictly dominated by B. The filter must keep {A, B, C}
    and drop {D, E}."""
    objective_names = ["a", "b"]
    iterations = [
        _iter(0, {"a": 1.0, "b": 4.0}, params={"k": 0.0}),  # A — keep
        _iter(1, {"a": 4.0, "b": 1.0}, params={"k": 1.0}),  # B — keep
        _iter(2, {"a": 2.0, "b": 3.0}, params={"k": 2.0}),  # C — keep
        _iter(3, {"a": 3.0, "b": 5.0}, params={"k": 3.0}),  # D — dominated by A
        _iter(4, {"a": 5.0, "b": 2.0}, params={"k": 4.0}),  # E — dominated by B
    ]

    front = _compute_pareto_front(iterations, objective_names)
    kept = {tuple(sorted(p.losses.items())) for p in front}

    assert kept == {
        (("a", 1.0), ("b", 4.0)),
        (("a", 4.0), ("b", 1.0)),
        (("a", 2.0), ("b", 3.0)),
    }


def test_compute_pareto_front_drops_infeasible_and_nonfinite_iterations():
    """Iterations with losses=None or a non-finite entry must be dropped
    before the non-domination filter runs — otherwise the inf entries would
    inflate the front and downstream Chebyshev-picker math would blow up."""
    objective_names = ["a", "b"]
    iterations = [
        _iter(0, {"a": 1.0, "b": 1.0}),  # keep
        _iter(1, None),  # drop: infeasible
        _iter(2, {"a": float("inf"), "b": 0.0}),  # drop: non-finite
        _iter(3, {"a": 2.0, "b": 2.0}),  # drop: dominated by 0
    ]

    front = _compute_pareto_front(iterations, objective_names)

    assert len(front) == 1
    assert front[0].losses == {"a": 1.0, "b": 1.0}


def test_compute_pareto_front_keeps_equal_points_as_mutually_non_dominated():
    """Two iterations with identical loss vectors are not strictly dominated
    by each other (le_all is True but lt_any is False), so both must survive.
    Catches a regression where the filter would call ``<=`` everywhere and
    silently drop duplicates."""
    objective_names = ["a", "b"]
    iterations = [
        _iter(0, {"a": 0.5, "b": 0.5}, params={"k": 0.0}),
        _iter(1, {"a": 0.5, "b": 0.5}, params={"k": 1.0}),
    ]

    front = _compute_pareto_front(iterations, objective_names)

    assert len(front) == 2


# ---------------------------------------------------------------------------
# 6. Verdict regression-fire on real MOBO data
# ---------------------------------------------------------------------------


def test_evaluate_run_quality_fires_regression_on_real_mobo_data():
    """End-to-end: a 3-objective problem with one unreachable target (β_y =
    1 mm against a seed in the few-metre range) forces the MOBO picker to
    sit on a Pareto point that improves the Chebyshev scalar but lets at
    least one per-objective residual blow past the seed. The verdict must
    catch the regression and downgrade to 'partial' with a reason naming
    'regressed'."""
    import pytest

    pytest.importorskip("cheetah")

    lattice = _two_quad_lattice()
    # β_y_m=0.001 is unreachable in this length; β_x_m and α_x are reasonable.
    # MOBO will pick a front point that improves overall scalar at the cost
    # of one objective regressing.
    requirements = _requirements(
        objectives=["match beta_x = 3.0 m, beta_y = 0.001 m, alpha_x = 0.0"]
    )
    problem = build_optimization_problem(lattice, requirements)
    assert set(problem.objectives) == {
        "beta_x_match",
        "beta_y_match",
        "alpha_x_match",
    }

    opt_result = run_optimization(
        problem=problem,
        beam=_beam(),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=1,
        bayes_evaluations=2,
        seed=42,
    )

    # The MOBO run itself succeeded with a populated front — that's the
    # precondition for the regression clause to even fire.
    assert opt_result.status == "ok"
    assert opt_result.initial_losses is not None
    assert opt_result.best_losses is not None
    # Verify at least one objective regressed materially (>5%); otherwise
    # this test isn't actually exercising the regression branch.
    regressed_any = False
    for name in opt_result.objective_names:
        seed_val = opt_result.initial_losses[name]
        best_val = opt_result.best_losses[name]
        denom = max(abs(seed_val), 1.0e-9)
        if (best_val - seed_val) / denom > 0.05:
            regressed_any = True
            break
    assert regressed_any, "test setup failed to produce a regressed objective"

    # Wire the optimization result into a Run skeleton with a re-simulated
    # tuned_simulation that lands close enough to β_x=3.0 that the
    # target-miss clause stays silent — the regression clause is what we want
    # to fire.
    run = _empty_run()
    run.confirmed_requirements = requirements
    run.lattice_design = lattice
    run.simulation_result = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(10.0),
        per_element=[_twiss(10.0)],
        total_length_m=1.9,
    )
    run.optimization_result = opt_result
    run.tuned_simulation = SimulationResult(
        status="ok",
        incoming=_twiss(10.0),
        outgoing=_twiss(3.1),  # β=3.1 vs target 3.0 → inside 20% tolerance
        per_element=[_twiss(3.1)],
        total_length_m=1.9,
    )

    status, reason = _evaluate_run_quality(run, error=None)

    assert status == "partial"
    assert "regressed" in reason.lower()


# ---------------------------------------------------------------------------
# 7. Single-objective fallback still emits a one-entry front
# ---------------------------------------------------------------------------


def test_compute_pareto_front_single_objective_returns_one_entry_for_min():
    """The dashboard's Pareto-front rendering and the report's
    initial→recommended block both iterate ``result.pareto_front`` and call
    ``len(...)`` on it. The single-objective code path goes through the same
    filter, so verify a one-objective history degenerates to a single
    non-dominated entry — the global minimum."""
    objective_names = ["loss"]
    iterations = [
        _iter(0, {"loss": 5.0}, params={"k": 0.0}),
        _iter(1, {"loss": 2.0}, params={"k": 1.0}),
        _iter(2, {"loss": 8.0}, params={"k": 2.0}),
        _iter(3, {"loss": 2.0}, params={"k": 3.0}),  # tie — both kept
    ]

    front = _compute_pareto_front(iterations, objective_names)

    # 2.0 dominates 5.0 and 8.0; the two 2.0 points tie so both survive.
    assert len(front) == 2
    assert all(p.losses == {"loss": 2.0} for p in front)
    # Picker still returns a valid index for downstream UI / report code.
    assert pick_recommended_point(front, objective_names) == 0


# ---------------------------------------------------------------------------
# 8. Public helpers defend against empty inputs
# ---------------------------------------------------------------------------


def test_scalarize_objectives_returns_zero_on_empty_dict():
    """An empty losses dict has no worst component; the contract returns 0.0
    so a problem with zero declared objectives doesn't propagate inf into
    initial_loss / best_loss and crash the runs index."""
    assert scalarize_objectives({}) == 0.0


def test_pick_recommended_point_returns_none_on_empty_front():
    """An empty front must collapse to None without raising — the dashboard
    relies on this when an early-terminated MOBO run returns an empty front
    before the per-objective UI fields can be filled. Holds regardless of
    objective_names being empty or populated; the front guard runs first."""
    assert pick_recommended_point([], []) is None
    assert pick_recommended_point([], ["a", "b"]) is None


def test_pick_recommended_point_returns_none_on_empty_names_with_populated_front():
    """Empty ``objective_names`` with a populated front returns None — the L∞
    distance is undefined without axes, so the picker surfaces "no
    recommendation" rather than crashing. Mirrors the empty-front guard."""
    front = [ParetoPoint(params={"x": 0.0}, losses={"a": 0.0})]
    assert pick_recommended_point(front, []) is None


def test_run_optimization_single_objective_fallback_emits_one_entry_front():
    """Closes the loop on requirement #7 with a real run: even on the legacy
    EI path, ``run_optimization`` must populate ``pareto_front`` with one
    ParetoPoint and ``recommended_point_index == 0`` so downstream UI code
    that calls ``len(result.pareto_front)`` keeps working."""
    import pytest

    pytest.importorskip("cheetah")

    lattice = _two_quad_lattice()
    # One target field → single-objective fallback (legacy EI path).
    requirements = _requirements(objectives=["match beta_x = 5.0 m"])
    problem = build_optimization_problem(lattice, requirements)
    assert problem.single_objective_fallback is True

    result = run_optimization(
        problem=problem,
        beam=_beam(),
        lattice=lattice,
        requirements=requirements,
        random_evaluations=2,
        bayes_evaluations=2,
        seed=42,
    )

    assert result.status == "ok"
    assert len(result.pareto_front) == 1
    assert result.recommended_point_index == 0
    # And the per-objective vector is present so the dashboard's
    # initial→recommended table doesn't see None.
    assert result.best_losses is not None
    assert set(result.best_losses) == {"beta_x_match"}


# ---------------------------------------------------------------------------
# Cross-cutting: OptimizationResult schema invariants for an empty run
# ---------------------------------------------------------------------------


def test_optimization_result_accepts_empty_objective_names_and_empty_front():
    """The result schema must allow an empty objective list and an empty
    Pareto front — the shape ``_build_result`` produces when every probed
    point was infeasible. Catches a regression where a future model change
    accidentally tightens these fields and breaks past-run reload."""
    result = OptimizationResult(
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
        error="Every evaluated point was infeasible.",
    )

    assert result.pareto_front == []
    assert result.recommended_point_index is None
    assert result.objective_names == []
