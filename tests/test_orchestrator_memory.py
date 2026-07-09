"""Cross-stage variable freezing + per-stage variable subsets.

Commit 6/6 of step 3 — first commit that materially changes optimization
behavior: multi-objective runs partition variables per stage (quads for β
match, sextupoles for chromaticity) and stage N+1 sees stage N's tuned
variables as frozen constants baked into the starting lattice.
"""

from __future__ import annotations

import threading

import pytest

import agentic_accelerator_design.orchestrator as orch_module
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
    Sextupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import (
    ChromaticityMatch,
    MinimizeFinalBeta,
    TwissMatch,
)
from agentic_accelerator_design.orchestrator import (
    _variables_for_objective,
    derive_stage_plan,
    run_stage_plan,
)


def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1e9,
        twiss_x=TwissPlane(beta_m=10.0),
        twiss_y=TwissPlane(beta_m=10.0),
        emittance_x_normalized_m_rad=1e-6,
        emittance_y_normalized_m_rad=1e-6,
    )


def _mixed_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="mix",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(
                name="QF",
                length_m=0.2,
                k1_1_per_m2=2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Sextupole(
                name="SF",
                length_m=0.2,
                k2_1_per_m3=100.0,
                k2_1_per_m3_min=-500.0,
                k2_1_per_m3_max=500.0,
            ),
            Quadrupole(
                name="QD",
                length_m=0.2,
                k1_1_per_m2=-2.0,
                k1_1_per_m2_min=-4.0,
                k1_1_per_m2_max=4.0,
            ),
            Drift(name="D2", length_m=0.5),
        ],
    )


def _reqs() -> ParsedRequirements:
    return ParsedRequirements(
        goal="freeze-test",
        incoming=BeamDescription(beam=_beam()),
        objectives=[],
        notes=NotesBundle(),
    )


def _twiss() -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=5.0,
        alpha_x=0.0,
        beta_y_m=5.0,
        alpha_y=0.0,
        sigma_x_m=1e-4,
        sigma_y_m=1e-4,
        energy_eV=1e9,
    )


def _stub_sim(*a, **kw) -> SimulationResult:
    t = _twiss()
    return SimulationResult(
        status="ok",
        incoming=t,
        outgoing=t,
        per_element=[t],
        total_length_m=1.6,
    )


def _stub_opt(best_params: dict[str, float]) -> OptimizationResult:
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


# ---------------------------------------------------------------------------
# _variables_for_objective + derive_stage_plan(lattice=...)
# ---------------------------------------------------------------------------


def test_variables_for_objective_returns_only_quadrupole_vars_for_twiss_match():
    lattice = _mixed_lattice()
    vars_ = _variables_for_objective(lattice, TwissMatch(beta_x_m=3.0))
    assert vars_ == ["QF.k1_1_per_m2", "QD.k1_1_per_m2"]


def test_variables_for_objective_returns_only_sextupole_vars_for_chromaticity_match():
    lattice = _mixed_lattice()
    vars_ = _variables_for_objective(lattice, ChromaticityMatch(chromaticity_x=0.0))
    assert vars_ == ["SF.k2_1_per_m3"]


def test_variables_for_objective_returns_quadrupoles_for_minimize_final_beta():
    lattice = _mixed_lattice()
    vars_ = _variables_for_objective(lattice, MinimizeFinalBeta())
    assert vars_ == ["QF.k1_1_per_m2", "QD.k1_1_per_m2"]


def test_derive_stage_plan_with_lattice_populates_variables_include_per_kind():
    """Two objectives (Twiss + chromaticity) → two stages, each with its
    own include set narrowed to the natural element kind."""
    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    assert plan is not None
    assert plan.stages[0].variables_include == [
        "QF.k1_1_per_m2",
        "QD.k1_1_per_m2",
    ]
    assert plan.stages[1].variables_include == ["SF.k2_1_per_m3"]


def test_derive_stage_plan_without_lattice_leaves_variables_include_empty():
    """Back-compat: callers that don't pass lattice (e.g. pre-commit-6
    tests) get the pre-commit-6 shape — empty includes, meaning the stage
    tunes every derived variable."""
    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=None)
    assert plan.stages[0].variables_include == []
    assert plan.stages[1].variables_include == []


# ---------------------------------------------------------------------------
# run_stage_plan: frozen memory across stages
# ---------------------------------------------------------------------------


def test_run_stage_plan_freezes_stage_1_best_params_into_stage_2_starting_lattice(
    monkeypatch,
):
    """Stage 1 tunes QF/QD. Stage 2 sees QF/QD baked into its starting
    lattice via apply_parameters and excluded from its optimizer search
    (so run_optimization only tunes SF)."""
    captured: list[dict] = []

    def _fake_run_opt(*, lattice, problem, **kwargs):
        captured.append(
            {
                "lattice": lattice,
                "variables": list(problem.variables.keys()),
            }
        )
        # Stage 1 returns tuned quads; stage 2 returns tuned sextupole.
        if len(captured) == 1:
            return _stub_opt({"QF.k1_1_per_m2": 1.7, "QD.k1_1_per_m2": -1.9})
        return _stub_opt({"SF.k2_1_per_m3": 250.0})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_sim)

    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    results = run_stage_plan(plan, _mixed_lattice(), _reqs(), typed)

    assert [r.status for r in results] == ["ok", "ok"]
    # Stage 1 saw quadrupole variables only (include filter).
    assert sorted(captured[0]["variables"]) == [
        "QD.k1_1_per_m2",
        "QF.k1_1_per_m2",
    ]
    # Stage 2 saw sextupole variables only. QF/QD are frozen (excluded).
    assert captured[1]["variables"] == ["SF.k2_1_per_m3"]
    # And stage 2's starting lattice carries stage 1's tuned QF/QD.
    stage2_lattice = captured[1]["lattice"]
    qf = next(el for el in stage2_lattice.elements if el.name == "QF")
    qd = next(el for el in stage2_lattice.elements if el.name == "QD")
    assert qf.k1_1_per_m2 == 1.7
    assert qd.k1_1_per_m2 == -1.9


def test_run_stage_plan_frozen_dict_accumulates_across_multiple_stages(monkeypatch):
    """After three stages, memory.frozen contains keys from all three
    (indirectly observable: stage 3's optimizer sees stages 1+2's
    variables excluded)."""
    captured: list[list[str]] = []

    def _fake_run_opt(*, problem, **kwargs):
        captured.append(list(problem.variables.keys()))
        # Vary best_params per stage so frozen dict grows deterministically.
        stage_idx = len(captured)
        if stage_idx == 1:
            return _stub_opt({"QF.k1_1_per_m2": 1.0})
        elif stage_idx == 2:
            return _stub_opt({"SF.k2_1_per_m3": 100.0})
        return _stub_opt({"QD.k1_1_per_m2": -1.5})

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_sim)

    # Hand-craft a plan where each stage's include isolates one variable
    # so we can watch frozen grow.
    from agentic_accelerator_design.models import StagePlan, StageSpec

    plan = StagePlan(
        stages=[
            StageSpec(id="s1", objectives=[0], variables_include=["QF.k1_1_per_m2"]),
            StageSpec(
                id="s2",
                objectives=[1],
                variables_include=["SF.k2_1_per_m3"],
                starting_lattice_from="s1",
            ),
            StageSpec(
                id="s3",
                objectives=[2],
                variables_include=["QD.k1_1_per_m2"],
                starting_lattice_from="s2",
            ),
        ]
    )
    typed = [
        TwissMatch(beta_x_m=3.0),
        ChromaticityMatch(chromaticity_x=0.0),
        MinimizeFinalBeta(),
    ]
    results = run_stage_plan(plan, _mixed_lattice(), _reqs(), typed)

    assert [r.status for r in results] == ["ok", "ok", "ok"]
    assert captured == [
        ["QF.k1_1_per_m2"],
        ["SF.k2_1_per_m3"],
        ["QD.k1_1_per_m2"],
    ]


def test_run_stage_plan_frozen_memory_survives_stage_reset_via_starting_lattice_none(
    monkeypatch,
):
    """When a stage's starting_lattice_from is None (documented: reset to
    base lattice), the FROZEN values from prior stages still get applied
    on top of the base — the "reset" is only for element structure/kind,
    not for tuned values. This matches the physicist intent: 'don't
    unfreeze QF just because you're starting from a fresh lattice.'"""
    captured: list[LatticeDesign] = []

    def _fake_run_opt(*, lattice, problem, **kwargs):
        captured.append(lattice)
        return _stub_opt(
            {"QF.k1_1_per_m2": 2.5} if len(captured) == 1 else {"SF.k2_1_per_m3": 50}
        )

    monkeypatch.setattr(orch_module, "run_optimization", _fake_run_opt)
    monkeypatch.setattr(orch_module, "simulate_design", _stub_sim)

    from agentic_accelerator_design.models import StagePlan, StageSpec

    plan = StagePlan(
        stages=[
            StageSpec(id="s1", objectives=[0], variables_include=["QF.k1_1_per_m2"]),
            StageSpec(
                id="s2",
                objectives=[1],
                variables_include=["SF.k2_1_per_m3"],
                starting_lattice_from=None,  # explicit reset
            ),
        ]
    )
    typed = [TwissMatch(beta_x_m=3.0), ChromaticityMatch(chromaticity_x=0.0)]
    results = run_stage_plan(plan, _mixed_lattice(), _reqs(), typed)

    assert [r.status for r in results] == ["ok", "ok"]
    # Stage 2 reset to base but the frozen QF value is baked in.
    stage2_lattice = captured[1]
    qf = next(el for el in stage2_lattice.elements if el.name == "QF")
    assert qf.k1_1_per_m2 == 2.5


# ---------------------------------------------------------------------------
# Single-stage byte-parity preserved (regression protection)
# ---------------------------------------------------------------------------


def test_derive_stage_plan_single_objective_still_produces_one_stage():
    """The single-objective-parity guarantee from commit 3 must hold —
    commit 6's per-stage inference still emits exactly one stage for a
    single-typed-objective input, and that stage's include narrows to
    quadrupoles (a proper subset for the mixed lattice; identical for a
    quad-only lattice)."""
    typed = [MinimizeFinalBeta()]
    plan = derive_stage_plan(_reqs(), typed, lattice=_mixed_lattice())
    assert plan is not None
    assert len(plan.stages) == 1
    assert plan.stages[0].variables_include == [
        "QF.k1_1_per_m2",
        "QD.k1_1_per_m2",
    ]
