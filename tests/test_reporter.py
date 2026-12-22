import json

import pytest

from agentic_accelerator_design.chromaticity import Chromaticity
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    LatticeDesign,
    NotesBundle,
    OptimizationResult,
    ParetoPoint,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.reporter import (
    build_deterministic_report,
    generate_report,
    judge_sparse_eval,
)


def _report_inputs():
    requirements = ParsedRequirements(
        goal="match β=3m",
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
    )
    lattice = LatticeDesign(
        name="L",
        elements=[Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.0)],
    )
    twiss = TwissPoint(
        s_m=0.0,
        beta_x_m=10.0,
        alpha_x=0.0,
        beta_y_m=10.0,
        alpha_y=0.0,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )
    sim = SimulationResult(
        status="ok",
        incoming=twiss,
        outgoing=twiss,
        per_element=[twiss],
        total_length_m=0.2,
    )
    opt = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=0.5,
        best_params={"QF.k1_1_per_m2": 1.5},
        iterations=[],
        total_iterations=10,
    )
    return requirements, lattice, sim, opt


def test_generate_report_parses_structured_json_output():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m",
        provider=None,
        api_key="k",
        api_base="https://x/v1",
    )

    def fake(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "name": "FODO β=3m, 1 GeV e⁻",
                                "report": "## Summary\n\nLoss dropped 10 → 0.5.",
                            }
                        )
                    }
                }
            ]
        }

    out = generate_report(requirements, lattice, sim, opt, sim, config, fake)

    assert out.name == "FODO β=3m, 1 GeV e⁻"
    assert "Summary" in out.report


def test_generate_report_strips_markdown_fences():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m",
        provider=None,
        api_key="k",
        api_base="https://x/v1",
    )
    payload = json.dumps({"name": "X", "report": "Y"})

    def fake(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    out = generate_report(requirements, lattice, sim, opt, None, config, fake)

    assert out.name == "X" and out.report == "Y"


def test_generate_report_rejects_oversized_name():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m",
        provider=None,
        api_key="k",
        api_base="https://x/v1",
    )

    def fake(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "name": "x" * 200,
                                "report": "y",
                            }
                        )
                    }
                }
            ]
        }

    with pytest.raises(Exception):
        generate_report(requirements, lattice, sim, opt, None, config, fake)


def test_judge_sparse_eval_parses_feasible_verdict():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )

    def fake(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasible": True,
                                "reason": "Loss dropped from 10 to 0.5 across 5 evals.",
                                "confidence": "high",
                            }
                        )
                    }
                }
            ]
        }

    verdict = judge_sparse_eval(requirements, lattice, opt, config, fake)

    assert verdict.feasible is True
    assert verdict.confidence == "high"
    assert "0.5" in verdict.reason


def test_judge_sparse_eval_strips_json_fences_and_marks_infeasible():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    payload = json.dumps(
        {
            "feasible": False,
            "reason": "Loss stuck at 10 — topology cannot reach beta=3 with two quads.",
            "confidence": "medium",
        }
    )

    def fake(**kwargs):
        return {"choices": [{"message": {"content": "```json\n" + payload + "\n```"}}]}

    verdict = judge_sparse_eval(requirements, lattice, opt, config, fake)

    assert verdict.feasible is False
    assert "topology" in verdict.reason


def test_generate_report_includes_per_objective_residuals_when_populated():
    """When MOBO has populated per-objective vectors on the result, the report
    LLM must see the initial → recommended residuals per objective, not just
    the scalar headline."""
    requirements, lattice, sim, _ = _report_inputs()
    opt = OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=0.5,
        best_params={"QF.k1_1_per_m2": 1.5},
        objective_names=["beta_x_match", "beta_y_match"],
        initial_losses={"beta_x_match": 10.0, "beta_y_match": 4.0},
        best_losses={"beta_x_match": 0.5, "beta_y_match": 0.2},
        pareto_front=[
            ParetoPoint(
                params={"QF.k1_1_per_m2": 1.5},
                losses={"beta_x_match": 0.5, "beta_y_match": 0.2},
            )
        ],
        recommended_point_index=0,
        iterations=[],
        total_iterations=10,
    )
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    captured = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "x", "report": "y"})}}
            ]
        }

    generate_report(requirements, lattice, sim, opt, sim, config, fake)

    user_msg = captured["messages"][1]["content"]
    assert "Per-objective residuals" in user_msg
    assert "beta_x_match" in user_msg
    assert "beta_y_match" in user_msg
    assert "Pareto front" in user_msg


def test_generate_report_includes_chromaticity_in_prompt_when_present():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    captured = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "x", "report": "y"})}}
            ]
        }

    chrom = Chromaticity(xi_x=-0.7, xi_y=-0.4, well_defined=True)
    generate_report(
        requirements, lattice, sim, opt, sim, config, fake, chromaticity=chrom
    )

    user_msg = captured["messages"][1]["content"]
    assert "Chromaticity" in user_msg
    assert "-0.7" in user_msg


def test_generate_report_includes_objective_program_in_prompt_when_present():
    """M2 seam: when an ObjectiveProgram is passed, the report prompt gains a
    block naming the program and quoting its rationale + source so the
    report narrator can explain the LLM's physics translation."""
    from agentic_accelerator_design.objectives_transform import ObjectiveProgram

    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    captured = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "x", "report": "y"})}}
            ]
        }

    program = ObjectiveProgram(
        name="llm_generated",
        source=(
            '"""Momentum resolution proxy via |η_x|/σ_x."""\n'
            "def objective(sim_output):\n"
            "    out = sim_output.result.outgoing\n"
            "    return {'resolution': -abs(out.dispersion_x_m) / out.sigma_x_m}\n"
        ),
        rationale="Momentum resolution ≈ |R_16|/σ_x at the screen; approximated R_16 by η_x.",
    )
    generate_report(
        requirements,
        lattice,
        sim,
        opt,
        sim,
        config,
        fake,
        objective_program=program,
    )

    user_msg = captured["messages"][1]["content"]
    assert "llm_generated" in user_msg
    assert "Momentum resolution" in user_msg
    assert "-abs(out.dispersion_x_m) / out.sigma_x_m" in user_msg


def test_judge_sparse_eval_receives_chromaticity_in_prompt():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    captured = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasible": True,
                                "reason": "ξ converging",
                                "confidence": "high",
                            }
                        )
                    }
                }
            ]
        }

    chrom = Chromaticity(xi_x=-0.5, xi_y=-0.3, well_defined=True)
    judge_sparse_eval(requirements, lattice, opt, config, fake, chromaticity=chrom)

    user_msg = captured["messages"][1]["content"]
    assert "Chromaticity" in user_msg
    assert "-0.5" in user_msg


def test_judge_sparse_eval_marks_unstable_cell_in_prompt():
    requirements, lattice, sim, opt = _report_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1"
    )
    captured = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "feasible": False,
                                "reason": "x",
                                "confidence": "high",
                            }
                        )
                    }
                }
            ]
        }

    bad = Chromaticity(xi_x=None, xi_y=None, well_defined=False)
    judge_sparse_eval(requirements, lattice, opt, config, fake, chromaticity=bad)

    user_msg = captured["messages"][1]["content"]
    assert "undefined" in user_msg or "unstable" in user_msg


def _tuned_twiss():
    return TwissPoint(
        s_m=1.0,
        beta_x_m=3.0,
        alpha_x=0.1,
        beta_y_m=3.0,
        alpha_y=-0.1,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )


def test_build_deterministic_report_stable_shape():
    requirements, lattice, sim, opt = _report_inputs()
    tuned_sim = SimulationResult(
        status="ok",
        incoming=sim.incoming,
        outgoing=_tuned_twiss(),
        per_element=[sim.incoming, _tuned_twiss()],
        total_length_m=1.0,
    )
    # Per-objective residuals require both dicts + objective_names populated.
    opt_with_residuals = opt.model_copy(
        update={
            "objective_names": ["beta_x_final", "beta_y_final"],
            "initial_losses": {"beta_x_final": 7.0, "beta_y_final": 7.0},
            "best_losses": {"beta_x_final": 0.0, "beta_y_final": 0.0},
        }
    )

    output = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt_with_residuals,
        tuned_simulation=tuned_sim,
        lattice_file_path="/hpc/runs/user.lte",
        beam_file_path="/hpc/runs/user_beam.pkl",
    )

    assert 1 <= len(output.name) <= 80
    assert "user.lte" in output.name
    assert "user_beam.pkl" in output.name
    body = output.report
    # Prose must not lie about LLM involvement.
    assert "No LLM was invoked" in body
    assert f"The evaluated line is `{lattice.name}`" in body
    # Objectives, lattice summary, optimization + Twiss tables all present.
    assert "## Objectives" in body
    assert "match beta_x = 3.0 m and beta_y = 3.0 m" in body
    assert "## Lattice" in body
    assert "1× quadrupole" in body
    assert "## Optimization" in body
    assert "10 evaluations" in body
    assert "beta_x_final" in body
    assert "## Twiss at exit" in body
    assert "β_x [m]" in body


def test_build_deterministic_report_truncates_long_paths_within_name_limit():
    requirements, lattice, sim, opt = _report_inputs()
    long_lat = "extremely_long_lattice_filename_that_exceeds_the_budget.lte"
    long_beam = "another_very_long_beam_distribution_filename.pkl"

    output = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=None,
        tuned_simulation=None,
        lattice_file_path=f"/tmp/{long_lat}",
        beam_file_path=f"/tmp/{long_beam}",
    )

    assert len(output.name) <= 80
    assert output.name.startswith("Optimized ")


# ---------------------------------------------------------------------------
# Step 4 commit 2: per-stage StageReports from build_deterministic_report
# ---------------------------------------------------------------------------


def _tuned_point(beta: float = 3.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta,
        alpha_x=0.0,
        beta_y_m=beta,
        alpha_y=0.0,
        sigma_x_m=1e-4,
        sigma_y_m=1e-4,
        energy_eV=1e9,
    )


def _tuned_sim(beta: float = 3.0) -> SimulationResult:
    t = _tuned_point(beta)
    return SimulationResult(
        status="ok", incoming=t, outgoing=t, per_element=[t], total_length_m=1.0
    )


def _opt_ok(initial=1.0, best=0.05, iters=25) -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=initial,
        best_loss=best,
        objective_names=["loss"],
        initial_losses={"loss": initial},
        best_losses={"loss": best},
        pareto_front=[],
        recommended_point_index=None,
        best_params={"QF.k1_1_per_m2": 1.5},
        iterations=[],
        total_iterations=iters,
        error=None,
    )


def test_build_deterministic_report_default_stage_reports_empty_for_legacy_call():
    """0-stage byte-parity: legacy call with no stage_results returns an
    empty stage_reports list — same as before commit 4."""
    requirements, lattice, sim, opt = _report_inputs()
    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=None,
        lattice_file_path=None,
        beam_file_path=None,
    )
    assert out.stage_reports == []
    # And no ## Stages markdown block leaks in.
    assert "## Stages" not in out.report


def test_build_deterministic_report_emits_one_stage_report_per_stage_result():
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import TwissMatch

    requirements, lattice, sim, opt = _report_inputs()
    typed = [TwissMatch(beta_x_m=3.0, beta_y_m=3.0)]
    plan = StagePlan(
        stages=[
            StageSpec(id="stage-1", description="Match target Twiss", objectives=[0])
        ]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )

    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        lattice_file_path=None,
        beam_file_path=None,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )

    assert len(out.stage_reports) == 1
    sr = out.stage_reports[0]
    assert sr.stage_id == "stage-1"
    assert sr.status == "done"
    assert sr.description == "Match target Twiss"
    assert sr.initial_loss == 1.0
    assert sr.best_loss == 0.05
    assert sr.iterations == 25
    # TwissMatch objective → β_x/β_y metrics from the tuned outgoing Twiss.
    metric_names = [m.name for m in sr.metrics]
    assert "beta_x_out" in metric_names
    assert "beta_y_out" in metric_names
    beta_x = next(m for m in sr.metrics if m.name == "beta_x_out")
    assert beta_x.value == 3.0
    assert beta_x.initial == 3.0  # target
    # Markdown body carries the ## Stages block as a table row.
    assert "## Stages" in out.report
    assert "**stage-1**" in out.report
    assert "| done |" in out.report


def test_build_deterministic_report_maps_skipped_stage_result_to_skipped_report():
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec

    requirements, lattice, sim, opt = _report_inputs()
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match", objectives=[0])]
    )
    skipped = StageResult(stage_id="stage-1", status="skipped")

    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=None,
        lattice_file_path=None,
        beam_file_path=None,
        stage_results=[skipped],
        stage_plan=plan,
        typed_objectives=[],
    )

    assert len(out.stage_reports) == 1
    sr = out.stage_reports[0]
    assert sr.status == "skipped"
    assert sr.initial_loss is None
    assert sr.best_loss is None
    assert "| **stage-1** | skipped |" in out.report


def test_build_deterministic_report_maps_failed_stage_result_to_error_report():
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec

    requirements, lattice, sim, opt = _report_inputs()
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match", objectives=[0])]
    )
    failed = StageResult(stage_id="stage-1", status="failed", error="beam diverged")

    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=None,
        lattice_file_path=None,
        beam_file_path=None,
        stage_results=[failed],
        stage_plan=plan,
        typed_objectives=[],
    )

    assert out.stage_reports[0].status == "error"
    assert out.stage_reports[0].error == "beam diverged"
    assert "beam diverged" in out.report


def test_build_deterministic_report_chromaticity_stage_emits_xi_metrics():
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import ChromaticityMatch

    requirements, lattice, sim, opt = _report_inputs()
    typed = [ChromaticityMatch(chromaticity_x=0.0, chromaticity_y=0.0)]
    plan = StagePlan(
        stages=[
            StageSpec(id="stage-1", description="Correct chromaticity", objectives=[0])
        ]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(),
    )

    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(),
        lattice_file_path=None,
        beam_file_path=None,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )

    names = [m.name for m in out.stage_reports[0].metrics]
    assert "chrom_x_target" in names
    assert "chrom_y_target" in names


def test_build_deterministic_report_two_stages_preserves_plan_order():
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import (
        ChromaticityMatch,
        TwissMatch,
    )

    requirements, lattice, sim, opt = _report_inputs()
    typed = [
        TwissMatch(beta_x_m=3.0, beta_y_m=3.0),
        ChromaticityMatch(chromaticity_x=0.0),
    ]
    plan = StagePlan(
        stages=[
            StageSpec(id="stage-1", description="Match Twiss", objectives=[0]),
            StageSpec(
                id="stage-2",
                description="Correct chromaticity",
                objectives=[1],
                starting_lattice_from="stage-1",
            ),
        ]
    )
    r1 = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(initial=1.0, best=0.05, iters=25),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )
    r2 = StageResult(
        stage_id="stage-2",
        status="ok",
        optimization_result=_opt_ok(initial=0.5, best=0.01, iters=18),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )

    out = build_deterministic_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        lattice_file_path=None,
        beam_file_path=None,
        stage_results=[r1, r2],
        stage_plan=plan,
        typed_objectives=typed,
    )

    assert [sr.stage_id for sr in out.stage_reports] == ["stage-1", "stage-2"]
    assert out.stage_reports[0].best_loss == 0.05
    assert out.stage_reports[1].best_loss == 0.01
    assert out.stage_reports[1].iterations == 18
    # Both stage lines appear in markdown body in plan order (table rows).
    lines = out.report.split("\n")
    stage_lines = [ln for ln in lines if ln.startswith("| **stage-")]
    assert stage_lines[0].startswith("| **stage-1**")
    assert stage_lines[1].startswith("| **stage-2**")


# ---------------------------------------------------------------------------
# Step 4 commit 3: LLM reporter emits stage_reports + deterministic fallback
# ---------------------------------------------------------------------------


def test_generate_report_uses_llm_stage_reports_when_valid():
    """LLM returns a well-formed stage_reports array — the reporter passes
    it through unchanged (falling back to deterministic on missing ids
    only if the LLM skipped any stage)."""
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import TwissMatch

    requirements, lattice, sim, opt = _report_inputs()
    typed = [TwissMatch(beta_x_m=3.0, beta_y_m=3.0)]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match Twiss", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )

    llm_payload = {
        "name": "LLM Run",
        "report": "Long-form report body",
        "stage_reports": [
            {
                "stage_id": "stage-1",
                "description": "Match Twiss",
                "status": "done",
                "kind": "optimizer",
                "metrics": [],
                "notes": "LLM's per-stage narrative for stage 1.",
                "initial_loss": 1.0,
                "best_loss": 0.05,
                "iterations": 25,
                "error": None,
            }
        ],
    }

    def _fake_client(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(llm_payload)}}]}

    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    output = generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_fake_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )

    assert output.name == "LLM Run"
    assert output.report == "Long-form report body"
    assert len(output.stage_reports) == 1
    # LLM's narrative wins when it's valid.
    assert output.stage_reports[0].notes == "LLM's per-stage narrative for stage 1."


def test_generate_report_falls_back_to_deterministic_stage_reports_on_validation_error():
    """LLM returns an invalid stage_reports payload — the reporter must
    swap in the deterministic version so the frontend still has cards to
    render. Top-level name/report from the LLM are preserved."""
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import MinimizeFinalBeta

    requirements, lattice, sim, opt = _report_inputs()
    typed = [MinimizeFinalBeta()]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Focus", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )

    bad_payload = {
        "name": "LLM Run",
        "report": "Body",
        # Invalid: skipped stage can't have losses.
        "stage_reports": [
            {
                "stage_id": "stage-1",
                "status": "skipped",
                "initial_loss": 1.0,
            }
        ],
    }

    def _fake_client(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad_payload)}}]}

    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    output = generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_fake_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )

    assert output.name == "LLM Run"
    assert output.report == "Body"
    # Deterministic fallback ran — status is 'done' not 'skipped'.
    assert output.stage_reports[0].status == "done"
    assert output.stage_reports[0].best_loss == 0.05


def test_generate_report_falls_back_when_llm_omits_stage_reports_on_multi_stage_run():
    """LLM forgets the stage_reports field entirely on a multi-stage run —
    the reporter uses the deterministic version so the frontend has
    something to render."""
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import MinimizeFinalBeta

    requirements, lattice, sim, opt = _report_inputs()
    typed = [MinimizeFinalBeta()]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Focus", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )

    payload_no_stages = {"name": "LLM Run", "report": "Body"}

    def _fake_client(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(payload_no_stages)}}]}

    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    output = generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_fake_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )

    assert len(output.stage_reports) == 1
    assert output.stage_reports[0].stage_id == "stage-1"


def test_generate_report_stage_reports_empty_for_zero_stage_call():
    """No stage_results passed (legacy caller) → stage_reports=[]. The
    LLM's [] is trusted; anything else would fall back to [] as well
    since the deterministic reporter returns [] with no stage_results."""
    requirements, lattice, sim, opt = _report_inputs()

    def _fake_client(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "name": "Legacy Run",
                                "report": "Body",
                                "stage_reports": [],
                            }
                        )
                    }
                }
            ]
        }

    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    output = generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=None,
        config=config,
        completion_client=_fake_client,
    )
    assert output.stage_reports == []


def test_generate_report_prompt_includes_stages_block_when_stage_results_present():
    """The LLM prompt should teach the model what stages ran — verify the
    'Stages' block appears in the user message."""
    from agentic_accelerator_design.models import StagePlan, StageResult, StageSpec
    from agentic_accelerator_design.objectives_transform import TwissMatch

    captured: list[dict] = []

    def _capture_client(**kwargs):
        captured.append(kwargs)
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "n", "report": "r"})}}
            ]
        }

    requirements, lattice, sim, opt = _report_inputs()
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match Twiss", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
    )
    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_capture_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )
    user_msg = captured[0]["messages"][1]["content"]
    assert "Stages" in user_msg
    assert "stage-1" in user_msg
    assert "twiss_match" in user_msg


# ---------------------------------------------------------------------------
# Step 5 commit 3: stage verdict threaded into the reporter LLM prompt
# ---------------------------------------------------------------------------


def test_generate_report_prompt_includes_stage_verdict_reason():
    """A populated StageVerdict (confidence > 0) should surface in the
    'Stages' block so the reporter LLM narrates the judge's take."""
    from agentic_accelerator_design.models import (
        StagePlan,
        StageResult,
        StageSpec,
        StageVerdict,
    )
    from agentic_accelerator_design.objectives_transform import TwissMatch

    captured: list[dict] = []

    def _capture_client(**kwargs):
        captured.append(kwargs)
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "n", "report": "r"})}}
            ]
        }

    requirements, lattice, sim, opt = _report_inputs()
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match Twiss", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
        verdict=StageVerdict(
            feasible=True,
            confidence=0.85,
            reason="β_x match within 2% of target; α_x closed to 0.03.",
            next_action="accept",
        ),
    )
    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_capture_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )
    user_msg = captured[0]["messages"][1]["content"]
    assert "judge:" in user_msg
    assert "feasible=True" in user_msg
    assert "next_action=accept" in user_msg
    assert "β_x match within 2%" in user_msg


def test_generate_report_prompt_omits_placeholder_verdict():
    """A zero-confidence placeholder verdict (fast path / judge exception)
    carries no signal — it should NOT be threaded into the prompt so the
    reporter LLM doesn't hallucinate a judge that never really ran."""
    from agentic_accelerator_design.models import (
        StagePlan,
        StageResult,
        StageSpec,
        StageVerdict,
    )
    from agentic_accelerator_design.objectives_transform import TwissMatch

    captured: list[dict] = []

    def _capture_client(**kwargs):
        captured.append(kwargs)
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "n", "report": "r"})}}
            ]
        }

    requirements, lattice, sim, opt = _report_inputs()
    typed = [TwissMatch(beta_x_m=3.0)]
    plan = StagePlan(
        stages=[StageSpec(id="stage-1", description="Match Twiss", objectives=[0])]
    )
    stage_result = StageResult(
        stage_id="stage-1",
        status="ok",
        optimization_result=_opt_ok(),
        tuned_lattice=lattice,
        simulation_result=_tuned_sim(3.0),
        verdict=StageVerdict(
            feasible=True,
            confidence=0.0,
            reason="no LLM configured; stage judge skipped",
            next_action="accept",
        ),
    )
    config = LLMRuntimeConfig(
        model="fake",
        provider="openai",
        api_key="sk-fake",
        api_base="https://fake.example.com/v1",
    )
    generate_report(
        requirements=requirements,
        lattice=lattice,
        simulation=sim,
        optimization=opt,
        tuned_simulation=_tuned_sim(3.0),
        config=config,
        completion_client=_capture_client,
        stage_results=[stage_result],
        stage_plan=plan,
        typed_objectives=typed,
    )
    user_msg = captured[0]["messages"][1]["content"]
    assert "judge:" not in user_msg
    assert "no LLM configured" not in user_msg
