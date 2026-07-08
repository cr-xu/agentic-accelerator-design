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


def _v2_inputs():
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, _ = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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


def test_judge_sparse_eval_receives_chromaticity_in_prompt():
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    requirements, lattice, sim, opt = _v2_inputs()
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
    assert "no LLM was invoked" in body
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
    requirements, lattice, sim, opt = _v2_inputs()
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
