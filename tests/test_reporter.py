import json

import pytest

from agentic_accelerator_design.chromaticity import Chromaticity
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamInput,
    LatticeDesign,
    NotesBundle,
    OptimizationResult,
    ParetoPoint,
    ParsedRequirements,
    Quadrupole,
    ResultRecord,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.reporter import (
    LiteLLMReporter,
    generate_report,
    judge_sparse_eval,
)


def test_litellm_reporter_uses_injected_client():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        assert kwargs["api_base"] == "https://llm.example.test/v1"
        return {"choices": [{"message": {"content": "# Report\n\nDone."}}]}

    result = ResultRecord(
        status="success",
        initial_loss=1.0,
        best_loss=0.5,
        best_parameters={"qf_k1": 1.0, "qd_k1": -1.0},
        final_beta={"beta_x_m": 3.0, "beta_y_m": 3.0},
    )
    config = LLMRuntimeConfig(
        model="provider/model",
        provider=None,
        api_key="secret",
        api_base="https://llm.example.test/v1",
    )

    report = LiteLLMReporter(fake_completion).generate(result, config)

    assert report.startswith("# Report")


def _v2_inputs():
    requirements = ParsedRequirements(
        summary="match β=3m",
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
