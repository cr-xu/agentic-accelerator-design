import json

import pytest

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamInput,
    LatticeDesign,
    NotesBundle,
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    ResultRecord,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.reporter import LiteLLMReporter, generate_report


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
            particle="electron", energy_eV=1.0e9,
            twiss_x=TwissPlane(beta_m=10.0), twiss_y=TwissPlane(beta_m=10.0),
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
        s_m=0.0, beta_x_m=10.0, alpha_x=0.0, beta_y_m=10.0, alpha_y=0.0,
        sigma_x_m=0.0, sigma_y_m=0.0, energy_eV=1.0e9,
    )
    sim = SimulationResult(
        status="ok", incoming=twiss, outgoing=twiss, per_element=[twiss],
        total_length_m=0.2,
    )
    opt = OptimizationResult(
        status="ok", initial_loss=10.0, best_loss=0.5,
        best_params={"QF.k1_1_per_m2": 1.5}, iterations=[], total_iterations=10,
    )
    return requirements, lattice, sim, opt


def test_generate_report_parses_structured_json_output():
    requirements, lattice, sim, opt = _v2_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1",
    )

    def fake(**kwargs):
        return {"choices": [{"message": {"content": json.dumps({
            "name": "FODO β=3m, 1 GeV e⁻",
            "report": "## Summary\n\nLoss dropped 10 → 0.5.",
        })}}]}

    out = generate_report(requirements, lattice, sim, opt, sim, config, fake)

    assert out.name == "FODO β=3m, 1 GeV e⁻"
    assert "Summary" in out.report


def test_generate_report_strips_markdown_fences():
    requirements, lattice, sim, opt = _v2_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1",
    )
    payload = json.dumps({"name": "X", "report": "Y"})

    def fake(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    out = generate_report(requirements, lattice, sim, opt, None, config, fake)

    assert out.name == "X" and out.report == "Y"


def test_generate_report_rejects_oversized_name():
    requirements, lattice, sim, opt = _v2_inputs()
    config = LLMRuntimeConfig(
        model="p/m", provider=None, api_key="k", api_base="https://x/v1",
    )

    def fake(**kwargs):
        return {"choices": [{"message": {"content": json.dumps({
            "name": "x" * 200,
            "report": "y",
        })}}]}

    with pytest.raises(Exception):
        generate_report(requirements, lattice, sim, opt, None, config, fake)
