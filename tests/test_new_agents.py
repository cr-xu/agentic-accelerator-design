"""Tests for the four new LLM-backed Academy agents."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from agentic_accelerator_design.models import (
    LatticeDesignTemplate,
    OptimizationSpec,
    ParsedRequirements,
    SimulationSpec,
    SimulationTemplate,
)

# ---------------------------------------------------------------------------
# Helper — fake LiteLLM response
# ---------------------------------------------------------------------------


def _fake_completion(content: str):
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _patch_env():
    return patch.dict(
        "os.environ",
        {
            "AAD_MODEL": "gpt-4o-mini",
            "AAD_API_KEY": "test-key",
            "AAD_API_BASE": "https://api.example.com/v1",
        },
    )


# ---------------------------------------------------------------------------
# RequirementParserAgent
# ---------------------------------------------------------------------------


class TestRequirementParserAgent:
    def test_parse_returns_requirements_dict(self):
        from agentic_accelerator_design.agents import RequirementParserAgent

        payload = ParsedRequirements(
            task_description="Match betas in FODO",
            lattice_template="fixed_fodo",
            beam_energy_eV=1e8,
            beam_emittance_x_m_rad=1e-6,
            beam_emittance_y_m_rad=1e-6,
            beam_beta_x_m=2.0,
            beam_beta_y_m=2.0,
            drift_length_m=1.0,
            quadrupole_length_m=0.2,
            final_drift_length_m=0.5,
            target_beta_x_m=3.0,
            target_beta_y_m=3.0,
        ).model_dump_json()

        agent = RequirementParserAgent()
        with (
            _patch_env(),
            patch(
                "agentic_accelerator_design.llm_clients._litellm_completion",
                return_value=_fake_completion(payload),
            ),
        ):
            result = asyncio.run(agent.parse("I need a FODO cell for 100 MeV protons"))

        assert result["lattice_template"] == "fixed_fodo"
        assert result["beam_energy_eV"] == pytest.approx(1e8)


# ---------------------------------------------------------------------------
# DesignPlannerAgent
# ---------------------------------------------------------------------------


class TestDesignPlannerAgent:
    def test_plan_returns_design_dict(self):
        from agentic_accelerator_design.agents import DesignPlannerAgent

        payload = LatticeDesignTemplate(
            template_name="fixed_fodo",
            drift_length_m=1.0,
            quadrupole_length_m=0.2,
            final_drift_length_m=0.5,
            rationale="Standard FODO",
        ).model_dump_json()

        requirements_data = ParsedRequirements(
            task_description="Match betas",
            lattice_template="fixed_fodo",
            beam_energy_eV=1e8,
            beam_emittance_x_m_rad=1e-6,
            beam_emittance_y_m_rad=1e-6,
            beam_beta_x_m=2.0,
            beam_beta_y_m=2.0,
            drift_length_m=1.0,
            quadrupole_length_m=0.2,
            final_drift_length_m=0.5,
            target_beta_x_m=3.0,
            target_beta_y_m=3.0,
        ).model_dump(mode="json")

        agent = DesignPlannerAgent()
        with (
            _patch_env(),
            patch(
                "agentic_accelerator_design.llm_clients._litellm_completion",
                return_value=_fake_completion(payload),
            ),
        ):
            result = asyncio.run(agent.plan(requirements_data))

        assert result["template_name"] == "fixed_fodo"
        assert result["drift_length_m"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# OptimizationConfigLLMAgent
# ---------------------------------------------------------------------------


class TestOptimizationConfigLLMAgent:
    def test_build_returns_optimization_spec(self):
        from agentic_accelerator_design.agents import OptimizationConfigLLMAgent

        payload = OptimizationSpec(
            generator={"name": "expected_improvement", "seed": 42},
            vocs={
                "variables": {"qf_k1": [0.0, 8.0], "qd_k1": [-8.0, 0.0]},
                "objectives": {"beta_loss": "MINIMIZE"},
                "observables": ["beta_x_m", "beta_y_m"],
            },
            seed=42,
            random_evaluations=5,
            bayes_evaluations=10,
        ).model_dump_json()

        requirements_data = ParsedRequirements(
            task_description="Match betas",
            lattice_template="fixed_fodo",
            beam_energy_eV=1e8,
            beam_emittance_x_m_rad=1e-6,
            beam_emittance_y_m_rad=1e-6,
            beam_beta_x_m=2.0,
            beam_beta_y_m=2.0,
            drift_length_m=1.0,
            quadrupole_length_m=0.2,
            final_drift_length_m=0.5,
            target_beta_x_m=3.0,
            target_beta_y_m=3.0,
        ).model_dump(mode="json")

        design_data = LatticeDesignTemplate(
            template_name="fixed_fodo",
            drift_length_m=1.0,
            quadrupole_length_m=0.2,
            final_drift_length_m=0.5,
        ).model_dump(mode="json")

        agent = OptimizationConfigLLMAgent()
        with (
            _patch_env(),
            patch(
                "agentic_accelerator_design.llm_clients._litellm_completion",
                return_value=_fake_completion(payload),
            ),
        ):
            result = asyncio.run(agent.build(requirements_data, design_data))

        spec = OptimizationSpec.model_validate(result)
        assert "qf_k1" in spec.vocs["variables"]
        assert "beta_loss" in spec.vocs["objectives"]
