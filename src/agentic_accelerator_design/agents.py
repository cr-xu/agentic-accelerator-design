"""Academy agent definitions for the v1 demo."""

from __future__ import annotations

from .academy_compat import Agent, action
from .config import resolve_report_llm_config
from .models import DesignRequest, OptimizationSpec, ResultRecord, SimulationSpec
from .optimization import XoptRunner, build_optimization_spec
from .reporter import LiteLLMReporter
from .simulation import FodoSimulation, build_simulation_spec

SUPPORTED_V1_AGENT_TYPES = {
    "planner": "static_fodo",
    "simulation": "cheetah_static_fodo",
    "optimization_config": "xopt_expected_improvement",
    "optimization_runner": "xopt_local",
    "reporter": "litellm",
}


def validate_v1_agent_types(request: DesignRequest) -> None:
    """Fail clearly when the request asks for an unimplemented agent."""

    configured = {
        "planner": request.agents.planner.type,
        "simulation": request.agents.simulation.type,
        "optimization_config": request.agents.optimization_config.type,
        "optimization_runner": request.agents.optimization_runner.type,
        "reporter": request.agents.reporter.type,
    }
    unsupported = {
        name: value
        for name, value in configured.items()
        if value != SUPPORTED_V1_AGENT_TYPES[name]
    }
    if unsupported:
        details = ", ".join(
            f"{name}={value!r} (expected {SUPPORTED_V1_AGENT_TYPES[name]!r})"
            for name, value in sorted(unsupported.items())
        )
        raise ValueError(f"Unsupported v1 agent type configuration: {details}")


class StaticPlannerAgent(Agent):
    """Validate fixed-FODO request YAML into a DesignRequest."""

    @action
    async def plan(self, request_data: dict) -> dict:
        request = DesignRequest.model_validate(request_data)
        validate_v1_agent_types(request)
        return request.model_dump(mode="json")


class CheetahSimulationAgent(Agent):
    """Create fixed-FODO Cheetah simulation metadata."""

    @action
    async def build(self, request_data: dict) -> dict:
        request = DesignRequest.model_validate(request_data)
        spec = build_simulation_spec(request)
        return spec.model_dump(mode="json")


class OptimizationConfigAgent(Agent):
    """Create Xopt Expected Improvement configuration."""

    @action
    async def build(self, request_data: dict) -> dict:
        request = DesignRequest.model_validate(request_data)
        spec = build_optimization_spec(request)
        return spec.model_dump(mode="json")


class OptimizationRunnerAgent(Agent):
    """Run the fixed-FODO Xopt optimization."""

    @action
    async def run(
        self,
        request_data: dict,
        simulation_data: dict,
        optimization_data: dict,
    ) -> dict:
        request = DesignRequest.model_validate(request_data)
        SimulationSpec.model_validate(simulation_data)
        optimization = OptimizationSpec.model_validate(optimization_data)
        result = XoptRunner().run(request, FodoSimulation(request), optimization)
        return result.model_dump(mode="json")


class LLMReporterAgent(Agent):
    """Generate a Markdown report with LiteLLM."""

    @action
    async def report(self, result_data: dict) -> str:
        result = ResultRecord.model_validate(result_data)
        config = resolve_report_llm_config()
        return LiteLLMReporter().generate(result, config)
