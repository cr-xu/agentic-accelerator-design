"""CLI workflow orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .agents import (
    CheetahSimulationAgent,
    LLMReporterAgent,
    OptimizationConfigAgent,
    OptimizationRunnerAgent,
    StaticPlannerAgent,
)
from .artifacts import planned_artifact_paths, write_run_artifacts
from .config import load_request_yaml
from .models import DesignRequest, OptimizationSpec, ResultRecord, SimulationSpec


async def run_v1_demo(request_path: Path, output_dir: Path) -> ResultRecord:
    raw_request = load_request_yaml(request_path)
    design_data, simulation_data, optimization_data, result_data, report = (
        await _run_with_academy(raw_request, output_dir)
    )

    design = DesignRequest.model_validate(design_data)
    simulation = SimulationSpec.model_validate(simulation_data)
    optimization = OptimizationSpec.model_validate(optimization_data)
    result = ResultRecord.model_validate(result_data)
    result = write_run_artifacts(
        output_dir=output_dir,
        raw_request=raw_request,
        design_request=design,
        simulation_spec=simulation,
        optimization_spec=optimization,
        result=result,
        report_markdown=report,
    )
    return result


async def _run_with_academy(
    raw_request: dict[str, Any],
    output_dir: Path,
) -> tuple[dict, dict, dict, dict, str]:
    try:
        from academy.exchange.local import LocalExchangeFactory
        from academy.handle import exchange_context
        from academy.manager import Manager
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise RuntimeError(
            "Academy workflow requires `academy-py`; run `uv sync`."
        ) from exc

    manager = await Manager.from_exchange_factory(LocalExchangeFactory())
    exchange_token = exchange_context.set(manager.exchange_client)
    try:
        planner = await manager.launch(StaticPlannerAgent, name="static-planner")
        simulation = await manager.launch(
            CheetahSimulationAgent,
            name="cheetah-simulation",
        )
        optimizer_config = await manager.launch(
            OptimizationConfigAgent,
            name="optimization-config",
        )
        optimizer_runner = await manager.launch(
            OptimizationRunnerAgent,
            name="optimization-runner",
        )
        reporter = await manager.launch(LLMReporterAgent, name="llm-reporter")

        design_data = await planner.action("plan", raw_request)
        simulation_data = await simulation.action("build", design_data)
        optimization_data = await optimizer_config.action("build", design_data)
        result_data = await optimizer_runner.action(
            "run",
            design_data,
            simulation_data,
            optimization_data,
        )
        result_data["artifacts"] = planned_artifact_paths(output_dir)
        report = await reporter.action("report", result_data)
        return design_data, simulation_data, optimization_data, result_data, report
    finally:
        try:
            await manager.close()
        finally:
            exchange_context.reset(exchange_token)
