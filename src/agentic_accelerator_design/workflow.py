"""CLI workflow orchestration — v1 static demo and interactive design pipeline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agents import (
    CheetahSimulationAgent,
    DesignPlannerAgent,
    LLMReporterAgent,
    OptimizationConfigAgent,
    OptimizationConfigLLMAgent,
    OptimizationRunnerAgent,
    RequirementParserAgent,
    SimulationBuilderAgent,
    StaticPlannerAgent,
)
from .artifacts import write_design_pipeline_artifacts, write_run_artifacts
from .config import load_request_yaml
from .models import (
    DesignRequest,
    LatticeDesignTemplate,
    OptimizationSpec,
    ParsedRequirements,
    ResultRecord,
    RunSpec,
    SimulationSpec,
    design_request_from_pipeline,
)
from .validators import PipelineValidationError, ValidationPipeline


async def run_v1_demo(request_path: Path, output_dir: Path) -> ResultRecord:
    raw_request = load_request_yaml(request_path)
    design_data, simulation_data, optimization_data, result_data, report = (
        await _run_with_academy(raw_request)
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


ConfirmFn = Callable[[ParsedRequirements], bool]


async def run_interactive_design(
    output_dir: Path,
    user_prompt: str,
    confirm_fn: ConfirmFn,
) -> ResultRecord:
    """Full interactive design pipeline.

    Steps
    -----
    1.  RequirementParserAgent  : NL prompt → ParsedRequirements
    2.  User confirmation        : ``confirm_fn`` displays requirements & returns True/False
    3.  DesignPlannerAgent       : ParsedRequirements → LatticeDesignTemplate
    4.  Schema + Template + Physics validators
    5.  SimulationBuilderAgent   : design → SimulationSpec (LLM-generated element list)
    6.  Simulation validator     : test Cheetah evaluation
    7.  OptimizationConfigLLMAgent: design + requirements → OptimizationSpec / VOCS
    8.  Optimisation validator
    9.  Execution validator
    10. OptimizationRunnerAgent  : Cheetah + Xopt Bayesian loop
    11. Result validator
    12. LLMReporterAgent         : Markdown report
    13. Artifact writer
    """

    pipeline = ValidationPipeline()

    (
        requirements,
        design,
        simulation,
        optimization,
        design_request,
        result,
        report,
    ) = await _run_design_with_academy(user_prompt, confirm_fn, output_dir, pipeline)

    return write_design_pipeline_artifacts(
        output_dir=output_dir,
        requirements=requirements,
        design=design,
        simulation_spec=simulation,
        optimization_spec=optimization,
        design_request=design_request,
        result=result,
        report_markdown=report,
    )


async def _run_design_with_academy(
    user_prompt: str,
    confirm_fn: ConfirmFn,
    output_dir: Path,
    pipeline: ValidationPipeline,
) -> tuple[
    ParsedRequirements,
    LatticeDesignTemplate,
    SimulationSpec,
    OptimizationSpec,
    DesignRequest,
    ResultRecord,
    str,
]:
    try:
        from academy.exchange.local import LocalExchangeFactory
        from academy.handle import exchange_context
        from academy.manager import Manager
    except ImportError as exc:
        raise RuntimeError(
            "Academy workflow requires `academy-py`; run `uv sync`."
        ) from exc

    manager = await Manager.from_exchange_factory(LocalExchangeFactory())
    exchange_token = exchange_context.set(manager.exchange_client)
    try:
        # Launch all agents
        parser = await manager.launch(RequirementParserAgent, name="requirement-parser")
        planner = await manager.launch(DesignPlannerAgent, name="design-planner")
        sim_builder = await manager.launch(SimulationBuilderAgent, name="sim-builder")
        opt_config = await manager.launch(
            OptimizationConfigLLMAgent, name="opt-config-llm"
        )
        opt_runner = await manager.launch(OptimizationRunnerAgent, name="opt-runner")
        reporter = await manager.launch(LLMReporterAgent, name="llm-reporter")

        # Step 1: Parse requirements
        requirements_data = await parser.action("parse", user_prompt)
        requirements = pipeline.validate_requirements(requirements_data)

        # Step 2: User confirmation
        if not confirm_fn(requirements):
            raise RuntimeError(
                "User rejected the parsed requirements. "
                "Please re-run with a more detailed prompt."
            )

        # Step 3: Design planner
        design_data = await planner.action("plan", requirements_data)
        design = pipeline.validate_design(design_data, requirements)

        # Step 4: Simulation builder
        simulation_data = await sim_builder.action(
            "build", requirements_data, design_data
        )
        simulation = SimulationSpec.model_validate(simulation_data)

        # Step 5: Build DesignRequest for downstream components
        design_request = design_request_from_pipeline(requirements, design)
        pipeline.validate_design_request(design_request)

        # Step 6: Optimisation config
        opt_data = await opt_config.action("build", requirements_data, design_data)
        optimization = OptimizationSpec.model_validate(opt_data)
        pipeline.validate_optimization(optimization, design_request)

        # Step 7: Execution validator
        run_spec = RunSpec(
            backend="academy_local",
            request=design_request,
            simulation=simulation,
            optimization=optimization,
        )
        pipeline.validate_execution(run_spec, output_dir)

        # Step 8: Run optimisation
        result_data = await opt_runner.action(
            "run",
            design_request.model_dump(mode="json"),
            simulation_data,
            opt_data,
        )
        result = ResultRecord.model_validate(result_data)

        # Step 9: Result validator
        pipeline.validate_result(result, design_request)

        # Step 10: Generate report
        report = await reporter.action("report", result_data)

        return (
            requirements,
            design,
            simulation,
            optimization,
            design_request,
            result,
            report,
        )

    finally:
        try:
            await manager.close()
        finally:
            exchange_context.reset(exchange_token)


async def _run_with_academy(
    raw_request: dict[str, Any],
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
        report = await reporter.action("report", result_data)
        return design_data, simulation_data, optimization_data, result_data, report
    finally:
        try:
            await manager.close()
        finally:
            exchange_context.reset(exchange_token)
