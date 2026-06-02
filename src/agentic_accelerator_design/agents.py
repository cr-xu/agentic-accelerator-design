"""Academy agent definitions for the agentic design pipeline."""

from __future__ import annotations

from .academy_compat import Agent, action
from .config import (
    resolve_opt_config_llm_config,
    resolve_parser_llm_config,
    resolve_planner_llm_config,
    resolve_report_llm_config,
    resolve_sim_builder_llm_config,
)
from .llm_clients import call_llm_structured, schema_instruction
from .models import (
    DesignRequest,
    LatticeDesignTemplate,
    OptimizationSpec,
    ParsedRequirements,
    ResultRecord,
    SimulationSpec,
    SimulationTemplate,
)
from .optimization import XoptRunner, build_optimization_spec
from .reporter import LiteLLMReporter
from .simulation import FodoSimulation, build_simulation_spec
from .templates import template_description_for_llm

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


# ---------------------------------------------------------------------------
# Interactive design pipeline agents (LLM-backed)
# ---------------------------------------------------------------------------

_PARSER_SYSTEM = """\
You are an accelerator physics expert assistant.
The user will describe a particle accelerator lattice design problem in natural language.
Your job is to extract ALL requirements into a structured JSON object.

If a beam or geometry parameter is not explicitly stated, use sensible accelerator-physics \
defaults:
  - beam_energy_eV: 1e8 (100 MeV)
  - beam_emittance_x_m_rad / beam_emittance_y_m_rad: 1e-6
  - beam_beta_x_m / beam_beta_y_m: 2.0
  - beam_alpha_x / beam_alpha_y: 0.0
  - drift_length_m: 1.0
  - quadrupole_length_m: 0.2
  - final_drift_length_m: 0.5
  - target_beta_x_m / target_beta_y_m: 3.0
  - qf_k1 bounds: [0, 10], initial 2.0
  - qd_k1 bounds: [-10, 0], initial -2.0
  - random_evaluations: 5
  - bayes_evaluations: 20
  - lattice_template: "fixed_fodo"

{schema}
"""

_PLANNER_SYSTEM = """\
You are an accelerator physicist designing a beam optics lattice.
Given structured design requirements, select and parameterise the best matching lattice template.

{templates}

Choose geometry parameters (drift lengths, quadrupole length) that are physically reasonable \
for the given beam energy and target beta functions.  Do not exceed the template geometry bounds.
Ensure quadrupole strength bounds are consistent with the polarity constraints:
  - qf_k1 (focusing): lower >= 0, upper > 0
  - qd_k1 (defocusing): lower < 0, upper <= 0

{schema}
"""

_SIM_BUILDER_SYSTEM = """\
You are an accelerator simulation expert using the Cheetah beam dynamics code.
Convert the given lattice design template into a Cheetah simulation element list.

For the "fixed_fodo" template the standard element sequence is:
  D1 (Drift) → QF (Quadrupole, variable=qf_k1) → D2 (Drift) → QD (Quadrupole, variable=qd_k1) → D3 (Drift)

Each element must have:
  - "type": "Drift" or "Quadrupole"
  - "name": element identifier (e.g. "D1", "QF", "D2", "QD", "D3")
  - "length_m": physical length in metres
  - "variable": (Quadrupoles only) the optimisation variable name

Use the geometry parameters from the design template exactly.

{schema}
"""

_OPT_CONFIG_SYSTEM = """\
You are a Bayesian optimisation expert configuring Xopt for beam physics.
Given the simulation template and lattice design, produce an Xopt OptimizationSpec.

The VOCS must follow this structure:
  variables: {{ var_name: [lower, upper], ... }}
  objectives: {{ "beta_loss": "MINIMIZE" }}
  observables: ["beta_x_m", "beta_y_m"]

Generator config: {{ "name": "expected_improvement", "seed": 42 }}
Use the variable bounds and evaluation budgets from the design template.

{schema}
"""


class RequirementParserAgent(Agent):
    """Convert a user natural-language prompt into structured ParsedRequirements."""

    @action
    async def parse(self, user_prompt: str) -> dict:
        config = resolve_parser_llm_config()
        system = _PARSER_SYSTEM.format(schema=schema_instruction(ParsedRequirements))
        requirements = call_llm_structured(
            prompt=user_prompt,
            system_prompt=system,
            model_cls=ParsedRequirements,
            config=config,
        )
        return requirements.model_dump(mode="json")


class DesignPlannerAgent(Agent):
    """Select and parameterise a lattice template from structured requirements."""

    @action
    async def plan(self, requirements_data: dict) -> dict:
        requirements = ParsedRequirements.model_validate(requirements_data)
        config = resolve_planner_llm_config()
        system = _PLANNER_SYSTEM.format(
            templates=template_description_for_llm(),
            schema=schema_instruction(LatticeDesignTemplate),
        )
        prompt = (
            f"Design requirements:\n"
            f"  Task: {requirements.task_description}\n"
            f"  Template requested: {requirements.lattice_template}\n"
            f"  Beam energy: {requirements.beam_energy_eV:.3g} eV\n"
            f"  Beam β_x = {requirements.beam_beta_x_m} m, β_y = {requirements.beam_beta_y_m} m\n"
            f"  Target β_x = {requirements.target_beta_x_m} m, β_y = {requirements.target_beta_y_m} m\n"
            f"  Drift hint: {requirements.drift_length_m} m, "
            f"Quad hint: {requirements.quadrupole_length_m} m\n"
            f"  Variable hints: "
            f"qf_k1 ∈ [{requirements.qf_k1_lower}, {requirements.qf_k1_upper}], "
            f"qd_k1 ∈ [{requirements.qd_k1_lower}, {requirements.qd_k1_upper}]\n"
            f"  Notes: {requirements.notes}"
        )
        design = call_llm_structured(
            prompt=prompt,
            system_prompt=system,
            model_cls=LatticeDesignTemplate,
            config=config,
        )
        return design.model_dump(mode="json")


class SimulationBuilderAgent(Agent):
    """Build a Cheetah simulation element list from the lattice design template."""

    @action
    async def build(self, requirements_data: dict, design_data: dict) -> dict:
        requirements = ParsedRequirements.model_validate(requirements_data)
        design = LatticeDesignTemplate.model_validate(design_data)
        config = resolve_sim_builder_llm_config()
        system = _SIM_BUILDER_SYSTEM.format(
            schema=schema_instruction(SimulationTemplate)
        )
        prompt = (
            f"Lattice design template:\n"
            f"  template_name: {design.template_name}\n"
            f"  drift_length_m: {design.drift_length_m}\n"
            f"  quadrupole_length_m: {design.quadrupole_length_m}\n"
            f"  final_drift_length_m: {design.final_drift_length_m}\n"
            f"  rationale: {design.rationale}\n\n"
            f"Beam parameters:\n"
            f"  energy_eV: {requirements.beam_energy_eV:.3g}\n"
            f"  β_x = {requirements.beam_beta_x_m} m, β_y = {requirements.beam_beta_y_m} m\n"
            f"  ε_x = {requirements.beam_emittance_x_m_rad:.3g} m·rad"
        )
        sim_template = call_llm_structured(
            prompt=prompt,
            system_prompt=system,
            model_cls=SimulationTemplate,
            config=config,
        )
        # Convert to the SimulationSpec format the rest of the pipeline expects
        from .models import BeamTwiss, FodoTemplate

        spec = SimulationSpec(
            template=FodoTemplate(
                name="fixed_fodo",
                drift_length_m=design.drift_length_m,
                quadrupole_length_m=design.quadrupole_length_m,
                final_drift_length_m=design.final_drift_length_m,
            ),
            beam=BeamTwiss(
                beta_x_m=requirements.beam_beta_x_m,
                alpha_x=requirements.beam_alpha_x,
                beta_y_m=requirements.beam_beta_y_m,
                alpha_y=requirements.beam_alpha_y,
                emittance_x_m_rad=requirements.beam_emittance_x_m_rad,
                emittance_y_m_rad=requirements.beam_emittance_y_m_rad,
                energy_eV=requirements.beam_energy_eV,
            ),
            lattice_metadata={"elements": sim_template.elements},
        )
        return spec.model_dump(mode="json")


class OptimizationConfigLLMAgent(Agent):
    """Generate Xopt VOCS and optimisation config from simulation + design templates."""

    @action
    async def build(self, requirements_data: dict, design_data: dict) -> dict:
        requirements = ParsedRequirements.model_validate(requirements_data)
        design = LatticeDesignTemplate.model_validate(design_data)
        config = resolve_opt_config_llm_config()
        system = _OPT_CONFIG_SYSTEM.format(schema=schema_instruction(OptimizationSpec))
        prompt = (
            f"Design template: {design.template_name}\n"
            f"Variables:\n"
            f"  qf_k1: lower={design.qf_k1_lower}, upper={design.qf_k1_upper}, "
            f"initial={design.qf_k1_initial}\n"
            f"  qd_k1: lower={design.qd_k1_lower}, upper={design.qd_k1_upper}, "
            f"initial={design.qd_k1_initial}\n"
            f"Evaluation budget: "
            f"random={requirements.random_evaluations}, "
            f"bayes={requirements.bayes_evaluations}\n"
            f"Objective: minimise beta_loss = "
            f"((β_x - {requirements.target_beta_x_m}) / {requirements.target_beta_x_m})² + "
            f"((β_y - {requirements.target_beta_y_m}) / {requirements.target_beta_y_m})²"
        )
        opt_spec = call_llm_structured(
            prompt=prompt,
            system_prompt=system,
            model_cls=OptimizationSpec,
            config=config,
        )
        return opt_spec.model_dump(mode="json")
