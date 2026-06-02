"""Seven deterministic validation layers for the agentic design pipeline.

Each validator takes structured data, runs its checks, and returns a
ValidationResult.  The pipeline stops if any result contains errors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from .models import (
    DesignRequest,
    LatticeDesignTemplate,
    OptimizationSpec,
    ParsedRequirements,
    ResultRecord,
    RunSpec,
    SimulationSpec,
    ValidationIssue,
    ValidationResult,
)
from .templates import get_template, supported_templates

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _error(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, severity="error")


def _warning(code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, severity="warning")


def _result(name: str, issues: list[ValidationIssue]) -> ValidationResult:
    passed = not any(i.severity == "error" for i in issues)
    return ValidationResult(validator_name=name, passed=passed, issues=issues)


# ---------------------------------------------------------------------------
# 1. Schema Validator
# ---------------------------------------------------------------------------


class SchemaValidator:
    """Ensure LLM agent outputs conform to expected Pydantic schemas."""

    NAME = "schema"

    def validate_requirements(self, data: dict[str, Any]) -> ValidationResult:
        issues = _validate_pydantic(ParsedRequirements, data, "ParsedRequirements")
        return _result(self.NAME, issues)

    def validate_design(self, data: dict[str, Any]) -> ValidationResult:
        issues = _validate_pydantic(
            LatticeDesignTemplate, data, "LatticeDesignTemplate"
        )
        return _result(self.NAME, issues)

    def validate_simulation(self, data: dict[str, Any]) -> ValidationResult:
        issues = _validate_pydantic(SimulationSpec, data, "SimulationSpec")
        return _result(self.NAME, issues)

    def validate_design_request(self, data: dict[str, Any]) -> ValidationResult:
        issues = _validate_pydantic(DesignRequest, data, "DesignRequest")
        return _result(self.NAME, issues)

    def validate_optimization(self, data: dict[str, Any]) -> ValidationResult:
        issues = _validate_pydantic(OptimizationSpec, data, "OptimizationSpec")
        return _result(self.NAME, issues)


def _validate_pydantic(
    model_cls: type,
    data: dict[str, Any],
    label: str,
) -> list[ValidationIssue]:
    try:
        model_cls.model_validate(data)
        return []
    except PydanticValidationError as exc:
        return [
            _error(
                "SCHEMA_ERROR",
                f"{label}.{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}",
            )
            for err in exc.errors()
        ]


# ---------------------------------------------------------------------------
# 2. Template Validator
# ---------------------------------------------------------------------------


class TemplateValidator:
    """Verify the design uses only registered templates with valid parameters."""

    NAME = "template"

    def validate(
        self,
        requirements: ParsedRequirements,
        design: LatticeDesignTemplate,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []

        # Template must exist in the registry
        if design.template_name not in supported_templates():
            issues.append(
                _error(
                    "UNSUPPORTED_TEMPLATE",
                    f"Template {design.template_name!r} is not supported. "
                    f"Supported: {supported_templates()}",
                )
            )
            return _result(self.NAME, issues)

        meta = get_template(design.template_name)
        geo = meta["geometry_bounds"]
        sb = meta["strength_bounds"]
        pol = meta["variable_polarities"]

        # Geometry bounds
        for field, lower, upper in [
            ("drift_length_m", geo["min_drift_length_m"], geo["max_drift_length_m"]),
            ("quadrupole_length_m", geo["min_quad_length_m"], geo["max_quad_length_m"]),
            (
                "final_drift_length_m",
                geo["min_drift_length_m"],
                geo["max_drift_length_m"],
            ),
        ]:
            val = getattr(design, field)
            if not (lower <= val <= upper):
                issues.append(
                    _error(
                        "GEOMETRY_OUT_OF_BOUNDS",
                        f"{field}={val} m is outside allowed range "
                        f"[{lower}, {upper}] m.",
                    )
                )

        # Variable polarity constraints
        max_mag = sb["max_k1_magnitude"]
        if pol.get("qf_k1") == "positive":
            if design.qf_k1_lower < 0:
                issues.append(
                    _error(
                        "POLARITY_VIOLATION",
                        "qf_k1_lower must be >= 0 (focusing polarity).",
                    )
                )
            if design.qf_k1_upper > max_mag:
                issues.append(
                    _error(
                        "STRENGTH_LIMIT",
                        f"qf_k1_upper={design.qf_k1_upper} exceeds max |k1|={max_mag} m⁻².",
                    )
                )
        if pol.get("qd_k1") == "negative":
            if design.qd_k1_upper > 0:
                issues.append(
                    _error(
                        "POLARITY_VIOLATION",
                        "qd_k1_upper must be <= 0 (defocusing polarity).",
                    )
                )
            if abs(design.qd_k1_lower) > max_mag:
                issues.append(
                    _error(
                        "STRENGTH_LIMIT",
                        f"|qd_k1_lower|={abs(design.qd_k1_lower)} exceeds max |k1|={max_mag} m⁻².",
                    )
                )

        # Bounds ordering
        if design.qf_k1_lower >= design.qf_k1_upper:
            issues.append(
                _error("INVALID_BOUNDS", "qf_k1_lower must be < qf_k1_upper.")
            )
        if design.qd_k1_lower >= design.qd_k1_upper:
            issues.append(
                _error("INVALID_BOUNDS", "qd_k1_lower must be < qd_k1_upper.")
            )

        # Initial values inside bounds
        if not (design.qf_k1_lower <= design.qf_k1_initial <= design.qf_k1_upper):
            issues.append(
                _error(
                    "INITIAL_OUT_OF_BOUNDS",
                    f"qf_k1_initial={design.qf_k1_initial} is outside "
                    f"[{design.qf_k1_lower}, {design.qf_k1_upper}].",
                )
            )
        if not (design.qd_k1_lower <= design.qd_k1_initial <= design.qd_k1_upper):
            issues.append(
                _error(
                    "INITIAL_OUT_OF_BOUNDS",
                    f"qd_k1_initial={design.qd_k1_initial} is outside "
                    f"[{design.qd_k1_lower}, {design.qd_k1_upper}].",
                )
            )

        # Requirement and design template names must match
        if requirements.lattice_template != design.template_name:
            issues.append(
                _warning(
                    "TEMPLATE_MISMATCH",
                    f"Requirements requested {requirements.lattice_template!r} but "
                    f"design planner chose {design.template_name!r}.",
                )
            )

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# 3. Physics Sanity Validator
# ---------------------------------------------------------------------------


class PhysicsSanityValidator:
    """Catch physically nonsensical configurations before any simulation is run."""

    NAME = "physics_sanity"

    def validate(
        self,
        requirements: ParsedRequirements,
        design: LatticeDesignTemplate,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []

        meta = (
            get_template(design.template_name)
            if design.template_name in supported_templates()
            else {}
        )
        bb = meta.get("beam_bounds", {})

        # Beam energy
        energy = requirements.beam_energy_eV
        min_e = bb.get("min_energy_eV", 1e4)
        max_e = bb.get("max_energy_eV", 1e13)
        if not (min_e <= energy <= max_e):
            issues.append(
                _error(
                    "UNPHYSICAL_ENERGY",
                    f"beam_energy_eV={energy:.3g} is outside expected range "
                    f"[{min_e:.3g}, {max_e:.3g}] eV.",
                )
            )

        # Emittances
        for name, val in [
            ("beam_emittance_x_m_rad", requirements.beam_emittance_x_m_rad),
            ("beam_emittance_y_m_rad", requirements.beam_emittance_y_m_rad),
        ]:
            if val <= 0 or not math.isfinite(val):
                issues.append(
                    _error(
                        "UNPHYSICAL_EMITTANCE", f"{name}={val} must be finite and > 0."
                    )
                )

        # Twiss beta functions
        for name, val in [
            ("beam_beta_x_m", requirements.beam_beta_x_m),
            ("beam_beta_y_m", requirements.beam_beta_y_m),
            ("target_beta_x_m", requirements.target_beta_x_m),
            ("target_beta_y_m", requirements.target_beta_y_m),
        ]:
            if val <= 0 or not math.isfinite(val):
                issues.append(
                    _error("UNPHYSICAL_BETA", f"{name}={val} must be finite and > 0.")
                )
            min_b = bb.get("min_beta_m", 0.01)
            max_b = bb.get("max_beta_m", 1000.0)
            if math.isfinite(val) and not (min_b <= val <= max_b):
                issues.append(
                    _warning(
                        "UNUSUAL_BETA",
                        f"{name}={val} m is outside typical range [{min_b}, {max_b}] m.",
                    )
                )

        # Lattice element lengths
        total_length = (
            2 * design.drift_length_m
            + design.final_drift_length_m
            + 2 * design.quadrupole_length_m
        )
        if design.quadrupole_length_m > design.drift_length_m:
            issues.append(
                _warning(
                    "UNUSUAL_GEOMETRY",
                    f"quadrupole_length_m={design.quadrupole_length_m} m > "
                    f"drift_length_m={design.drift_length_m} m; unusual for FODO.",
                )
            )
        if total_length > 50.0:
            issues.append(
                _warning(
                    "LONG_CELL",
                    f"Total cell length ≈ {total_length:.1f} m; consider shorter drifts.",
                )
            )

        # Quadrupole strength — check initial value has sufficient gradient
        qf = design.qf_k1_initial
        qd = design.qd_k1_initial
        if qf <= 0 or qd >= 0:
            issues.append(
                _error(
                    "WRONG_INITIAL_POLARITY",
                    f"FODO initial strengths must have qf_k1_initial > 0 and "
                    f"qd_k1_initial < 0; got qf={qf}, qd={qd}.",
                )
            )

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# 4. Simulation Validator
# ---------------------------------------------------------------------------


class SimulationValidator:
    """Run a test Cheetah evaluation before launching the full optimisation."""

    NAME = "simulation"

    def validate(self, design_request: DesignRequest) -> ValidationResult:
        issues: list[ValidationIssue] = []

        try:
            from .simulation import FodoSimulation

            sim = FodoSimulation(design_request)
            result = sim.evaluate(design_request.initial_parameters)
        except Exception as exc:
            issues.append(
                _error(
                    "SIMULATION_RUNTIME_ERROR",
                    f"Test evaluation failed: {exc}",
                )
            )
            return _result(self.NAME, issues)

        for name, val in [
            ("beta_x_m", result.beta_x_m),
            ("beta_y_m", result.beta_y_m),
            ("beta_loss", result.beta_loss),
        ]:
            if not math.isfinite(val):
                issues.append(
                    _error(
                        "NON_FINITE_OBSERVABLE",
                        f"Test evaluation produced {name}={val}; "
                        "check initial parameters and lattice geometry.",
                    )
                )

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# 5. Optimisation Validator
# ---------------------------------------------------------------------------


class OptimizationValidator:
    """Ensure the optimisation problem is well-defined before launching Xopt."""

    NAME = "optimization"

    def validate(
        self,
        opt_spec: OptimizationSpec,
        design_request: DesignRequest,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []

        vocs = opt_spec.vocs
        variables: dict = vocs.get("variables", {})
        objectives: dict = vocs.get("objectives", {})
        observables: list = vocs.get("observables", [])

        # All design variables must appear in VOCS
        for var_name in design_request.variables:
            if var_name not in variables:
                issues.append(
                    _error(
                        "MISSING_VARIABLE",
                        f"Design variable {var_name!r} is not in VOCS variables.",
                    )
                )

        # Each VOCS variable must have a valid [lower, upper] bound pair
        for var_name, bounds in variables.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                issues.append(
                    _error(
                        "INVALID_VARIABLE_BOUNDS",
                        f"VOCS variable {var_name!r} must be [lower, upper]; got {bounds!r}.",
                    )
                )
            else:
                lo, hi = bounds
                if lo >= hi:
                    issues.append(
                        _error(
                            "INVALID_VARIABLE_BOUNDS",
                            f"VOCS variable {var_name!r}: lower={lo} >= upper={hi}.",
                        )
                    )

        # At least one objective is required
        if not objectives:
            issues.append(
                _error("NO_OBJECTIVES", "VOCS must define at least one objective.")
            )

        for obj_name, direction in objectives.items():
            if direction not in ("MINIMIZE", "MAXIMIZE"):
                issues.append(
                    _error(
                        "INVALID_OBJECTIVE_DIRECTION",
                        f"Objective {obj_name!r}: direction must be MINIMIZE or MAXIMIZE, "
                        f"got {direction!r}.",
                    )
                )

        # Validate that Xopt can parse the VOCS
        try:
            from xopt import VOCS

            VOCS(**vocs)
        except Exception as exc:
            issues.append(_error("XOPT_VOCS_ERROR", f"Xopt rejected VOCS: {exc}"))

        # Generator config
        generator = opt_spec.generator
        if generator.get("name") not in ("expected_improvement",):
            issues.append(
                _warning(
                    "UNKNOWN_GENERATOR",
                    f"Generator {generator.get('name')!r} is not a known Demo-1 generator.",
                )
            )

        if opt_spec.random_evaluations < 1:
            issues.append(_error("INVALID_BUDGET", "random_evaluations must be >= 1."))
        if opt_spec.bayes_evaluations < 1:
            issues.append(_error("INVALID_BUDGET", "bayes_evaluations must be >= 1."))

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# 6. Execution Validator
# ---------------------------------------------------------------------------


class ExecutionValidator:
    """Check RunSpec and execution environment before Academy is started."""

    NAME = "execution"

    def validate(self, run_spec: RunSpec, output_dir: Path) -> ValidationResult:
        issues: list[ValidationIssue] = []

        if run_spec.backend != "academy_local":
            issues.append(
                _error(
                    "UNSUPPORTED_BACKEND",
                    f"Backend {run_spec.backend!r} is not supported in Demo 1. "
                    "Only 'academy_local' is available.",
                )
            )

        # Check output directory is writable (or can be created)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            test_file = output_dir / ".aad_write_check"
            test_file.touch()
            test_file.unlink()
        except OSError as exc:
            issues.append(
                _error(
                    "OUTPUT_DIR_NOT_WRITABLE",
                    f"Cannot write to output directory {output_dir}: {exc}",
                )
            )

        # Academy must be importable
        try:
            from academy.exchange.local import LocalExchangeFactory  # noqa: F401
        except ImportError:
            issues.append(
                _error(
                    "MISSING_ACADEMY",
                    "Academy is not installed; run `uv sync`.",
                )
            )

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# 7. Result Validator
# ---------------------------------------------------------------------------


class ResultValidator:
    """Confirm that a completed run produced a complete, consistent ResultRecord."""

    NAME = "result"

    def validate(
        self,
        result: ResultRecord,
        design_request: DesignRequest,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []

        if result.status != "success":
            issues.append(
                _error(
                    "RUN_FAILED",
                    f"Optimisation run status is {result.status!r}: {result.error}",
                )
            )
            return _result(self.NAME, issues)

        if not result.history:
            issues.append(_error("EMPTY_HISTORY", "Optimisation history is empty."))

        if result.best_loss is None or not math.isfinite(result.best_loss):
            issues.append(
                _error(
                    "INVALID_BEST_LOSS",
                    f"best_loss={result.best_loss} is not a finite number.",
                )
            )

        # best_parameters must contain all design variables
        for var_name in design_request.variables:
            if var_name not in result.best_parameters:
                issues.append(
                    _error(
                        "MISSING_BEST_PARAM",
                        f"best_parameters is missing variable {var_name!r}.",
                    )
                )

        # Final beta values must be finite and positive
        for name, val in result.final_beta.items():
            if not math.isfinite(val) or val <= 0:
                issues.append(
                    _error(
                        "INVALID_FINAL_BETA",
                        f"final_beta[{name!r}]={val} must be finite and > 0.",
                    )
                )

        # Warn if best loss is still high (poor convergence)
        if (
            result.best_loss is not None
            and result.initial_loss is not None
            and result.initial_loss > 0
            and result.best_loss / result.initial_loss > 0.5
        ):
            issues.append(
                _warning(
                    "POOR_CONVERGENCE",
                    f"Best loss ({result.best_loss:.4g}) is more than 50% of initial "
                    f"loss ({result.initial_loss:.4g}); optimiser may not have converged.",
                )
            )

        return _result(self.NAME, issues)


# ---------------------------------------------------------------------------
# Pipeline helper — run all relevant validators in sequence
# ---------------------------------------------------------------------------


class ValidationPipeline:
    """Run validators in order and raise on the first layer that has errors."""

    def __init__(self) -> None:
        self.schema = SchemaValidator()
        self.template = TemplateValidator()
        self.physics = PhysicsSanityValidator()
        self.simulation = SimulationValidator()
        self.optimization = OptimizationValidator()
        self.execution = ExecutionValidator()
        self.result = ResultValidator()

    def validate_requirements(
        self,
        requirements_data: dict[str, Any],
    ) -> ParsedRequirements:
        """Schema-validate requirements and return the model."""

        vr = self.schema.validate_requirements(requirements_data)
        _raise_if_errors(vr)
        return ParsedRequirements.model_validate(requirements_data)

    def validate_design(
        self,
        design_data: dict[str, Any],
        requirements: ParsedRequirements,
    ) -> LatticeDesignTemplate:
        """Schema-validate design template and run template + physics checks."""

        vr_schema = self.schema.validate_design(design_data)
        _raise_if_errors(vr_schema)
        design = LatticeDesignTemplate.model_validate(design_data)

        vr_tpl = self.template.validate(requirements, design)
        _raise_if_errors(vr_tpl)

        vr_phys = self.physics.validate(requirements, design)
        _raise_if_errors(vr_phys)

        return design

    def validate_design_request(
        self,
        design_request: "DesignRequest",
    ) -> None:
        """Run simulation test evaluation and schema check."""

        vr_sim = self.simulation.validate(design_request)
        _raise_if_errors(vr_sim)

    def validate_optimization(
        self,
        opt_spec: OptimizationSpec,
        design_request: "DesignRequest",
    ) -> None:
        vr = self.optimization.validate(opt_spec, design_request)
        _raise_if_errors(vr)

    def validate_execution(
        self,
        run_spec: RunSpec,
        output_dir: Path,
    ) -> None:
        vr = self.execution.validate(run_spec, output_dir)
        _raise_if_errors(vr)

    def validate_result(
        self,
        result: ResultRecord,
        design_request: "DesignRequest",
    ) -> None:
        vr = self.result.validate(result, design_request)
        _raise_if_errors(vr)


class PipelineValidationError(RuntimeError):
    """Raised when a validation layer produces errors."""

    def __init__(self, result: ValidationResult) -> None:
        errors = [f"  [{i.code}] {i.message}" for i in result.errors]
        super().__init__(
            f"Validation failed in layer '{result.validator_name}':\n"
            + "\n".join(errors)
        )
        self.validation_result = result


def _raise_if_errors(vr: ValidationResult) -> None:
    if not vr.passed:
        raise PipelineValidationError(vr)
