"""Validated data models for the v1 demo workflow."""

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Interactive design pipeline models (LLM-driven flow)
# ---------------------------------------------------------------------------


class ParsedRequirements(BaseModel):
    """Structured design requirements extracted from a user natural-language prompt."""

    task_description: str = Field(
        description="One-sentence summary of what the user wants to achieve."
    )
    lattice_template: str = Field(
        description="Template name to use. Supported: 'fixed_fodo'."
    )

    # Beam parameters
    beam_energy_eV: float = Field(
        gt=0, description="Beam kinetic energy in eV. Example: 1e8 for 100 MeV."
    )
    beam_emittance_x_m_rad: float = Field(
        gt=0, description="Horizontal geometric emittance in m·rad."
    )
    beam_emittance_y_m_rad: float = Field(
        gt=0, description="Vertical geometric emittance in m·rad."
    )
    beam_beta_x_m: float = Field(
        gt=0, description="Initial horizontal Twiss beta function in metres."
    )
    beam_beta_y_m: float = Field(
        gt=0, description="Initial vertical Twiss beta function in metres."
    )
    beam_alpha_x: float = Field(
        default=0.0, description="Initial horizontal Twiss alpha (dimensionless)."
    )
    beam_alpha_y: float = Field(
        default=0.0, description="Initial vertical Twiss alpha (dimensionless)."
    )

    # Lattice geometry
    drift_length_m: float = Field(
        gt=0, description="Length of each drift section in metres."
    )
    quadrupole_length_m: float = Field(
        gt=0, description="Length of each quadrupole in metres."
    )
    final_drift_length_m: float = Field(
        gt=0, description="Length of the trailing drift section in metres."
    )

    # Optimization targets
    target_beta_x_m: float = Field(
        gt=0, description="Desired final horizontal beta function in metres."
    )
    target_beta_y_m: float = Field(
        gt=0, description="Desired final vertical beta function in metres."
    )

    # Variable bounds for the two FODO quadrupole strengths (m^-2)
    qf_k1_lower: float = Field(default=0.0, ge=0.0)
    qf_k1_upper: float = Field(default=10.0, gt=0.0)
    qf_k1_initial: float = Field(default=2.0)
    qd_k1_lower: float = Field(default=-10.0, lt=0.0)
    qd_k1_upper: float = Field(default=0.0, le=0.0)
    qd_k1_initial: float = Field(default=-2.0)

    # Optimizer settings
    random_evaluations: int = Field(default=5, ge=1)
    bayes_evaluations: int = Field(default=20, ge=1)

    notes: str = Field(
        default="", description="Additional constraints or context from the user."
    )


class LatticeDesignTemplate(BaseModel):
    """LLM-planned lattice design — template selection and parameterisation."""

    template_name: str = Field(
        description="Name of the chosen template. Must match the template registry."
    )
    drift_length_m: float = Field(gt=0, description="Drift section length in metres.")
    quadrupole_length_m: float = Field(gt=0, description="Quadrupole length in metres.")
    final_drift_length_m: float = Field(
        gt=0, description="Trailing drift length in metres."
    )
    qf_k1_lower: float = Field(default=0.0)
    qf_k1_upper: float = Field(default=10.0)
    qf_k1_initial: float = Field(default=2.0)
    qd_k1_lower: float = Field(default=-10.0)
    qd_k1_upper: float = Field(default=0.0)
    qd_k1_initial: float = Field(default=-2.0)
    rationale: str = Field(
        default="",
        description="Brief explanation of design choices made by the planner.",
    )


class SimulationTemplate(BaseModel):
    """LLM-generated Cheetah simulation element list."""

    template_name: str
    elements: list[dict[str, Any]] = Field(
        description=(
            "Ordered list of lattice elements. Each element has 'type' (Drift or "
            "Quadrupole), 'name', 'length_m', and optionally 'variable' for "
            "quadrupoles."
        )
    )
    notes: str = Field(default="")


class ValidationIssue(BaseModel):
    """One issue found by a validator."""

    code: str
    message: str
    severity: Literal["error", "warning"]


class ValidationResult(BaseModel):
    """Outcome of running one validation layer."""

    validator_name: str
    passed: bool
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]


class AgentConfig(BaseModel):
    """Configures one swappable workflow agent."""

    model_config = ConfigDict(extra="allow")

    type: str


class AgentSetConfig(BaseModel):
    """Agent selection for the v1 workflow."""

    planner: AgentConfig = Field(
        default_factory=lambda: AgentConfig(type="static_fodo")
    )
    simulation: AgentConfig = Field(
        default_factory=lambda: AgentConfig(type="cheetah_static_fodo")
    )
    optimization_config: AgentConfig = Field(
        default_factory=lambda: AgentConfig(type="xopt_expected_improvement")
    )
    optimization_runner: AgentConfig = Field(
        default_factory=lambda: AgentConfig(type="xopt_local")
    )
    reporter: AgentConfig = Field(default_factory=lambda: AgentConfig(type="litellm"))


class FodoTemplate(BaseModel):
    """Fixed FODO lattice geometry for the first demo."""

    name: Literal["fixed_fodo"] = "fixed_fodo"
    drift_length_m: PositiveFloat
    quadrupole_length_m: PositiveFloat
    final_drift_length_m: PositiveFloat


class BeamTwiss(BaseModel):
    """Incoming beam Twiss parameters."""

    beta_x_m: PositiveFloat
    alpha_x: float
    beta_y_m: PositiveFloat
    alpha_y: float
    emittance_x_m_rad: PositiveFloat
    emittance_y_m_rad: PositiveFloat
    energy_eV: PositiveFloat


class DesignVariable(BaseModel):
    """One scalar optimization variable."""

    lower: float
    upper: float
    initial: float

    @model_validator(mode="after")
    def validate_bounds(self) -> "DesignVariable":
        if self.lower >= self.upper:
            raise ValueError("variable lower bound must be smaller than upper bound")
        if not self.lower <= self.initial <= self.upper:
            raise ValueError("variable initial value must be inside bounds")
        return self


class TargetBeta(BaseModel):
    """Target final beta functions."""

    beta_x_m: PositiveFloat
    beta_y_m: PositiveFloat


class OptimizerConfig(BaseModel):
    """Xopt Bayesian optimization settings."""

    generator: Literal["expected_improvement"] = "expected_improvement"
    seed: int = 42
    random_evaluations: int = Field(default=5, ge=1)
    bayes_evaluations: int = Field(default=20, ge=1)


class DesignRequest(BaseModel):
    """Validated request consumed by downstream agents."""

    agents: AgentSetConfig = Field(default_factory=AgentSetConfig)
    template: FodoTemplate
    beam: BeamTwiss
    variables: dict[str, DesignVariable]
    target: TargetBeta
    optimizer: OptimizerConfig

    @field_validator("variables")
    @classmethod
    def validate_variable_names(
        cls,
        variables: dict[str, DesignVariable],
    ) -> dict[str, DesignVariable]:
        expected = {"qf_k1", "qd_k1"}
        actual = set(variables)
        if actual != expected:
            raise ValueError(f"fixed_fodo variables must be exactly {sorted(expected)}")
        return variables

    @model_validator(mode="after")
    def validate_fodo_polarity(self) -> "DesignRequest":
        qf = self.variables["qf_k1"]
        qd = self.variables["qd_k1"]
        if qf.lower < 0:
            raise ValueError("qf_k1 must preserve focusing polarity with lower >= 0")
        if qd.upper > 0:
            raise ValueError("qd_k1 must preserve defocusing polarity with upper <= 0")
        return self

    @property
    def initial_parameters(self) -> dict[str, float]:
        return {name: variable.initial for name, variable in self.variables.items()}


class SimulationSpec(BaseModel):
    """Serializable Cheetah simulation metadata."""

    template: FodoTemplate
    beam: BeamTwiss
    lattice_metadata: dict[str, Any]


class OptimizationSpec(BaseModel):
    """Serializable Xopt optimization configuration."""

    generator: dict[str, Any]
    vocs: dict[str, Any]
    seed: int
    random_evaluations: int
    bayes_evaluations: int


class RunSpec(BaseModel):
    """Validated execution bundle for the local Academy demo path."""

    backend: Literal["academy_local"] = "academy_local"
    request: DesignRequest
    simulation: SimulationSpec
    optimization: OptimizationSpec


class EvaluationResult(BaseModel):
    """One evaluated lattice setting."""

    qf_k1: float
    qd_k1: float
    beta_x_m: float
    beta_y_m: float
    beta_loss: float


class ResultRecord(BaseModel):
    """Run result and artifact index."""

    status: Literal["success", "failed"]
    initial_loss: float | None = None
    best_loss: float | None = None
    best_parameters: dict[str, float] = Field(default_factory=dict)
    final_beta: dict[str, float] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def design_request_from_pipeline(
    requirements: ParsedRequirements,
    design: LatticeDesignTemplate,
) -> DesignRequest:
    """Convert LLM pipeline outputs into a validated DesignRequest."""

    return DesignRequest(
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
        variables={
            "qf_k1": DesignVariable(
                lower=design.qf_k1_lower,
                upper=design.qf_k1_upper,
                initial=design.qf_k1_initial,
            ),
            "qd_k1": DesignVariable(
                lower=design.qd_k1_lower,
                upper=design.qd_k1_upper,
                initial=design.qd_k1_initial,
            ),
        },
        target=TargetBeta(
            beta_x_m=requirements.target_beta_x_m,
            beta_y_m=requirements.target_beta_y_m,
        ),
        optimizer=OptimizerConfig(
            generator="expected_improvement",
            seed=42,
            random_evaluations=requirements.random_evaluations,
            bayes_evaluations=requirements.bayes_evaluations,
        ),
    )
