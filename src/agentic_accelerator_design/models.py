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
