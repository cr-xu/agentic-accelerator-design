"""Validated data models for the dashboard pipeline."""

from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    field_validator,
    model_validator,
)


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str


class AgentSetConfig(BaseModel):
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


class TwissPlane(BaseModel):
    beta_m: PositiveFloat
    alpha: float = 0.0
    dispersion_m: float = 0.0
    dispersion_prime: float = 0.0


class BeamInput(BaseModel):
    particle: Literal["proton", "electron", "positron"] = "proton"
    energy_eV: PositiveFloat
    energy_spread: float = 0.0  # sigma_E / E, relative
    bunch_charge_C: float | None = None
    bunch_length_m: float | None = None
    twiss_x: TwissPlane
    twiss_y: TwissPlane
    emittance_x_normalized_m_rad: PositiveFloat
    emittance_y_normalized_m_rad: PositiveFloat


class TargetTwiss(BaseModel):
    """Desired beam state at the lattice exit. Any subset may be specified."""

    beta_x_m: PositiveFloat | None = None
    alpha_x: float | None = None
    beta_y_m: PositiveFloat | None = None
    alpha_y: float | None = None
    dispersion_x_m: float | None = None
    dispersion_y_m: float | None = None
    # When set, the loss includes a chromaticity term (chromatic beta-beat
    # slope) so the optimizer can drive sextupoles to satisfy it. 0.0 means
    # full correction.
    chromaticity_x: float | None = None
    chromaticity_y: float | None = None


class NotesBundle(BaseModel):
    beam: str | None = None
    lattice: str | None = None
    goal: str | None = None


class TwissPoint(BaseModel):
    s_m: float
    beta_x_m: float
    alpha_x: float
    beta_y_m: float
    alpha_y: float
    sigma_x_m: float
    sigma_y_m: float
    energy_eV: float
    # Defaulted so artifacts written before per-element dispersion existed
    # still deserialize.
    dispersion_x_m: float = 0.0
    dispersion_y_m: float = 0.0


class SimulationResult(BaseModel):
    status: Literal["ok", "failed"]
    incoming: TwissPoint
    outgoing: TwissPoint
    per_element: list[TwissPoint]
    total_length_m: float
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class ParsedRequirements(BaseModel):
    summary: str
    beam: BeamInput
    target: TargetTwiss | None = None
    objective: str | None = None
    notes: NotesBundle = Field(default_factory=NotesBundle)
    optimization_budget: int | None = Field(default=None, ge=4, le=500)


def _check_bounds_consistency(
    field_name: str,
    value: float | None,
    lower: float | None,
    upper: float | None,
) -> None:
    """Each bound is optional; the value (if set) must lie inside whichever are present."""
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(
            f"{field_name}_min must be strictly less than {field_name}_max"
        )
    if value is not None:
        if lower is not None and value < lower:
            raise ValueError(f"{field_name} must be >= {field_name}_min")
        if upper is not None and value > upper:
            raise ValueError(f"{field_name} must be <= {field_name}_max")


class _ElementBase(BaseModel):
    name: str
    length_m: float = Field(default=0.0, ge=0.0)


class Drift(_ElementBase):
    kind: Literal["drift"] = "drift"


class Quadrupole(_ElementBase):
    kind: Literal["quadrupole"] = "quadrupole"
    k1_1_per_m2: float | None = None
    gradient_T_per_m: float | None = None
    k1_1_per_m2_min: float | None = None
    k1_1_per_m2_max: float | None = None

    @model_validator(mode="after")
    def needs_strength(self) -> "Quadrupole":
        if self.k1_1_per_m2 is None and self.gradient_T_per_m is None:
            raise ValueError(
                "Quadrupole needs either k1_1_per_m2 (normalized) or gradient_T_per_m (physical)"
            )
        _check_bounds_consistency(
            "k1_1_per_m2", self.k1_1_per_m2, self.k1_1_per_m2_min, self.k1_1_per_m2_max
        )
        return self


class Sextupole(_ElementBase):
    kind: Literal["sextupole"] = "sextupole"
    k2_1_per_m3: float | None = None
    gradient2_T_per_m2: float | None = None
    k2_1_per_m3_min: float | None = None
    k2_1_per_m3_max: float | None = None

    @model_validator(mode="after")
    def needs_strength(self) -> "Sextupole":
        if self.k2_1_per_m3 is None and self.gradient2_T_per_m2 is None:
            raise ValueError(
                "Sextupole needs either k2_1_per_m3 (normalized) or gradient2_T_per_m2 (physical)"
            )
        _check_bounds_consistency(
            "k2_1_per_m3", self.k2_1_per_m3, self.k2_1_per_m3_min, self.k2_1_per_m3_max
        )
        return self


class Octupole(_ElementBase):
    kind: Literal["octupole"] = "octupole"
    k3_1_per_m4: float | None = None
    gradient3_T_per_m3: float | None = None

    @model_validator(mode="after")
    def needs_strength(self) -> "Octupole":
        if self.k3_1_per_m4 is None and self.gradient3_T_per_m3 is None:
            raise ValueError(
                "Octupole needs either k3_1_per_m4 (normalized) or gradient3_T_per_m3 (physical)"
            )
        return self


class Dipole(_ElementBase):
    kind: Literal["dipole"] = "dipole"
    bend_angle_rad: float | None = None
    field_T: float | None = None
    edge_angle_in_rad: float = 0.0
    edge_angle_out_rad: float = 0.0
    gap_m: float = 0.0
    fringe_field_integral: float = 0.0
    bend_angle_rad_min: float | None = None
    bend_angle_rad_max: float | None = None

    @model_validator(mode="after")
    def needs_bend(self) -> "Dipole":
        if self.bend_angle_rad is None and self.field_T is None:
            raise ValueError(
                "Dipole needs either bend_angle_rad (geometric) or field_T (physical)"
            )
        _check_bounds_consistency(
            "bend_angle_rad",
            self.bend_angle_rad,
            self.bend_angle_rad_min,
            self.bend_angle_rad_max,
        )
        return self


class Solenoid(_ElementBase):
    kind: Literal["solenoid"] = "solenoid"
    k_1_per_m: float | None = None
    field_T: float | None = None
    k_1_per_m_min: float | None = None
    k_1_per_m_max: float | None = None

    @model_validator(mode="after")
    def needs_strength(self) -> "Solenoid":
        if self.k_1_per_m is None and self.field_T is None:
            raise ValueError(
                "Solenoid needs either k_1_per_m (normalized) or field_T (physical axial B_z)"
            )
        _check_bounds_consistency(
            "k_1_per_m", self.k_1_per_m, self.k_1_per_m_min, self.k_1_per_m_max
        )
        return self


class Cavity(_ElementBase):
    kind: Literal["cavity"] = "cavity"
    voltage_V: float
    frequency_Hz: PositiveFloat
    phase_rad: float = 0.0
    voltage_V_min: float | None = None
    voltage_V_max: float | None = None
    phase_rad_min: float | None = None
    phase_rad_max: float | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "Cavity":
        _check_bounds_consistency(
            "voltage_V", self.voltage_V, self.voltage_V_min, self.voltage_V_max
        )
        _check_bounds_consistency(
            "phase_rad", self.phase_rad, self.phase_rad_min, self.phase_rad_max
        )
        return self


class HorizontalCorrector(_ElementBase):
    kind: Literal["hcor"] = "hcor"
    angle_rad: float | None = None
    field_integral_T_m: float | None = None
    angle_rad_min: float | None = None
    angle_rad_max: float | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "HorizontalCorrector":
        _check_bounds_consistency(
            "angle_rad", self.angle_rad, self.angle_rad_min, self.angle_rad_max
        )
        return self


class VerticalCorrector(_ElementBase):
    kind: Literal["vcor"] = "vcor"
    angle_rad: float | None = None
    field_integral_T_m: float | None = None
    angle_rad_min: float | None = None
    angle_rad_max: float | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "VerticalCorrector":
        _check_bounds_consistency(
            "angle_rad", self.angle_rad, self.angle_rad_min, self.angle_rad_max
        )
        return self


class Monitor(_ElementBase):
    kind: Literal["monitor"] = "monitor"


class Marker(_ElementBase):
    kind: Literal["marker"] = "marker"


Element = Annotated[
    Union[
        Drift,
        Quadrupole,
        Sextupole,
        Octupole,
        Dipole,
        Solenoid,
        Cavity,
        HorizontalCorrector,
        VerticalCorrector,
        Monitor,
        Marker,
    ],
    Field(discriminator="kind"),
]


class LatticeDesign(BaseModel):
    name: str
    description: str = ""
    elements: list[Element]

    @property
    def total_length_m(self) -> float:
        return sum(e.length_m for e in self.elements)


class OptimizationProblem(BaseModel):
    variables: dict[str, "DesignVariable"]
    # Per-objective minimize/maximize sense. Multi-objective when len > 1;
    # collapses to single-objective EI when len == 1 (single_objective_fallback).
    objectives: dict[str, Literal["MINIMIZE", "MAXIMIZE"]]
    # Upper-bound "still acceptable" residual per objective, used as the
    # hypervolume reference point by MOBO when len(objectives) > 1.
    reference_point: dict[str, float]
    objective_description: str
    # True when only one objective is active OR when MOBO is intentionally
    # disabled (commit 1 sets this for every problem so the legacy EI path
    # stays in charge; commit 2 will flip it on multi-objective problems).
    single_objective_fallback: bool = True
    # Variables the planner emitted that were deliberately removed from BO,
    # mapped to the human-readable reason (e.g. sextupoles whose chromatic
    # kick is zero by construction because η_x ≈ 0 at the element).
    variables_skipped: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_objective(cls, data: Any) -> Any:
        """Past-run reload: old artifacts carry `objective: Literal[...]` instead of `objectives: dict`. Map them forward so hydration doesn't fail."""
        if not isinstance(data, dict):
            return data
        if "objectives" in data:
            return data
        legacy = data.pop("objective", None)
        if legacy is None:
            return data
        data["objectives"] = {"legacy_loss": "MINIMIZE"}
        data.setdefault("reference_point", {"legacy_loss": 1.0})
        data.setdefault("single_objective_fallback", True)
        return data

    @model_validator(mode="after")
    def _validate_reference_point_matches_objectives(self) -> "OptimizationProblem":
        missing = set(self.objectives) - set(self.reference_point)
        if missing:
            raise ValueError(
                "reference_point missing entries for objectives: " f"{sorted(missing)}"
            )
        extra = set(self.reference_point) - set(self.objectives)
        if extra:
            raise ValueError(
                "reference_point has entries with no matching objective: "
                f"{sorted(extra)}"
            )
        return self

    @property
    def initial_point(self) -> dict[str, float]:
        return {name: v.initial for name, v in self.variables.items()}


class OptimizationIteration(BaseModel):
    """One evaluated point in the Xopt loop; loss is None when infeasible."""

    i: int
    params: dict[str, float]
    # Scalar summary kept for back-compat with past runs, the /api/runs index,
    # and the LLM judge in sparse-eval. Equals the L∞ (Chebyshev) distance to
    # the ideal-zero point over `losses`. None signals an infeasible point.
    loss: float | None
    # Per-objective vector; None when infeasible. Always populated on feasible
    # points so commit 2's MOBO branch and downstream UI can use it.
    losses: dict[str, float] | None = None
    is_best_so_far: bool


class ParetoPoint(BaseModel):
    """One non-dominated design from the MOBO front (populated by commit 2)."""

    params: dict[str, float]
    losses: dict[str, float]


class OptimizationResult(BaseModel):
    status: Literal["ok", "failed"]
    # Scalar summaries — L∞ (Chebyshev) distance to the ideal-zero point in
    # objective space at the seed and at the recommended point respectively.
    # Kept as floats for result.json / runs index / past-runs reload.
    initial_loss: float | None
    best_loss: float | None
    # Canonical objective order; drives every dict iteration in UI/report.
    objective_names: list[str] = Field(default_factory=list)
    # Per-objective values at the seed and at the recommended point.
    initial_losses: dict[str, float] | None = None
    best_losses: dict[str, float] | None = None
    # Full Pareto front (single entry in single-objective mode, populated by
    # commit 2 in MOBO mode).
    pareto_front: list[ParetoPoint] = Field(default_factory=list)
    # Index into pareto_front for the deterministically-recommended design.
    recommended_point_index: int | None = None
    best_params: dict[str, float]
    iterations: list[OptimizationIteration]
    total_iterations: int
    error: str | None = None


class ReportOutput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    report: str


class SparseVerdict(BaseModel):
    """LLM judgement of whether a lattice can be optimized to the user's goal."""

    feasible: bool
    reason: str = Field(min_length=1, max_length=600)
    confidence: Literal["low", "medium", "high"] = "medium"
    should_retry: bool = True


class RetryAttempt(BaseModel):
    """One design attempt captured during the outer loop. Winner is the lowest sparse_best_loss."""

    attempt_index: int = Field(ge=1)
    lattice: LatticeDesign
    sim_status: Literal["ok", "failed"]
    verdict_reason: str = Field(min_length=1, max_length=800)
    verdict_confidence: Literal["low", "medium", "high"] | None = None
    was_feasible: bool = False
    sparse_best_loss: float | None = None


class FodoTemplate(BaseModel):
    name: Literal["fixed_fodo"] = "fixed_fodo"
    drift_length_m: PositiveFloat
    quadrupole_length_m: PositiveFloat
    final_drift_length_m: PositiveFloat


class BeamTwiss(BaseModel):
    beta_x_m: PositiveFloat
    alpha_x: float
    beta_y_m: PositiveFloat
    alpha_y: float
    emittance_x_m_rad: PositiveFloat
    emittance_y_m_rad: PositiveFloat
    energy_eV: PositiveFloat


class DesignVariable(BaseModel):
    lower: float
    upper: float
    initial: float
    bound_source: Literal["planner", "physics-default"] | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "DesignVariable":
        if self.lower >= self.upper:
            raise ValueError("variable lower bound must be smaller than upper bound")
        if not self.lower <= self.initial <= self.upper:
            raise ValueError("variable initial value must be inside bounds")
        return self


class TargetBeta(BaseModel):
    beta_x_m: PositiveFloat
    beta_y_m: PositiveFloat


class OptimizerConfig(BaseModel):
    generator: Literal["expected_improvement"] = "expected_improvement"
    seed: int = 42
    random_evaluations: int = Field(default=5, ge=1)
    bayes_evaluations: int = Field(default=20, ge=1)


class DesignRequest(BaseModel):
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
    template: FodoTemplate
    beam: BeamTwiss
    lattice_metadata: dict[str, Any]


class OptimizationSpec(BaseModel):
    generator: dict[str, Any]
    vocs: dict[str, Any]
    seed: int
    random_evaluations: int
    bayes_evaluations: int


class RunSpec(BaseModel):
    backend: Literal["academy_local"] = "academy_local"
    request: DesignRequest
    simulation: SimulationSpec
    optimization: OptimizationSpec


class EvaluationResult(BaseModel):
    qf_k1: float
    qd_k1: float
    beta_x_m: float
    beta_y_m: float
    beta_loss: float


class ResultRecord(BaseModel):
    status: Literal["success", "failed"]
    initial_loss: float | None = None
    best_loss: float | None = None
    best_parameters: dict[str, float] = Field(default_factory=dict)
    final_beta: dict[str, float] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
