"""Validated data models for the dashboard pipeline."""

import math
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PrivateAttr,
    computed_field,
    field_validator,
    model_validator,
)


class TwissPlane(BaseModel):
    beta_m: PositiveFloat
    alpha: float = 0.0
    dispersion_m: float = 0.0
    dispersion_prime: float = 0.0


class BeamInput(BaseModel):
    # Runtime tracking input. JSON artifacts and planner prompts carry only moments.
    _particle_beam: Any = PrivateAttr(default=None)

    particle: Literal["proton", "electron", "positron"] = "proton"
    energy_eV: PositiveFloat
    energy_spread: float = 0.0  # sigma_E / E, relative
    bunch_charge_C: float | None = None
    bunch_length_m: float | None = None
    twiss_x: TwissPlane
    twiss_y: TwissPlane
    emittance_x_normalized_m_rad: PositiveFloat
    emittance_y_normalized_m_rad: PositiveFloat


class NotesBundle(BaseModel):
    beam: str | None = None
    lattice: str | None = None
    goal: str | None = None


class BeamDescription(BaseModel):
    """Incoming beam supplied as a structured BeamInput (from natural language)."""

    kind: Literal["described"] = "described"
    beam: BeamInput


class GaussianProfile(BaseModel):
    """Uncoupled Gaussian source at a waist, with RMS widths in SI units."""

    kind: Literal["gaussian_profile"] = "gaussian_profile"
    particle: Literal["electron", "positron", "proton"] | None = None
    energy_eV: PositiveFloat | None = None
    rms_radius_m: PositiveFloat | None = None
    sigma_x_m: PositiveFloat | None = None
    sigma_y_m: PositiveFloat | None = None
    sigma_xp_rad: PositiveFloat | None = None
    sigma_yp_rad: PositiveFloat | None = None
    bunch_length_m: PositiveFloat | None = None
    energy_spread: float | None = Field(default=None, ge=0)
    bunch_charge_C: float | None = None

    @model_validator(mode="after")
    def check_widths(self) -> "GaussianProfile":
        if self.rms_radius_m is not None and (
            self.sigma_x_m is not None or self.sigma_y_m is not None
        ):
            raise ValueError("Specify either RMS radius or per-plane RMS sizes.")
        return self

    def tracking_input(self) -> BeamInput:
        from .simulation import REST_MASS_eV, momentum_eV_over_c, total_energy_eV

        sx, sy = self.sigma_x_m, self.sigma_y_m
        if self.rms_radius_m is not None:
            sx = sy = self.rms_radius_m / math.sqrt(2)
        missing = [
            label
            for label, value in (
                ("particle species", self.particle),
                ("kinetic energy", self.energy_eV),
                ("horizontal RMS size", sx),
                ("vertical RMS size", sy),
                ("horizontal RMS divergence", self.sigma_xp_rad),
                ("vertical RMS divergence", self.sigma_yp_rad),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "Complete the Gaussian profile for tracking: " + ", ".join(missing)
            )
        total = total_energy_eV(self.particle, self.energy_eV)
        bg = momentum_eV_over_c(total, self.particle) / REST_MASS_eV[self.particle]
        return BeamInput(
            particle=self.particle,
            energy_eV=self.energy_eV,
            energy_spread=self.energy_spread or 0.0,
            bunch_charge_C=self.bunch_charge_C,
            bunch_length_m=self.bunch_length_m,
            twiss_x=TwissPlane(beta_m=sx / self.sigma_xp_rad),
            twiss_y=TwissPlane(beta_m=sy / self.sigma_yp_rad),
            emittance_x_normalized_m_rad=bg * sx * self.sigma_xp_rad,
            emittance_y_normalized_m_rad=bg * sy * self.sigma_yp_rad,
        )


class BeamFileReference(BaseModel):
    """Incoming beam that lives in a server-side file (resolved by the ingestion layer)."""

    kind: Literal["file"] = "file"
    path: str


class PeriodicSolution(BaseModel):
    """Request for a matched periodic solution rather than a specific incoming beam.

    Carries the minimum reference-beam metadata Elegant needs to set
    ``p_central_mev`` (particle + energy) and downstream code needs for
    unit conversions (beam rigidity, k1 ↔ gradient). No Twiss / emittance
    fields — the whole point of matched=1 is that Elegant computes those
    from the closed-orbit + one-turn matrix rather than accepting them
    as input.
    """

    kind: Literal["periodic"] = "periodic"
    particle: Literal["electron", "positron", "proton"] = "electron"
    energy_eV: float = Field(default=1.0e9, gt=0.0)


def synthetic_beam_from_periodic(source: PeriodicSolution) -> BeamInput:
    """Fabricate a placeholder :class:`BeamInput` for periodic-mode runs.

    Some pipeline pieces (planner unit augmentation, chromaticity solver)
    need a beam only for reference-momentum lookups (β·γ, magnetic rigidity)
    and don't touch Twiss/emittance at all. This helper hands them a
    consistent stand-in whose particle + energy come from the periodic
    request and whose Twiss/emittance are placeholder floats — Elegant's
    matched=1 path ignores them, and any caller that DOES look at them
    for a periodic run is a bug we want to surface loudly.
    """
    return BeamInput(
        particle=source.particle,
        energy_eV=source.energy_eV,
        twiss_x=TwissPlane(beta_m=1.0, alpha=0.0),
        twiss_y=TwissPlane(beta_m=1.0, alpha=0.0),
        emittance_x_normalized_m_rad=1.0e-9,
        emittance_y_normalized_m_rad=1.0e-9,
    )


BeamSource = Annotated[
    Union[BeamDescription, BeamFileReference, PeriodicSolution, GaussianProfile],
    Field(discriminator="kind"),
]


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
    """Parsed design request.

    Deliberately loose: ``goal``, ``objectives``, ``constraints``, and
    ``available_elements`` are free-text. The important validation happens
    when this loose input is transformed into typed BO objectives (see
    ``optimization.derive_bo_objectives``) and typed lattice constraints
    (see ``planner.derive_lattice_constraints``). Structuring at parse time
    would prematurely constrain the LLM's reasoning — the transformation
    boundary is a much clearer place to schema-validate.
    """

    goal: str = Field(min_length=1)
    incoming: BeamSource
    objectives: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    available_elements: list[str] = Field(default_factory=list)
    tunable_element_kinds: list[str] = Field(default_factory=list)

    notes: NotesBundle = Field(default_factory=NotesBundle)
    # No upper bound on the model — the runtime cap comes from
    # RunConfig.mode (see run_config.max_budget). Keeping the Pydantic
    # ceiling here would prevent prod HPC runs from picking large budgets.
    optimization_budget: int | None = Field(default=None, ge=4)


def is_periodic_run(req: "ParsedRequirements") -> bool:
    """True when this run wants Elegant's periodic / matched-Twiss solver
    (ring cell, storage ring, etc.). Every place that would dispatch to a
    simulation should ask this instead of ``isinstance(req.incoming,
    PeriodicSolution)`` inline — keeps the periodic-detection policy in one
    spot so we can widen it later (e.g., rule-based safety net over the
    LLM parser's classification)."""
    return isinstance(req.incoming, PeriodicSolution)


def beam_for_pipeline(req: "ParsedRequirements") -> BeamInput:
    """Return a ``BeamInput`` that downstream steps can use for unit
    conversions and (for transport runs) actual tracking.

    For transport / file requests this delegates to :func:`resolved_beam`
    (so an unresolved BeamFileReference still surfaces as a pipeline bug).
    For periodic requests, returns the synthetic beam built from the
    PeriodicSolution's particle + energy — Elegant's matched=1 path
    ignores the Twiss/emittance placeholder values, but downstream code
    that needs a beam (planner unit augmentation, chromaticity solver's
    reference-momentum lookup) still gets a valid object rather than a
    ValueError.
    """
    if is_periodic_run(req):
        assert isinstance(req.incoming, PeriodicSolution)
        return synthetic_beam_from_periodic(req.incoming)
    return resolved_beam(req)


def resolved_beam(req: "ParsedRequirements") -> BeamInput:
    """Return the described-form ``BeamInput`` for downstream simulation.

    Raises ``ValueError`` when the request is for a periodic solution (there
    is no incoming beam to resolve — the pipeline must handle periodic at
    the ingestion layer via :func:`beam_for_pipeline`). Raises
    ``RuntimeError`` when ``incoming`` is still a file reference: that
    indicates the ingestion layer failed to resolve the file to a described
    beam before dispatching, which is a pipeline bug rather than a caller
    error.
    """
    source = req.incoming
    if isinstance(source, GaussianProfile):
        return source.tracking_input()
    if isinstance(source, BeamDescription):
        return source.beam
    if isinstance(source, BeamFileReference):
        raise RuntimeError(
            f"BeamFileReference({source.path!r}) reached resolved_beam; the "
            "ingestion layer must resolve file references to BeamDescription "
            "before dispatching to downstream steps."
        )
    if isinstance(source, PeriodicSolution):
        raise ValueError(
            "This request asks for a periodic solution; there is no incoming "
            "beam to resolve. Handle the periodic case at the pipeline level."
        )
    raise ValueError(f"Unknown BeamSource kind: {getattr(source, 'kind', source)!r}")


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


class _RFCavityBase(_ElementBase):
    voltage_V: float
    frequency_Hz: PositiveFloat
    phase_rad: float = 0.0
    voltage_V_min: float | None = None
    voltage_V_max: float | None = None
    phase_rad_min: float | None = None
    phase_rad_max: float | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "_RFCavityBase":
        _check_bounds_consistency(
            "voltage_V", self.voltage_V, self.voltage_V_min, self.voltage_V_max
        )
        _check_bounds_consistency(
            "phase_rad", self.phase_rad, self.phase_rad_min, self.phase_rad_max
        )
        return self


class Cavity(_RFCavityBase):
    """Accelerating cavity. Zero phase is on crest."""

    kind: Literal["cavity"] = "cavity"


class TransverseDeflectingCavity(_RFCavityBase):
    """Transverse RF kick. Zero phase is zero crossing; zero tilt is horizontal."""

    kind: Literal["transverse_deflecting_cavity"] = "transverse_deflecting_cavity"
    tilt_rad: float = 0.0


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
        TransverseDeflectingCavity,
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
    # Per-residual-key target value, populated when the objective program came
    # from the deterministic template composition (target values live in the
    # regex captures). ``None`` for LLM-generated programs where targets are
    # baked into the residual formula and can't be recovered structurally.
    # Consumed by the reporter to render target-vs-actual rows without needing
    # a typed-class round-trip.
    expected_targets: dict[str, float] | None = None
    # True when only one objective is active; run_optimization takes the
    # legacy ExpectedImprovement path in that case so the one-target run is
    # bit-for-bit comparable to pre-MOBO behavior.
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
                f"reference_point missing entries for objectives: {sorted(missing)}"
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
    # Per-objective vector; None when infeasible. Always populated on
    # feasible points so the MOBO branch and downstream UI can use it.
    losses: dict[str, float] | None = None
    is_best_so_far: bool


class ParetoPoint(BaseModel):
    """One non-dominated design from the MOBO front."""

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
    # Full Pareto front; single entry in single-objective mode.
    pareto_front: list[ParetoPoint] = Field(default_factory=list)
    # Index into pareto_front for the deterministically-recommended design.
    recommended_point_index: int | None = None
    best_params: dict[str, float]
    iterations: list[OptimizationIteration]
    total_iterations: int
    error: str | None = None


class MetricValue(BaseModel):
    """One named number in a StageReport — β_x at exit, ξ_x, initial vs
    best loss, etc. ``initial`` is optional so a metric that only reports
    the final value (e.g. Twiss at exit for a MinimizeFinalBeta stage)
    doesn't need to synthesize a start. ``delta`` is computed on the fly
    as ``value - initial`` when both are set; sense drives whether the
    frontend renders green/red for a positive vs negative delta."""

    name: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1, max_length=120)
    value: float
    unit: str = Field(default="", max_length=32)
    initial: float | None = None
    sense: Literal["lower_better", "higher_better"] = "lower_better"

    @computed_field
    @property
    def delta(self) -> float | None:
        if self.initial is None:
            return None
        return self.value - self.initial


class StageReport(BaseModel):
    """One entry in ReportOutput.stage_reports: what one stage produced,
    in a shape the reporter, the LLM prompt, and the frontend all read
    uniformly. status mirrors the SSE step enum ('done', 'skipped',
    'error'); the map from StageResult.status is StageResult.status='ok'
    → StageReport.status='done'."""

    stage_id: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=400)
    status: Literal["done", "skipped", "error"]
    kind: Literal["optimizer", "best-solution", "custom"] = "optimizer"
    metrics: list[MetricValue] = Field(default_factory=list)
    notes: str = Field(default="", max_length=800)
    initial_loss: float | None = None
    best_loss: float | None = None
    iterations: int = 0
    error: str | None = None

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> "StageReport":
        if self.status == "skipped" and (
            self.initial_loss is not None or self.best_loss is not None
        ):
            raise ValueError(
                "status='skipped' forbids initial_loss/best_loss "
                "(a skipped stage never ran an optimizer)"
            )
        if self.status == "error" and not self.error:
            raise ValueError("status='error' requires a non-empty error message")
        return self


class ReportOutput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    report: str
    # Per-stage summaries produced by the multi-stage orchestrator.
    # Default [] keeps every pre-step-4 legacy call byte-identical: an
    # empty list serialises to `"stage_reports": []` and existing readers
    # (which never referenced this key) ignore it.
    stage_reports: list[StageReport] = Field(default_factory=list)


class SparseVerdict(BaseModel):
    """LLM judgement of whether a lattice can be optimized to the user's goal."""

    feasible: bool
    reason: str = Field(min_length=1, max_length=600)
    confidence: Literal["low", "medium", "high"] = "medium"
    should_retry: bool = True


class RetryAttempt(BaseModel):
    """One design attempt captured during the outer loop. Winner is the
    lowest sparse_best_loss.

    Optional ``physics_snapshot`` fields populate on outer-loop
    ``redesign_topology`` retries (A2b path). They let the planner LLM
    read the failing lattice's actual tuned physics (Twiss at exit, loss
    trajectory, ObjectiveProgram rationale) alongside the judge's
    verdict summary, so it can reason about the results rather than
    only trusting the judge's compressed critique. Left ``None`` on the
    sparse-eval retry path (`_design_loop`) which builds a
    ``RetryAttempt`` BEFORE any real optimization runs and has nothing
    to snapshot yet.
    """

    attempt_index: int = Field(ge=1)
    lattice: LatticeDesign
    sim_status: Literal["ok", "failed"]
    verdict_reason: str = Field(min_length=1, max_length=800)
    verdict_confidence: Literal["low", "medium", "high"] | None = None
    was_feasible: bool = False
    sparse_best_loss: float | None = None
    # Physics snapshot (A2c). All optional so pre-A2c code paths
    # constructing RetryAttempt keep working unchanged. Designed to be
    # observables-AGNOSTIC — nothing is hardcoded to Twiss / a particular
    # SimulationBackend; whatever the LLM's ObjectiveProgram returned as
    # residual keys is what shows up in ``residuals``, and whatever the
    # SimulationOutput populated shows up in ``observables``. That way
    # the planner sees relevant data for ANY goal the LLM might chase
    # (Twiss match, ring ν/ξ, R_16 spectrometry, damping-time targets,
    # dynamic-aperture proxies, custom user-defined residuals).
    best_loss: float | None = None
    initial_loss: float | None = None
    # Downsampled loss trajectory (first / best / last few points) so
    # the planner sees the OPTIMIZER'S convergence pattern, not just
    # the final number. Bounded to keep the retry prompt from
    # exploding on long runs.
    loss_trace_sample: list[float] | None = None
    # The residual dict BO minimized at its best point — exactly what
    # the ObjectiveProgram's ``objective(sim_output)`` returned. Keys
    # are program-defined ('beta_x_match', 'chrom_x_match',
    # 'momentum_resolution', ...); values are the numbers BO drove to
    # (or failed to). This is the DIRECT signal of "what did the
    # optimizer actually accomplish"; the planner reads it to reason
    # about which residuals were unreachable on the failing topology.
    residuals: dict[str, float] | None = None
    # Adaptive observables dict — whatever the SimulationOutput
    # populated at the tuned-lattice exit that a physicist would want
    # to see. Populated by the server's snapshot helper walking the
    # available fields: Twiss exit for every backend, twiss_scalars
    # (ν, ξ, α_c, damping) when Elegant was matched=1, R_16 / R_56 if
    # matrix_R_cumulative is populated, normalized emittances if
    # Cheetah's per_element_full is present. Keys use physicist
    # notation ("beta_x_m [m]", "nu_x", "R_16 [m]") so the planner's
    # rendered prompt is human-readable.
    observables: dict[str, float] | None = None
    # The ObjectiveProgram's own rationale (short physics blurb the
    # LLM wrote when generating the residual function) — tells the
    # planner what the optimizer THOUGHT it was scoring, which the
    # judge may have critiqued indirectly.
    objective_program_rationale: str | None = None


class DesignVariable(BaseModel):
    lower: float
    upper: float
    initial: float
    # "user" tags variables that came from a StartRequest.vocs override,
    # bypassing the planner-emitted / physics-default range.
    bound_source: Literal["planner", "physics-default", "user"] | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "DesignVariable":
        if self.lower >= self.upper:
            raise ValueError("variable lower bound must be smaller than upper bound")
        if not self.lower <= self.initial <= self.upper:
            raise ValueError("variable initial value must be inside bounds")
        return self


class VocsVariable(BaseModel):
    """One user-declared tuning variable for the optimization-only fast path.

    ``initial`` is optional: when omitted, the pipeline reads the current
    value off the referenced lattice element so the user only has to think
    about bounds.
    """

    lower: float
    upper: float
    initial: float | None = None

    @model_validator(mode="after")
    def _bounds_are_ordered(self) -> "VocsVariable":
        if self.lower >= self.upper:
            raise ValueError("VocsVariable.lower must be strictly less than .upper")
        if self.initial is not None and not self.lower <= self.initial <= self.upper:
            raise ValueError("VocsVariable.initial must fall inside [lower, upper]")
        return self


class VocsOverride(BaseModel):
    """User-declared VOCS attached to a fast-path run.

    ``variables`` keys must be the same ``element_name.field_name`` strings
    the optimizer produces (e.g. ``"QF.k1_1_per_m2"``). ``objectives`` is
    forwarded to ``derive_bo_objectives`` unchanged, so any string the
    regex path recognizes (``"match beta_x = 3.0 m"`` etc.) works. Empty
    lists / dicts fall back to the same auto-derivation the LLM path uses.

    Precedence on the fast path: ``variables`` wins over any planner-emitted
    ``*_min``/``*_max`` on the lattice and over physics-default bounds;
    ``objectives`` wins over whatever the unified parser (LLM path or
    deterministic fallback) emitted for the run's objective list.
    """

    variables: dict[str, VocsVariable] = Field(default_factory=dict)
    objectives: list[str] = Field(default_factory=list)


class VerificationSummary(BaseModel):
    """Cheetah-vs-Elegant agreement report for a tuned lattice.

    Emitted by verification.py after the primary (Cheetah) simulation has
    already been shown to the user. Every diff field is None when the
    verifier failed or was skipped — consumers must gate on `status` first.
    """

    primary_backend: str
    verifier_backend: str
    status: Literal["ok", "failed", "skipped"]
    verifier_result: SimulationResult | None = None
    outgoing_beta_x_rel_diff: float | None = None
    outgoing_beta_y_rel_diff: float | None = None
    outgoing_alpha_x_abs_diff: float | None = None
    outgoing_alpha_y_abs_diff: float | None = None
    total_length_abs_diff_m: float | None = None
    agreement: Literal["good", "questionable", "poor", "unknown"] = "unknown"
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class VerificationPlan(BaseModel):
    """Instruction for the verification step: what to check, with which backends.

    Today built deterministically from RunConfig — one plan per run with
    primary=cheetah, verifier=elegant. Long-term an LLM verdict step can
    emit one plan per stage so different stages verify against different
    backends or skip verification entirely; consumers of compute_verification
    already accept whatever plan this hook produces.
    """

    should_run: bool
    primary_backend: str
    verifier_backend: str
    stage_label: str = "post-optimization"
    reason: str = "default policy for this run mode"


# ---------------------------------------------------------------------------
# Multi-stage orchestration
# ---------------------------------------------------------------------------
# StagePlan is an ordered list of StageSpec entries; the orchestrator walks
# it sequentially, feeding stage N's tuned lattice into stage N+1. Each
# StageSpec carves out a subset of the run's typed objectives (by index into
# run.typed_objectives) and optionally a subset of variables to tune;
# StageResult records what one stage produced; StageMemory threads frozen
# variable values across stages so stage N+1's optimizer doesn't re-tune
# knobs stage N already locked in.
#
# Deliberate shape notes:
# - StageSpec.objectives is a list of INDICES into the run's typed_objectives
#   list, not the objectives themselves. Loose-text subset checks against
#   LLM-generated content are fragile; indices make ordering + partitioning
#   unambiguous. The orchestrator resolves them on demand.
# - StageSpec.starting_lattice_from names a PRIOR stage's id whose tuned
#   lattice this stage starts from. None means "reset to run.lattice_design"
#   (the run's initial lattice); on the first stage None is the only valid
#   value. Forward references are rejected by StagePlan's validator.
# - StageMemory.frozen is a name→value map, not just names, so the
#   orchestrator's apply_parameters call has concrete values to seed with;
#   frozen_by_stage records which stage originated each value.


class StageSpec(BaseModel):
    """One optimization stage in an ordered StagePlan."""

    id: str = Field(pattern=r"^[a-z][a-z0-9-]*$", max_length=64)
    description: str = ""
    # Indices into the run's typed_objectives list. Non-empty: a stage with
    # no objectives has nothing to optimize.
    objectives: list[int] = Field(min_length=1)
    # Optional variable-name filters. Both empty (default) tunes every
    # variable build_optimization_problem produces. Include is intersection
    # with derived variables; exclude is set-subtract. Commit 6 wires these
    # into build_optimization_problem — they're inert until then.
    variables_include: list[str] = Field(default_factory=list)
    variables_exclude: list[str] = Field(default_factory=list)
    # Prior stage id whose tuned lattice this stage's optimizer starts from.
    # None on a non-first stage means "reset to run.lattice_design"; on the
    # first stage None is the only valid value. Forward references
    # (referencing a stage that comes later) are rejected by StagePlan.
    starting_lattice_from: str | None = None

    @model_validator(mode="after")
    def _validate_dedup_and_disjoint(self) -> "StageSpec":
        for label, xs in (
            ("objectives", self.objectives),
            ("variables_include", self.variables_include),
            ("variables_exclude", self.variables_exclude),
        ):
            if len(set(xs)) != len(xs):
                raise ValueError(f"{label} must be unique within a stage")
        overlap = set(self.variables_include) & set(self.variables_exclude)
        if overlap:
            raise ValueError(
                "variables_include and variables_exclude must be disjoint "
                f"(overlap: {sorted(overlap)})"
            )
        return self


class StagePlan(BaseModel):
    """Ordered list of StageSpec + metadata about how the plan was derived.

    ``derivation="one_per_objective"`` is the deterministic default; ``"llm"``
    is reserved for the multi-stage LLM planner that lands in a later step.
    """

    derivation: Literal["one_per_objective", "llm"] = "one_per_objective"
    stages: list[StageSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_ids_and_lattice_refs(self) -> "StagePlan":
        seen: set[str] = set()
        for stage in self.stages:
            if stage.id in seen:
                raise ValueError(f"duplicate stage id: {stage.id!r}")
            seen.add(stage.id)
        for i, stage in enumerate(self.stages):
            if stage.starting_lattice_from is None:
                continue
            prior_ids = {s.id for s in self.stages[:i]}
            if stage.starting_lattice_from not in prior_ids:
                raise ValueError(
                    f"stage {stage.id!r} starting_lattice_from="
                    f"{stage.starting_lattice_from!r} does not reference a "
                    "prior stage"
                )
        return self


class StageVerdict(BaseModel):
    """Per-stage LLM judgment attached to a StageResult by the step-5 judge.

    Annotation-only in step 5: the orchestrator stores and emits the verdict
    but never reads ``next_action`` or ``should_reoptimize`` for control
    flow. Step 6 will consume those fields to drive retries and plan-level
    aborts without moving the hook — it flips a switch, not a location.

    ``confidence`` is a numeric ``[0, 1]`` on purpose (not the sparse
    verdict's low/med/high enum): the step-6 selection function will
    weight retries by it, and starting numeric avoids a later migration.
    """

    feasible: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=600)
    should_reoptimize: bool = False
    # A2: ``redesign_topology`` is the outer-loop vote — the LLM has decided
    # this stage's LATTICE is wrong for the goal (not just under-converged
    # or unlucky-seeded, which are ``retry_same_stage``'s domain) and asks
    # the orchestrator to re-invoke the planner with a fresh topology.
    # Meant for cases like "chromaticity target missed and the tuned β_x
    # profile shows there's no dispersion generated anywhere — the LLM
    # topology has no dipole where one is needed." Orchestrator wiring
    # bounds this to ``max_plan_redesigns`` per run (see ``RunConfig``)
    # so an over-eager judge can't loop forever.
    next_action: Literal[
        "accept", "retry_same_stage", "redesign_topology", "abort_plan"
    ] = "accept"


class StageResult(BaseModel):
    """What one stage produced. ``error`` is required iff ``status='failed'``.

    ``problem`` is the ``OptimizationProblem`` the stage's optimizer ran
    against — populated by the orchestrator right after
    :func:`build_optimization_problem` returns. The reporter needs it to
    resolve variable metadata (bounds, names) and objective identity per
    stage, which ``optimization_result`` alone doesn't carry.

    ``verdict`` is the step-5 per-stage LLM judgment. Default ``None`` so
    every pre-step-5 caller (test fixtures, the fast path when no LLM is
    configured, and any legacy on-disk ``result.json`` written before step
    5) still constructs and validates cleanly. When populated, multi-stage
    ``result.json`` gains a ``"verdict": {...}`` object — 0-stage legacy
    runs never construct a StageResult, so their byte parity is unaffected.
    """

    stage_id: str
    # 'aborted' is the step-6 status for a stage whose optimizer produced a
    # usable OptimizationResult but whose LLM judge voted next_action=
    # 'abort_plan'. The tuned artifacts stay populated (unlike 'failed'
    # where the optimizer itself couldn't produce them), and no 'error'
    # string is required — the abort reason lives on verdict.reason.
    status: Literal["ok", "failed", "skipped", "aborted"]
    problem: OptimizationProblem | None = None
    optimization_result: OptimizationResult | None = None
    tuned_lattice: LatticeDesign | None = None
    simulation_result: SimulationResult | None = None
    exit_observables: dict[str, float] = Field(default_factory=dict)
    confirmed_residuals: dict[str, float] | None = None
    error: str | None = None
    verdict: StageVerdict | None = None
    # Step-6 per-stage retry history: earlier attempts whose verdicts said
    # retry_same_stage, in chronological order. The winning (accepted or
    # aborted) attempt is THIS StageResult; prior_attempts are the tries
    # that came before it. Default [] keeps every pre-step-6 legacy result
    # constructible and validating cleanly; the orchestrator + persistence
    # layer pop the key when the list is empty so single-attempt runs
    # produce byte-identical result.json output.
    prior_attempts: list["StageResult"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_error_iff_failed(self) -> "StageResult":
        if self.status == "failed" and not self.error:
            raise ValueError("status='failed' requires a non-empty error message")
        if self.status != "failed" and self.error is not None:
            raise ValueError("error may only be set when status='failed'")
        return self

    @model_validator(mode="after")
    def _validate_prior_attempts_not_nested(self) -> "StageResult":
        # Non-nesting invariant: retry history is one level deep. A
        # prior_attempts element with its OWN prior_attempts would let
        # the tree branch arbitrarily, which nothing in the pipeline
        # produces and which no consumer knows how to render.
        for pa in self.prior_attempts:
            if pa.prior_attempts:
                raise ValueError(
                    "prior_attempts entries must themselves have "
                    "prior_attempts=[]; retry history is one level deep"
                )
        return self


class StageMemory(BaseModel):
    """Cross-stage state threaded through run_stage_plan.

    ``frozen`` maps variable name → value locked by an earlier stage; the
    orchestrator seeds later stages' lattices with these via apply_parameters
    and (in commit 6) excludes them from the optimizer search space.
    ``frozen_by_stage`` records which stage originated each frozen value.
    """

    completed_stages: list[StageResult] = Field(default_factory=list)
    frozen: dict[str, float] = Field(default_factory=dict)
    frozen_by_stage: dict[str, str] = Field(default_factory=dict)
