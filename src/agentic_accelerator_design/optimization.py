"""Xopt configuration and execution helpers."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Any, Literal, NamedTuple

from .models import (
    BeamInput,
    DesignVariable,
    LatticeDesign,
    OptimizationIteration,
    OptimizationProblem,
    OptimizationResult,
    ParetoPoint,
    ParsedRequirements,
    SimulationResult,
    VocsVariable,
    resolved_beam,
)
from .objectives_transform import (
    ChromaticityMatch,
    FreeTextObjective,
    MinimizeFinalBeta,
    ObjectiveProgram,
    TwissMatch,
    TypedObjective,
    compile_objective_program,
    run_objective_program,
    transform_objectives_regex,
)
from .simulation import (
    DEFAULT_NUM_PARTICLES,
    MissingDependencyError,
    simulate_design,
    simulate_design_full,
)
from .simulation_backends.output import SimulationOutput

# Public alias kept until commit 3 of the objectives-transform sequence renames
# call sites (server.py, tests, exploratory). New code should call
# ``transform_objectives_regex`` directly.
derive_bo_objectives = transform_objectives_regex


class TunableField(NamedTuple):
    """`conjugate` is the paired physical/normalized field cleared on overwrite so a stale value from the other representation can't leak into simulation."""

    name: str
    conjugate: str | None = None


TUNABLE_FIELDS: dict[str, tuple[TunableField, ...]] = {
    "quadrupole": (TunableField("k1_1_per_m2", conjugate="gradient_T_per_m"),),
    "sextupole": (TunableField("k2_1_per_m3", conjugate="gradient2_T_per_m2"),),
    "solenoid": (TunableField("k_1_per_m", conjugate="field_T"),),
    "dipole": (TunableField("bend_angle_rad", conjugate="field_T"),),
    "hcor": (TunableField("angle_rad", conjugate="field_integral_T_m"),),
    "vcor": (TunableField("angle_rad", conjugate="field_integral_T_m"),),
    "cavity": (TunableField("voltage_V"), TunableField("phase_rad")),
}


_SPEED_OF_LIGHT_M_PER_S = 2.99792458e8

# Conservative nominal hardware ceilings used when deriving physics-default
# bounds from beam rigidity. These are intentionally pessimistic so the
# fallback search range never exceeds what real hardware could deliver.
_GRADIENT_T_PER_M_CEILING = 30.0  # high-gradient electromagnet quad
_SEXT_GRADIENT2_T_PER_M2_CEILING = 200.0  # strong chromaticity sextupole
_SOLENOID_FIELD_T_CEILING = 2.0  # warm-bore solenoid
_CORRECTOR_ANGLE_RAD_CEILING = 1.0e-3  # ±1 mrad steering


def _magnetic_rigidity_T_m(beam: BeamInput) -> float:
    """Bρ = p/q ≈ E/c in the ultra-relativistic limit; tolerable for V2 defaults."""
    return float(beam.energy_eV) / _SPEED_OF_LIGHT_M_PER_S


def _physics_bounds(
    field_name: str, kind: str, beam: BeamInput
) -> tuple[float, float] | None:
    """Conservative tunable range from beam rigidity × nominal hardware limits; None when no defensible default exists for this (kind, field)."""
    brho = _magnetic_rigidity_T_m(beam)
    if brho <= 0:
        return None
    if kind == "quadrupole" and field_name == "k1_1_per_m2":
        k = _GRADIENT_T_PER_M_CEILING / brho
        return (-k, k)
    if kind == "sextupole" and field_name == "k2_1_per_m3":
        k = _SEXT_GRADIENT2_T_PER_M2_CEILING / brho
        return (-k, k)
    if kind == "solenoid" and field_name == "k_1_per_m":
        k = _SOLENOID_FIELD_T_CEILING / brho
        return (-k, k)
    if kind in ("hcor", "vcor") and field_name == "angle_rad":
        return (-_CORRECTOR_ANGLE_RAD_CEILING, _CORRECTOR_ANGLE_RAD_CEILING)
    # Dipole bend angles set lattice geometry; cavity voltage/phase scale with
    # machine type. No defensible nominal — require explicit planner bounds.
    return None


def _variables_from_lattice(
    lattice: LatticeDesign, beam: BeamInput
) -> dict[str, DesignVariable]:
    variables: dict[str, DesignVariable] = {}
    for el in lattice.elements:
        for field in TUNABLE_FIELDS.get(el.kind, ()):
            value = getattr(el, field.name, None)
            if value is None:
                continue
            planner_lo = getattr(el, f"{field.name}_min", None)
            planner_hi = getattr(el, f"{field.name}_max", None)
            if planner_lo is not None and planner_hi is not None:
                lower, upper, source = (
                    float(planner_lo),
                    float(planner_hi),
                    "planner",
                )
            else:
                physics = _physics_bounds(field.name, el.kind, beam)
                if physics is None:
                    continue
                phys_lo, phys_hi = physics
                lower = float(planner_lo) if planner_lo is not None else phys_lo
                upper = float(planner_hi) if planner_hi is not None else phys_hi
                source = "physics-default"
            initial = float(value)
            # A planner-chosen initial outside the physics range widens the
            # bounds rather than rejecting the lattice.
            lower = min(lower, initial)
            upper = max(upper, initial)
            variables[f"{el.name}.{field.name}"] = DesignVariable(
                initial=initial, lower=lower, upper=upper, bound_source=source
            )
    return variables


def _variables_from_user_declaration(
    lattice: LatticeDesign, user_variables: dict[str, VocsVariable]
) -> dict[str, DesignVariable]:
    """Materialize user-declared VOCS into DesignVariables.

    Each key must reference a real ``{element_name}.{tunable_field}`` on
    the lattice. Missing initials fall back to the element's current value
    so the caller only has to think about bounds.
    """
    lattice_by_name = {el.name: el for el in lattice.elements}
    variables: dict[str, DesignVariable] = {}
    for name, decl in user_variables.items():
        if "." not in name:
            raise ValueError(
                f"vocs variable name {name!r} must be 'element.field' "
                "(e.g. 'QF.k1_1_per_m2')"
            )
        el_name, field_name = name.rsplit(".", 1)
        el = lattice_by_name.get(el_name)
        if el is None:
            raise ValueError(
                f"vocs variable {name!r} references unknown element {el_name!r}"
            )
        tunable = {tf.name for tf in TUNABLE_FIELDS.get(el.kind, ())}
        if field_name not in tunable:
            raise ValueError(
                f"vocs variable {name!r} references non-tunable field "
                f"{field_name!r} on {el.kind} {el_name!r}"
            )
        if decl.initial is not None:
            initial = float(decl.initial)
        else:
            current = getattr(el, field_name, None)
            if current is None:
                raise ValueError(
                    f"vocs variable {name!r} has no initial and the lattice "
                    f"element has no current value for {field_name!r}"
                )
            initial = float(current)
        # Widen if the seed sits outside the declared range — matches the
        # planner-emitted policy above so a lattice with a strong prior
        # value isn't rejected on the user's chosen bounds.
        lower = min(float(decl.lower), initial)
        upper = max(float(decl.upper), initial)
        variables[name] = DesignVariable(
            initial=initial, lower=lower, upper=upper, bound_source="user"
        )
    return variables


def build_optimization_problem(
    lattice: LatticeDesign,
    requirements: ParsedRequirements,
    user_variables: dict[str, VocsVariable] | None = None,
    typed_objectives: list[TypedObjective] | None = None,
    include_variables: list[str] | None = None,
    exclude_variables: list[str] | None = None,
) -> OptimizationProblem:
    """Planner-emitted bounds win; otherwise fall back to a physics-derived range from beam rigidity. When ``user_variables`` is set and non-empty, it REPLACES the auto-derived variables dict — every planner/physics bound is bypassed and only the declared names are tuned. Passing pre-computed ``typed_objectives`` skips the loose→typed transform — the server pre-computes it once per run so the LLM transform doesn't fire on every sparse-eval iteration. ``include_variables`` (intersection) and ``exclude_variables`` (set-subtract) narrow the derived variables dict — the multi-stage orchestrator uses these to tune only a stage's subset; both empty (default) means "tune everything derived"."""
    beam = resolved_beam(requirements)
    if user_variables:
        variables = _variables_from_user_declaration(lattice, user_variables)
    else:
        variables = _variables_from_lattice(lattice, beam)
    if include_variables is not None:
        variables = {k: v for k, v in variables.items() if k in include_variables}
        if not variables:
            raise ValueError(
                f"include_variables={include_variables} removed every derived "
                "variable; nothing left to tune."
            )
    if exclude_variables:
        variables = {k: v for k, v in variables.items() if k not in exclude_variables}
        if not variables:
            raise ValueError(
                f"exclude_variables={exclude_variables} removed every derived "
                "variable; nothing left to tune."
            )
    if not variables:
        raise ValueError(
            "No tunable elements — no field has planner bounds or a physics "
            "default. Add Quadrupole/Sextupole/Solenoid/Corrector elements, or "
            "emit *_min/_max on a Dipole or Cavity."
        )
    if typed_objectives is None:
        typed_objectives = transform_objectives_regex(requirements)
    objectives, description = _select_objectives(typed_objectives)
    # Conservative default: a residual of 1.0 already means "100% off-target on
    # β" or "unit absolute error on α/ξ". _build_mobo_xopt sharpens this from
    # the actual seed residuals before constructing the MOBO generator.
    reference_point = {name: 1.0 for name in objectives}
    return OptimizationProblem(
        variables=variables,
        objectives=objectives,
        reference_point=reference_point,
        objective_description=description,
        # Multi-objective problems take the MOBO branch in run_optimization; a
        # one-objective problem still uses the legacy single-objective EI path
        # so the simple case stays bit-for-bit comparable to pre-MOBO behavior.
        single_objective_fallback=len(objectives) <= 1,
    )


# Per-target-field objective names. Stable across runs because they end up in
# persisted artifacts, the LLM report prompt, and the verdict reason text.
_BETA_X_OBJ = "beta_x_match"
_BETA_Y_OBJ = "beta_y_match"
_ALPHA_X_OBJ = "alpha_x_match"
_ALPHA_Y_OBJ = "alpha_y_match"
_CHROM_X_OBJ = "chrom_x_match"
_CHROM_Y_OBJ = "chrom_y_match"
_FINAL_BETA_X_OBJ = "final_beta_x"
_FINAL_BETA_Y_OBJ = "final_beta_y"


def _select_objectives(
    objectives: list[TypedObjective],
) -> tuple[dict[str, str], str]:
    """Walk the typed BO objectives (produced by ``derive_bo_objectives``); emit one MINIMIZE BO name per matched Twiss/chromaticity field. Empty input falls back to a two-plane final-β minimization so a run always has something to optimize."""
    if not objectives:
        objectives = [MinimizeFinalBeta()]

    bo_objectives: dict[str, str] = {}
    description_parts: list[str] = []

    for obj in objectives:
        if isinstance(obj, MinimizeFinalBeta):
            planes = obj.planes or ["x", "y"]
            if "x" in planes:
                bo_objectives[_FINAL_BETA_X_OBJ] = "MINIMIZE"
            if "y" in planes:
                bo_objectives[_FINAL_BETA_Y_OBJ] = "MINIMIZE"
            names = ", ".join(f"β_{p}" for p in planes)
            description_parts.append(f"Minimize {names} at the lattice exit.")
        elif isinstance(obj, TwissMatch):
            if obj.beta_x_m is not None:
                bo_objectives[_BETA_X_OBJ] = "MINIMIZE"
            if obj.beta_y_m is not None:
                bo_objectives[_BETA_Y_OBJ] = "MINIMIZE"
            if obj.alpha_x is not None:
                bo_objectives[_ALPHA_X_OBJ] = "MINIMIZE"
            if obj.alpha_y is not None:
                bo_objectives[_ALPHA_Y_OBJ] = "MINIMIZE"
            desc = _describe_twiss_match(obj)
            if desc:
                description_parts.append(desc)
        elif isinstance(obj, ChromaticityMatch):
            if obj.chromaticity_x is not None:
                bo_objectives[_CHROM_X_OBJ] = "MINIMIZE"
            if obj.chromaticity_y is not None:
                bo_objectives[_CHROM_Y_OBJ] = "MINIMIZE"
            desc = _describe_chromaticity_match(obj)
            if desc:
                description_parts.append(desc)
        elif isinstance(obj, FreeTextObjective):
            # No BO objective — the executor cannot yet score free text.
            # Recorded in the description so the LLM judge/reporter sees it.
            description_parts.append(f"Note: {obj.description}")

    if not bo_objectives:
        # Every objective was a no-op (empty match or free text only).
        # Guarantee something to optimize so a run always has a scalar surface.
        bo_objectives[_FINAL_BETA_X_OBJ] = "MINIMIZE"
        bo_objectives[_FINAL_BETA_Y_OBJ] = "MINIMIZE"
        description_parts.append("Fall back to minimizing β_x and β_y at exit.")

    description = " ".join(description_parts) or "Minimize final β."
    return bo_objectives, description


def prune_nondispersive_sextupoles(
    problem: OptimizationProblem,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    threshold_m: float = 0.01,
) -> OptimizationProblem:
    """Drop Sextupole k2 variables whose element sits at |η_x| < threshold.

    A sextupole's chromatic kick scales as ``k2 · η_x``, so at zero dispersion
    its k2 has no effect on the loss surface and BO would just thrash.
    """
    if simulation.status != "ok" or not simulation.per_element:
        return problem
    # per_element has len(elements)+1 entries: points[i] is BEFORE element i,
    # points[i+1] is AFTER. Take the mean to estimate η_x at the element.
    points = simulation.per_element
    dropped: dict[str, str] = dict(problem.variables_skipped)
    new_variables = dict(problem.variables)
    for i, el in enumerate(lattice.elements):
        if el.kind != "sextupole":
            continue
        before = points[i] if i < len(points) else points[-1]
        after = points[i + 1] if (i + 1) < len(points) else points[-1]
        eta_x = 0.5 * (before.dispersion_x_m + after.dispersion_x_m)
        if abs(eta_x) < threshold_m:
            for field in TUNABLE_FIELDS.get("sextupole", ()):
                key = f"{el.name}.{field.name}"
                if key in new_variables:
                    new_variables.pop(key)
                    dropped[key] = (
                        f"η_x≈{eta_x:.3g} m at this sextupole is below the "
                        f"{threshold_m:g}-m dispersion threshold; k2 cannot "
                        "affect chromaticity here."
                    )
    if not new_variables:
        # Better to BO a useless surface than crash the run.
        return problem
    return problem.model_copy(
        update={"variables": new_variables, "variables_skipped": dropped}
    )


def apply_parameters(
    lattice: LatticeDesign, params: Mapping[str, float]
) -> LatticeDesign:
    new_elements = []
    for el in lattice.elements:
        updates: dict[str, Any] = {}
        for field in TUNABLE_FIELDS.get(el.kind, ()):
            key = f"{el.name}.{field.name}"
            if key in params:
                updates[field.name] = float(params[key])
                if field.conjugate is not None:
                    updates[field.conjugate] = None
        if updates:
            el = el.model_copy(update=updates)
        new_elements.append(el)
    return lattice.model_copy(update={"elements": new_elements})


def _twiss_match_terms(out, obj: TwissMatch) -> dict[str, float]:
    """Per-objective normalized squared residuals for the active TwissMatch fields."""
    terms: dict[str, float] = {}
    if obj.beta_x_m is not None:
        terms[_BETA_X_OBJ] = ((out.beta_x_m - obj.beta_x_m) / obj.beta_x_m) ** 2
    if obj.beta_y_m is not None:
        terms[_BETA_Y_OBJ] = ((out.beta_y_m - obj.beta_y_m) / obj.beta_y_m) ** 2
    if obj.alpha_x is not None:
        terms[_ALPHA_X_OBJ] = (out.alpha_x - obj.alpha_x) ** 2
    if obj.alpha_y is not None:
        terms[_ALPHA_Y_OBJ] = (out.alpha_y - obj.alpha_y) ** 2
    return terms


def evaluate_objectives(
    result: SimulationResult,
    problem: OptimizationProblem,
    requirements: ParsedRequirements,
    lattice: LatticeDesign | None = None,
    seed: int = 0,
    typed_objectives: list[TypedObjective] | None = None,
    objective_program: ObjectiveProgram | None = None,
    _compiled_program_fn: Callable[[Any], dict[str, float] | None] | None = None,
    sim_output: SimulationOutput | None = None,
) -> dict[str, float] | None:
    """Per-objective residuals at this evaluation, or None when the simulation failed/diverged.

    Chromaticity objectives need ``lattice`` to recompute ξ via three-energy
    tracking; if ``lattice`` is omitted they're silently dropped (matches the
    legacy scalar behavior). ``typed_objectives`` is the loose→typed transform
    result; the server pre-computes it once per run so the LLM transform doesn't
    re-fire on every Xopt evaluation.

    When ``objective_program`` (or the pre-compiled ``_compiled_program_fn``)
    is provided, the new path runs — the program's ``objective(sim_output)``
    callable produces the residual dict. When ``sim_output`` is also
    provided it's passed to the program AS-IS so programs can reach
    backend-native fields (CheetahOutput.per_element_full,
    ElegantOutput.per_element_full / matrix_R_cumulative / twiss_scalars);
    when only ``result`` is available we wrap it in a bare
    :class:`SimulationOutput` and programs can only read ``.result``.
    Returned residuals are filtered to ``problem.objectives.keys()`` so
    MOBO gets exactly the objectives it knows about; a program that
    returns none of the expected keys is treated as infeasible (returns
    None) the same way a sim failure is.
    """
    if result.status != "ok":
        return None
    if objective_program is not None or _compiled_program_fn is not None:
        fn = _compiled_program_fn
        if fn is None:
            fn = compile_objective_program(objective_program)
        # Prefer the real backend output when available (Cheetah/Elegant
        # subclass with per_element_full / matrix_R_cumulative / twiss_scalars)
        # so programs can reach backend-native fields; otherwise wrap the
        # flat SimulationResult in a bare SimulationOutput as before.
        wrapper = sim_output if sim_output is not None else SimulationOutput(result=result)
        # Pre-compute chromaticity and stuff it on the wrapper when the
        # problem asks for a ξ objective — the program's source has no way
        # to run a three-energy re-track itself, so we do it once per iteration
        # outside the sandbox and hand the result in via sim_output.chromaticity.
        needs_chrom = (
            _CHROM_X_OBJ in problem.objectives or _CHROM_Y_OBJ in problem.objectives
        )
        if needs_chrom and lattice is not None:
            from .chromaticity import compute_chromaticity

            wrapper.chromaticity = compute_chromaticity(
                requirements, lattice, seed=seed
            )
        else:
            wrapper.chromaticity = None
        program_losses = run_objective_program(fn, wrapper)
        if program_losses is None:
            return None
        filtered = {
            k: v for k, v in program_losses.items() if k in problem.objectives
        }
        return filtered if filtered else None
    out = result.outgoing
    losses: dict[str, float] = {}
    chrom_target: ChromaticityMatch | None = None

    if typed_objectives is None:
        typed_objectives = transform_objectives_regex(requirements)

    for obj in typed_objectives:
        if isinstance(obj, MinimizeFinalBeta):
            planes = obj.planes or ["x", "y"]
            if "x" in planes and _FINAL_BETA_X_OBJ in problem.objectives:
                losses[_FINAL_BETA_X_OBJ] = float(out.beta_x_m)
            if "y" in planes and _FINAL_BETA_Y_OBJ in problem.objectives:
                losses[_FINAL_BETA_Y_OBJ] = float(out.beta_y_m)
        elif isinstance(obj, TwissMatch):
            twiss_terms = _twiss_match_terms(out, obj)
            for name in (_BETA_X_OBJ, _BETA_Y_OBJ, _ALPHA_X_OBJ, _ALPHA_Y_OBJ):
                if name in problem.objectives and name in twiss_terms:
                    losses[name] = twiss_terms[name]
        elif isinstance(obj, ChromaticityMatch):
            # The chromaticity computation is expensive (three-energy tracking);
            # do it once even if both ξ_x and ξ_y are targeted.
            chrom_target = obj

    # Fallback for the "no objectives" case: _select_objectives injected a
    # MinimizeFinalBeta above, but the objectives list on requirements may
    # still be empty. Mirror that here so BO always gets a value.
    if _FINAL_BETA_X_OBJ in problem.objectives and _FINAL_BETA_X_OBJ not in losses:
        losses[_FINAL_BETA_X_OBJ] = float(out.beta_x_m)
    if _FINAL_BETA_Y_OBJ in problem.objectives and _FINAL_BETA_Y_OBJ not in losses:
        losses[_FINAL_BETA_Y_OBJ] = float(out.beta_y_m)

    needs_chrom = (
        _CHROM_X_OBJ in problem.objectives or _CHROM_Y_OBJ in problem.objectives
    )
    if needs_chrom and lattice is not None and chrom_target is not None:
        from .chromaticity import compute_chromaticity

        chrom = compute_chromaticity(requirements, lattice, seed=seed)
        if not chrom.well_defined:
            # Unstable lattice — treat the whole evaluation as infeasible
            # rather than reporting a partial objective vector.
            return None
        # Floor the denominator at 0.1 so a target of 0 stays well-scaled.
        if (
            _CHROM_X_OBJ in problem.objectives
            and chrom_target.chromaticity_x is not None
            and chrom.xi_x is not None
        ):
            denom = max(abs(chrom_target.chromaticity_x), 0.1)
            losses[_CHROM_X_OBJ] = (
                (chrom.xi_x - chrom_target.chromaticity_x) / denom
            ) ** 2
        if (
            _CHROM_Y_OBJ in problem.objectives
            and chrom_target.chromaticity_y is not None
            and chrom.xi_y is not None
        ):
            denom = max(abs(chrom_target.chromaticity_y), 0.1)
            losses[_CHROM_Y_OBJ] = (
                (chrom.xi_y - chrom_target.chromaticity_y) / denom
            ) ** 2
    return losses


def scalarize_objectives(losses: dict[str, float] | None) -> float:
    """L∞ (Chebyshev) distance to the ideal-zero point — the worst per-objective residual. Used as the back-compat scalar surface for the LLM judge, the runs index, and the per-iteration loss field. Picked over an L1 sum so the scalar matches `OptimizationResult.initial_loss`/`best_loss` exactly and "loss improved by X%" means "the worst-objective residual shrank by X%"."""
    if losses is None:
        return float("inf")
    if not losses:
        return 0.0
    return float(max(losses.values()))


def pick_recommended_point(
    pareto_front: list[ParetoPoint], objective_names: list[str]
) -> int | None:
    """Index of the Pareto point closest to the ideal-zero point under L∞ distance, tie-broken by L1 sum. Returns None for an empty front OR for empty objective_names (Chebyshev is undefined without axes — better to surface "no recommendation" than to crash on max() of an empty sequence)."""
    if not pareto_front or not objective_names:
        return None
    best_i = 0
    best_key: tuple[float, float] = (float("inf"), float("inf"))
    for i, point in enumerate(pareto_front):
        vals = [point.losses.get(name, float("inf")) for name in objective_names]
        chebyshev = max(vals)
        l1 = sum(vals)
        key = (chebyshev, l1)
        if key < best_key:
            best_key = key
            best_i = i
    return best_i


def _compute_pareto_front(
    iterations: list[OptimizationIteration], objective_names: list[str]
) -> list[ParetoPoint]:
    """Non-domination filter over the iteration history. ``a`` dominates ``b`` iff ``a`` is ≤ on every objective and strictly < on at least one. Infeasible points (losses is None or a non-finite entry) are dropped."""
    feasible: list[tuple[dict[str, float], dict[str, float]]] = [
        (dict(it.params), dict(it.losses))
        for it in iterations
        if it.losses is not None
        and all(math.isfinite(it.losses.get(n, float("inf"))) for n in objective_names)
    ]
    if not feasible:
        return []
    front: list[ParetoPoint] = []
    for i, (params_i, losses_i) in enumerate(feasible):
        dominated = False
        for j, (_, losses_j) in enumerate(feasible):
            if i == j:
                continue
            le_all = all(losses_j[n] <= losses_i[n] for n in objective_names)
            lt_any = any(losses_j[n] < losses_i[n] for n in objective_names)
            if le_all and lt_any:
                dominated = True
                break
        if not dominated:
            front.append(ParetoPoint(params=params_i, losses=losses_i))
    return front


def problem_to_xopt_vocs(problem: OptimizationProblem) -> dict[str, Any]:
    """For single-objective fallback, emit the legacy `{"loss": "MINIMIZE"}` shape so the EI evaluator's `{"loss": ...}` return stays valid. For multi-objective, hand MOBO the per-objective dict directly."""
    variables = {name: [v.lower, v.upper] for name, v in problem.variables.items()}
    if problem.single_objective_fallback:
        return {"variables": variables, "objectives": {"loss": "MINIMIZE"}}
    return {"variables": variables, "objectives": dict(problem.objectives)}


def suggest_budget(problem: OptimizationProblem) -> int:
    n = len(problem.variables)
    return max(20, min(100, 10 * n))


def split_budget(total: int) -> tuple[int, int]:
    """Reserves 1 slot for the planner's initial point so 1 + random + bayes == total."""
    total = max(4, total)
    remaining = total - 1
    random = max(2, remaining // 5)
    bayes = max(1, remaining - random)
    return random, bayes


def _describe_twiss_match(obj: TwissMatch) -> str:
    parts = []
    if obj.beta_x_m is not None:
        parts.append(f"β_x → {obj.beta_x_m:g} m")
    if obj.beta_y_m is not None:
        parts.append(f"β_y → {obj.beta_y_m:g} m")
    if obj.alpha_x is not None:
        parts.append(f"α_x → {obj.alpha_x:g}")
    if obj.alpha_y is not None:
        parts.append(f"α_y → {obj.alpha_y:g}")
    if not parts:
        return ""
    return "Match target Twiss: " + ", ".join(parts) + "."


def _describe_chromaticity_match(obj: ChromaticityMatch) -> str:
    parts = []
    if obj.chromaticity_x is not None:
        parts.append(f"ξ_x → {obj.chromaticity_x:g}")
    if obj.chromaticity_y is not None:
        parts.append(f"ξ_y → {obj.chromaticity_y:g}")
    if not parts:
        return ""
    return "Correct chromaticity: " + ", ".join(parts) + "."


def run_optimization(
    problem: OptimizationProblem,
    beam: BeamInput,
    lattice: LatticeDesign,
    requirements: ParsedRequirements,
    on_iteration: Callable[[dict[str, Any]], None] | None = None,
    random_evaluations: int = 5,
    bayes_evaluations: int = 20,
    seed: int = 42,
    stop_event: threading.Event | None = None,
    num_particles: int = DEFAULT_NUM_PARTICLES,
    typed_objectives: list[TypedObjective] | None = None,
    objective_program: ObjectiveProgram | None = None,
) -> OptimizationResult:
    """`seed` is reused for every per-evaluation simulation so the particle realization is fixed across BO steps; otherwise sampling noise drowns the real signal in the BO surface. ``typed_objectives`` is the pre-computed loose→typed transform result; when omitted the deterministic regex path runs once here and is reused for every evaluation. When ``objective_program`` is set, it wins: the program is compiled once at run start and its callable is threaded through evaluate_objectives on every iteration, so BO's loss surface is defined by the LLM-written Python source rather than the typed-class dispatch."""
    if typed_objectives is None:
        typed_objectives = transform_objectives_regex(requirements)
    compiled_program_fn = (
        compile_objective_program(objective_program)
        if objective_program is not None
        else None
    )
    objective_names = list(problem.objectives.keys())
    state: dict[str, Any] = {
        "i": 0,
        "best_loss": float("inf"),
        "best_losses": None,
        "best_params": dict(problem.initial_point),
        "iterations": [],
        "initial_loss": None,
        "initial_losses": None,
    }
    total = 1 + random_evaluations + bayes_evaluations

    def record(params: dict[str, float], losses: dict[str, float] | None) -> None:
        i = state["i"]
        scalar = scalarize_objectives(losses)
        is_best = scalar < state["best_loss"]
        if is_best:
            state["best_loss"] = scalar
            state["best_losses"] = dict(losses) if losses is not None else None
            state["best_params"] = dict(params)
        if i == 0:
            state["initial_loss"] = scalar
            state["initial_losses"] = dict(losses) if losses is not None else None
        sanitized_loss = _sanitize_loss(scalar)
        state["iterations"].append(
            OptimizationIteration(
                i=i,
                params=dict(params),
                loss=sanitized_loss,
                losses=dict(losses) if losses is not None else None,
                is_best_so_far=is_best,
            )
        )
        state["i"] += 1
        if on_iteration is not None:
            on_iteration(
                {
                    "i": i,
                    "loss": sanitized_loss,
                    "best_loss": _sanitize_loss(state["best_loss"]),
                    "params": dict(params),
                    "best_params": dict(state["best_params"]),
                    "is_best": is_best,
                    "total": total,
                    "losses": dict(losses) if losses is not None else None,
                }
            )

    def evaluate_at(params: dict[str, float]) -> dict[str, float] | None:
        tuned = apply_parameters(lattice, params)
        # Reach for the full backend output so LLM-written objective functions
        # can read backend-native fields (Cheetah per_element_full, Elegant
        # matrix_R_cumulative / twiss_scalars). Fall back to the flat result
        # for the typed-class path via .result.
        sim_output = simulate_design_full(
            beam, tuned, seed=seed, num_particles=num_particles
        )
        return evaluate_objectives(
            sim_output.result,
            problem,
            requirements,
            lattice=tuned,
            seed=seed,
            typed_objectives=typed_objectives,
            _compiled_program_fn=compiled_program_fn,
            sim_output=sim_output,
        )

    initial_params = {k: float(v) for k, v in problem.initial_point.items()}
    record(initial_params, evaluate_at(initial_params))

    import torch

    saved_dtype = torch.get_default_dtype()
    try:
        try:
            from xopt import VOCS, Evaluator, Xopt
        except ImportError as exc:  # pragma: no cover - depends on uv sync.
            raise MissingDependencyError(
                "Optimization requires `xopt`; run `uv sync`."
            ) from exc

        # xopt / botorch tensor math needs float64. xopt's package __init__
        # flips the default dtype at import time, so the FIRST run in a
        # process gets float64 "for free"; the finally-clause below then
        # restores the pre-import float32 and every subsequent run silently
        # regresses to float32. Under float32 the diverging-lattice
        # infeasibility test flips 'failed' → 'ok'. Pin float64 here so
        # every call is order-independent.
        torch.set_default_dtype(torch.float64)

        vocs = VOCS(**problem_to_xopt_vocs(problem))
        if problem.single_objective_fallback:
            xopt = _build_single_objective_xopt(
                vocs=vocs,
                evaluator_cls=Evaluator,
                xopt_cls=Xopt,
                seed=seed,
                stop_event=stop_event,
                evaluate_at=evaluate_at,
                record=record,
                initial_params=initial_params,
                initial_losses=state["initial_losses"],
            )
        else:
            xopt = _build_mobo_xopt(
                vocs=vocs,
                evaluator_cls=Evaluator,
                xopt_cls=Xopt,
                problem=problem,
                seed=seed,
                stop_event=stop_event,
                evaluate_at=evaluate_at,
                record=record,
                initial_params=initial_params,
                initial_losses=state["initial_losses"],
                objective_names=objective_names,
            )

        # Perturbed-seed exploration instead of uniform random_evaluate:
        # random sampling across wide physics-default bounds (k1 ∈ [-9, 9]
        # for a 1 GeV quad) lands in divergent regions where the loss clamps
        # to 1e6 and GP variance becomes dominated by catastrophe. Local
        # Gaussian perturbations give the GP useful gradient info near the
        # known-good basin while EI still explores further out.
        try:
            import numpy as _np

            rng = _np.random.default_rng(seed)
            perturbed: dict[str, list[float]] = {k: [] for k in initial_params}
            for _ in range(random_evaluations):
                for k, v in initial_params.items():
                    scale = max(abs(v), 1.0) * 0.25
                    sample = v + float(rng.normal(0, scale))
                    var = problem.variables[k]
                    sample = max(var.lower, min(var.upper, sample))
                    perturbed[k].append(sample)
            if random_evaluations > 0:
                xopt.evaluate_data(perturbed)
        except Exception:
            xopt.random_evaluate(random_evaluations)

        try:
            for _ in range(bayes_evaluations):
                if stop_event is not None and stop_event.is_set():
                    break
                xopt.step()
        except Exception as exc:
            return _build_result(
                state,
                objective_names,
                status="failed",
                error=f"Xopt error: {exc}",
            )
    finally:
        torch.set_default_dtype(saved_dtype)

    if not math.isfinite(state["best_loss"]):
        return _build_result(
            state,
            objective_names,
            status="failed",
            error="Every evaluated point was infeasible.",
        )

    return _build_result(state, objective_names, status="ok", error=None)


# MOBO evaluator returns this per-objective when the simulation failed: well
# above any sensible reference_point (default 1.0) so hypervolume isn't
# inflated, but finite so per-objective GPs don't choke on NaN/inf.
_MOBO_INFEASIBLE_VALUE = 1.0e6


def _build_single_objective_xopt(
    *,
    vocs,
    evaluator_cls,
    xopt_cls,
    seed: int,
    stop_event: threading.Event | None,
    evaluate_at: Callable[[dict[str, float]], dict[str, float] | None],
    record: Callable[[dict[str, float], dict[str, float] | None], None],
    initial_params: dict[str, float],
    initial_losses: dict[str, float] | None,
):
    """Legacy ExpectedImprovement path: log1p-compressed Chebyshev scalar, seed-injected GP. Active when only one objective is set."""
    try:
        from xopt.generators.bayesian import ExpectedImprovementGenerator
    except ImportError:
        from xopt.generators.bayesian.expected_improvement import (
            ExpectedImprovementGenerator,
        )

    def evaluator_fn(inputs: Mapping[str, Any]) -> dict[str, float]:
        if stop_event is not None and stop_event.is_set():
            return {"loss": float("inf")}
        params = {k: float(v) for k, v in inputs.items()}
        losses = evaluate_at(params)
        record(params, losses)
        return {"loss": _compress_for_gp(scalarize_objectives(losses))}

    generator = ExpectedImprovementGenerator(vocs=vocs)
    evaluator_obj = evaluator_cls(function=evaluator_fn)
    xopt = xopt_cls(generator=generator, evaluator=evaluator_obj, vocs=vocs)
    _seed_generator(generator, seed)

    # Seed Xopt's training data with the planner's initial point; without it
    # the GP starts empty and EI can never locate the seed's basin.
    if initial_losses is not None:
        try:
            import pandas as _pd

            scalar = scalarize_objectives(initial_losses)
            xopt.add_data(
                _pd.DataFrame([{**initial_params, "loss": _compress_for_gp(scalar)}])
            )
        except Exception:
            pass
    return xopt


def _build_mobo_xopt(
    *,
    vocs,
    evaluator_cls,
    xopt_cls,
    problem: OptimizationProblem,
    seed: int,
    stop_event: threading.Event | None,
    evaluate_at: Callable[[dict[str, float]], dict[str, float] | None],
    record: Callable[[dict[str, float], dict[str, float] | None], None],
    initial_params: dict[str, float],
    initial_losses: dict[str, float] | None,
    objective_names: list[str],
):
    """MOBO path: per-objective raw residuals (no log1p — hypervolume handles scale), reference point sharpened from the seed so the seed sits inside the hypervolume box even when its residuals exceed the declared default."""
    try:
        from xopt.generators.bayesian.mobo import MOBOGenerator
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise MissingDependencyError(
            "Multi-objective optimization requires `xopt` with MOBO support; "
            "run `uv sync`."
        ) from exc

    ref_point = dict(problem.reference_point)
    if initial_losses is not None:
        for name in objective_names:
            ref_point[name] = max(ref_point[name], 2.0 * initial_losses.get(name, 0.0))

    def evaluator_fn(inputs: Mapping[str, Any]) -> dict[str, float]:
        if stop_event is not None and stop_event.is_set():
            return {n: _MOBO_INFEASIBLE_VALUE for n in objective_names}
        params = {k: float(v) for k, v in inputs.items()}
        losses = evaluate_at(params)
        record(params, losses)
        if losses is None:
            return {n: _MOBO_INFEASIBLE_VALUE for n in objective_names}
        return {
            n: float(losses.get(n, _MOBO_INFEASIBLE_VALUE)) for n in objective_names
        }

    generator = MOBOGenerator(vocs=vocs, reference_point=ref_point)
    evaluator_obj = evaluator_cls(function=evaluator_fn)
    xopt = xopt_cls(generator=generator, evaluator=evaluator_obj, vocs=vocs)
    _seed_generator(generator, seed)

    if initial_losses is not None:
        try:
            import pandas as _pd

            row = {**initial_params}
            for n in objective_names:
                row[n] = float(initial_losses.get(n, _MOBO_INFEASIBLE_VALUE))
            xopt.add_data(_pd.DataFrame([row]))
        except Exception:
            pass
    return xopt


def _build_result(
    state: dict[str, Any],
    objective_names: list[str],
    *,
    status: Literal["ok", "failed"],
    error: str | None,
) -> OptimizationResult:
    """Assemble an OptimizationResult from the recorder state. The Pareto front is computed from the iteration history (non-domination filter), and the recommended point is the L∞-closest front entry to the ideal-zero. For single-objective the front degenerates to a single ParetoPoint at the best-recorded design."""
    iterations: list[OptimizationIteration] = state["iterations"]
    pareto_front = _compute_pareto_front(iterations, objective_names)
    recommended_index = pick_recommended_point(pareto_front, objective_names)

    if recommended_index is not None:
        best_point = pareto_front[recommended_index]
        best_losses = dict(best_point.losses)
        best_params = dict(best_point.params)
        best_scalar = scalarize_objectives(best_losses)
    else:
        best_losses = state["best_losses"]
        best_params = state["best_params"]
        best_scalar = state["best_loss"]

    if status == "failed" and not math.isfinite(best_scalar):
        best_scalar_out: float | None = None
    else:
        best_scalar_out = _sanitize_loss(best_scalar)

    return OptimizationResult(
        status=status,
        initial_loss=_sanitize_loss(state["initial_loss"]),
        best_loss=best_scalar_out,
        objective_names=list(objective_names),
        initial_losses=state["initial_losses"],
        best_losses=best_losses,
        pareto_front=pareto_front,
        recommended_point_index=recommended_index,
        best_params=best_params,
        iterations=iterations,
        total_iterations=len(iterations),
        error=error,
    )


def _sanitize_loss(loss: float | None) -> float | None:
    if loss is None:
        return None
    return float(loss) if math.isfinite(loss) else None


# Cap so even an inf/NaN sim still lands at a finite, bounded log value (~20).
# log1p(1e9) ≈ 20.7, log1p(1.0) ≈ 0.69, log1p(0.04) ≈ 0.039 — three decades
# of useful raw loss compress into a one-decade GP-friendly band.
_GP_LOSS_SENTINEL = 1.0e9


def _compress_for_gp(loss: float) -> float:
    """Log1p-compress the loss before handing it to the GP.

    Raw losses span 0.01 → 1e8 when the beam blows up at the bounds; that
    dynamic range destroys the GP's noise model and EI never locates the
    basin. log1p maps that into ~0.01 → ~18, so cliffs and good samples
    coexist on the same scale. Non-finite (failed sim) clamps to the
    sentinel so the GP still sees a definite-bad value.
    """
    if not math.isfinite(loss):
        loss = _GP_LOSS_SENTINEL
    return math.log1p(max(0.0, float(loss)))


def _seed_generator(generator: object, seed: int) -> None:
    for attr in ("random_state", "seed"):
        if hasattr(generator, attr):
            try:
                setattr(generator, attr, seed)
                return
            except Exception:
                return
