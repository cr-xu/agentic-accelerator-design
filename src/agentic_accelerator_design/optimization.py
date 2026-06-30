"""Xopt configuration and execution helpers."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Any, Literal, NamedTuple

from .models import (
    BeamInput,
    DesignRequest,
    DesignVariable,
    EvaluationResult,
    LatticeDesign,
    OptimizationIteration,
    OptimizationProblem,
    OptimizationResult,
    OptimizationSpec,
    ParetoPoint,
    ParsedRequirements,
    ResultRecord,
    SimulationResult,
    TargetTwiss,
)
from .simulation import (
    DEFAULT_NUM_PARTICLES,
    FodoSimulation,
    MissingDependencyError,
    simulate_design,
)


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


def build_optimization_problem(
    lattice: LatticeDesign, requirements: ParsedRequirements
) -> OptimizationProblem:
    """Planner-emitted bounds win; otherwise fall back to a physics-derived range from beam rigidity."""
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
                physics = _physics_bounds(field.name, el.kind, requirements.beam)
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
    if not variables:
        raise ValueError(
            "No tunable elements — no field has planner bounds or a physics "
            "default. Add Quadrupole/Sextupole/Solenoid/Corrector elements, or "
            "emit *_min/_max on a Dipole or Cavity."
        )
    objectives, description = _select_objectives(requirements.target)
    # Conservative default: a residual of 1.0 already means "100% off-target on
    # β" or "unit absolute error on α/ξ". Commit 2 will sharpen this from the
    # actual seed residuals before constructing the MOBO generator.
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
    target: TargetTwiss | None,
) -> tuple[dict[str, str], str]:
    """Split the user's target fields into independent MINIMIZE objectives, one per non-None field. Without a target, fall back to a two-objective β-minimization."""
    objectives: dict[str, str] = {}
    if target is None or not _has_any_target_or_chromaticity(target):
        objectives[_FINAL_BETA_X_OBJ] = "MINIMIZE"
        objectives[_FINAL_BETA_Y_OBJ] = "MINIMIZE"
        return objectives, (
            "Minimize β_x and β_y at the lattice exit (no target Twiss given)."
        )
    if target.beta_x_m is not None:
        objectives[_BETA_X_OBJ] = "MINIMIZE"
    if target.beta_y_m is not None:
        objectives[_BETA_Y_OBJ] = "MINIMIZE"
    if target.alpha_x is not None:
        objectives[_ALPHA_X_OBJ] = "MINIMIZE"
    if target.alpha_y is not None:
        objectives[_ALPHA_Y_OBJ] = "MINIMIZE"
    if target.chromaticity_x is not None:
        objectives[_CHROM_X_OBJ] = "MINIMIZE"
    if target.chromaticity_y is not None:
        objectives[_CHROM_Y_OBJ] = "MINIMIZE"
    description = _describe_target_match(target) + _describe_chromaticity(target)
    return objectives, description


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


def _twiss_match_terms(out, target) -> dict[str, float]:
    """Per-objective normalized squared residuals for the active Twiss targets."""
    terms: dict[str, float] = {}
    if target.beta_x_m is not None:
        terms[_BETA_X_OBJ] = ((out.beta_x_m - target.beta_x_m) / target.beta_x_m) ** 2
    if target.beta_y_m is not None:
        terms[_BETA_Y_OBJ] = ((out.beta_y_m - target.beta_y_m) / target.beta_y_m) ** 2
    if target.alpha_x is not None:
        terms[_ALPHA_X_OBJ] = (out.alpha_x - target.alpha_x) ** 2
    if target.alpha_y is not None:
        terms[_ALPHA_Y_OBJ] = (out.alpha_y - target.alpha_y) ** 2
    return terms


def evaluate_objectives(
    result: SimulationResult,
    problem: OptimizationProblem,
    requirements: ParsedRequirements,
    lattice: LatticeDesign | None = None,
    seed: int = 0,
) -> dict[str, float] | None:
    """Per-objective residuals at this evaluation, or None when the simulation failed/diverged. Chromaticity objectives need ``lattice`` to recompute ξ via three-energy tracking; if ``lattice`` is omitted they're silently dropped (matches the legacy scalar behavior)."""
    if result.status != "ok":
        return None
    out = result.outgoing
    target = requirements.target
    losses: dict[str, float] = {}

    if _FINAL_BETA_X_OBJ in problem.objectives:
        losses[_FINAL_BETA_X_OBJ] = float(out.beta_x_m)
    if _FINAL_BETA_Y_OBJ in problem.objectives:
        losses[_FINAL_BETA_Y_OBJ] = float(out.beta_y_m)

    if target is not None:
        twiss_terms = _twiss_match_terms(out, target)
        for name in (_BETA_X_OBJ, _BETA_Y_OBJ, _ALPHA_X_OBJ, _ALPHA_Y_OBJ):
            if name in problem.objectives and name in twiss_terms:
                losses[name] = twiss_terms[name]

        needs_chrom = (
            _CHROM_X_OBJ in problem.objectives or _CHROM_Y_OBJ in problem.objectives
        )
        if needs_chrom and lattice is not None:
            from .chromaticity import compute_chromaticity

            chrom = compute_chromaticity(requirements, lattice, seed=seed)
            if not chrom.well_defined:
                # Unstable lattice — treat the whole evaluation as infeasible
                # rather than reporting a partial objective vector.
                return None
            # Floor the denominator at 0.1 so a target of 0 stays well-scaled.
            if (
                _CHROM_X_OBJ in problem.objectives
                and target.chromaticity_x is not None
                and chrom.xi_x is not None
            ):
                denom = max(abs(target.chromaticity_x), 0.1)
                losses[_CHROM_X_OBJ] = (
                    (chrom.xi_x - target.chromaticity_x) / denom
                ) ** 2
            if (
                _CHROM_Y_OBJ in problem.objectives
                and target.chromaticity_y is not None
                and chrom.xi_y is not None
            ):
                denom = max(abs(target.chromaticity_y), 0.1)
                losses[_CHROM_Y_OBJ] = (
                    (chrom.xi_y - target.chromaticity_y) / denom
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


def _has_any_target_or_chromaticity(target: TargetTwiss) -> bool:
    return _has_any_target(target) or _has_chromaticity_target(target)


def _has_any_target(target: TargetTwiss) -> bool:
    return any(
        getattr(target, f) is not None
        for f in ("beta_x_m", "beta_y_m", "alpha_x", "alpha_y")
    )


def _describe_target_match(target: TargetTwiss) -> str:
    parts = []
    if target.beta_x_m is not None:
        parts.append(f"β_x → {target.beta_x_m:g} m")
    if target.beta_y_m is not None:
        parts.append(f"β_y → {target.beta_y_m:g} m")
    if target.alpha_x is not None:
        parts.append(f"α_x → {target.alpha_x:g}")
    if target.alpha_y is not None:
        parts.append(f"α_y → {target.alpha_y:g}")
    if not parts:
        return ""
    return "Match target Twiss: " + ", ".join(parts) + "."


def _has_chromaticity_target(target: TargetTwiss) -> bool:
    return target.chromaticity_x is not None or target.chromaticity_y is not None


def _describe_chromaticity(target: TargetTwiss) -> str:
    parts = []
    if target.chromaticity_x is not None:
        parts.append(f"ξ_x → {target.chromaticity_x:g}")
    if target.chromaticity_y is not None:
        parts.append(f"ξ_y → {target.chromaticity_y:g}")
    if not parts:
        return ""
    return " Correct chromaticity: " + ", ".join(parts) + "."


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
) -> OptimizationResult:
    """`seed` is reused for every per-evaluation simulation so the particle realization is fixed across BO steps; otherwise sampling noise drowns the real signal in the BO surface. Commit 1: every problem uses the legacy single-objective EI path on the Chebyshev scalarization of the per-objective residuals; commit 2 will add a MOBO branch for multi-objective problems."""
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
        sim = simulate_design(beam, tuned, seed=seed, num_particles=num_particles)
        return evaluate_objectives(sim, problem, requirements, lattice=tuned, seed=seed)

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


def build_optimization_spec(request: DesignRequest) -> OptimizationSpec:
    vocs = {
        "variables": {
            name: [variable.lower, variable.upper]
            for name, variable in request.variables.items()
        },
        "objectives": {"beta_loss": "MINIMIZE"},
        "observables": ["beta_x_m", "beta_y_m"],
    }
    generator = {
        "name": "expected_improvement",
        "seed": request.optimizer.seed,
    }
    return OptimizationSpec(
        generator=generator,
        vocs=vocs,
        seed=request.optimizer.seed,
        random_evaluations=request.optimizer.random_evaluations,
        bayes_evaluations=request.optimizer.bayes_evaluations,
    )


class XoptRunner:
    def run(
        self,
        request: DesignRequest,
        simulation: FodoSimulation,
        spec: OptimizationSpec,
    ) -> ResultRecord:
        initial = simulation.evaluate(request.initial_parameters)
        history = [initial.model_dump(mode="json") | {"source": "initial"}]

        try:
            from xopt import VOCS, Evaluator, Xopt

            try:
                from xopt.generators.bayesian import ExpectedImprovementGenerator
            except ImportError:
                from xopt.generators.bayesian.expected_improvement import (
                    ExpectedImprovementGenerator,
                )
        except ImportError as exc:  # pragma: no cover - depends on uv sync.
            raise MissingDependencyError(
                "Xopt execution requires `xopt`; run `uv sync`."
            ) from exc

        def evaluate(inputs: dict[str, float]) -> dict[str, float]:
            result = simulation.evaluate(inputs)
            return {
                "beta_x_m": result.beta_x_m,
                "beta_y_m": result.beta_y_m,
                "beta_loss": result.beta_loss,
            }

        vocs = VOCS(**spec.vocs)
        generator = ExpectedImprovementGenerator(vocs=vocs)
        evaluator = Evaluator(function=evaluate)
        xopt = Xopt(generator=generator, evaluator=evaluator, vocs=vocs)
        _seed_generator(generator, spec.seed)

        xopt.random_evaluate(spec.random_evaluations)
        for _ in range(spec.bayes_evaluations):
            xopt.step()

        rows = _records_from_xopt_data(xopt.data)
        history.extend(rows)
        best = _best_row(history)
        return ResultRecord(
            status="success",
            initial_loss=initial.beta_loss,
            best_loss=float(best["beta_loss"]),
            best_parameters={
                "qf_k1": float(best["qf_k1"]),
                "qd_k1": float(best["qd_k1"]),
            },
            final_beta={
                "beta_x_m": float(best["beta_x_m"]),
                "beta_y_m": float(best["beta_y_m"]),
            },
            history=history,
        )


def _seed_generator(generator: object, seed: int) -> None:
    for attr in ("random_state", "seed"):
        if hasattr(generator, attr):
            try:
                setattr(generator, attr, seed)
                return
            except Exception:
                return


def _records_from_xopt_data(data: Any) -> list[dict[str, Any]]:
    if hasattr(data, "to_dict"):
        records = data.to_dict(orient="records")
    else:
        records = list(data)
    return [_clean_record(record) | {"source": "xopt"} for record in records]


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: _to_json_scalar(value) for key, value in record.items()}


def _to_json_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _best_row(history: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        (row for row in history if "beta_loss" in row),
        key=lambda row: float(row["beta_loss"]),
    )
