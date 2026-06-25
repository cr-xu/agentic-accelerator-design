"""Xopt configuration and execution helpers."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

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
    """One tunable field on an element class.

    `conjugate` names the paired physical/normalized field that must be cleared
    when this one is overwritten so a stale value from the other representation
    doesn't leak into simulation.
    """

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
    """Conservative tunable range derived from beam rigidity and nominal hardware limits.

    Returns None when no defensible default exists for this (kind, field) and the
    optimizer should leave the field fixed unless the planner emits bounds.
    """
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
    """Emit one Xopt variable per tunable field. Planner-emitted bounds win;
    otherwise fall back to a physics-derived range from beam rigidity."""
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
            # Safety net: a planner-chosen initial outside the physics range
            # widens the bounds rather than rejecting the lattice.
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
    target = requirements.target
    if target is not None and _has_chromaticity_target(target):
        objective = "target_twiss_and_chromaticity_match"
        description = _describe_target_match(target) + _describe_chromaticity(target)
    elif target is not None and _has_any_target(target):
        objective = "target_twiss_match"
        description = _describe_target_match(target)
    else:
        objective = "minimize_final_beta_sum"
        description = "Minimize β_x + β_y at the lattice exit (no target Twiss given)."
    return OptimizationProblem(
        variables=variables,
        objective=objective,
        objective_description=description,
    )


def prune_nondispersive_sextupoles(
    problem: OptimizationProblem,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    threshold_m: float = 0.01,
) -> OptimizationProblem:
    """Drop Sextupole k2 variables whose element sits at |η_x| < threshold.

    A sextupole's chromatic kick scales as ``k2 · η_x``, so at zero dispersion
    its k2 has no effect on the loss surface and BO would just thrash. We
    move the variable from ``variables`` into ``variables_skipped`` with the
    reason recorded so the UI can surface it.

    Caller should run one ``simulate_design`` on the planner's lattice first;
    we look up dispersion at each sextupole's mid-point from ``per_element``.
    """
    if simulation.status != "ok" or not simulation.per_element:
        return problem
    # per_element[i] is the Twiss BEFORE element i (i=0 is the incoming beam);
    # per_element[i+1] is AFTER element i. The dispersion seen by element i
    # is best estimated as the mean of those two endpoints.
    points = simulation.per_element
    dropped: dict[str, str] = dict(problem.variables_skipped)
    new_variables = dict(problem.variables)
    for i, el in enumerate(lattice.elements):
        if el.kind != "sextupole":
            continue
        # i indexes into the lattice; per_element has len(elements)+1 entries
        # (points[i] is BEFORE element i, points[i+1] is AFTER).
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
        # If pruning removed every tunable variable, leave the original
        # problem alone — better to BO a useless surface than crash.
        return problem
    return problem.model_copy(
        update={"variables": new_variables, "variables_skipped": dropped}
    )


def apply_parameters(
    lattice: LatticeDesign, params: Mapping[str, float]
) -> LatticeDesign:
    """Return a copy of the lattice with any matching tunable-field values overwritten."""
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


def _twiss_match_terms(out, target) -> list[float]:
    terms: list[float] = []
    if target.beta_x_m is not None:
        terms.append(((out.beta_x_m - target.beta_x_m) / target.beta_x_m) ** 2)
    if target.beta_y_m is not None:
        terms.append(((out.beta_y_m - target.beta_y_m) / target.beta_y_m) ** 2)
    if target.alpha_x is not None:
        terms.append((out.alpha_x - target.alpha_x) ** 2)
    if target.alpha_y is not None:
        terms.append((out.alpha_y - target.alpha_y) ** 2)
    return terms


def evaluate_loss(
    result: SimulationResult,
    problem: OptimizationProblem,
    requirements: ParsedRequirements,
    lattice: LatticeDesign | None = None,
    seed: int = 0,
) -> float:
    """Returns +inf when tracking failed or diverged.

    The chromaticity-objective path needs the lattice to recompute ξ via
    three-energy tracking. Older callers that pass only ``requirements`` keep
    working as long as they aren't using ``target_twiss_and_chromaticity_match``.
    """
    if result.status != "ok":
        return float("inf")
    out = result.outgoing
    if problem.objective == "target_twiss_match":
        target = requirements.target
        if target is None:
            return 0.0
        return sum(_twiss_match_terms(out, target))
    if problem.objective == "minimize_final_beta_sum":
        return float(out.beta_x_m + out.beta_y_m)
    if problem.objective == "target_twiss_and_chromaticity_match":
        target = requirements.target
        if target is None:
            return 0.0
        terms = _twiss_match_terms(out, target)
        if lattice is None:
            # Caller didn't supply the lattice — skip the chromaticity term
            # rather than crashing. Sparse pre-eval can still rank attempts
            # by the Twiss part alone.
            return sum(terms)
        from .chromaticity import compute_chromaticity

        chrom = compute_chromaticity(requirements, lattice, seed=seed)
        if not chrom.well_defined:
            return float("inf")
        # Normalize by max(|target|, 0.1) so a target of 0 stays well-scaled
        # (otherwise dividing by 0 explodes).
        if target.chromaticity_x is not None and chrom.xi_x is not None:
            denom = max(abs(target.chromaticity_x), 0.1)
            terms.append(((chrom.xi_x - target.chromaticity_x) / denom) ** 2)
        if target.chromaticity_y is not None and chrom.xi_y is not None:
            denom = max(abs(target.chromaticity_y), 0.1)
            terms.append(((chrom.xi_y - target.chromaticity_y) / denom) ** 2)
        return sum(terms)
    raise ValueError(f"Unknown objective {problem.objective!r}")


def problem_to_xopt_vocs(problem: OptimizationProblem) -> dict[str, Any]:
    return {
        "variables": {
            name: [v.lower, v.upper] for name, v in problem.variables.items()
        },
        "objectives": {"loss": "MINIMIZE"},
    }


def suggest_budget(problem: OptimizationProblem) -> int:
    """Default total evaluation count when the user didn't specify one."""
    n = len(problem.variables)
    return max(20, min(100, 10 * n))


def split_budget(total: int) -> tuple[int, int]:
    """Split a total budget into (random_evaluations, bayes_evaluations). Reserves 1 for the planner's initial point so 1 + random + bayes == total."""
    total = max(4, total)
    remaining = total - 1
    random = max(2, remaining // 5)
    bayes = max(1, remaining - random)
    return random, bayes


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
    """Run Xopt over `problem`; iteration 0 is always the planner's initial design.

    `seed` is reused for every per-evaluation simulation so the particle
    realization is fixed across BO steps — without that the BO surface picks
    up sampling noise that masks the real signal.
    """
    state: dict[str, Any] = {
        "i": 0,
        "best_loss": float("inf"),
        "best_params": dict(problem.initial_point),
        "iterations": [],
        "initial_loss": None,
    }
    total = 1 + random_evaluations + bayes_evaluations

    def record(params: dict[str, float], loss: float) -> None:
        i = state["i"]
        is_best = loss < state["best_loss"]
        if is_best:
            state["best_loss"] = loss
            state["best_params"] = dict(params)
        if state["initial_loss"] is None:
            state["initial_loss"] = loss
        sanitized_loss = _sanitize_loss(loss)
        state["iterations"].append(
            OptimizationIteration(
                i=i, params=dict(params), loss=sanitized_loss, is_best_so_far=is_best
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
                }
            )

    def evaluate_at(params: dict[str, float]) -> float:
        tuned = apply_parameters(lattice, params)
        sim = simulate_design(beam, tuned, seed=seed, num_particles=num_particles)
        return evaluate_loss(sim, problem, requirements, lattice=tuned, seed=seed)

    initial_params = {k: float(v) for k, v in problem.initial_point.items()}
    record(initial_params, evaluate_at(initial_params))

    import torch

    saved_dtype = torch.get_default_dtype()
    try:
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
                "Optimization requires `xopt`; run `uv sync`."
            ) from exc

        def evaluator_fn(inputs: Mapping[str, Any]) -> dict[str, float]:
            if stop_event is not None and stop_event.is_set():
                return {"loss": float("inf")}
            params = {k: float(v) for k, v in inputs.items()}
            loss = evaluate_at(params)
            record(params, loss)
            # Clip divergent/NaN losses to a large-but-finite ceiling so the GP
            # noise model stays coherent. The earlier 1e30 clamp drowned out
            # variance among merely-bad random samples and prevented EI from
            # locating the seed's basin when random_evaluate hit wild k values.
            return {"loss": float(loss) if math.isfinite(loss) else 1.0e6}

        vocs = VOCS(**problem_to_xopt_vocs(problem))
        generator = ExpectedImprovementGenerator(vocs=vocs)
        evaluator_obj = Evaluator(function=evaluator_fn)
        xopt = Xopt(generator=generator, evaluator=evaluator_obj, vocs=vocs)
        _seed_generator(generator, seed)

        # Push the planner's seed point into Xopt's training data BEFORE BO
        # starts. Without this, Xopt's GP starts empty and EI can never locate
        # the seed's basin.
        seed_loss_recorded = state["best_loss"]
        if math.isfinite(seed_loss_recorded):
            try:
                import pandas as _pd

                xopt.add_data(
                    _pd.DataFrame(
                        [{**initial_params, "loss": float(seed_loss_recorded)}]
                    )
                )
            except Exception:
                pass

        # Replace Xopt's random_evaluate with PERTURBED-SEED exploration: N
        # samples drawn from a Gaussian centered on the planner's seed,
        # clamped to bounds. Random sampling across wide physics-default
        # bounds (e.g. k1 ∈ [-9, 9] for a 1 GeV quad) tends to land in
        # divergent regions where the simulation blows up; the loss gets
        # clamped to 1e6 and the GP variance becomes dominated by
        # catastrophe, preventing EI from refining around the seed.
        # Local perturbations give the GP useful gradient information near
        # the known-good basin while letting BO's acquisition function
        # explore further out from there.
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
            # Fallback: original random_evaluate behavior.
            xopt.random_evaluate(random_evaluations)

        try:
            for _ in range(bayes_evaluations):
                if stop_event is not None and stop_event.is_set():
                    break
                xopt.step()
        except Exception as exc:
            return OptimizationResult(
                status="failed",
                initial_loss=_sanitize_loss(state["initial_loss"]),
                best_loss=_sanitize_loss(state["best_loss"]),
                best_params=state["best_params"],
                iterations=state["iterations"],
                total_iterations=len(state["iterations"]),
                error=f"Xopt error: {exc}",
            )
    finally:
        torch.set_default_dtype(saved_dtype)

    if not math.isfinite(state["best_loss"]):
        return OptimizationResult(
            status="failed",
            initial_loss=_sanitize_loss(state["initial_loss"]),
            best_loss=None,
            best_params=state["best_params"],
            iterations=state["iterations"],
            total_iterations=len(state["iterations"]),
            error="Every evaluated point was infeasible.",
        )

    return OptimizationResult(
        status="ok",
        initial_loss=_sanitize_loss(state["initial_loss"]),
        best_loss=_sanitize_loss(state["best_loss"]),
        best_params=state["best_params"],
        iterations=state["iterations"],
        total_iterations=len(state["iterations"]),
    )


def _sanitize_loss(loss: float | None) -> float | None:
    if loss is None:
        return None
    return float(loss) if math.isfinite(loss) else None


def build_optimization_spec(request: DesignRequest) -> OptimizationSpec:
    """Build an Xopt Expected Improvement config for beta matching."""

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
    """Run the v1 optimization using Xopt."""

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
