"""Xopt configuration and execution helpers."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Any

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
from .simulation import FodoSimulation, MissingDependencyError, simulate_design


def build_optimization_problem(
    lattice: LatticeDesign, requirements: ParsedRequirements
) -> OptimizationProblem:
    """Pick every quadrupole's k1 as a tunable variable; derive the loss from `target` or fall back."""
    variables: dict[str, DesignVariable] = {}
    for el in lattice.elements:
        if el.kind != "quadrupole":
            continue
        initial = float(el.k1_1_per_m2) if el.k1_1_per_m2 is not None else 0.0
        lower, upper = _default_bounds(initial)
        variables[f"{el.name}.k1_1_per_m2"] = DesignVariable(
            initial=initial, lower=lower, upper=upper
        )
    if not variables:
        raise ValueError(
            "Lattice has no tunable quadrupoles — nothing to optimize."
        )
    if requirements.target is not None and _has_any_target(requirements.target):
        objective = "target_twiss_match"
        description = _describe_target_match(requirements.target)
    else:
        objective = "minimize_final_beta_sum"
        description = "Minimize β_x + β_y at the lattice exit (no target Twiss given)."
    return OptimizationProblem(
        variables=variables,
        objective=objective,
        objective_description=description,
    )


def apply_parameters(
    lattice: LatticeDesign, params: Mapping[str, float]
) -> LatticeDesign:
    """Return a copy of the lattice with the named `.k1_1_per_m2` values overwritten."""
    new_elements = []
    for el in lattice.elements:
        if el.kind == "quadrupole":
            key = f"{el.name}.k1_1_per_m2"
            if key in params:
                el = el.model_copy(
                    update={
                        "k1_1_per_m2": float(params[key]),
                        "gradient_T_per_m": None,
                    }
                )
        new_elements.append(el)
    return lattice.model_copy(update={"elements": new_elements})


def evaluate_loss(
    result: SimulationResult,
    problem: OptimizationProblem,
    requirements: ParsedRequirements,
) -> float:
    """Returns +inf when tracking failed or diverged."""
    if result.status != "ok":
        return float("inf")
    out = result.outgoing
    if problem.objective == "target_twiss_match":
        target = requirements.target
        if target is None:
            return 0.0
        terms = []
        if target.beta_x_m is not None:
            terms.append(((out.beta_x_m - target.beta_x_m) / target.beta_x_m) ** 2)
        if target.beta_y_m is not None:
            terms.append(((out.beta_y_m - target.beta_y_m) / target.beta_y_m) ** 2)
        if target.alpha_x is not None:
            terms.append((out.alpha_x - target.alpha_x) ** 2)
        if target.alpha_y is not None:
            terms.append((out.alpha_y - target.alpha_y) ** 2)
        return sum(terms)
    if problem.objective == "minimize_final_beta_sum":
        return float(out.beta_x_m + out.beta_y_m)
    raise ValueError(f"Unknown objective {problem.objective!r}")


def problem_to_xopt_vocs(problem: OptimizationProblem) -> dict[str, Any]:
    return {
        "variables": {
            name: [v.lower, v.upper] for name, v in problem.variables.items()
        },
        "objectives": {"loss": "MINIMIZE"},
    }


def _default_bounds(initial: float) -> tuple[float, float]:
    magnitude = max(abs(initial), 1.0)
    return (-2.0 * magnitude, 2.0 * magnitude)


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
    return "Match target Twiss: " + ", ".join(parts) + "."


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
) -> OptimizationResult:
    """Run Xopt over `problem`; iteration 0 is always the planner's initial design."""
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
        sim = simulate_design(beam, tuned)
        return evaluate_loss(sim, problem, requirements)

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
            return {"loss": float(loss) if math.isfinite(loss) else 1.0e30}

        vocs = VOCS(**problem_to_xopt_vocs(problem))
        generator = ExpectedImprovementGenerator(vocs=vocs)
        evaluator_obj = Evaluator(function=evaluator_fn)
        xopt = Xopt(generator=generator, evaluator=evaluator_obj, vocs=vocs)
        _seed_generator(generator, seed)

        try:
            xopt.random_evaluate(random_evaluations)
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
