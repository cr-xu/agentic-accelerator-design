"""Xopt configuration and execution helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .models import DesignRequest, EvaluationResult, OptimizationSpec, ResultRecord
from .simulation import FodoSimulation, MissingDependencyError

EvalCallback = Callable[[dict[str, Any]], None]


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
        *,
        on_evaluation: EvalCallback | None = None,
    ) -> ResultRecord:
        initial = simulation.evaluate(request.initial_parameters)
        initial_record: dict[str, Any] = initial.model_dump(mode="json") | {
            "source": "initial"
        }
        history = [initial_record]
        if on_evaluation is not None:
            on_evaluation(initial_record)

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

        # Random phase — one at a time so callback fires per evaluation
        for _ in range(spec.random_evaluations):
            xopt.random_evaluate(1)
            rows = _records_from_xopt_data(xopt.data)
            if rows:
                row = rows[-1] | {"phase": "random"}
                history.append(row)
                if on_evaluation is not None:
                    on_evaluation(row)

        # Bayesian phase — one step at a time
        n_random = len(history) - 1  # subtract the initial record
        for _ in range(spec.bayes_evaluations):
            xopt.step()
            rows = _records_from_xopt_data(xopt.data)
            n_bayes_so_far = len(history) - 1 - n_random
            if len(rows) > n_random + n_bayes_so_far:
                row = rows[-1] | {"phase": "bayesian"}
                history.append(row)
                if on_evaluation is not None:
                    on_evaluation(row)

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
